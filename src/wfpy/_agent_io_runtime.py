"""Internal helpers for agent chat history, config, and IO parsing."""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from wfpy import _port_types
from wfpy._action_keys import name_in, quoted
from wfpy._agent_tools_runtime import _resolve_api_key
from wfpy._agent_validation_runtime import _is_resource_type
from wfpy._file_names import name_part, output_file
from wfpy._node_rules import form_of, shown
from wfpy._stdio_runtime import say

logger = logging.getLogger("wfpy")

_RE_TRAILING_BACKTICKS = re.compile(r"\n?```\s*$")

SUMMARIZATION_PROMPT = (
    "You are a conversation summarizer. Condense the following conversation "
    "history into a concise summary that preserves all important facts, "
    "decisions, and context. Output ONLY the summary text — no preamble, "
    "no markdown fences, no JSON wrapping."
)

ChatMessage = dict[str, Any]
"""Type alias for persisted chat messages and provider continuation payloads."""


def trim_chat_history(history: list[ChatMessage], budget: int) -> list[ChatMessage]:
    """Keep at most *budget* messages, dropping oldest first.

    After trimming, drops leading non-user messages to avoid orphaned
    assistant/tool messages at the start.  Mutates *history* in-place.
    """

    if len(history) > budget:
        del history[: len(history) - budget]
    while history and history[0].get("role") != "user":
        history.pop(0)
    return history


def reply_ends_record(actor: Any) -> list[dict[str, Any]]:
    """An agent's ``replyEnds`` as a record says them, beside its
    ``chatHistory``: each the ``replyEnd`` of a reply, with ``fireCount``,
    the firing it came in (as the journal counts it), and ``message``, the index of the reply's
    message in the same record's ``chatHistory``. No request is made of it."""

    at = {id(message): index for index, message in enumerate(actor.chat_history)}
    return [
        {**end, "message": at[id(message)]}
        for message, end in getattr(actor, "reply_ends", [])
        if id(message) in at
    ]


def restore_reply_ends(actor: Any, history: list[ChatMessage], entry: dict[str, Any]) -> None:
    """Put back the ``replyEnds`` of *entry*, a record that `reply_ends_record`
    wrote beside *history*, the decoded ``chatHistory`` of the same record,
    each with its message; then keep those whose message *actor*'s history
    still holds (`keep_reply_ends`)."""

    restored: list[tuple[ChatMessage, dict[str, Any]]] = []
    for item in entry.get("replyEnds") or []:
        if not isinstance(item, dict):
            continue
        end = dict(item)
        at = end.pop("message", None)
        if isinstance(at, int) and not isinstance(at, bool) and 0 <= at < len(history):
            restored.append((history[at], end))
    actor.reply_ends = restored
    keep_reply_ends(actor)


def keep_reply_ends(actor: Any) -> None:
    """Keep the reply ends whose message is still in the history: one goes
    with its message, so they are bounded as the history is."""

    ends = getattr(actor, "reply_ends", None)
    if ends:
        held = {id(message) for message in actor.chat_history}
        actor.reply_ends = [(message, end) for message, end in ends if id(message) in held]


def bound_chat_history(history: list[ChatMessage], budget: int) -> list[ChatMessage]:
    """Keep at most *budget* messages of a history that is only shown, the
    newest kept. Mutates *history* in-place.

    :func:`trim_chat_history` also drops a leading message that is not the
    user's, which keeps the start of a request whole. This history is never
    sent, and a budget smaller than one exchange would leave nothing of it.
    """

    if budget > 0 and len(history) > budget:
        del history[: len(history) - budget]
    return history


def _build_summarization_payload(messages: list[ChatMessage]) -> str:
    """Render messages into a text block suitable for summarization."""

    parts: list[str] = []
    for message in messages:
        role = message.get("role", "unknown")
        content = message.get("content", "")
        parts.append(f"[{role}]: {content}")
    return "\n".join(parts)


def summarize_chat_history(
    history: list[ChatMessage],
    budget: int,
    provider: str,
    model: str,
    endpoint: str,
    api_key: str,
    timeout_ms: int = 30_000,
    verbose: bool = False,
    warn: Callable[[str, str], None] | None = None,
) -> list[ChatMessage]:
    """Summarize older messages, keeping *budget* - 1 recent ones.

    Makes a real HTTP request to the configured model. Falls back to
    ``trim_chat_history`` on failure.  Mutates *history* in-place.
    A summary cut at its limit, kept, and one with no text, which the trim
    replaces, are said by ``warn(kind, text)`` (``"summary-cut"``,
    ``"summary-empty"``); without it, by the ``wfpy`` logger.
    """

    def said(kind: str, text: str) -> None:
        if warn is not None:
            warn(kind, text)
        else:
            logger.warning("[wfpy][agent] warning: %s", text)

    if len(history) <= budget:
        return history

    try:
        import httpx
    except ImportError:
        return trim_chat_history(history, budget)

    recent_count = max(budget - 1, 1)
    split_index = len(history) - recent_count
    old_messages = history[:split_index]
    recent_messages = history[split_index:]

    payload_text = _build_summarization_payload(old_messages)

    try:
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if api_key:
            if provider == "anthropic":
                headers["x-api-key"] = api_key
                headers["anthropic-version"] = "2023-06-01"
            else:
                headers["Authorization"] = f"Bearer {api_key}"

        if provider == "anthropic":
            body: dict[str, Any] = {
                "model": model,
                "max_tokens": 1024,
                "system": SUMMARIZATION_PROMPT,
                "messages": [{"role": "user", "content": payload_text}],
            }
        else:
            body = {
                "model": model,
                "max_tokens": 1024,
                "messages": [
                    {"role": "system", "content": SUMMARIZATION_PROMPT},
                    {"role": "user", "content": payload_text},
                ],
            }

        resp = httpx.post(
            endpoint,
            json=body,
            headers=headers,
            timeout=timeout_ms / 1000,
        )
        resp.raise_for_status()
        data = resp.json()
        if provider == "anthropic":
            summary_text = data["content"][0]["text"]
            reason = data.get("stop_reason")
        else:
            summary_text = data["choices"][0]["message"]["content"]
            reason = data["choices"][0].get("finish_reason")
        if not isinstance(summary_text, str) or not summary_text.strip():
            # A summary with no text (a thinking model may spend its 1024
            # tokens on reasoning) would replace the older messages with
            # nothing: the sliding trim keeps the recent ones instead.
            said(
                "summary-empty",
                "the summary of the chat history has no text (finish reason "
                f"{reason}, wfpy's request sets max_tokens to 1024 for a summary); "
                "the history is trimmed to its newest messages instead",
            )
            raise ValueError(f"the summary has no text (finish reason {reason})")
        if reason in ("length", "max_tokens"):
            said(
                "summary-cut",
                "the summary of the chat history was cut at wfpy's limit of 1024 "
                f"tokens for a summary (finish reason {reason}); it is kept as it is",
            )

        history.clear()
        history.append(
            {
                "role": "user",
                "content": f"[Summary of prior conversation]\n{summary_text}",
            }
        )
        history.extend(recent_messages)
        if verbose:
            logger.info(
                "Chat history summarized (%d old -> 1 summary + %d recent)",
                len(old_messages),
                len(recent_messages),
            )
    except Exception as exc:  # noqa: BLE001
        if verbose:
            logger.warning(
                "Summarization failed (%s), falling back to sliding trim",
                exc,
            )
        trim_chat_history(history, budget)

    return history


def restore_chat_histories(
    plan: Any,
    prior_record: dict[str, Any],
) -> int:
    """Restore stateful agent chat histories from a prior run record.

    The record lists the actors of the top workflow, each by instance name.
    An agent of the plan's top workflow takes back the conversation of the
    entry of its name when `_checkpoint_runtime.resumes_conversation` says
    the entry is its own: recorded by a stateful agent of the same class, and
    the agent is stateful now. The record holds no nested agent, so none is
    restored.

    Returns the number of actors whose history was restored.
    """
    from wfpy._checkpoint_runtime import resumes_conversation

    entries: dict[str, dict[str, Any]] = {}
    for entry in prior_record.get("actors", []):
        instance_name = str(entry.get("instanceName", "")).strip()
        if instance_name:
            entries[instance_name] = entry

    def _sessions(entry: dict[str, Any]) -> dict[str, str]:
        session_map = entry.get("agentCliSessionIds")
        if not isinstance(session_map, dict):
            return {}
        normalized_sessions: dict[str, str] = {}
        for key, value in session_map.items():
            key_text = str(key).strip()
            if not key_text:
                continue
            value_text = str(value).strip() if isinstance(value, str) else ""
            if value_text:
                normalized_sessions[key_text] = value_text
        return normalized_sessions

    def _session_id_from_history(messages: list[ChatMessage]) -> str | None:
        for message in reversed(messages):
            role = str(message.get("role", "")).strip().lower()
            if role != "assistant":
                continue
            session_id = message.get("opencodeSessionID")
            if isinstance(session_id, str) and session_id.strip():
                return session_id.strip()
        return None

    restored = 0
    for actor in plan.actors:
        if actor.kind != "agent":
            continue
        entry = entries.get(actor.name)
        if entry is None:
            continue
        if not resumes_conversation(actor, entry):
            # Said, and not only counted: a record written before the rule
            # names no owner, and a renamed class is another agent.
            if entry.get("chatHistory"):
                logger.warning(
                    "--resume-chat-from: the conversation of '%s' in the run record is "
                    "not this agent's (recorded stateful=%s for %s, now stateful=%s for "
                    "%s): it starts afresh",
                    actor.name,
                    entry.get("stateful"),
                    entry.get("entityName"),
                    bool(actor.meta.agent_spec and actor.meta.agent_spec.stateful),
                    type(actor.instance).__name__,
                )
            continue
        meta = actor.meta
        prior = entry.get("chatHistory")
        if isinstance(prior, list) and prior:
            actor.chat_history.extend(prior)
            trim_chat_history(actor.chat_history, meta.agent_spec.context_budget)
            restore_reply_ends(actor, prior, entry)
            restored += 1
        prior_sessions = _sessions(entry)
        if prior_sessions:
            actor.agent_cli_session_ids.update(prior_sessions)
        elif not actor.agent_cli_session_ids:
            inferred_opencode = _session_id_from_history(actor.chat_history)
            if inferred_opencode:
                actor.agent_cli_session_ids["opencode"] = inferred_opencode

    return restored


def _read_agent_config(preferred_provider: str | None = None) -> dict[str, str | None]:
    """Read ``~/.config/wf-lang/config.json`` and merge with env vars.

    Returns ``{"provider", "token", "endpoint", "model"}`` — any may be None.
    Cascade (highest priority first): annotation → env → config → defaults.
    """

    file_cfg: dict[str, str] = {}
    provider_cfgs: dict[str, dict[str, str]] = {}

    cfg_path = Path.home() / ".config" / "wf-lang" / "config.json"
    try:
        raw = cfg_path.read_text()
        parsed = json.loads(raw)
        agent_block = parsed.get("agent") or {}
        for key in ("provider", "token", "endpoint", "model"):
            if key in agent_block:
                file_cfg[key] = str(agent_block[key])
        for name, block in (parsed.get("agents") or {}).items():
            provider_cfgs[name] = {
                key: str(value)
                for key, value in block.items()
                if key in ("provider", "token", "endpoint", "model")
            }
    except (OSError, json.JSONDecodeError, ValueError):
        pass

    env_provider = os.environ.get("WF_AGENT_PROVIDER")
    provider = preferred_provider or env_provider or file_cfg.get("provider") or "openai"

    provider_cfg = provider_cfgs.get(provider, {})

    token = (
        os.environ.get("WF_AGENT_TOKEN")
        or os.environ.get("AGENT_API_KEY")
        or _resolve_api_key(provider)
        or provider_cfg.get("token")
        or file_cfg.get("token")
    )

    endpoint = (
        os.environ.get("WF_AGENT_ENDPOINT")
        or provider_cfg.get("endpoint")
        or file_cfg.get("endpoint")
    )

    model = os.environ.get("WF_AGENT_MODEL") or provider_cfg.get("model") or file_cfg.get("model")

    return {
        "provider": provider,
        "token": token or None,
        "endpoint": endpoint or None,
        "model": model or None,
    }


def _type_to_say(desc: Any) -> str:
    """The type a model is told of a port, which its reply is held to: none
    for a text, a file or a port that takes any value."""
    if desc is None or _is_resource_type(desc.port_type):
        return ""
    form = form_of(desc)
    return "" if _port_types.takes(form, "") else form.text


def _build_agent_runtime_instruction(
    output_ports: dict[str, Any] | None = None,
    extra_rules: list[str] | None = None,
) -> str:
    """Build the system prompt that instructs the LLM on output format."""

    schema_hint = ""
    if output_ports:
        port_descs = []
        for port_name, desc in output_ports.items():
            ext = desc.ext if desc and desc.ext else ""
            type_text = _type_to_say(desc)
            said: list[str] = []
            if ext:
                said.append(f"format: {ext.lstrip('.')}")
            elif type_text:
                said.append(f"type: {type_text}")
            # A null is a value of such a port's, and is sent on it.
            if desc is not None and takes_null(desc):
                said.append("null allowed")
            port_descs.append(f"{port_name} ({'; '.join(said)})" if said else port_name)
        names = ", ".join(port_descs)
        schema_hint = (
            f" Declared output ports are: {names}. "
            "Respect the declared format for each port — e.g. a .json port must contain valid JSON content, a .md port must contain Markdown. "
            "Return exactly one JSON object with top-level key 'outputs' and one value for each declared output port."
        )
    extra = ""
    if extra_rules:
        extra = " " + " ".join(str(rule).strip() for rule in extra_rules if str(rule).strip())
    return (
        "You are executing a wfpy @agent task. "
        "Use only the JSON payload provided by the user message as task input context. "
        "Do not use @tool placeholders like {in.port} or {param.name}; those are not expanded for @agent tasks. "
        "Read input tokens from inputs.<port> and task parameters from parameters.<name>. "
        "For Resource/File ports, use resourceInputs.<port> for path/kind/existence metadata when present. "
        "When resourceInputs.<port>.originalPath or fileInputs.<port>.originalPath is present, treat path as the staged working copy and originalPath as read-only provenance metadata. "
        "For folder inputs, resourceInputs.<port>.listing contains the directory tree — use it to understand available files without needing a tool call. "
        "If the task skill references scripts, those paths are pre-resolved to absolute paths in the skill prompt. "
        "For File inputs, prefer fileInputs.<port>.content as text content "
        "and fileInputs.<port>.path as source metadata when present. "
        'Return only strict JSON in the shape {"outputs": {"<port>": <value>}}. '
        "Do not include markdown fences, explanations, commentary, or any text before or after the JSON. "
        "Do not return an empty response. "
        "Use exactly one value for each declared output port and no extra keys or prose. "
        f"{schema_hint}"
        "For File/Resource output ports produce the actual text content inline as the value - "
        "do NOT return file paths pointing to pre-existing files in the input directory. "
        "Give every declared output port a value in every reply: a reply that leaves a port out, "
        "or gives null to a port that does not say null allowed, is sent back to be fixed. "
        "Run extraction scripts or tools when needed and include the resulting content directly in your JSON output. "
        "If the task has exactly one File output, plain text is accepted as a fallback output value."
        f"{extra}"
    )


def _parse_json_from_text(text: str | None, ctx: str) -> dict[str, Any]:
    """Extract a JSON object from *text*, trying full parse then first/last braces."""

    if text is None:
        raise ValueError(f"Could not parse {ctx} as JSON object (empty response).")
    if not isinstance(text, str):
        text = str(text)

    def _try(s: str) -> dict[str, Any] | None:
        try:
            parsed = json.loads(s)
            if isinstance(parsed, dict):
                return parsed
        except (json.JSONDecodeError, ValueError):
            pass
        return None

    def _close_truncated_json_object(s: str) -> dict[str, Any] | None:
        candidate = s.strip()
        if not candidate.startswith("{"):
            return None
        stack: list[str] = []
        in_string = False
        escaped = False
        for ch in candidate:
            if in_string:
                if escaped:
                    escaped = False
                    continue
                if ch == "\\":
                    escaped = True
                    continue
                if ch == '"':
                    in_string = False
                continue
            if ch == '"':
                in_string = True
                continue
            if ch == "{":
                stack.append("}")
                continue
            if ch == "[":
                stack.append("]")
                continue
            if ch in "}]":
                if not stack or stack[-1] != ch:
                    return None
                stack.pop()
        if in_string:
            return None
        if not stack:
            return None
        repaired = candidate + "".join(reversed(stack))
        return _try(repaired)

    def _try_raw_dict_with_closer_trailing(s: str) -> dict[str, Any] | None:
        candidate = s.strip()
        if not candidate.startswith("{"):
            return None
        decoder = json.JSONDecoder()
        try:
            parsed, end = decoder.raw_decode(candidate)
        except json.JSONDecodeError:
            return None
        if not isinstance(parsed, dict):
            return None
        trailing = candidate[end:].strip()
        if not trailing or set(trailing) == {"}"}:
            return parsed
        return None

    result = _try(text.strip())
    if result is not None:
        return result
    result = _close_truncated_json_object(text)
    if result is not None:
        return result
    start = text.find("{")
    end = text.rfind("}")
    if start >= 0:
        result = _try_raw_dict_with_closer_trailing(text[start:])
        if result is not None:
            return result
    if start >= 0 and end > start:
        result = _try(text[start : end + 1])
        if result is not None:
            return result
    raise ValueError(f"Could not parse {ctx} as JSON object.")


def _normalize_agent_response_text(
    content: str | None,
    output_ports: dict[str, Any],
) -> str | None:
    """Repair one narrow malformed multi-output JSON shape.

    Some CLI agent turns occasionally emit a valid ``outputs`` object but place
    one or more declared output ports at the top level, sometimes followed only
    by stray closing braces. When the top-level extras are all declared outputs,
    normalize back to the canonical ``{"outputs": {...}}`` shape.
    """

    if content is None:
        return None

    content_text = str(content)
    stripped = content_text.strip()

    # Strip trailing markdown backtick fences leaked from agent output.
    stripped = _RE_TRAILING_BACKTICKS.sub("", stripped).rstrip()
    if stripped != content_text.strip():
        content_text = stripped
    if not stripped:
        return content_text

    if len(output_ports) == 1:
        single_port_name, single_desc = next(iter(output_ports.items()))
        ext = str(getattr(single_desc, "ext", "") or "").strip().lower()
        if ext in {".cpp", ".cc", ".cxx", ".c", ".h", ".hpp", ".cu"}:
            candidate_text = stripped
            if '"outputs"' in content_text and f'"{single_port_name}"' in content_text:
                extracted = _extract_wrapped_single_output_text(content_text, single_port_name)
                if isinstance(extracted, str) and extracted.strip():
                    candidate_text = extracted.strip()
            escaped_line_markers = [
                r"\n#include",
                r"\nextern",
                r"\nAICORE ",
                r"\ntemplate <",
                r"\nusing namespace ",
                r"\nnamespace ",
                r"\n#if",
                r"\n#ifdef",
            ]
            looks_like_json_wrapper = candidate_text.startswith("{") or candidate_text.startswith("[")
            if (
                not looks_like_json_wrapper
                and "\n" not in candidate_text
                and "\\n" in candidate_text
                and any(marker in candidate_text for marker in escaped_line_markers)
            ):
                try:
                    decoded_candidate = json.loads(f'"{candidate_text}"')
                except (json.JSONDecodeError, ValueError):
                    decoded_candidate = (
                        candidate_text.replace("\\n", "\n")
                        .replace("\\t", "\t")
                        .replace('\\"', '"')
                        .replace("\\\\", "\\")
                    )
                if isinstance(decoded_candidate, str) and "\n" in decoded_candidate:
                    candidate_text = decoded_candidate.strip()

            first_code_pos = _find_first_cpp_code_line_start(candidate_text)
            if first_code_pos is not None:
                if first_code_pos > 0:
                    prefix = candidate_text[:first_code_pos]
                    if "\n" in prefix and not _has_only_comments_before_code(prefix):
                        comment_preamble = _extract_trailing_comment_preamble(prefix)
                        if comment_preamble:
                            return comment_preamble.lstrip() + candidate_text[first_code_pos:]
                        return candidate_text[first_code_pos:].lstrip()
                if candidate_text != stripped:
                    return candidate_text
        return content_text

    if len(output_ports) < 2:
        return content_text

    try:
        parsed = json.loads(stripped)
    except (json.JSONDecodeError, ValueError):
        decoder = json.JSONDecoder()
        try:
            parsed, end = decoder.raw_decode(stripped)
        except json.JSONDecodeError:
            return content_text
        trailing = stripped[end:].strip()
        if trailing and set(trailing) != {"}"}:
            return content_text
    else:
        trailing = ""

    if not isinstance(parsed, dict):
        return content_text

    outputs_val = parsed.get("outputs")
    if not isinstance(outputs_val, dict):
        return content_text

    declared_set = set(output_ports.keys())
    misplaced_keys = [key for key in parsed if key in declared_set]
    if not misplaced_keys:
        return content_text

    allowed_top_level = {"outputs", "contextPatch", *declared_set}
    if any(key not in allowed_top_level for key in parsed):
        return content_text

    merged_outputs = dict(outputs_val)
    for key in misplaced_keys:
        value = parsed[key]
        if key in merged_outputs and merged_outputs[key] != value:
            return content_text
        merged_outputs[key] = value

    normalized: dict[str, Any] = {"outputs": merged_outputs}
    if "contextPatch" in parsed:
        normalized["contextPatch"] = parsed["contextPatch"]
    return json.dumps(normalized, separators=(",", ":"), default=str)


def _extract_wrapped_single_output_text(content_text: str, port_name: str) -> str | None:
    """Extract single-output text from malformed wrapped JSON-like payload.

    Handles common broken shapes such as:
    - {"outputs": {"Port": "..."}} with truncation outside string payload
    - nested escaped JSON text that still contains "outputs" / port marker
    """

    match = re.search(rf'"{re.escape(port_name)}"\s*:\s*"', content_text)
    if match is None:
        return None

    payload = content_text[match.end() :]
    chars: list[str] = []
    escaped = False
    for ch in payload:
        if escaped:
            chars.append(ch)
            escaped = False
            continue
        if ch == "\\":
            chars.append(ch)
            escaped = True
            continue
        if ch == '"':
            break
        chars.append(ch)

    raw = "".join(chars).strip()
    if not raw:
        return None

    try:
        decoded = json.loads(f'"{raw}"')
    except (json.JSONDecodeError, ValueError):
        decoded = (
            raw.replace("\\n", "\n").replace("\\t", "\t").replace('\\"', '"').replace("\\\\", "\\")
        )

    if not isinstance(decoded, str):
        return None
    return decoded if decoded.strip() else None


def _has_only_comments_before_code(prefix: str) -> bool:
    for line in prefix.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith(("//", "/*", "*", "*/")):
            continue
        return False
    return True


def _extract_trailing_comment_preamble(prefix: str) -> str:
    """Preserve a trailing comment banner when stripping leading prose."""

    lines = prefix.splitlines(keepends=True)
    start = len(lines)
    saw_comment = False

    for idx in range(len(lines) - 1, -1, -1):
        stripped = lines[idx].strip()
        if not stripped:
            if saw_comment:
                start = idx
            continue
        if stripped.startswith(("//", "/*", "*", "*/")):
            start = idx
            saw_comment = True
            continue
        break

    if start >= len(lines):
        return ""
    suffix = "".join(lines[start:])
    return suffix if _has_only_comments_before_code(suffix) else ""


def _find_first_cpp_code_line_start(text: str) -> int | None:
    """Return the first line-start that looks like actual C/C++ source."""

    code_line_patterns = (
        re.compile(r"^\s*#include\b"),
        re.compile(r'^\s*extern\s+"C"\b'),
        re.compile(r"^\s*AICORE\b"),
        re.compile(r"^\s*template\b"),
        re.compile(r"^\s*using\s+namespace\b"),
        re.compile(r"^\s*namespace\b"),
        re.compile(r"^\s*#if\b"),
        re.compile(r"^\s*#ifdef\b"),
        re.compile(r"^\s*#pragma\b"),
    )

    offset = 0
    for line in text.splitlines(keepends=True):
        if any(pattern.search(line) for pattern in code_line_patterns):
            return offset
        offset += len(line)

    if text and any(pattern.search(text) for pattern in code_line_patterns):
        return 0
    return None


class ReplyNotOfPort(ValueError):
    """An agent's reply gives a port a value of another type than the port
    takes, a null included. The message is for the model, which is asked
    again with it; the person reads `_node_rules.reply_refused`."""

    def __init__(self, port: str, desc: Any, value: Any) -> None:
        self.port = port
        self.form = form_of(desc)
        self.value = value
        given = "null" if value is None else shown(value)
        super().__init__(
            f"Output port {quoted(port)} takes {self.form.text}, and your reply gave it {given}."
        )


class ReplyLacksPorts(ValueError):
    """An agent's reply gives no value for ``ports``, output ports of the
    agent: a firing fills each one. The message is for the model, which is
    asked again with it; the person reads `_node_rules.reply_lacks`."""

    def __init__(self, ports: list[str], said: str | None = None) -> None:
        self.ports = ports
        super().__init__(
            said or "Agent response is missing declared output(s): " + ", ".join(ports) + "."
        )


class ReplyNamesOther(ValueError):
    """An agent's reply gives a value for ``key``, which is none of its output
    ports. The message is for the model, which is asked again with it; the
    person reads `_node_rules.reply_names_other`."""

    def __init__(self, key: str, beside_a_port: bool = False) -> None:
        self.key = key
        #: Whether the reply names one of the ports too: it is then the
        #: wrapper, and no text of a port.
        self.beside_a_port = beside_a_port
        super().__init__(f"Agent returned undeclared output '{key}'.")


class ReplyEchoesExample(ValueError):
    """An agent's reply gives back the example of wfpy's repair prompt, its
    placeholders in place of values (`_matches_repair_example_outputs`). The
    message is for the model, which is asked again with it; the person reads
    `_node_rules.reply_echoes`."""

    def __init__(self) -> None:
        super().__init__(
            "Your reply gave back the example of the request, not values of your own: "
            "replace each placeholder with the port's real value."
        )


def takes_null(desc: Any) -> bool:
    """Whether a port's type says that ``None`` is one of its values (``str |
    None``): a null a reply gives it is a token. A port of no type, or of
    ``Any``, takes it too, and says nothing of it."""
    form = form_of(desc)
    return not form.is_open and _port_types.takes(form, None)


def _held_to_types(outputs: dict[str, Any], output_ports: dict[str, Any]) -> dict[str, Any]:
    """``outputs``, the values of a reply by port, each as its port takes it
    (`_as_taken`); one that it takes in no way is `ReplyNotOfPort`. A null is
    ``None``, a token on a port whose type takes it (``str | None``, ``Any``,
    no type), and of another type than any other port takes."""
    held = dict(outputs)
    for name, value in outputs.items():
        desc = output_ports.get(name)
        if desc is None:
            continue
        if value is None:
            if not _port_types.takes(form_of(desc), None):
                raise ReplyNotOfPort(name, desc, value)
            continue
        held[name] = _as_taken(value, name, desc)
        if held[name] is _NOT_READ:
            raise ReplyNotOfPort(name, desc, value)
    return held


#: No value was read.
_NOT_READ: Any = object()


def _as_taken(value: Any, port: str, desc: Any) -> Any:
    """``value``, of a reply's JSON, as the port takes it: itself; else what
    JSON has no other word for (a list for a tuple, ``42.0`` for an int); else
    its JSON for a port of texts or a file; else what its text is read as for
    the port (``"42"`` for an int, as a reply of a plain ``42`` is).
    `_NOT_READ` where it is none of them."""
    a_file = _is_resource_type(desc.port_type)
    if a_file and isinstance(value, (str, dict, list, os.PathLike)):
        return value
    form = form_of(desc)
    if not a_file:
        if _port_types.takes(form, value):
            return value
        if isinstance(value, list) and _port_types.takes(form, tuple(value)):
            return tuple(value)
        if isinstance(value, float) and value.is_integer() and _port_types.takes(form, int(value)):
            return int(value)
    if isinstance(value, str):
        return _read_plain_text(value, port, desc)
    if not isinstance(value, (bool, int, float, list, dict)):
        return _NOT_READ  # a mock's, which is Python's
    try:
        text = json.dumps(value, ensure_ascii=False)
    except (TypeError, ValueError):
        return _NOT_READ
    if a_file or _port_types.takes(form, text):
        return text
    return _NOT_READ if isinstance(value, (list, dict)) else _read_plain_text(text, port, desc)


def _outputs_of_values(
    values: dict[str, Any], output_ports: dict[str, Any], *, required_ports: set[str] | None = None
) -> dict[str, Any]:
    """The outputs of a mock whose values are Python's, not JSON's, held to
    the ports as those of a reply are."""
    return _held_to_types(
        _validate_agent_output_keys(values, output_ports, required_ports=required_ports),
        output_ports,
    )


def _read_plain_text(text: str, port: str, desc: Any) -> Any:
    """The value that ``text``, which is no JSON object, gives a port of a
    type that takes no text: read as a workflow's input of that type is
    (`_validation_runtime.read_input_text`), a JSON string as what it holds."""
    from wfpy._validation_runtime import read_input_text

    text = text.strip()
    if not text or _is_resource_type(desc.port_type):
        return _NOT_READ
    form = form_of(desc)
    if _port_types.takes(form, ""):
        return _NOT_READ  # a text's port: the reply as it is
    if text.startswith('"'):
        try:
            text = str(json.loads(text)).strip()
        except ValueError:
            pass
    if _port_types.takes(form, text):
        return text  # one of the texts of a `Literal`
    try:
        value = read_input_text(port, text, _port_types.type_of(form))
    except ValueError:
        return _NOT_READ
    return value if value is None or _port_types.takes(form, value) else _NOT_READ


#: A block of a Markdown text; its closing fence may have been taken off
#: (`_normalize_agent_response_text`).
_RE_FENCED = re.compile(r"^[ \t]*```[^\n`]*\n(.*?)(?:^[ \t]*```|\Z)", re.DOTALL | re.MULTILINE)


def _unfenced(text: str) -> str:
    """What the one fenced block of ``text`` holds; ``text`` where it has none,
    or several."""
    blocks = _RE_FENCED.findall(text)
    return str(blocks[0]) if len(blocks) == 1 else text


def _value_of_object(parsed: dict[str, Any], text: str, desc: Any) -> Any:
    """What a reply that is a JSON object naming no port gives the agent's one
    port: its one value, or the object, or the text of it, the first of them
    that the port takes. For a ``.json`` file it is the file, but where its one
    value is a file's whole JSON itself."""
    inner = next(iter(parsed.values())) if len(parsed) == 1 else parsed
    if _is_resource_type(desc.port_type):
        if str(desc.ext or "").strip().lower() != ".json" or isinstance(inner, (dict, list)):
            return inner
        try:
            json.loads(inner)
        except (TypeError, ValueError):
            return parsed
        return inner
    form = form_of(desc)
    return next(
        (value for value in (inner, parsed, text) if _port_types.takes(form, value)), inner
    )


def _single_output_plain_text_fallback_allowed(
    output_ports: dict[str, Any], exc: Exception | None = None
) -> bool:
    """Return whether a single File output may fall back to raw text.

    Single-output text values and text artifacts such as ``.cpp`` and
    ``.md`` still accept raw text when the agent skips the wrapper. Structured
    ``.json`` file outputs do not, because falling back to raw text bypasses
    parse-repair and writes malformed JSON directly to disk; nor does a port
    of a type that takes no text, nor a reply that gave the port a value of
    another type, left it out or named beside it a port it has not (``exc``):
    the wrapper's own text is no value of the port.
    """

    if len(output_ports) != 1 or isinstance(exc, (ReplyNotOfPort, ReplyLacksPorts)):
        return False
    if isinstance(exc, ReplyNamesOther) and exc.beside_a_port:
        # The wrapper, since it names the port too: its text is no value.
        return False
    port_name, desc = next(iter(output_ports.items()))
    del port_name
    if not _is_resource_type(desc.port_type):
        return _port_types.takes(form_of(desc), "")
    ext = str(getattr(desc, "ext", "") or "").strip().lower()
    return ext != ".json"


def _sample_agent_output_value(desc: Any) -> Any:
    """Return an explicit placeholder value for repair prompt examples."""

    ext = str(getattr(desc, "ext", "") or "").strip().lower()
    if ext == ".json":
        return {"replace_with_real_output": True}
    if ext == ".md":
        return "# Replace with real content\n"
    if ext in {".cpp", ".cc", ".cxx", ".c", ".h", ".hpp"}:
        return "// Replace with real content\n"

    if _is_resource_type(getattr(desc, "port_type", None)):
        return "<replace with real content>"
    form = form_of(desc)
    if _port_types.takes(form, ""):
        return "<replace with real value>"
    literal = [value for one in form.members() for value in one.values]
    if literal:
        return f"<replace with one of {', '.join(map(json.dumps, literal))}>"
    samples: tuple[Any, ...] = (
        True,
        0,
        0.0,
        {"replace_with_real_output": True},
        ["replace_with_real_output"],
        ("replace_with_real_output",),
    )
    return next(
        (sample for sample in samples if _port_types.takes(form, sample)),
        "<replace with real value>",
    )


def _matches_repair_example_outputs(
    outputs: dict[str, Any],
    output_ports: dict[str, Any],
) -> bool:
    """Whether a reply of an agent of several ports gives back the example of
    the repair prompt: each port whose example is a placeholder holds it, and
    one port at least has one. A number or a truth value of the example
    (``0``, ``0.0``, ``True``) is a value a right reply gives of its own, a
    mock's ``0`` and a model's zeros among them, so it is not compared: a
    reply of such ports alone is never the example."""

    if len(output_ports) < 2:
        return False
    compared = 0
    for port_name, desc in output_ports.items():
        if port_name not in outputs:
            return False
        example = _sample_agent_output_value(desc)
        if isinstance(example, (bool, int, float)):
            continue
        if isinstance(example, tuple):
            # As the prompt shows it, and a reply gives it: a JSON list.
            example = list(example)
        if outputs[port_name] != example:
            return False
        compared += 1
    return compared > 0


def _validate_agent_output_keys(
    outputs: dict[str, Any],
    output_ports: dict[str, Any],
    *,
    required_ports: set[str] | None = None,
) -> dict[str, Any]:
    """Validate declared output keys and reject template echo payloads."""

    declared = list(output_ports.keys())
    declared_set = set(declared)
    single = declared[0] if len(declared) == 1 else None
    # A prompt may ask for a port by its attribute; its name has it first.
    for key in [key for key in outputs if key not in declared_set]:
        name = name_in(key, output_ports)
        if name not in outputs:
            outputs = {name if k == key else k: value for k, value in outputs.items()}

    for key in list(outputs.keys()):
        if key not in declared_set:
            if single and len(outputs) == 1:
                return {single: outputs[key]}
            raise ReplyNamesOther(key, any(k in declared_set for k in outputs))

    # Every port: a firing of an agent fills each one.
    if required_ports is None:
        required_ports = declared_set
    missing = [key for key in declared if key in required_ports and key not in outputs]
    if missing:
        raise ReplyLacksPorts(missing)

    if _matches_repair_example_outputs(outputs, output_ports):
        raise ReplyEchoesExample()
    return outputs


def _parse_agent_outputs(
    content: str | None,
    output_ports: dict[str, Any],
    *,
    required_ports: set[str] | None = None,
) -> dict[str, Any]:
    """Parse LLM response text into a {portName: value} dict.

    Resolution order (matching TS runtime):
    1. Try JSON parse -> ``{"outputs": {"port": val}}``
    2. Top-level key matching declared port name (single output)
    3. Single top-level key -> remap to declared output
    4. Whole parsed object as value (single output)
    5. Top-level keys intersecting declared names (multi output)
    Fallback A: plain text -> single File-typed output

    Each value is held to its port's type (`ReplyNotOfPort`), and a plain text
    is read as the type of the agent's one port (`_read_plain_text`).
    """

    declared = list(output_ports.keys())
    declared_set = set(declared)
    single = declared[0] if len(declared) == 1 else None
    normalized = _normalize_agent_response_text(content, output_ports)
    content_text = "" if normalized is None else str(normalized)

    if single and _unfenced(content_text).strip() == "null":
        # A null is None, a token where the port takes it, never a text.
        if not _port_types.takes(form_of(output_ports[single]), None):
            raise ReplyNotOfPort(single, output_ports[single], None)
        return {single: None}
    if single and not content_text.lstrip().startswith("{"):
        value = _read_plain_text(_unfenced(content_text), single, output_ports[single])
        if value is not _NOT_READ:
            return {single: value}
    try:
        parsed = _parse_json_from_text(content_text, "agent response")
    except ValueError as exc:
        if single and _single_output_plain_text_fallback_allowed(output_ports):
            extracted = _extract_wrapped_single_output_text(content_text, single)
            if extracted is not None:
                return {single: extracted}
            return {single: content_text}
        if single and content_text.strip() and _type_to_say(output_ports[single]):
            raise ReplyNotOfPort(single, output_ports[single], content_text.strip()) from None
        # A reply that is no JSON object gives no port a value.
        raise ReplyLacksPorts(declared, said=str(exc)) from None

    outputs_val = parsed.get("outputs")
    if (
        single
        and outputs_val is None
        and single not in parsed
        and ("outputs" in parsed or "contextPatch" in parsed)
    ):
        # The wrapper with no outputs leaves the port out, whatever its type.
        raise ReplyLacksPorts([single])
    if isinstance(outputs_val, dict):
        named = any(name_in(key, output_ports) in declared_set for key in outputs_val)
        if single and len(outputs_val) == 1 and not named:
            text = json.dumps(outputs_val, ensure_ascii=False)
            out = {single: _value_of_object(outputs_val, text, output_ports[single])}
        else:
            out = _validate_agent_output_keys(
                outputs_val, output_ports, required_ports=required_ports
            )
    elif single:
        if single in parsed:
            out = {single: parsed[single]}
        else:
            out = {single: _value_of_object(parsed, content_text, output_ports[single])}
    else:
        if any(key in declared_set for key in parsed):
            out = _validate_agent_output_keys(parsed, output_ports, required_ports=required_ports)
        else:
            raise ReplyLacksPorts(
                declared,
                said="Agent response must contain top-level 'outputs' or "
                f"keys matching declared ports ({', '.join(declared)}).",
            )
    return _held_to_types(out, output_ports)


def _extract_agent_context_patch(response_text: str) -> dict[str, Any] | None:
    """Extract optional context patch from raw agent response text."""

    try:
        parsed = _parse_json_from_text(response_text, "agent response")
    except ValueError:
        return None
    patch = parsed.get("contextPatch")
    if isinstance(patch, dict):
        return patch
    return None


def _build_agent_repair_prompt(
    response_text: str | None,
    output_ports: dict[str, Any],
    exc: Exception,
) -> str:
    """Build retry instruction for malformed/invalid agent output."""

    port_names = list(output_ports.keys())
    response_text_norm = "" if response_text is None else str(response_text)
    bad_preview = response_text_norm[:1000]
    if len(response_text_norm) > 1000:
        bad_preview += "... (truncated)"
    port_example = ", ".join(
        '"{0}": {1}'.format(
            port_name,
            json.dumps(_sample_agent_output_value(output_ports[port_name])),
        )
        for port_name in port_names
    )
    return (
        "Your previous response was invalid and must be repaired.\n\n"
        f"Validation error: {exc}\n\n"
        "Preserve the same factual analysis from the previous attempt; only fix the output format.\n"
        "Do not change the decision, candidate family/class, requested evidence, proof obligations, validation plan, or optimized code content.\n"
        "Do not add new reasoning about malformed output, repair-only turns, or prior-response recovery.\n"
        "Return ONLY one valid JSON object.\n"
        "Do not include markdown fences, commentary, or any text before or after the JSON.\n"
        f"Required output ports: {', '.join(port_names)}\n"
        "Every declared output port is required. Do not omit ports and do not substitute placeholder/example values.\n"
        "Use this exact top-level shape:\n"
        '{"outputs": {' + port_example + "}}\n\n"
        "Previous invalid response:\n"
        f"{bad_preview}"
    )


def _print_agent_usage_summary(
    response_debug_meta: dict[str, Any],
    actor_name: str,
    provider: str,
) -> None:
    """Print a human-readable usage/cost summary for an agent invocation."""
    usage_meta = response_debug_meta.get("usage")
    if not isinstance(usage_meta, dict):
        return

    tok = usage_meta.get("total_tokens", 0)
    pt = usage_meta.get("prompt_tokens", 0)
    ct = usage_meta.get("completion_tokens", 0)
    nr = usage_meta.get("num_requests", 0)
    tr = usage_meta.get("tool_rounds", 0)
    cost = usage_meta.get("total_cost_usd")

    # Try to fetch cost from OpenRouter Generation Stats API
    if cost is None and provider == "openrouter":
        from wfpy._agent_request_runtime import _lookup_openrouter_cost

        gen_ids = response_debug_meta.get("openrouter_generation_ids")
        if isinstance(gen_ids, list) and gen_ids:
            cost = _lookup_openrouter_cost(gen_ids, usage_meta)

    cost_str = f", cost=${cost:.4f}" if cost is not None else ""
    tool_round_str = f", tool_rounds={tr}" if tr else ""
    cache_write = usage_meta.get("cache_creation_input_tokens", 0)
    cache_read = usage_meta.get("cache_read_input_tokens", 0)
    cache_str = (
        f", cache write={cache_write} read={cache_read}"
        if cache_write or cache_read
        else ""
    )
    say(
        f"[wfpy][agent] {actor_name} usage: "
        f"{tok} tokens ({pt} prompt + {ct} completion), "
        f"{nr} requests{tool_round_str}{cache_str}{cost_str}"
    )


# ── Agent file-output provenance helpers ──────────────────────────────


def _tool_belongs_to_server(tool_name: str, server_names: Iterable[str]) -> bool:
    """Whether ``tool_name`` is a tool exposed by one of ``server_names``.

    Backends qualify MCP tool names with the server they came from, using
    either ``<server>.<tool>`` or ``<server>_<tool>``.
    """
    name = str(tool_name).strip()
    if not name:
        return False
    return any(
        name.startswith(f"{server}.") or name.startswith(f"{server}_")
        for server in (str(s).strip() for s in server_names)
        if server
    )


def _agent_mcp_verification_status(
    response_debug_meta: dict[str, Any],
    agent_spec: Any,
) -> str:
    """Summarize observable MCP usage for generated-code provenance headers."""
    configured = sorted(
        {str(name).strip() for name in (agent_spec.mcp_servers or []) if str(name).strip()}
    )
    cli_tools_mode = str(response_debug_meta.get("cliToolsMode") or "").strip().lower()
    used_servers = sorted(
        {
            str(name).strip()
            for name in (response_debug_meta.get("opencodeMcpServers") or [])
            if str(name).strip()
        }
    )
    tool_names = sorted(
        {
            str(name).strip()
            for name in (response_debug_meta.get("opencodeToolNames") or [])
            if str(name).strip()
        }
    )

    if used_servers:
        return f"used ({', '.join(used_servers)})"
    if configured and any(
        _tool_belongs_to_server(name, configured) for name in tool_names
    ):
        return f"used ({', '.join(configured)})"
    if configured:
        if cli_tools_mode == "native":
            return f"usage unknown ({', '.join(configured)} configured via native tools)"
        return f"not used ({', '.join(configured)} configured)"
    return "not configured"


def _observed_mcp_tool_names(
    response_debug_meta: dict[str, Any], agent_spec: Any
) -> list[str]:
    """Return observed MCP tool names from agent debug metadata.

    Only tools qualified with one of the agent's configured MCP servers count;
    unqualified backend-native tool names are ignored.
    """
    configured_names = {
        str(getattr(item, "name", "")).strip()
        for item in (agent_spec.mcp_server_configs or [])
        if str(getattr(item, "name", "")).strip()
    }
    configured_names.update(
        str(name).strip()
        for name in (agent_spec.mcp_servers or [])
        if isinstance(name, str) and str(name).strip()
    )
    observed = [
        str(name).strip()
        for name in response_debug_meta.get("opencodeToolNames") or []
        if _tool_belongs_to_server(str(name).strip(), configured_names)
    ]
    return sorted(set(observed))


def _stamp_agent_file_output_provenance(
    file_path: Path,
    response_debug_meta: dict[str, Any],
    agent_spec: Any,
) -> None:
    """Replace template MCP provenance comments with actual runtime status.

    Opt-in per output file: only files whose template already carries the
    ``// MCP verification:`` marker line are rewritten.
    """
    marker = "// MCP verification:"
    try:
        text = file_path.read_text()
    except OSError:
        return
    except UnicodeDecodeError:
        # A File port can hold a picture or any other binary file, which
        # carries no comment line to stamp.
        return
    if marker not in text:
        return

    status = _agent_mcp_verification_status(response_debug_meta, agent_spec)
    updated_lines: list[str] = []
    replaced = False
    for line in text.splitlines():
        if line.startswith(marker):
            updated_lines.append(f"// MCP verification: {status}.")
            replaced = True
        else:
            updated_lines.append(line)
    if not replaced:
        return

    new_text = "\n".join(updated_lines)
    if text.endswith("\n"):
        new_text += "\n"
    if new_text != text:
        file_path.write_text(new_text)


# ── Agent file-output materialization ─────────────────────────────────


def _looks_like_code(text: str, ext: str) -> bool:
    """Check if text looks like actual code vs a summary.
    
    Returns True if the text appears to be code, False if it looks like
    a summary or description.
    """
    if not text or len(text) < 10:
        return False
    
    # Check first few lines for code indicators
    lines = text.split('\n')[:5]
    first_lines = '\n'.join(lines).strip()
    
    # Code indicators for C/C++
    if ext in [".cpp", ".c", ".h", ".hpp"]:
        code_indicators = [
            '//',           # Comment
            '#include',     # Include directive
            '#define',      # Define directive
            '/*',           # Block comment
            'int ',         # Type declaration
            'void ',        # Type declaration
            'float ',       # Type declaration
            'double ',      # Type declaration
            'class ',       # Class declaration
            'struct ',      # Struct declaration
            'namespace ',   # Namespace declaration
            'template',     # Template declaration
            'using ',       # Using declaration
        ]
        return any(indicator in first_lines for indicator in code_indicators)
    
    # For other extensions, assume it's code if it's not empty
    return True


def _find_kernel_in_work_dir(work_dir: Path, ext: str, first: str | None = None) -> Path | None:
    """Search for kernel files in the work directory.
    
    Looks for files with the given extension that might be the actual kernel.
    Returns the first matching file, or None if not found. `first` is looked
    for before the common names: the file the validation instructions had
    the agent save the port to (`validation_file_name`).
    """
    if not work_dir.exists():
        return None
    
    # Common kernel file names
    kernel_names = [
        *([first] if first else []),
        "kernel.cpp",
        "kernel.c",
        "kernel.h",
        "kernel.hpp",
        "main.cpp",
        "main.c",
    ]
    
    # First, try common names
    for name in kernel_names:
        if name.endswith(ext):
            candidate = work_dir / name
            if candidate.exists() and candidate.stat().st_size > 100:
                return candidate
    
    # If not found, look for any .cpp/.c file that's not the output file
    for candidate in work_dir.glob(f"*{ext}"):
        # Skip files that look like output files (contain __)
        if '__' not in candidate.name and candidate.stat().st_size > 100:
            return candidate
    
    return None


def _materialize_agent_file_outputs(
    output_ports: dict[str, Any],
    parsed_outputs: dict[str, Any],
    response_text: str,
    actor_name: str,
    fire_count: int,
    out_dir: Path,
    response_debug_meta: dict[str, Any],
    agent_spec: Any,
    *,
    is_multi_output: bool,
    preserve_existing: bool = False,
    existing_materialized: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Write File-typed agent outputs to disk.

    Returns a ``{port_name: output_value}`` mapping where file-typed values
    are replaced with their on-disk paths.

    Args:
        output_ports: Port descriptors keyed by port name.
        parsed_outputs: Parsed agent response outputs.
        response_text: Raw response text (used as fallback for single-output).
        actor_name: Name of the actor producing the outputs.
        fire_count: Current fire count for unique file naming.
        out_dir: Directory to write materialized files.
        response_debug_meta: Debug metadata for provenance stamping.
        agent_spec: Agent specification for provenance stamping.
        is_multi_output: True when the agent has more than one output port.
        preserve_existing: When True (validation repair), an empty-string
            output of a multi-output agent keeps the port's last
            materialized file; otherwise it is an empty file.
        existing_materialized: Prior materialized dict to merge with when
            preserve_existing is True. Ports not re-materialized keep their
            prior value.
    """
    materialized: dict[str, Any] = {}
    for port_name, pd in output_ports.items():
        if port_name not in parsed_outputs and is_multi_output:
            # Port absent from response — keep prior value if preserving
            if preserve_existing and existing_materialized and port_name in existing_materialized:
                materialized[port_name] = existing_materialized[port_name]
            continue
        value = parsed_outputs.get(port_name, response_text)
        ext = pd.ext or ".txt"
        is_file = _is_resource_type(pd.port_type)

        # An empty text is an empty file, sent as any other. Only in a
        # validation repair (preserve_existing) does it keep the port's last
        # materialized file, which the repair was told not to blank.
        if (
            is_multi_output
            and is_file
            and value == ""
            and preserve_existing
            and existing_materialized
            and port_name in existing_materialized
        ):
            materialized[port_name] = existing_materialized[port_name]
            continue

        if is_file and isinstance(value, (dict, list)):
            out_file = output_file(out_dir, actor_name, port_name, fire_count, ext)
            out_file.write_text(json.dumps(value, indent=2, default=str))
            _stamp_agent_file_output_provenance(
                out_file, response_debug_meta, agent_spec
            )
            materialized[port_name] = str(out_file)
        elif is_file and isinstance(value, str) and not os.path.isfile(value):
            # Check if response text looks like valid code
            actual_content = value
            # An empty text of an agent of several ports is the empty file it
            # gave, never a summary: no other source of the run is its value.
            left_empty = is_multi_output and value == ""
            if (
                ext in [".cpp", ".c", ".h", ".hpp"]
                and not left_empty
                and not _looks_like_code(value, ext)
            ):
                # Response is a summary, search for actual kernel file in work directory
                kernel_file = _find_kernel_in_work_dir(
                    out_dir, ext, first=f"{name_part(port_name)}{ext}"
                )
                if kernel_file:
                    actual_content = kernel_file.read_text()
            
            out_file = output_file(out_dir, actor_name, port_name, fire_count, ext)
            out_file.write_text(actual_content)
            _stamp_agent_file_output_provenance(
                out_file, response_debug_meta, agent_spec
            )
            materialized[port_name] = str(out_file)
        elif is_file and isinstance(value, str):
            out_file = output_file(out_dir, actor_name, port_name, fire_count, ext)
            shutil.copy2(value, out_file)
            _stamp_agent_file_output_provenance(
                out_file, response_debug_meta, agent_spec
            )
            materialized[port_name] = str(out_file)
        else:
            materialized[port_name] = value

    return materialized
