"""wfpy.core — Decorators and metaclass machinery for tasks, workflows, agents, and tools."""

from __future__ import annotations

import copy
import contextvars as _contextvars
import dataclasses
import inspect
import functools
import os as _os
import re as _re
import subprocess as _subprocess
import sys as _sys
from pathlib import Path as _Path
from typing import Any, Callable

from wfpy._action_keys import keys_by_name, name_in, rows_of
from wfpy._node_rules import (
    NodeRuleBroken,
    check_class,
    is_inferred,
    refuse_agent_members,
    says_nothing,
)
from wfpy.types import (
    PortDescriptor,
    PortInstance,
    Resource,
    extract_ports,
    port_side,
)

__all__ = [
    "task",
    "action",
    "guard",
    "workflow",
    "agent",
    "tool",
    "streaming",
    "pipeline",
    "keep",
    "config",
    "viewer",
    "streamblocks",
    "source",
    # Internal helpers exposed for the runner
    "TaskMeta",
    "WorkflowDef",
    "AgentSpec",
    "ToolSpec",
    "ActionDef",
    "McpServerInlineConfig",
    "LspServerConfig",
    "AgentOutputValidator",
    "_active_wf_config",
    "_active_wf_builder_depth",
    "_WorkflowEnvConfig",
]


_SKIP_FACTORY_PARAMETER = object()


def _normalize_factory_parameter_value(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (bytes, bytearray)):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, (list, tuple)):
        normalized_items: list[Any] = []
        for item in value:
            normalized = _normalize_factory_parameter_value(item)
            if normalized is _SKIP_FACTORY_PARAMETER:
                return _SKIP_FACTORY_PARAMETER
            normalized_items.append(normalized)
        return normalized_items
    if isinstance(value, dict):
        normalized_dict: dict[str, Any] = {}
        for key, item in value.items():
            normalized = _normalize_factory_parameter_value(item)
            if normalized is _SKIP_FACTORY_PARAMETER:
                return _SKIP_FACTORY_PARAMETER
            normalized_dict[str(key)] = normalized
        return normalized_dict
    if inspect.isclass(value) or inspect.ismodule(value) or callable(value):
        return _SKIP_FACTORY_PARAMETER
    return _SKIP_FACTORY_PARAMETER


def _extract_factory_parameters(target: Callable[..., Any]) -> list[dict[str, Any]]:
    qualname = getattr(target, "__qualname__", "")
    freevar_names = list(getattr(target.__code__, "co_freevars", ()))
    if "<locals>" not in qualname or not freevar_names:
        return []

    closure_values = inspect.getclosurevars(target).nonlocals
    params: list[dict[str, Any]] = []
    for name in freevar_names:
        if name not in closure_values:
            continue
        raw_value = closure_values[name]
        normalized_value = _normalize_factory_parameter_value(raw_value)
        if normalized_value is _SKIP_FACTORY_PARAMETER:
            continue
        params.append(
            {
                "name": name,
                "value": normalized_value,
                "type": type(raw_value).__name__,
            }
        )
    return params


def _extract_factory_name(target: Callable[..., Any]) -> str | None:
    qualname = getattr(target, "__qualname__", "")
    if "<locals>" not in qualname:
        return None
    prefix = qualname.rsplit(".<locals>", 1)[0].strip()
    if not prefix:
        return None
    return prefix.rsplit(".", 1)[-1] or None


def _make_workflow_proxy(wf_def: WorkflowDef) -> Any:
    """Create a lightweight instance proxy for nested workflow composition."""

    class WorkflowInstanceProxy:
        def __getattr__(self, attr: str) -> Any:
            if attr in wf_def.input_names:
                return PortInstance(
                    actor_instance=self,
                    port_descriptor=PortDescriptor(
                        name=attr,
                        port_type=wf_def.input_names[attr],
                        direction="in",
                        ext=getattr(wf_def.input_names[attr], "ext", "") or "",
                        validate=[],
                        attr_name=attr,
                    ),
                )
            if attr in wf_def.output_names:
                return PortInstance(
                    actor_instance=self,
                    port_descriptor=PortDescriptor(
                        name=attr,
                        port_type=wf_def.output_names[attr],
                        direction="out",
                        ext=getattr(wf_def.output_names[attr], "ext", "") or "",
                        validate=[],
                        attr_name=attr,
                    ),
                )
            raise AttributeError(f"{wf_def.name!s} has no port '{attr}'")

    # Said by its type (`graph.node_definition`), not by its `__getattr__`.
    WorkflowInstanceProxy._wfpy_workflow = wf_def  # type: ignore[attr-defined]
    WorkflowInstanceProxy._wfpy_proxy = True  # type: ignore[attr-defined]
    proxy = WorkflowInstanceProxy()
    proxy._wfpy_workflow = wf_def  # type: ignore[attr-defined]
    proxy._wfpy_instance_name = ""  # type: ignore[attr-defined]
    proxy._wfpy_class_name = wf_def.name  # type: ignore[attr-defined]
    return proxy


# ═══════════════════════════════════════════════════════════════════════════
# Action / Guard descriptors (decorated methods inside a @task class)
# ═══════════════════════════════════════════════════════════════════════════


@dataclasses.dataclass
class ActionDef:
    """Metadata for one @action-decorated method inside a task."""

    name: str
    fn: Callable[..., Any]
    consumes: dict[str, int] | None  # None = auto-infer, {} = explicit zero-input
    # The ports a firing sends a value on, one each. None as `@action` is
    # written without it; an action of a class (`TaskMeta.actions`) has a dict.
    produces: dict[str, int] | None
    guard_fn: Callable[..., bool] | None = None
    # source order index — used for priority
    order: int = 0


@dataclasses.dataclass(frozen=True)
class ScheduleTransition:
    """One transition in a task-local action scheduler."""

    state: str
    action: str
    next_state: str


@dataclasses.dataclass
class ScheduleDef:
    """Declarative action scheduler metadata for a task."""

    initial: str
    transitions: list[ScheduleTransition]
    by_state: dict[str, dict[str, str]]


@dataclasses.dataclass
class PriorityDef:
    """Declarative action-priority metadata for a task."""

    rules: list[list[str]]
    rank: dict[str, tuple[int, int]]


def action(
    fn: Callable[..., Any] | None = None,
    *,
    consumes: dict[str, int] | None = None,
    produces: dict[str, int] | None = None,
) -> Any:
    """Decorator marking a task method as a named *action*.

    When used without arguments on a task that has a single ``action`` method,
    the token consumption/production is inferred from the method signature and
    return annotation.

    A firing sends one value on each port of ``produces``, of the port's type,
    and on no other: an action that returns no value for one of them, or a
    value for another, fails the run. Without ``produces=`` it sends nothing,
    and returns nothing.

    Usage::

        @action
        def my_action(self, x: int) -> int:
            ...

        @action(consumes={"In": 2}, produces={"Out": 1})
        def pair_sum(self, a: int, b: int) -> int:
            ...
    """

    def decorator(method: Callable[..., Any]) -> Callable[..., Any]:
        # Attach metadata; the @task decorator will collect these later.
        method._wfpy_action = ActionDef(  # type: ignore[attr-defined]
            name=method.__name__,
            fn=method,
            consumes=consumes,
            produces=produces,
        )
        return method

    if fn is not None:
        # @action without parens
        return decorator(fn)
    return decorator


def guard(predicate: Callable[..., bool]) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Decorator attaching a guard predicate to an @action method.

    The guard receives the same arguments as the action (peeked tokens), and
    returns ``True`` when the action may fire, else ``False``. Any other
    answer fails the run, and so does an error it raises, or a field of its
    node that it changes.

    Usage::

        @action(consumes={"In": 2})
        @guard(lambda self, a, b: a < b)
        def sum_pair(self, a: int, b: int) -> int:
            ...
    """

    def decorator(method: Callable[..., Any]) -> Callable[..., Any]:
        # The method may or may not already have _wfpy_action set
        if hasattr(method, "_wfpy_action"):
            method._wfpy_action.guard_fn = predicate
        else:
            method._wfpy_guard = predicate  # type: ignore[attr-defined]
        return method

    return decorator


# ═══════════════════════════════════════════════════════════════════════════
# TaskMeta — the processed task class metadata
# ═══════════════════════════════════════════════════════════════════════════


@dataclasses.dataclass
class TaskMeta:
    """Compiled metadata for a @task-decorated class."""

    cls: type
    name: str
    kind: str  # "internal" | "external" | "agent" | "viewer"
    ports: dict[str, PortDescriptor]
    input_ports: dict[str, PortDescriptor]
    output_ports: dict[str, PortDescriptor]
    actions: list[ActionDef]
    parameters: dict[str, Any]  # name → annotation
    state_fields: dict[str, Any]  # name → default value
    schedule: ScheduleDef | None = None
    priority: PriorityDef | None = None
    # External-specific
    tool_spec: ToolSpec | None = None
    agent_spec: AgentSpec | None = None
    annotations: dict[str, Any] = dataclasses.field(default_factory=dict)
    # Agent-specific, recorded by `agent` as it makes the class: the file and
    # line of the `class` statement it was applied at, and whether the limit
    # was given (``decorator``) or is the kind's (``kind``). The graph export
    # reads them (`_graph_export._generation_agent_meta`).
    agent_site: tuple[str, int] | None = None
    agent_timeout_from: str | None = None


# ═══════════════════════════════════════════════════════════════════════════
# ToolSpec / AgentSpec
# ═══════════════════════════════════════════════════════════════════════════


@dataclasses.dataclass
class ToolSpec:
    """Specification for an external tool (subprocess) task."""

    cmd: str = ""
    args: list[str] = dataclasses.field(default_factory=list)
    cwd: str | None = None
    env: dict[str, str] = dataclasses.field(default_factory=dict)
    shell: bool = False
    inherit_stdio: bool = True
    fireable_without_input: int = 1


@dataclasses.dataclass
class McpServerInlineConfig:
    """Inline MCP server configuration for per-agent server definitions."""

    name: str
    transport: str = "streamable-http"  # "stdio" | "http" | "streamable-http"
    url: str = ""
    command: str = ""
    args: list[str] = dataclasses.field(default_factory=list)
    env: dict[str, str] = dataclasses.field(default_factory=dict)


@dataclasses.dataclass
class LspServerConfig:
    """Per-agent LSP server configuration for automatic output validation.

    When configured on an agent, the runtime automatically validates all File
    output ports by spawning the LSP server and collecting diagnostics.  If
    errors are found the agent is re-prompted with structured line-level
    feedback.

    Example::

        @agent(
            prompt="...",
            lspServers=[
                {"command": "clangd", "args": ["--log=error"],
                 "languageId": "cpp",
                 "extraFlags": ["-xcce", "--npu-arch=dav-2201", "-std=c++17"]},
            ],
        )
    """

    command: str
    args: list[str] = dataclasses.field(default_factory=list)
    language_id: str = "cpp"
    root_uri: str | None = None
    initialization_options: dict[str, Any] | None = None
    extra_flags: list[str] | None = None
    severity_threshold: str = "error"
    ports: list[str] | None = None  # None = all File ports
    max_repair_attempts: int = 2
    timeout_ms: int = 30_000


@dataclasses.dataclass
class AgentOutputValidator:
    """Per-agent output validation configuration.

    Two modes:

    **Command mode** (default, ``kind="cmd"``):
      Runs ``cmd`` with ``args`` against the output file.
      ``{file}`` in args is replaced with the materialized path.

    **LSP mode** (``kind="lsp"``):
      Spawns an LSP server, opens the file, collects structured diagnostics.
      Re-prompt includes line numbers, severity, and error messages.

    Examples::

        # Command mode (bisheng syntax check)
        {"cmd": "bisheng", "args": ["-fsyntax-only", "-xcce", "{file}"],
         "ports": ["Optimized"]}

        # LSP mode (clangd)
        {"kind": "lsp", "cmd": "clangd", "args": ["--log=error"],
         "languageId": "cpp",
         "extraFlags": ["-xcce", "--npu-arch=dav-2201", "-I/path/include"],
         "ports": ["Optimized"]}
    """

    cmd: str
    args: list[str] = dataclasses.field(default_factory=list)
    ports: list[str] | None = None  # None = all File ports; list = named ports
    max_repair_attempts: int = 2
    timeout_ms: int = 30_000
    kind: str = "cmd"  # "cmd" | "lsp"
    env: dict[str, str] | None = None  # per-validator env (merged on top of @config env)
    # LSP-specific fields
    language_id: str = "cpp"
    root_uri: str | None = None
    initialization_options: dict[str, Any] | None = None
    extra_flags: list[str] | None = None  # e.g. clangd fallback compiler flags
    severity_threshold: str = "error"  # only fail on this severity or worse


@dataclasses.dataclass
class AgentSpec:
    """Specification for an LLM agent task."""

    prompt: str
    claude_agent: str | None = None
    use_claude_agent: bool = False
    skill: str | None = None
    use_prompt: bool = True
    use_skill: bool = True
    use_skill_hooks: bool = True
    # None: the agent names no model. Each transport then uses its own
    # default -- the HTTP one DEFAULT_HTTP_MODEL, an ACP connector its
    # configured model, a CLI the one it is set up with.
    model: str | None = None
    provider: str | None = None
    endpoint: str | None = None
    timeout_ms: int = 120_000
    fireable_without_input: int = 0
    stateful: bool = True
    ask_user: bool = False  # the agent may ask the user: the `ask_user` tool (HTTP, and ACP over MCP)
    ask_permissions: bool = False  # ACP: the agent's permission requests go to the user too
    context_budget: int = 50
    truncation_strategy: str = "sliding"  # "sliding" | "summarize"
    mcp_servers: list[str] | None = None  # per-agent MCP server filter
    mcp_server_configs: list[McpServerInlineConfig] | None = None  # per-agent inline server defs
    # LSP output validation — first-class, auto-validates File output ports
    lsp_servers: list[LspServerConfig] | None = None
    lsp_command: str | None = None  # shorthand: single LSP command (e.g. "clangd")
    lsp_args: list[str] | None = None
    lsp_language_id: str = "cpp"
    lsp_extra_flags: list[str] | None = None
    lsp_severity_threshold: str = "error"
    lsp_max_repair_attempts: int = 2
    # Legacy — kept for backward compatibility
    output_validators: list[AgentOutputValidator] | None = None  # per-agent output validation
    # Invocation backend transport
    transport: str = "http"  # "http" | "acp" | "opencode-cli" | "claude-cli" | "codex-cli" | "mock"
    # transport="acp": which ACP connector spawns the agent (`wfpy connectors`);
    # empty means the run's --acp-connector, else opencode. `mode` is a session
    # mode the agent offers (Claude Code: default, acceptEdits, plan, ...).
    connector: str = ""
    mode: str = ""
    # CLI tool execution mode for non-http transports
    cli_tools_mode: str = "wfpy-none"  # "wfpy-none" | "native"
    # Reasoning level. `opencode run` takes it as `--variant`, or in the model
    # (`provider/model#variant`) from OpenCode 2 on; an ACP session takes it
    # where the agent offers a `thought_level` config option.
    variant: str = ""  # "max" | "high" | "minimal" | "" (default)
    # transport="mock" only: fixed {port: value} outputs. Ports left unlisted are
    # synthesized from their declared type.
    mock_outputs: dict[str, Any] | None = None
    # A generation agent's options (transport="local"): size, steps, seed, ...,
    # checked when the class is made (`_generation_runtime.OPTIONS`).
    options: dict[str, Any] | None = None


def _camel_name(snake: str) -> str:
    """``ask_user`` as an IDE writes it: ``askUser``."""
    head, *rest = snake.split("_")
    return head + "".join(part.capitalize() for part in rest)


def _normalize_context_scopes(raw: Any) -> list[str]:
    if not isinstance(raw, (list, tuple)):
        return []
    return [str(item).strip() for item in raw if str(item).strip()]


def context(
    cls: type | None = None,
    *,
    read: list[str] | None = None,
    write: list[str] | None = None,
) -> Any:
    """Attach shared-context read/write policy metadata to a task class."""

    def decorator(klass: type) -> type:
        if not hasattr(klass, "_wfpy_meta"):
            klass = task(klass)
        meta: TaskMeta = klass._wfpy_meta  # type: ignore[attr-defined]
        meta.annotations["context"] = {
            "read": _normalize_context_scopes(read or []),
            "write": _normalize_context_scopes(write or []),
        }
        return klass

    if cls is not None:
        return decorator(cls)
    return decorator


# ═══════════════════════════════════════════════════════════════════════════
# @task — class decorator
# ═══════════════════════════════════════════════════════════════════════════


def _infer_direction(
    ports: dict[str, PortDescriptor],
) -> tuple[dict[str, PortDescriptor], dict[str, PortDescriptor]]:
    """Split ports into inputs and outputs, by the direction each declares;
    one that declares neither by its name (`types.port_side`).

    Each is under its name, the word its queues, a payload and a reply have
    for it; ``ports`` is keyed by the attribute, another word where the class
    gives ``name=``. A word a person writes for a port may be either
    (`_action_keys.name_in`)."""
    inputs: dict[str, PortDescriptor] = {}
    outputs: dict[str, PortDescriptor] = {}
    for attr, pd in ports.items():
        name = pd.name or attr
        (inputs if port_side(name, pd.direction) == "in" else outputs).setdefault(name, pd)
    return inputs, outputs


def _name_the_ports(adef: ActionDef, ports: dict[str, PortDescriptor]) -> None:
    """Make each key of the action's ``consumes`` and ``produces`` the name
    of its port, which its queues have (`_action_keys.keys_by_name`). A key
    that names no port of this class is kept: a subclass may declare it, and
    it is a node of the class that is held to its keys
    (`_node_rules.check_node`)."""
    rows = rows_of(ports)
    if isinstance(adef.consumes, dict):
        adef.consumes = keys_by_name(adef.consumes, "in", rows)
    if isinstance(adef.produces, dict):
        adef.produces = keys_by_name(adef.produces, "out", rows)


def _inferred_produces(
    fn: Callable[..., Any], ports: dict[str, PortDescriptor]
) -> dict[str, int]:
    """What an action sends that declares nothing: by its return type, one
    token on every output port; with none, or ``-> None``, nothing."""
    if says_nothing(inspect.signature(fn).return_annotation):
        return {}
    return dict.fromkeys(_infer_direction(ports)[1], 1)


def _collect_actions(cls: type, ports: dict[str, PortDescriptor]) -> list[ActionDef]:
    """Collect @action-decorated methods from a class, or auto-wrap a single 'action' method."""
    actions: list[ActionDef] = []

    # Gather methods in definition order across the MRO so task subclasses can
    # inherit and selectively override action methods without re-declaring the
    # entire action set.
    order = 0
    action_positions: dict[str, int] = {}
    for klass in reversed(cls.__mro__):
        if klass is object:
            continue
        for name, val in vars(klass).items():
            if callable(val) and hasattr(val, "_wfpy_action"):
                adef = dataclasses.replace(getattr(val, "_wfpy_action"))
                # If guard was set separately (via @guard before @action), merge it
                if hasattr(val, "_wfpy_guard") and adef.guard_fn is None:
                    adef.guard_fn = getattr(val, "_wfpy_guard")
                existing_idx = action_positions.get(name)
                if existing_idx is not None:
                    adef.order = actions[existing_idx].order
                    actions[existing_idx] = adef
                    continue
                adef.order = order
                actions.append(adef)
                action_positions[name] = len(actions) - 1
                order += 1

    if actions:
        for adef in actions:
            if adef.produces is None:
                # It sends nothing, but for the one bare `@action` of a class,
                # which sends what its return type says.
                adef.produces = (
                    _inferred_produces(adef.fn, ports) if is_inferred(adef, actions) else {}
                )
            _name_the_ports(adef, ports)
        return actions

    # Check for a single method named "action"
    action_method = getattr(cls, "action", None)
    if action_method is not None and callable(action_method):
        # Auto-infer consumes/produces from signature
        sig = inspect.signature(action_method)
        params = [p for p in sig.parameters.values() if p.name != "self"]
        # Build default consumes: one token per input port, matched by param position
        inputs = list(_infer_direction(ports)[0])
        consumes = dict.fromkeys(inputs[: len(params)], 1)

        actions.append(
            ActionDef(
                name="action",
                fn=action_method,
                consumes=consumes,
                produces=_inferred_produces(action_method, ports),
                guard_fn=getattr(action_method, "_wfpy_guard", None),
                order=0,
            )
        )

    return actions


def _collect_schedule(cls: type, actions: list[ActionDef]) -> ScheduleDef | None:
    """Collect optional task Schedule metadata from an inner class."""

    schedule_cls = getattr(cls, "Schedule", None)
    if schedule_cls is None:
        return None

    initial = getattr(schedule_cls, "initial", None)
    if not isinstance(initial, str) or not initial.strip():
        raise TypeError(f"{cls.__name__}.Schedule.initial must be a non-empty string")

    transitions_raw = getattr(schedule_cls, "transitions", None)
    if not isinstance(transitions_raw, (list, tuple)):
        raise TypeError(f"{cls.__name__}.Schedule.transitions must be a list of 3-tuples")

    action_names = {adef.name for adef in actions}
    transitions: list[ScheduleTransition] = []
    by_state: dict[str, dict[str, str]] = {}
    seen_pairs: set[tuple[str, str]] = set()

    for idx, item in enumerate(transitions_raw):
        if not isinstance(item, (list, tuple)) or len(item) != 3:
            raise TypeError(
                f"{cls.__name__}.Schedule.transitions[{idx}] must be a 3-tuple "
                "of (state, action, next_state)"
            )
        state, action_name, next_state = item
        if not isinstance(state, str) or not state.strip():
            raise TypeError(
                f"{cls.__name__}.Schedule.transitions[{idx}][0] must be a non-empty string"
            )
        if not isinstance(action_name, str) or not action_name.strip():
            raise TypeError(
                f"{cls.__name__}.Schedule.transitions[{idx}][1] must be a non-empty string"
            )
        if not isinstance(next_state, str) or not next_state.strip():
            raise TypeError(
                f"{cls.__name__}.Schedule.transitions[{idx}][2] must be a non-empty string"
            )

        normalized_state = state.strip()
        normalized_action = action_name.strip()
        normalized_next_state = next_state.strip()
        if normalized_action not in action_names:
            raise TypeError(
                f"{cls.__name__}.Schedule references unknown action {normalized_action!r}"
            )
        state_action = (normalized_state, normalized_action)
        if state_action in seen_pairs:
            raise TypeError(
                f"{cls.__name__}.Schedule has duplicate transition for {state_action!r}"
            )
        seen_pairs.add(state_action)
        transitions.append(
            ScheduleTransition(
                state=normalized_state,
                action=normalized_action,
                next_state=normalized_next_state,
            )
        )
        by_state.setdefault(normalized_state, {})[normalized_action] = normalized_next_state

    return ScheduleDef(initial=initial.strip(), transitions=transitions, by_state=by_state)


def _collect_priority(cls: type, actions: list[ActionDef]) -> PriorityDef | None:
    """Collect optional task Priority metadata from an inner class."""

    priority_cls = getattr(cls, "Priority", None)
    if priority_cls is None:
        return None

    rules_raw = getattr(priority_cls, "rules", None)
    if not isinstance(rules_raw, (list, tuple)):
        raise TypeError(f"{cls.__name__}.Priority.rules must be a list of ordered action groups")

    action_names = {adef.name for adef in actions}
    rules: list[list[str]] = []
    rank: dict[str, tuple[int, int]] = {}

    for group_idx, group in enumerate(rules_raw):
        if not isinstance(group, (list, tuple)):
            raise TypeError(
                f"{cls.__name__}.Priority.rules[{group_idx}] must be a list of action names"
            )
        normalized_group: list[str] = []
        for item_idx, action_name in enumerate(group):
            if not isinstance(action_name, str) or not action_name.strip():
                raise TypeError(
                    f"{cls.__name__}.Priority.rules[{group_idx}][{item_idx}] must be a non-empty string"
                )
            normalized_action = action_name.strip()
            if normalized_action not in action_names:
                raise TypeError(
                    f"{cls.__name__}.Priority references unknown action {normalized_action!r}"
                )
            if normalized_action in rank:
                raise TypeError(
                    f"{cls.__name__}.Priority contains duplicate action {normalized_action!r}"
                )
            normalized_group.append(normalized_action)
            rank[normalized_action] = (group_idx, item_idx)
        rules.append(normalized_group)

    return PriorityDef(rules=rules, rank=rank)


def _classify_fields(
    cls: type, ports: dict[str, PortDescriptor]
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Separate class annotations into parameters vs. state fields.

    Convention:
    - Fields with a **class-level default** and a type annotation are *state* fields
      (they persist across firings).
    - Fields with a type annotation but **no default** are *parameters* (provided at
      instantiation in the workflow).
    - Fields starting with _ are always state.
    """
    port_attrs = set(ports.keys())
    annotations = {}
    for klass in reversed(cls.__mro__):
        if hasattr(klass, "__annotations__"):
            annotations.update(klass.__annotations__)

    parameters: dict[str, Any] = {}
    state_fields: dict[str, Any] = {}

    for field_name, field_type in annotations.items():
        if field_name.startswith("__") or field_name == "Ports" or field_name in port_attrs:
            continue
        has_default = hasattr(cls, field_name)
        default_val = getattr(cls, field_name, None)

        if field_name.startswith("_"):
            # Private → always state
            state_fields[field_name] = default_val
        elif has_default:
            # Has default → state
            state_fields[field_name] = default_val
        else:
            # No default → parameter
            parameters[field_name] = field_type

    return parameters, state_fields


def task(cls: type) -> type:
    """Decorator that registers a class as a wfpy task.

    Refuses, where the class is made, one that no run could follow
    (`_node_rules.check_class`): the other decorators that make a task of a
    class do it for their own kind."""
    klass = _task(cls)
    check_class(klass, "task")
    return klass


def _task(cls: type) -> type:
    """The task of class ``cls``, as `task` makes it, held to no rule yet.

    Extracts ports, actions, parameters, and state from the class definition.
    The decorated class gains:
    - ``_wfpy_meta: TaskMeta`` attribute
    - A custom ``__init__`` that accepts parameters as keyword args
    - Port attribute access on instances returns ``PortInstance`` objects
    """
    ports = extract_ports(cls)
    input_ports, output_ports = _infer_direction(ports)
    actions = _collect_actions(cls, ports)
    parameters, state_fields = _classify_fields(cls, ports)
    schedule = _collect_schedule(cls, actions)
    priority = _collect_priority(cls, actions)

    meta = TaskMeta(
        cls=cls,
        name=cls.__name__,
        kind="internal",
        ports=ports,
        input_ports=input_ports,
        output_ports=output_ports,
        actions=actions,
        parameters=parameters,
        state_fields=state_fields,
        schedule=schedule,
        priority=priority,
    )
    cls._wfpy_meta = meta  # type: ignore[attr-defined]

    # Build a custom __init__
    original_init = vars(cls).get("__init__")

    def _try_capture_instance_name(self: Any) -> None:
        try:
            import inspect

            # wfpy's own `self` (of `__init__`, of `__getattr__`) is no name
            # of a node: a node is named from the workflow's locals when its
            # builder returns, or from its definition.
            frame = inspect.currentframe()
            caller = frame.f_back if frame is not None else None
            if caller is None:
                return
            for key, val in caller.f_locals.items():
                if val is self and key and key != "self" and not key.startswith("_"):
                    if not getattr(self, "_wfpy_instance_name", ""):
                        self._wfpy_instance_name = key
                    try:
                        from wfpy import _graph_context

                        if _graph_context._current_graph is not None:
                            _graph_context._current_graph.rename_actor_instance(self, key)
                    except Exception:
                        pass
                    break
        except Exception:
            pass

    def __init__(self: Any, **kwargs: Any) -> None:
        unexpected = set(kwargs) - set(meta.parameters)
        if unexpected:
            names = ", ".join(repr(name) for name in sorted(unexpected))
            raise TypeError(f"{meta.name}() got unexpected parameter(s): {names}")

        # Set parameters from kwargs
        for pname in meta.parameters:
            if pname in kwargs:
                setattr(self, pname, kwargs[pname])
            else:
                raise TypeError(f"{meta.name}() missing required parameter {pname!r}")

        # Initialize state fields with copies of defaults
        for sname, sdefault in meta.state_fields.items():
            setattr(self, sname, copy.deepcopy(sdefault))

        # Instance name (set later by workflow builder)
        self._wfpy_instance_name = ""
        self._wfpy_meta = meta
        if meta.schedule is not None:
            self._wfpy_schedule_state = meta.schedule.initial

        try:
            from wfpy import _graph_context

            if _graph_context._current_graph is not None:
                _graph_context._current_graph.register_actor(self)
            else:
                from wfpy.graph import note_made_without_a_graph

                note_made_without_a_graph(self)
        except Exception as exc:
            from wfpy._validation_runtime import refusal

            # What the graph refuses of the class, or warns of where a
            # warning is an error, is the person's to read.
            if isinstance(exc, (NodeRuleBroken, Warning)) or refusal(exc) is not None:
                raise

        _try_capture_instance_name(self)

        if original_init is not None:
            original_init(self, **kwargs)

    cls.__init__ = __init__  # type: ignore[misc]

    # Port access: instance.PortAttr → PortInstance
    def __getattr__(self: Any, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
        ports_map = self._wfpy_meta.ports
        if name in ports_map:
            port_instance = PortInstance(actor_instance=self, port_descriptor=ports_map[name])
            _try_capture_instance_name(self)
            return port_instance
        raise AttributeError(f"{type(self).__name__!r} has no port or attribute {name!r}")

    cls.__getattr__ = __getattr__  # type: ignore[attr-defined]

    return cls


# ═══════════════════════════════════════════════════════════════════════════
# @tool — class decorator for external subprocess tasks
#         + function decorator for subprocess-backed callables
# ═══════════════════════════════════════════════════════════════════════════

# Placeholder pattern: {kw_name} — simple single-level substitution for @tool functions
_TOOL_FN_PLACEHOLDER_RE = _re.compile(r"\{(\w+)\}")


@dataclasses.dataclass
class _WorkflowEnvConfig:
    """Snapshot of @config(env=, path=) for the active workflow."""

    env: dict[str, str] = dataclasses.field(default_factory=dict)
    search_paths: list[str] = dataclasses.field(default_factory=list)


# Set by the runner before executing an action so that function-style
# @tool wrappers can pick up the workflow's @config(env=, path=) settings.
_active_wf_config: _contextvars.ContextVar[_WorkflowEnvConfig | None] = _contextvars.ContextVar(
    "_active_wf_config", default=None
)


# Set while executing a workflow builder body. Nested workflow function calls
# inside an active builder are treated as workflow actor composition.
_active_wf_builder_depth: _contextvars.ContextVar[int] = _contextvars.ContextVar(
    "_active_wf_builder_depth", default=0
)


def tool(
    cls_or_fn: type | None = None,
    *,
    cmd: str = "",
    args: list[str] | None = None,
    cwd: str | None = None,
    env: dict[str, str] | None = None,
    shell: bool = False,
    inherit_stdio: bool = False,
    timeout: int | None = None,
    fireable_without_input: int | None = None,
) -> Any:
    """Decorator for external-tool tasks (class) or subprocess-backed callables (function).

    On a **class**: marks it as an external-tool task. With no input port
    it fires once per run, or ``fireable_without_input`` times if given.

    On a **function**: replaces the body with a subprocess invocation.
    The function's kwargs are substituted into ``{name}`` placeholders
    in *cmd* and *args*, then the subprocess is executed. The function
    need not have a body (use ``...`` or ``pass``).

    Class usage::

        @tool(cmd="zip", args=["-j", "{out.zip}", "{in.file}"])
        class ZipOne:
            class Ports:
                file = Port[File](direction="in")
                zip  = Port[File](direction="out", ext=".zip")

    Function usage::

        @tool(cmd="python", args=["scripts/run.py", "--no-cleanup", "{so_path}"])
        def run_validation(so_path: str, num_tests: int = 5) -> subprocess.CompletedProcess:
            ...

    ``inherit_stdio=True`` gives the tool the terminal: it runs in wfpy's
    process group with wfpy's stdin, as a foreground program beside wfpy,
    and the terminal's Ctrl-C reaches it too; every other tool has no
    terminal (a session of its own, stdin ``/dev/null``), so that opening
    ``/dev/tty`` fails at once.
    """
    _args = args or []
    _cwd = cwd
    _env = env or {}
    _timeout = timeout

    def _wrap_function(fn: Any) -> Any:
        """Create a subprocess-invoking wrapper for a @tool-decorated function."""
        import inspect

        if fireable_without_input is not None:
            raise TypeError("fireable_without_input requires a @tool class without input ports")
        sig = inspect.signature(fn)

        @functools.wraps(fn)
        def wrapper(*call_args: Any, **call_kwargs: Any) -> _subprocess.CompletedProcess:  # type: ignore[type-arg]
            bound = sig.bind(*call_args, **call_kwargs)
            bound.apply_defaults()
            kw = dict(bound.arguments)

            def _sub(template: str) -> str:
                return _TOOL_FN_PLACEHOLDER_RE.sub(
                    lambda m: str(kw[m.group(1)]) if m.group(1) in kw else m.group(0),
                    template,
                )

            resolved_cmd = _sub(cmd)
            resolved_args = [_sub(a) for a in _args]

            # Merge environment: OS env ← workflow @config(env=) ← per-tool env
            from wfpy import _child_group, _run_folder

            # The run's folder is the firing's run's, not the process's.
            run_env: dict[str, str] = _run_folder.environ()
            wf_cfg = _active_wf_config.get()
            if wf_cfg:
                if wf_cfg.env:
                    run_env.update(wf_cfg.env)
                if wf_cfg.search_paths:
                    prefix = _os.pathsep.join(wf_cfg.search_paths)
                    existing = run_env.get("PATH", "")
                    run_env["PATH"] = f"{prefix}{_os.pathsep}{existing}" if existing else prefix
            if _env:
                run_env.update(_env)

            # Given the terminal by `inherit_stdio`: wfpy's group and stdin,
            # the terminal's Ctrl-C its too. Otherwise no terminal at all.
            start = _child_group.foreground_run if inherit_stdio else _child_group.run
            result = start(
                [resolved_cmd, *resolved_args],
                cwd=_cwd,
                env=run_env,
                capture_output=not inherit_stdio,
                text=True,
                shell=shell,
                timeout=_timeout,
            )
            return result

        wrapper._tool_spec = ToolSpec(  # type: ignore[attr-defined]
            cmd=cmd,
            args=_args,
            cwd=_cwd,
            env=_env,
            shell=shell,
            inherit_stdio=inherit_stdio,
        )
        return wrapper

    def _wrap_class(klass: type) -> type:
        """Mark a class as an external-tool task."""
        klass = _task(klass)
        meta: TaskMeta = klass._wfpy_meta  # type: ignore[attr-defined]
        # _task also collects an undecorated method named action.
        if any(
            hasattr(member, "_wfpy_action") or hasattr(member, "_wfpy_guard")
            for base in klass.__mro__
            for member in vars(base).values()
        ):
            raise TypeError(f"{klass.__name__}: use @task for @action or @guard on a tool")
        if fireable_without_input is not None:
            if meta.input_ports:
                raise TypeError(
                    f"{klass.__name__}: fireable_without_input requires a tool with no input port"
                )
            if type(fireable_without_input) is not int or fireable_without_input < 1:
                raise TypeError(
                    f"{klass.__name__}: fireable_without_input must be a positive integer"
                )
        meta.kind = "external"
        meta.tool_spec = ToolSpec(
            cmd=cmd,
            args=_args,
            cwd=_cwd,
            env=_env,
            shell=shell,
            inherit_stdio=inherit_stdio,
            fireable_without_input=fireable_without_input or 1,
        )
        return klass

    def decorator(cls_or_fn_inner: Any) -> Any:
        if isinstance(cls_or_fn_inner, type):
            return _wrap_class(cls_or_fn_inner)
        if callable(cls_or_fn_inner):
            return _wrap_function(cls_or_fn_inner)
        raise TypeError("@tool can only decorate a class or a function")

    if cls_or_fn is not None:
        # @tool without arguments — need at least cmd=
        raise TypeError("@tool requires at least cmd= argument")
    return decorator


# ═══════════════════════════════════════════════════════════════════════════
# @agent — class decorator for LLM agent tasks
# ═══════════════════════════════════════════════════════════════════════════


def agent(
    cls: type | None = None,
    *,
    prompt: str = "",
    transport: str = "http",
    cli_tools_mode: str = "wfpy-none",
    connector: str = "",
    mode: str = "",
    claude_agent: str | None = None,
    use_claude_agent: bool = False,
    skill: str | None = None,
    use_prompt: bool = True,
    use_skill: bool = True,
    use_skill_hooks: bool = True,
    model: str | None = None,
    provider: str | None = None,
    endpoint: str | None = None,
    timeout_ms: int | None = None,
    fireable_without_input: int | None = None,
    stateful: bool = True,
    ask_user: bool = False,
    ask_permissions: bool = False,
    context_budget: int = 50,
    truncation_strategy: str = "sliding",
    mcp_servers: list[str | dict[str, Any]] | None = None,
    mcp_server_configs: list[dict[str, Any]] | None = None,
    # LSP output validation — first-class params
    lsp_servers: list[dict[str, Any]] | None = None,
    lsp_command: str | None = None,
    lsp_args: list[str] | None = None,
    lsp_language_id: str = "cpp",
    lsp_extra_flags: list[str] | None = None,
    lsp_severity_threshold: str = "error",
    lsp_max_repair_attempts: int = 2,
    # Legacy
    output_validators: list[dict[str, Any]] | None = None,
    # Compatibility aliases used by GUI/editor integrations.
    claudeAgent: str | None = None,
    useClaudeAgent: bool | None = None,
    usePrompt: bool | None = None,
    useSkill: bool | None = None,
    useSkillHooks: bool | None = None,
    askUser: bool | None = None,
    askPermissions: bool | None = None,
    timeoutMs: int | None = None,
    fireableWithoutInput: int | None = None,
    contextBudget: int | None = None,
    truncationStrategy: str | None = None,
    mcpServers: list[str | dict[str, Any]] | None = None,
    mcpServerConfigs: list[dict[str, Any]] | None = None,
    lspServers: list[dict[str, Any]] | None = None,
    lspCommand: str | None = None,
    lspArgs: list[str] | None = None,
    lspLanguageId: str | None = None,
    lspExtraFlags: list[str] | None = None,
    lspSeverityThreshold: str | None = None,
    lspMaxRepairAttempts: int | None = None,
    outputValidators: list[dict[str, Any]] | None = None,
    cliToolsMode: str | None = None,
    variant: str | None = None,
    reasoningEffort: str | None = None,
    mock_outputs: dict[str, Any] | None = None,
    mockOutputs: dict[str, Any] | None = None,
    options: dict[str, Any] | None = None,
) -> Any:
    """Decorator marking a class as an LLM agent task.

    Each agent instance retains conversation context across firings by default.
    Pass ``stateful=False`` for independent requests.

    Usage::

        @agent(prompt="Analyze the document.", model="openai/gpt-4o")
        class AnalyzeDocument:
            class Ports:
                inp    = Port[File](direction="in")
                report = Port[File](direction="out", ext=".md")

    Per-agent MCP server config::

        @agent(
            prompt="...",
            mcpServers=[
                {"name": "my-mcp", "transport": "streamable-http", "url": "http://localhost:8080/mcp"},
            ],
        )
        class AgentWithMcp:
            class Ports:
                In = Port[File](direction="in")
                Out = Port[File](direction="out", ext=".md")

    Per-agent LSP output validation (auto-validates File outputs)::

        @agent(
            prompt="...",
            lspServers=[
                {"command": "clangd", "args": ["--log=error"],
                 "languageId": "cpp",
                 "extraFlags": ["-xcce", "--npu-arch=dav-2201"]},
            ],
        )
        class AgentWithLsp:
            class Ports:
                In = Port[File](direction="in")
                CodeOut = Port[File](direction="out", ext=".cpp")

    Simple LSP (single command shorthand)::

        @agent(prompt="...", lspCommand="clangd", lspLanguageId="cpp")
        class AgentSimpleLsp:
            class Ports:
                In = Port[File](direction="in")
                Out = Port[File](direction="out", ext=".cpp")

    An agent that declares no input port fires once in a run, and
    ``fireable_without_input`` says how many times instead. That is 1 or more:
    0 is refused when the class is made, since the agent would never fire::

        @agent(prompt="Propose a kernel.", fireable_without_input=3)
        class Propose:
            class Ports:
                Candidate = Port[File](direction="out", ext=".cpp")

    On an agent that has input ports the count is how many times it may fire
    with nothing on them, besides once for each token it is sent.

    A generation agent runs an image or video model (``transport="local"``):
    its prompt is a template of its text inputs, ``options`` holds the size,
    the steps, the base seed and the like, and each output port is a File
    port that gets one image or video per firing
    (docs/proposals/generation-agents.md)::

        @agent(prompt="{in.Subject}, watercolor", transport="local",
               model="fake", options={"size": "64x64", "seed": 1})
        class Illustrate:
            class Ports:
                Subject = Port[str](direction="in")
                Image = Port[File](direction="out", ext=".png")

    ``timeout_ms`` given by neither spelling is 120,000 ms, and for a
    generation agent 600,000 ms (images) or 3,600,000 ms (video).
    """

    def decorator(klass: type) -> type:
        # Where the `class` statement is: Python applies a decorator from the
        # frame that runs the statement. `inspect` finds the first class of
        # a name in a file before Python 3.13, not the one in force.
        caller = _sys._getframe(1)
        # An action, a guard or a schedule is never run by an agent's firing:
        # refused first, in words of its own, before the task's reading of a
        # schedule refuses it in other words.
        refuse_agent_members(klass)
        klass = _task(klass)
        meta: TaskMeta = klass._wfpy_meta  # type: ignore[attr-defined]
        meta.kind = "agent"
        meta.agent_site = (caller.f_code.co_filename, caller.f_lineno)

        # Parse configurations using extracted helpers
        from wfpy._agent_decorator import (
            _normalize_agent_kwargs,
            _parse_mcp_configs,
            _parse_lsp_configs,
            _parse_output_validators,
        )

        normalized = _normalize_agent_kwargs(
            claude_agent=claude_agent,
            use_claude_agent=use_claude_agent,
            use_prompt=use_prompt,
            use_skill=use_skill,
            use_skill_hooks=use_skill_hooks,
            timeout_ms=timeout_ms,
            fireable_without_input=fireable_without_input,
            context_budget=context_budget,
            truncation_strategy=truncation_strategy,
            cli_tools_mode=cli_tools_mode,
            connector=connector,
            mode=mode,
            ask_user=ask_user,
            ask_permissions=ask_permissions,
            claudeAgent=claudeAgent,
            useClaudeAgent=useClaudeAgent,
            usePrompt=usePrompt,
            useSkill=useSkill,
            useSkillHooks=useSkillHooks,
            timeoutMs=timeoutMs,
            fireableWithoutInput=fireableWithoutInput,
            contextBudget=contextBudget,
            truncationStrategy=truncationStrategy,
            cliToolsMode=cliToolsMode,
            askUser=askUser,
            askPermissions=askPermissions,
        )

        # How many times the agent may fire with nothing on its inputs; None
        # when the decorator does not say. An agent with no input port fires
        # in no other way, so a count below 1 is one that never fires: refuse
        # it here, where the person who wrote it reads the message.
        from wfpy._generation_runtime import refusal_of

        fire_count = normalized["fireable_without_input"]
        if fire_count is not None and fire_count < 1 and not meta.input_ports:
            written = (
                "fireable_without_input" if fireableWithoutInput is None else "fireableWithoutInput"
            )
            with refusal_of(written):
                raise TypeError(
                    f"{klass.__name__}: {written}={fire_count} on an agent with no input port. "
                    "The count is how many times such an agent fires, so it is 1 or more; "
                    "leave it out and the agent fires once."
                )

        server_name_filters, inline_configs = _parse_mcp_configs(
            mcp_servers, mcp_server_configs, mcpServers, mcpServerConfigs
        )

        parsed_lsp_servers, lsp_shorthand = _parse_lsp_configs(
            lsp_servers,
            lsp_command,
            lsp_args,
            lsp_language_id,
            lsp_extra_flags,
            lsp_severity_threshold,
            lsp_max_repair_attempts,
            lspServers,
            lspCommand,
            lspArgs,
            lspLanguageId,
            lspExtraFlags,
            lspSeverityThreshold,
            lspMaxRepairAttempts,
        )

        parsed_validators = _parse_output_validators(output_validators, outputValidators)

        # Normalize variant/reasoningEffort: neither given is no level, and so is
        # the text "None" (that spelling only: "none" is a level some models
        # take), which an IDE wrote back into files while wfpy exported
        # `str(None)` as the level.
        given_variant = variant if reasoningEffort is None else reasoningEffort
        effective_variant = "" if given_variant is None else str(given_variant).strip()
        if effective_variant == "None":
            effective_variant = ""

        from wfpy._generation_runtime import (
            check_agent_class,
            default_timeout_ms,
            generation_transport,
            options_on_another_transport,
        )

        # Given by neither spelling, the limit is the transport's: unchanged
        # for a conversing agent, longer for a model that makes a video.
        generation = generation_transport(transport)
        timeout = normalized["timeout_ms"]
        meta.agent_timeout_from = "kind" if timeout is None else "decorator"
        if timeout is None:
            timeout = default_timeout_ms(transport, meta.output_ports)

        meta.agent_spec = AgentSpec(
            prompt=prompt,
            transport=transport,
            cli_tools_mode=normalized["cli_tools_mode"],
            connector=normalized.get("connector", ""),
            mode=normalized.get("mode", ""),
            claude_agent=normalized["claude_agent"],
            use_claude_agent=normalized["use_claude_agent"],
            skill=skill,
            use_prompt=normalized["use_prompt"],
            use_skill=normalized["use_skill"],
            use_skill_hooks=normalized["use_skill_hooks"],
            model=model,
            provider=provider,
            endpoint=endpoint,
            timeout_ms=timeout,
            fireable_without_input=fire_count or 0,
            stateful=stateful,
            ask_user=normalized["ask_user"],
            ask_permissions=normalized["ask_permissions"],
            context_budget=normalized["context_budget"],
            truncation_strategy=normalized["truncation_strategy"],
            mcp_servers=server_name_filters,
            mcp_server_configs=inline_configs or None,
            lsp_servers=parsed_lsp_servers,
            lsp_command=lsp_shorthand["lsp_command"],
            lsp_args=lsp_shorthand["lsp_args"],
            lsp_language_id=lsp_shorthand["lsp_language_id"],
            lsp_extra_flags=lsp_shorthand["lsp_extra_flags"],
            lsp_severity_threshold=lsp_shorthand["lsp_severity_threshold"],
            lsp_max_repair_attempts=lsp_shorthand["lsp_max_repair_attempts"],
            output_validators=parsed_validators,
            variant=effective_variant,
            mock_outputs=mock_outputs if mockOutputs is None else mockOutputs,
            options=dict(options) if isinstance(options, dict) else options,
        )
        if generation is not None:
            # A model keeps no conversation: nothing to send again, nothing
            # for the checkpoint to keep.
            meta.agent_spec.stateful = False
            # A refusal names the spelling the file wrote (an IDE writes
            # camelCase), as the refusal of fireable_without_input does.
            camel = {
                "claude_agent": claudeAgent,
                "use_claude_agent": useClaudeAgent,
                "ask_user": askUser,
                "ask_permissions": askPermissions,
                "mcp_servers": mcpServers,
                "mcp_server_configs": mcpServerConfigs,
                "lsp_servers": lspServers,
                "lsp_command": lspCommand,
                "lsp_args": lspArgs,
                "lsp_extra_flags": lspExtraFlags,
                "variant": reasoningEffort,
                "mock_outputs": mockOutputs,
                "cli_tools_mode": cliToolsMode,
                "output_validators": outputValidators,
                "use_prompt": usePrompt,
            }
            spellings = {
                field: _camel_name(field) if field != "variant" else "reasoningEffort"
                for field, value in camel.items()
                if value is not None
            }
            check_agent_class(klass.__name__, meta.agent_spec, meta, spellings)
        elif options is not None:
            raise options_on_another_transport(klass.__name__, transport)
        return klass

    if cls is not None:
        raise TypeError("@agent requires at least prompt= argument: @agent(prompt='...')")
    return decorator


# ═══════════════════════════════════════════════════════════════════════════
# @viewer — class decorator for viewer/sink tasks
# ═══════════════════════════════════════════════════════════════════════════


def _ports_by_name(words: list[str], meta: TaskMeta) -> list[str]:
    """The ports a ``viewer`` annotation gives by `words`, each by the name the
    graph has for it, by which an editor finds a port of the node. A word is
    an input's, else an output's; one of no port is given back."""
    return [
        named if (named := name_in(word, meta.input_ports)) in meta.input_ports
        else name_in(word, meta.output_ports)
        for word in words
    ]


def viewer(
    cls: type | None = None,
    *,
    action_name: str = "open",
    inputs: list[str] | None = None,
    viewType: str | None = None,
    command: str | None = None,
    args: list[str] | None = None,
    command_name: str | None = None,
    command_args: list[str] | None = None,
) -> Any:
    """Decorator marking a class as a viewer (sink-only, no output).

    ``command`` / ``args`` are the canonical command-mode parameters.
    ``command_name`` / ``command_args`` are accepted as Python-friendly aliases.
    Canonical names take precedence when both forms are provided.
    """

    def decorator(klass: type) -> type:
        klass = _task(klass)
        check_class(klass, "viewer")
        meta: TaskMeta = klass._wfpy_meta  # type: ignore[attr-defined]
        meta.kind = "viewer"
        normalized_command = command if command is not None else command_name
        normalized_args = args if args is not None else command_args
        if action_name == "command" and (
            not isinstance(normalized_command, str) or normalized_command.strip() == ""
        ):
            raise TypeError(
                "@viewer(action_name='command') requires command= or command_name="
            )
        viewer_annotation: dict[str, Any] = {
            "action": action_name,
            "inputs": _ports_by_name(inputs or [], meta),
        }
        if isinstance(viewType, str) and viewType.strip() != "":
            viewer_annotation["viewType"] = viewType
        if isinstance(normalized_command, str) and normalized_command.strip() != "":
            viewer_annotation["command"] = normalized_command
        if isinstance(normalized_args, list) and normalized_args:
            viewer_annotation["args"] = [str(item) for item in normalized_args]
        meta.annotations["viewer"] = viewer_annotation
        return klass

    if cls is not None:
        return decorator(cls)
    return decorator


def streamblocks(
    cls: type | None = None,
    *,
    facade: str = "design",
    network: str | None = None,
    inputs: list[str] | None = None,
    env: dict[str, str] | None = None,
    run: bool = True,
) -> Any:
    """Decorator marking a class as a StreamBlocks/CalPy design node.

    Two facades, chosen per class:

    ``design``
        An ordinary task. You declare the ports and write the actions; wfpy
        imposes no shape, so a plain producer and the four-port feedback form
        are equally available. Double-clicking it in the diagram opens whatever
        it last produced, which means after a run.

    ``instance``
        A typed facade over ``calpy run`` for the network named by ``network=``.
        CalPy already ships the main — ``calpy run <file.py> --input <file>``
        compiles and runs in one step — so nothing here drives it beyond mapping
        ports onto flags. Double-clicking opens the DECLARED file, so it works
        before anything has run and while a long compile is still going.

    ``network=`` is required for ``instance`` -- or a ``network`` parameter
    (annotated, no default), which gives every node of the class its own
    network: without one there is nothing to compile, run or open, which is a
    static error rather than a run-time failure. It stays optional for
    ``design``, where having produced nothing yet is a legitimate state.

    ``run=False`` makes an ``instance`` stand for its network instead of
    running it: firing hands the network on, for a flow that lowers the design
    rather than executing it (``calpy run`` compiles it natively).

    The double-click is not new machinery. It rides the same ``viewer``
    annotation the IDE already reads, with ``source`` saying whether the target
    is the declared path or the last token.
    """

    if facade not in {"design", "instance"}:
        raise TypeError(
            f"@streamblocks(facade={facade!r}): expected 'design' or 'instance'"
        )
    if not run and facade != "instance":
        raise TypeError(
            "@streamblocks(run=False) is for facade='instance': a design runs its "
            "own actions and never calls `calpy run`"
        )
    has_network = isinstance(network, str) and network.strip() != ""

    def decorator(klass: type) -> type:
        klass = _task(klass)
        if facade == "design":
            check_class(klass, "streamblocks")
        meta: TaskMeta = klass._wfpy_meta  # type: ignore[attr-defined]
        if facade == "instance" and not has_network and "network" not in meta.parameters:
            raise TypeError(
                f"@streamblocks(facade='instance') on {klass.__name__} requires "
                "network='path/to/network.py' or a `network` parameter (annotated, "
                "no default) — an instance with no network has nothing to compile, "
                "run or open"
            )
        meta.kind = "streamblocks"

        streamblocks_annotation: dict[str, Any] = {"facade": facade}
        if has_network:
            streamblocks_annotation["network"] = network
        if not run:
            streamblocks_annotation["run"] = False
        if env:
            # Merged over the workflow's own `@config(env=)`, as a tool's is.
            streamblocks_annotation["env"] = dict(env)
        meta.annotations["streamblocks"] = streamblocks_annotation

        # Reuse the viewer annotation rather than inventing a second way to open
        # something: the IDE keys on the annotation, not on the node's kind. An
        # instance resolves its target from the declared path; a design has no
        # path to declare, so it resolves from the last token it produced.
        viewer_annotation: dict[str, Any] = {
            "action": "openWith",
            "viewType": "calpy.networkDiagram",
            "source": "declared" if facade == "instance" else "token",
        }
        if isinstance(network, str) and network.strip() != "":
            viewer_annotation["path"] = network
        if inputs:
            viewer_annotation["inputs"] = _ports_by_name(inputs, meta)
        elif facade == "design":
            # Fall back to the outputs, since a design's target is what it made.
            viewer_annotation["inputs"] = list(meta.output_ports)
        meta.annotations["viewer"] = viewer_annotation
        return klass

    if cls is not None:
        return decorator(cls)
    return decorator


def source(
    cls: type | None = None,
    *,
    viewType: str | None = None,
    action_name: str = "open",
) -> Any:
    """Decorator marking a class as a source: one resource, emitted once.

    The mirror of :func:`viewer`. A viewer is a sink you can open; a source is
    a producer you can open, and what it emits is the resource it holds::

        @source
        class Frames:
            path: File          # a parameter: annotated, no class-level default

            class Ports:
                Out = Port[File](direction="out")

    ``path`` is an ordinary task parameter, so one class serves many files and
    each node carries its own::

        Frames(path=File("a.yuv"))
        Frames(path=File("b.yuv"))

    Giving it a class-level default would make it *state* rather than a
    parameter — wfpy's rule, not this decorator's — and every node would then
    share one resource. That is refused rather than silently accepted.

    It may name a file, a folder or a URL — :class:`Resource` already covers
    all three, and the kind is resolved when the graph is exported, where the
    filesystem is visible. Double-clicking the node opens it: in the editor
    named by ``viewType=`` if one is named, in the default editor otherwise, in
    a browser for a URL, and in the explorer for a folder.

    Unlike every other producer, a source has nothing to wait for — no inputs
    means nothing can trigger it and nothing can stop it. So the emit-once
    action is written for you, guarded on having not yet fired. A class that
    declares its own actions keeps them and is left alone; the guarantee is
    only that you never have to hand-roll the latch.
    """

    def decorator(klass: type) -> type:
        ports = extract_ports(klass)
        inputs, outputs = _infer_direction(ports)
        if inputs:
            raise TypeError(
                f"@source on {klass.__name__}: a source has no inputs, but "
                f"{', '.join(sorted(inputs))} "
                f"{'is' if len(inputs) == 1 else 'are'} declared as one. "
                "A node that consumes is a task, not a source."
            )
        if len(outputs) != 1:
            raise TypeError(
                f"@source on {klass.__name__}: expected exactly one output "
                f"port, found {len(outputs)}. A source emits one resource, so "
                'declare one — Out = Port[File](direction="out").'
            )
        out_port = next(iter(outputs))

        # Only when the class writes none of its own: a source that needs to do
        # something more than hand over its path is an ordinary task, and this
        # must not quietly outvote it.
        if not any(
            callable(getattr(klass, attr, None))
            and hasattr(getattr(klass, attr), "_wfpy_action")
            for attr in dir(klass)
        ):
            def emit(self: Any) -> Any:
                self._wfpy_source_emitted = True
                return getattr(self, "path")

            emit.__name__ = "emit"
            emit.__doc__ = "Emit the declared resource. Fires once."
            emit._wfpy_action = ActionDef(  # type: ignore[attr-defined]
                name="emit",
                fn=emit,
                # Explicitly zero-input rather than inferred: a source fires
                # with nothing to consume, and `None` here would mean "work it
                # out from the signature", which is not the same statement.
                consumes={},
                produces={out_port: 1},
                guard_fn=lambda self: not getattr(self, "_wfpy_source_emitted", False),
            )
            setattr(klass, "emit", emit)
            # State, so the latch is per instance and the runner can see it.
            klass.__annotations__["_wfpy_source_emitted"] = bool
            setattr(klass, "_wfpy_source_emitted", False)

        klass = _task(klass)
        check_class(klass, "source")
        meta: TaskMeta = klass._wfpy_meta  # type: ignore[attr-defined]
        meta.kind = "source"

        # Checked against the classified parameters rather than the raw
        # annotations, so the two ways of getting this wrong are told apart: a
        # `path` with a class-level default is state, which every instance would
        # share, and that reads as a working declaration until two nodes point
        # at the same file.
        if "path" not in meta.parameters:
            if "path" in meta.state_fields:
                raise TypeError(
                    f"@source on {klass.__name__}: `path` has a class-level "
                    "default, which makes it state shared by every instance. "
                    "Drop the default so each node carries its own resource — "
                    "`path: File`, then Frames(path=File(\"a.yuv\"))."
                )
            raise TypeError(
                f"@source on {klass.__name__} requires a `path` parameter — "
                "the resource it emits. Declare it as `path: File`, with no "
                "class-level default."
            )

        # The same annotation the IDE already reads to open a node, rather than
        # a second way to say the same thing. `path` is deliberately absent: it
        # is per instance, and this dict is shared by every instance of the
        # class, so the exporter fills it in per node instead.
        viewer_annotation: dict[str, Any] = {
            "action": "openWith" if viewType else action_name,
            "source": "declared",
            "inputs": [],
        }
        if isinstance(viewType, str) and viewType.strip() != "":
            viewer_annotation["viewType"] = viewType
        meta.annotations["viewer"] = viewer_annotation
        meta.annotations["source"] = {"port": out_port}
        return klass

    if cls is not None:
        return decorator(cls)
    return decorator


# ═══════════════════════════════════════════════════════════════════════════
# Simple annotation decorators
# ═══════════════════════════════════════════════════════════════════════════


def streaming(cls_or_fn: Any) -> Any:
    """Mark a task or workflow as streaming."""
    if hasattr(cls_or_fn, "_wfpy_meta"):
        cls_or_fn._wfpy_meta.annotations["streaming"] = True
    else:
        cls_or_fn._wfpy_streaming = True
    return cls_or_fn


def pipeline(cls_or_fn: Any) -> Any:
    """Mark a workflow as a pipeline (layout hint for diagram)."""
    if hasattr(cls_or_fn, "_wfpy_meta"):
        cls_or_fn._wfpy_meta.annotations["pipeline"] = True
    else:
        cls_or_fn._wfpy_pipeline = True
    return cls_or_fn


def keep(cls_or_fn: Any) -> Any:
    """Mark task outputs as kept (not cleaned up after run)."""
    if hasattr(cls_or_fn, "_wfpy_meta"):
        cls_or_fn._wfpy_meta.annotations["keep"] = True
    else:
        cls_or_fn._wfpy_keep = True
    return cls_or_fn


def config(
    *,
    path: list[str] | None = None,
    env: dict[str, str] | None = None,
) -> Callable[[Any], Any]:
    """Workflow-level configuration: tool search paths and environment variables.

    Usage::

        @config(path=["/opt/tools/bin"], env={"TURNUS_HOME": "/opt/turnus"})
        @workflow
        def my_pipeline():
            ...
    """

    def decorator(cls_or_fn: Any) -> Any:
        if hasattr(cls_or_fn, "_wfpy_workflow"):
            wf: WorkflowDef = getattr(cls_or_fn, "_wfpy_workflow")
            if path:
                wf.search_paths = path
            if env:
                wf.env = env
        else:
            if path:
                setattr(cls_or_fn, "_wfpy_search_paths", path)
            if env:
                setattr(cls_or_fn, "_wfpy_env", env)
        return cls_or_fn

    return decorator


# ═══════════════════════════════════════════════════════════════════════════
# @workflow — function or class decorator
# ═══════════════════════════════════════════════════════════════════════════


@dataclasses.dataclass
class WorkflowDef:
    """Compiled metadata for a @workflow-decorated function or class."""

    name: str
    builder_fn: Callable[..., Any] | None  # the decorated function body
    cls: type | None  # the decorated class, if class-based
    input_names: dict[str, Any]  # port_name → type
    output_names: dict[str, Any]  # port_name → type
    search_paths: list[str] = dataclasses.field(default_factory=list)
    env: dict[str, str] = dataclasses.field(default_factory=dict)
    annotations: dict[str, Any] = dataclasses.field(default_factory=dict)
    ports: dict[str, PortDescriptor] = dataclasses.field(default_factory=dict)
    max_workers: int | None = None  # None → ThreadPoolExecutor default
    factory_name: str | None = None
    factory_parameters: list[dict[str, Any]] = dataclasses.field(default_factory=list)


def declared_port_exts(wf_def: WorkflowDef) -> dict[tuple[str, str], str]:
    """The extension of each boundary port of ``wf_def`` that declares one,
    by the port's side (``in`` for an input, ``out`` for an output) and its
    name, which an input and an output may share, as the run takes it: a
    ``Ports`` entry's ``ext=`` (a class workflow's), else the type of
    ``inputs=``/``outputs=`` when it is a resource with one
    (``File(ext=".png")``), which is the extension a function workflow's
    output keeps (`runner.build_plan`)."""
    exts: dict[tuple[str, str], str] = {}
    described = [(pd.name or attr, pd) for attr, pd in (wf_def.ports or {}).items()]
    for name, pd in described:
        exts.setdefault((pd.direction, name), pd.ext)
    for name, pd in described:
        # A side its `direction=` does not say: what `inputs=` or `outputs=` says.
        for side in ("in", "out"):
            exts.setdefault((side, name), pd.ext)
    for side, names in (("in", wf_def.input_names), ("out", wf_def.output_names)):
        for name, port_type in (names or {}).items():
            ext = getattr(port_type, "ext", "") if isinstance(port_type, Resource) else ""
            exts.setdefault((side, name), ext)
    return {port: ext for port, ext in exts.items() if ext}


def workflow(
    fn_or_cls: Any = None,
    *,
    inputs: dict[str, Any] | None = None,
    outputs: dict[str, Any] | None = None,
    max_workers: int | None = None,
) -> Any:
    """Decorator for defining a workflow.

    Can be applied to a function (builder style) or a class.

    Function style::

        @workflow(inputs={"Input": int}, outputs={"Output": int})
        def my_pipeline():
            d = Doubler(factor=2)
            connect("Input", d.In)
            connect(d.Out, "Output")

    Class style::

        @workflow
        class MyPipeline:
            class Ports:
                inp = Port[int](direction="in")
                out = Port[int](direction="out")
            ...

    *max_workers* controls the size of the thread pool for parallel execution.
    ``None`` (the default) uses the ``ThreadPoolExecutor`` default (typically
    ``min(32, os.cpu_count()+4)``).  Set to ``1`` for sequential execution.
    """

    def decorator(target: Any) -> Any:
        if inspect.isclass(target):
            return _process_workflow_class(target, inputs, outputs, max_workers)
        elif callable(target):
            return _process_workflow_function(target, inputs, outputs, max_workers)
        else:
            raise TypeError(f"@workflow must be applied to a class or function, got {type(target)}")

    if fn_or_cls is not None:
        return decorator(fn_or_cls)
    return decorator


def _nested_workflow_arguments(
    wf_def: WorkflowDef, args: tuple[Any, ...], kwargs: dict[str, Any]
) -> tuple[tuple[Any, ...], dict[str, Any]]:
    """The arguments a parent's call gives a nested function workflow, as
    ``(args, kwargs)``, its body called with them when the plan is built.

    Refused here, when the parent's graph is built, in the words a task's
    parameters are refused in: a call its body would refuse otherwise fails
    later, inside wfpy, or not at all (an argument dropped on the way). An
    argument that holds a node of the parent, in whatever holder, is not
    looked for: the child's `connect()` of it is refused, as every
    connection of a node of another graph is (`WorkflowGraph.connect`)."""
    fn = wf_def.builder_fn
    try:
        signature = inspect.signature(fn) if fn is not None else None
    except (TypeError, ValueError):
        signature = None
    if signature is None:
        return tuple(args), dict(kwargs)
    try:
        signature.bind(*args, **kwargs)
    except TypeError as exc:
        params = signature.parameters
        kinds = [p.kind for p in params.values()]
        named = {
            name
            for name, p in params.items()
            if p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)
        }
        if inspect.Parameter.VAR_KEYWORD not in kinds:
            unexpected = sorted(set(kwargs) - named)
            if unexpected:
                names = ", ".join(repr(name) for name in unexpected)
                raise TypeError(f"{wf_def.name}() got unexpected parameter(s): {names}") from None
        positional = [
            p for p in params.values() if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
        ]
        if inspect.Parameter.VAR_POSITIONAL not in kinds and len(args) > len(positional):
            takes = f"{len(positional)} positional parameter"
            takes += "" if len(positional) == 1 else "s"
            given_count = f"{len(args)} " + ("was" if len(args) == 1 else "were")
            raise TypeError(f"{wf_def.name}() takes {takes} but {given_count} given") from None
        given = {p.name for p in positional[: len(args)]}
        twice = sorted(given & set(kwargs))
        if twice:
            raise TypeError(
                f"{wf_def.name}() got more than one value for parameter {twice[0]!r}"
            ) from None
        for name, p in params.items():
            if (
                p.default is p.empty
                and p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)
                and name not in given
                and name not in kwargs
            ):
                raise TypeError(f"{wf_def.name}() missing required parameter {name!r}") from None
        raise TypeError(f"{wf_def.name}(): {exc}") from None
    return tuple(args), dict(kwargs)


def _process_workflow_function(
    fn: Any,
    inputs: dict[str, Any] | None,
    outputs: dict[str, Any] | None,
    max_workers: int | None = None,
) -> Any:
    """Process a function-based @workflow definition."""
    wf_def = WorkflowDef(
        name=fn.__name__,
        builder_fn=fn,
        cls=None,
        input_names=inputs or {},
        output_names=outputs or {},
        max_workers=max_workers,
    )
    wf_def.factory_name = _extract_factory_name(fn)
    wf_def.factory_parameters = _extract_factory_parameters(fn)
    # Transfer any pre-set annotations
    search_paths = getattr(fn, "_wfpy_search_paths", None)
    if search_paths:
        wf_def.search_paths = search_paths
    env = getattr(fn, "_wfpy_env", None)
    if env:
        wf_def.env = env
    if hasattr(fn, "_wfpy_pipeline"):
        wf_def.annotations["pipeline"] = True
    if hasattr(fn, "_wfpy_streaming"):
        wf_def.annotations["streaming"] = True

    setattr(fn, "_wfpy_workflow", wf_def)

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        from wfpy import _graph_context

        instance_path = kwargs.pop("instance", None)
        graph = _graph_context._current_graph
        nested = graph is not None and _active_wf_builder_depth.get() > 0
        if instance_path is not None and not nested:
            raise TypeError(
                f"{wf_def.name}(instance=...) is only meaningful nested in another workflow"
            )

        if graph is not None and nested:
            if instance_path is not None and (args or kwargs):
                # An instance answers from its past run, which never runs its
                # body again: an argument would be dropped without a word.
                given = [*(repr(a) for a in args), *(f"{k}={v!r}" for k, v in kwargs.items())]
                raise TypeError(
                    f"{wf_def.name}(instance=...): an instance answers from its past run "
                    f"and takes no arguments, but the call gives {', '.join(given)}. "
                    f"Remove them, or leave out instance= to run {wf_def.name} with them."
                )
            # The child's body runs later, when the plan is built
            # (`runner.build_plan`): what the caller wrote is kept on the
            # instance for it, and checked now, as a task's are.
            arguments = _nested_workflow_arguments(wf_def, args, kwargs)
            proxy = _make_workflow_proxy(wf_def)
            proxy._wfpy_workflow_arguments = arguments
            if instance_path is not None:
                from wfpy._workflow_instance import load_workflow_instance

                # Relative to the file that wrote it, as the IDE writes it, so
                # the run is found whatever directory `wfpy run` starts in;
                # failing that, at the same place in another checkout.
                run_path = _Path(instance_path).expanduser()
                root: _Path | None = None
                tried: list[_Path] = []
                if not run_path.is_absolute():
                    caller = _Path(_sys._getframe(1).f_code.co_filename)
                    if caller.is_file():
                        from wfpy._workflow_instance import resolve_instance_path

                        run_path, root, tried = resolve_instance_path(caller, run_path)
                try:
                    recorded = load_workflow_instance(wf_def, run_path)
                    proxy._wfpy_workflow_instance = (
                        dataclasses.replace(recorded, root=root) if root else recorded
                    )
                except (FileNotFoundError, ValueError) as exc:
                    if tried and isinstance(exc, FileNotFoundError):
                        exc = FileNotFoundError(f"{exc}, nor at {', '.join(map(str, tried))}")
                    # A run that is missing or unreadable is the environment's
                    # fault, not the source's: the node is drawn with the
                    # error, and only a run refuses it (`runner.build_plan`).
                    # A child with inputs (TypeError) is the source's.
                    from wfpy._workflow_instance import UnresolvedWorkflowInstance

                    proxy._wfpy_workflow_instance = UnresolvedWorkflowInstance(str(exc), exc)
                proxy._wfpy_workflow_instance_path = str(instance_path)
            if wf_def.factory_name:
                proxy._wfpy_factory_name = wf_def.factory_name
            if wf_def.factory_parameters:
                proxy._wfpy_factory_parameters = copy.deepcopy(wf_def.factory_parameters)
            graph.register_actor(proxy)
            return proxy

        if _graph_context._current_graph is not None:
            if wf_def.factory_name:
                _graph_context._current_graph.factory_name = wf_def.factory_name
                _graph_context._current_graph.factory_builder = wf_def.builder_fn
            if wf_def.factory_parameters:
                _graph_context._current_graph.factory_parameters = copy.deepcopy(wf_def.factory_parameters)

        token = _active_wf_builder_depth.set(_active_wf_builder_depth.get() + 1)
        try:
            return fn(*args, **kwargs)
        finally:
            _active_wf_builder_depth.reset(token)

    setattr(wrapper, "_wfpy_workflow", wf_def)
    # Preserve annotations set before/after @workflow
    if search_paths:
        setattr(wrapper, "_wfpy_search_paths", search_paths)
    if env:
        setattr(wrapper, "_wfpy_env", env)
    if hasattr(fn, "_wfpy_pipeline"):
        setattr(wrapper, "_wfpy_pipeline", True)
    if hasattr(fn, "_wfpy_streaming"):
        setattr(wrapper, "_wfpy_streaming", True)

    return wrapper


def _process_workflow_class(
    cls: type,
    inputs: dict[str, Any] | None,
    outputs: dict[str, Any] | None,
    max_workers: int | None = None,
) -> type:
    """Process a class-based @workflow definition."""
    # With `inputs=` or `outputs=` the side of a port is what they say, and
    # its name is not read: the warning of a port with no direction says so.
    stated: dict[str, str] | None = None
    if inputs or outputs:
        stated = {**dict.fromkeys(inputs or {}, "in"), **dict.fromkeys(outputs or {}, "out")}
    ports = extract_ports(cls, stated)

    # Derive inputs/outputs from Ports class if not explicitly provided
    in_names = inputs or {}
    out_names = outputs or {}
    if not in_names and not out_names:
        for attr, pd in ports.items():
            name = pd.name or attr
            side = port_side(name, pd.direction)
            (in_names if side == "in" else out_names)[name] = pd.port_type

    wf_def = WorkflowDef(
        name=cls.__name__,
        builder_fn=None,
        cls=cls,
        input_names=in_names,
        output_names=out_names,
        ports=ports,
        max_workers=max_workers,
    )
    cls._wfpy_workflow = wf_def  # type: ignore[attr-defined]
    return cls
