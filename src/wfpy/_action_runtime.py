"""Internal helpers for internal (dataflow) action execution."""

from __future__ import annotations

import contextlib
import logging
import operator
import shutil
from pathlib import Path
from typing import Any

from wfpy import _tokens
from wfpy._agent_validation_runtime import _is_resource_type
from wfpy._context_runtime import (
    _ActionContextFacade,
    _action_accepts_ctx,
    _actor_context_policy,
    _apply_context_patch,
    _build_context_view,
)
from wfpy._dropped_values import say_of_a_guard, say_of_a_result
from wfpy._file_names import output_file
from wfpy._stdio_runtime import say
from wfpy.core import ActionDef, _active_wf_config, _WorkflowEnvConfig
from wfpy.types import File, Resource

logger = logging.getLogger("wfpy")


def _ordered_internal_actions(actor: Any) -> list[ActionDef]:
    """Return candidate internal actions after schedule / priority filtering."""
    meta = actor.meta
    actions = list(meta.actions)

    schedule = meta.schedule
    if schedule is not None:
        current_state = getattr(actor.instance, "_wfpy_schedule_state", schedule.initial)
        if not isinstance(current_state, str) or not current_state.strip():
            current_state = schedule.initial
            setattr(actor.instance, "_wfpy_schedule_state", current_state)
        allowed = schedule.by_state.get(current_state, {})
        if not allowed:
            return []
        actions = [adef for adef in actions if adef.name in allowed]

    priority = meta.priority
    if priority is None:
        return actions

    max_group = len(priority.rules)
    max_rank = sum(len(rule) for rule in priority.rules)

    def _priority_key(adef: ActionDef) -> tuple[int, int, int]:
        group_rank = priority.rank.get(adef.name)
        if group_rank is None:
            return (max_group, max_rank, adef.order)
        return (group_rank[0], group_rank[1], adef.order)

    return sorted(actions, key=_priority_key)


def _by_port_names(meta: Any, produces: dict[str, int], result: dict[Any, Any]) -> dict[Any, Any]:
    """``result``, a dict an action returned for its ports, keyed by their
    names: a value may be given by the port's attribute too, as a key of
    ``produces`` may (`_action_keys.port_of_key`)."""
    names = {
        attr: pd.name or pd.attr_name
        for attr, pd in getattr(meta, "ports", {}).items()
        if pd.direction != "in"
    }
    return {
        names[key]
        if key not in produces and names.get(key) in produces and names[key] not in result
        else key: value
        for key, value in result.items()
    }


def _say_dict_without_its_port(
    actor: Any, action: str, port: str, result: dict[Any, Any], plan: Any
) -> None:
    """One line, the first time in a run an action of ``actor`` returns a
    dict with no key of its only output port: wfpy reads such a dict as a
    port map (``result.get(port)``), so nothing was emitted. What runs is
    not changed; it is said."""
    said: set[str] | None = getattr(actor, "said_dicts_without_port", None)
    if said is None:
        said = set()
        actor.said_dicts_without_port = said
    if action in said:
        return
    said.add(action)
    name = "/".join([*getattr(plan, "overlay_path_prefix", []), actor.name])
    keys = ", ".join(repr(key) for key in result) or "none"
    # For a port whose token is a dict, the value itself is what was
    # returned: only the port map sends it.
    declared = (getattr(getattr(actor, "meta", None), "output_ports", None) or {}).get(port)
    advice = (
        f"To send a dict through {port!r}, return {{{port!r}: value}}"
        if declared is not None and _holds_dicts(declared.port_type)
        else f"Return the value itself, or {{{port!r}: value}}"
    )
    say(
        f"[wfpy][task] {name}.{action} returned a dict with no key {port!r}, its only "
        f"output port, so it emitted nothing (the dict's keys: {keys}). {advice}.",
        flush=True,
    )


def _holds_dicts(port_type: Any) -> bool:
    """Whether a port of ``port_type`` carries dicts (``dict``,
    ``dict[str, int]``, a ``Mapping``, wfpy's ``Map``)."""
    import collections.abc
    import typing

    from wfpy.types import Map

    if port_type is Map or isinstance(port_type, Map):
        return True
    origin = typing.get_origin(port_type) or port_type
    return isinstance(origin, type) and issubclass(origin, (dict, collections.abc.Mapping))


def _ask_guard(actor: Any, adef: ActionDef, tokens: list[Any]) -> Any:
    """What the guard of an action answers on *tokens*, looking at a copy.

    A guard that refuses is asked again at each step of the run while its
    tokens wait, whatever node made the step, and a copy of a picture at each
    is most of a run. So the copy a guard refused on is kept for it, as long as
    the same tokens wait, and it is asked on that one first. No other code has
    that copy, and it never decides a firing: only a refusal is taken from it,
    and any other answer is asked again on a new copy of the tokens. So an
    action fires on what its guard says of the tokens as they were sent,
    whatever the guard did to the copy it had before."""
    ask = adef.guard_fn
    assert ask is not None
    kept = actor.guard_copies.pop(adef.name, None)
    if kept is not None and len(kept[0]) == len(tokens) and all(map(operator.is_, kept[0], tokens)):
        with contextlib.suppress(Exception):  # said of a new copy, below
            answer = ask(actor.instance, *kept[1])
            if not answer:
                actor.guard_copies[adef.name] = kept
                return answer
    kept = None  # gone before another is made
    said = f"be read by the guard of {actor.name}.{adef.name}"
    copies = [_tokens.sealed(token, said) for token in tokens]
    answer = ask(actor.instance, *copies)
    if not answer and not all(map(operator.is_, copies, tokens)):
        actor.guard_copies[adef.name] = (tokens, copies)
    return answer


def _try_fire_action(
    actor: Any,
    adef: ActionDef,
    out_dir: Path,
    plan: Any,
    verbose: bool,
) -> tuple[bool, Any | None]:
    """Attempt to fire a single action. Returns (fired, result)."""
    # Determine required tokens per input port
    consumes = adef.consumes
    if consumes is None:
        # Auto-infer: one token per input port that has a queue
        consumes = {}
        for port_name, queues in actor.in_queues.items():
            consumes[port_name] = 1

    # Check token availability (peek)
    peeked_values: dict[str, list[Any]] = {}
    for port_name, count in consumes.items():
        queues = actor.in_queues.get(port_name, [])
        if not queues:
            return False, None  # no queue for this port → can't fire
        q = queues[0]  # take from first queue for this port
        if q.size() < count:
            return False, None  # not enough tokens
        peeked_values[port_name] = q.peek(count)

    # Flatten peeked values for function args
    flat_args: list[Any] = []
    for port_name in consumes:
        flat_args.extend(peeked_values[port_name])

    # Check guard
    if adef.guard_fn is not None:
        try:
            guard_result = _ask_guard(actor, adef, flat_args)
        except _tokens.TokenNotCopied:
            raise
        except Exception:
            logger.warning(
                "Guard %s.%s raised; treating as not fireable",
                actor.name,
                adef.name,
                exc_info=True,
            )
            return False, None
        say_of_a_guard(actor, adef, guard_result, plan)
        if not guard_result:
            return False, None

    # Guard passed — commit consumption (dequeue tokens). The action works on
    # a copy of its own: the token stays as it was sent, for the other
    # consumers, the journal, and a firing that fails and gives it back.
    actor.guard_copies.clear()
    consumed_values: list[Any] = []
    for port_name, count in consumes.items():
        queues = actor.in_queues.get(port_name, [])
        if queues:
            q = queues[0]
            said = _tokens.port_said(plan, actor.name, port_name)
            for _ in range(count):
                consumed_values.append(_tokens.sealed(q.dequeue(), said))
    flat_args = consumed_values

    policy = _actor_context_policy(actor)
    view = _build_context_view(plan, actor, policy)
    ctx_facade = _ActionContextFacade(plan, actor, policy, view)

    # Expose workflow @config env/path so function-style @tool wrappers
    # can merge them into their subprocess environment.
    _wf_token = _active_wf_config.set(
        _WorkflowEnvConfig(env=dict(plan.env), search_paths=list(plan.search_paths))
    )

    # Execute the action
    try:
        if _action_accepts_ctx(adef.fn, len(flat_args)):
            result = adef.fn(actor.instance, *flat_args, ctx_facade)
        else:
            result = adef.fn(actor.instance, *flat_args)
    except Exception as e:
        # Said as the firing ended (`runner._settled`): a firing the stop at
        # once cut, whose end is the stop's doing, did not fail.
        from wfpy.runner import _settled

        if _settled(actor, e, plan)[0] == "stopped":
            logger.info("Action %s.%s stopped by the run's stop", actor.name, adef.name)
        else:
            logger.error("Action %s.%s raised: %s", actor.name, adef.name, e)
        raise
    finally:
        _active_wf_config.reset(_wf_token)

    def _is_within(base: Path, candidate: Path) -> bool:
        try:
            candidate.resolve().relative_to(base.resolve())
            return True
        except (ValueError, OSError, RuntimeError):
            return False

    def _remember_preserved_resource_path(locator: str) -> None:
        if not locator:
            return
        try:
            plan.wf_input_resource_paths.add(str(Path(locator).resolve()))
        except OSError:
            plan.wf_input_resource_paths.add(locator)

    def _normalize_internal_output(port_name: str, value: Any) -> Any:
        if value is None:
            return None
        pd = actor.meta.output_ports.get(port_name)
        if pd is None or not _is_resource_type(pd.port_type):
            return value

        locator: str | None = None
        if isinstance(value, (File, Resource)):
            locator = value.path or None
        elif isinstance(value, str):
            locator = value
        if not locator:
            return value

        # Preserve pass-through file/resource tokens that already came from an
        # upstream queue. Only materialize genuinely new outputs produced by the
        # current action.
        for consumed in consumed_values:
            if consumed is value:
                return value
            if isinstance(consumed, (File, Resource)) and consumed.path == locator:
                return value
            if isinstance(consumed, str) and consumed == locator:
                return value

        # Preserve configured file/resource paths that tasks re-emit directly,
        # such as FileSource outputs. Re-materializing them into the run workdir
        # can break sibling-relative includes/imports for source files.
        actor_path = getattr(actor.instance, "path", None)
        if isinstance(actor_path, (File, Resource)) and actor_path.path == locator:
            _remember_preserved_resource_path(locator)
            return value
        if isinstance(actor_path, str) and actor_path == locator:
            _remember_preserved_resource_path(locator)
            return value

        path = Path(locator)
        try:
            resolved_locator = str(path.resolve())
        except OSError:
            resolved_locator = locator
        if resolved_locator in plan.wf_input_resource_paths:
            _remember_preserved_resource_path(locator)
            return value
        if not path.exists() or _is_within(out_dir, path):
            return value

        ext = path.suffix or (pd.ext or "")
        target = output_file(out_dir, actor.name, port_name, actor.fire_count, ext)
        target.parent.mkdir(parents=True, exist_ok=True)

        if path.is_dir():
            shutil.copytree(path, target, dirs_exist_ok=True)
        else:
            shutil.copy2(path, target)

        if isinstance(value, File):
            return File(str(target), ext=value.ext, validate=list(value.validate))
        if isinstance(value, Resource):
            return Resource(
                str(target),
                ext=value.ext,
                validate=list(value.validate),
                kind=value.kind,
            )
        return str(target)

    effective_produces = adef.produces
    if effective_produces is None:
        effective_produces = {
            port_name: 1
            for port_name, pd in actor.meta.output_ports.items()
            if pd.direction in ("out",)
            or (pd.name or pd.attr_name).lower() in ("out", "output", "result", "report", "summary")
        }

    if isinstance(result, dict) and adef.produces:
        result = _by_port_names(actor.meta, adef.produces, result)

    # What of the result goes to no port is said, once an action of a node.
    say_of_a_result(actor, adef, result, plan)

    # The outputs, by port: each sealed here, before anything of the firing is
    # kept, so that one refused leaves the context and the schedule as they
    # were (`_atomic_firing` gives the inputs back).
    sends: list[tuple[list[Any], Any]] = []

    def _send(port_name: str, value: Any) -> None:
        queues = actor.out_queues.get(port_name, [])
        if queues:
            said = _tokens.port_said(plan, actor.name, port_name)
            sends.append((queues, _tokens.sealed(value, said)))

    if result is not None:
        produces = adef.produces
        if produces is None:
            # Auto: push to all output ports
            for port_name in actor.out_queues:
                _send(port_name, _normalize_internal_output(port_name, result))
        else:
            if isinstance(result, dict) and len(produces) > 1:
                # Dict result → distribute by port name
                for port_name in produces:
                    val = _normalize_internal_output(port_name, result.get(port_name))
                    if val is not None:
                        _send(port_name, val)
            elif isinstance(result, (tuple, list)) and len(produces) > 1:
                # Positional result → distribute by index
                port_names = list(produces.keys())
                for i, port_name in enumerate(port_names):
                    if i < len(result):
                        _send(port_name, _normalize_internal_output(port_name, result[i]))
            elif isinstance(result, dict) and len(produces) == 1:
                # Single declared output may still be returned as {port_name: value}
                port_name = next(iter(produces))
                if port_name not in result:
                    _say_dict_without_its_port(actor, adef.name, port_name, result, plan)
                val = _normalize_internal_output(port_name, result.get(port_name))
                if val is not None:
                    _send(port_name, val)
            else:
                # Single output → all produced ports
                for port_name in produces:
                    _send(port_name, _normalize_internal_output(port_name, result))

    patch = ctx_facade.context_patch()
    if patch is not None:
        _apply_context_patch(plan, actor, policy, patch, source="internal-action")

    schedule = actor.meta.schedule
    schedule_state_changed = False
    if schedule is not None:
        current_state = getattr(actor.instance, "_wfpy_schedule_state", schedule.initial)
        next_state = schedule.by_state.get(current_state, {}).get(adef.name)
        if next_state is not None:
            setattr(actor.instance, "_wfpy_schedule_state", next_state)
            schedule_state_changed = next_state != current_state

    # Enqueue outputs (fan-out to all connected queues)
    for queues, token in sends:
        _tokens.hand_on(plan, queues, token)

    # If the action consumed input tokens or advanced schedule state, it already
    # made observable progress even when it intentionally emits no output.
    fired = (
        result is not None
        or not bool(effective_produces)
        or bool(consumed_values)
        or schedule_state_changed
    )
    return fired, result
