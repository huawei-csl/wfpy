"""Internal helpers for internal (dataflow) action execution."""

from __future__ import annotations

import logging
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
from wfpy._file_names import output_file
from wfpy._node_rules import check_fields, check_guard, fields_of, put_back, tokens_of
from wfpy.core import ActionDef, PriorityDef, _active_wf_config, _WorkflowEnvConfig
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
    return by_priority(actions, meta.priority)


def by_priority(actions: list[ActionDef], priority: PriorityDef | None) -> list[ActionDef]:
    """``actions`` in the order they are tried: as defined, or as a class's
    ``Priority`` says."""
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


def _unread(actor: Any, adef: ActionDef) -> frozenset[int]:
    """Which tokens the action's guard never reads (`_tokens.unread_by`), found
    once a run for each code the guard has: a tool that loads an edited file
    into a running program gives a function another."""
    code = getattr(adef.guard_fn, "__code__", None)
    found = actor.guard_unread.get(adef.name)
    if found is None or found[0] is not code:
        found = actor.guard_unread[adef.name] = (code, _tokens.unread_by(adef.guard_fn))
    unread: frozenset[int] = found[1]
    return unread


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

    # Check guard. It is asked once, on a copy of the tokens as they were sent
    # (`_tokens.Asked`), but for those it never reads. A copy that cannot be made
    # is no refusal, and an answer that is not True or False (`x > 0` of an
    # array) is none: both stop the run, as an error of the guard does.
    if adef.guard_fn is not None:
        asked, unread = actor.guard_copies.pop(adef.name, None), _unread(actor, adef)
        if asked is None or not asked.about(flat_args, unread):
            where = f"be read by the guard of {actor.name}.{adef.name}"
            asked = _tokens.Asked(flat_args, where, unread)
        copies = asked.copies()
        fields = fields_of(actor.instance)
        try:
            guard_result = adef.guard_fn(actor.instance, *copies)
        except BaseException as exc:  # `exit()` too: a checkpoint is written
            put_back(actor.instance, fields)
            if isinstance(exc, Exception):
                logger.error("Guard of %s.%s raised: %s", actor.name, adef.name, exc)
            raise
        if not check_guard(actor, adef, guard_result, fields, plan):
            actor.guard_copies[adef.name] = asked.refused_on(copies)
            return False, None
        del copies  # gone before the action's own copy is made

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
    parameters = fields_of(actor.instance, actor.meta.parameters)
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

    # What the firing sends, before anything of it is kept: a firing that
    # breaks a rule did not happen. Each value is held to its port's type, a
    # ``None`` as any other, and then sealed: one with no copy is refused here
    # too, with the context and the schedule as they were (`_atomic_firing`
    # gives the inputs back).
    check_fields(actor, adef, parameters, plan)
    sends: list[tuple[list[Any], Any]] = []
    for port_name, value in tokens_of(actor, adef, result, plan).items():
        output = _normalize_internal_output(port_name, value)
        queues = actor.out_queues.get(port_name, [])
        if queues:
            said = _tokens.port_said(plan, actor.name, port_name)
            sends.append((queues, _tokens.sealed(output, said)))

    patch = ctx_facade.context_patch()
    if patch is not None:
        _apply_context_patch(plan, actor, policy, patch, source="internal-action")

    schedule = actor.meta.schedule
    if schedule is not None:
        current_state = getattr(actor.instance, "_wfpy_schedule_state", schedule.initial)
        next_state = schedule.by_state.get(current_state, {}).get(adef.name)
        if next_state is not None:
            setattr(actor.instance, "_wfpy_schedule_state", next_state)

    # Enqueue outputs (fan-out to all connected queues)
    for queues, token in sends:
        _tokens.hand_on(plan, queues, token)
    return True, result
