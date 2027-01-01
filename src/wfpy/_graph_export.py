"""Internal helpers for graph JSON export (diagram IR)."""

from __future__ import annotations

import inspect
from collections.abc import Collection, Iterable, Mapping
from typing import Any

from wfpy import _source_text
from wfpy._connection_rules import CONTROL_PORTS
from wfpy._workflow_instance import UnresolvedWorkflowInstance
from wfpy.core import TaskMeta, WorkflowDef, declared_port_exts
from wfpy.types import Resource, infer_resource_kind, port_side


def _instance_type_name(instance: Any) -> str:
    """Return the class name of an instance for the diagram IR."""
    return str(getattr(instance, "_wfpy_class_name", type(instance).__name__))


def _display_type(tp: Any) -> str:
    """Return a human-readable type name for port schemas."""
    try:
        if tp is None:
            return "Any"
        if isinstance(tp, type):
            return tp.__name__
        if isinstance(tp, Resource):
            # The type, not the path: `File("out.md")` as a port type is no file.
            return tp.as_type()
        s = str(tp)
        if s.startswith("<class '") and s.endswith("'>"):
            inner = s[len("<class '") : -2]
            return inner.split(".")[-1]
        return s
    except Exception:
        return "Any"


def _ext_field(ext: Any) -> dict[str, str]:
    """A port's ``ext``, the extension it declares (``.png``), as a field of
    its own beside ``type``; none when it declares none. The ``type`` stays
    the type (``File``)."""
    return {"ext": ext} if isinstance(ext, str) and ext else {}


def _place_node(node: dict[str, Any], written_at: Mapping[str, Any] | None) -> None:
    """Say where ``node`` is written, in the field the sidecar's export has it
    in, ``location``: a task, an `if_` and a `loop` at the line that makes it,
    a workflow's own port where it is declared. An editor lists what is said
    of a node (`meta.diagnostics`) at this place, and looks for none in the
    node's ``meta``, whose ``source`` is where its own jump to a node goes."""
    if written_at:
        node["location"] = dict(written_at)


def _upsert_definition_annotation(
    meta_obj: dict[str, Any],
    annotation_name: str,
    annotation_args: list[dict[str, Any]] | None = None,
    derived: bool = False,
) -> None:
    """Add or replace a definition annotation entry in meta_obj.

    ``derived``: wfpy works the annotation out (a source's `viewer`); the
    class does not write it."""
    ann_list = meta_obj.setdefault("definitionAnnotations", [])
    if not isinstance(ann_list, list):
        ann_list = []
        meta_obj["definitionAnnotations"] = ann_list

    payload: dict[str, Any] = {"name": annotation_name}
    if derived:
        payload["derived"] = True
    if annotation_args is not None:
        payload["arguments"] = annotation_args

    for idx, existing in enumerate(ann_list):
        if isinstance(existing, dict) and str(existing.get("name", "")) == annotation_name:
            ann_list[idx] = payload
            return
    ann_list.append(payload)


def _wf_string_literal(value: str) -> str:
    """Escape a string value for use in wf-lang expressions."""
    escaped = (
        value.replace("\\", "\\\\")
        .replace("\r", "\\r")
        .replace("\n", "\\n")
        .replace("\t", "\\t")
        .replace('"', '\\"')
    )
    return f'"{escaped}"'


def _wf_string_list_expr(items: list[str]) -> str:
    """Build a wf-lang list expression from string items."""
    return "[" + ", ".join(_wf_string_literal(item) for item in items) + "]"


def _annotation_entries(
    ann: Any, written: dict[str, dict[str, Any]] | None = None
) -> list[dict[str, Any]]:
    """Convert raw annotations dict to structured annotation entries.

    Each argument's ``value`` is a Python expression: the text the class's
    decorator wrote for it, or the value written as a literal where the
    decorator does not write it. ``written`` is the class's decorators
    (``_source_text.class_decorators``); with it, an annotation no decorator
    of the class writes, and an argument its decorator does not, are marked
    ``derived``: wfpy worked them out, and writing them back would add what
    the class never said."""
    entries: list[dict[str, Any]] = []
    if isinstance(ann, dict):
        for name, args in ann.items():
            decorator = written.get(name) if written is not None else None
            entry: dict[str, Any] = {"name": name}
            if written is not None and decorator is None:
                entry["derived"] = True
            if isinstance(args, dict):
                arguments: list[dict[str, Any]] = []
                for k, v in args.items():
                    text = decorator["keywords"].get(str(k)) if decorator is not None else None
                    argument: dict[str, Any] = {
                        "name": str(k),
                        "value": text if text is not None else _source_text.python_literal(v),
                    }
                    if decorator is not None and text is None and not decorator["starred"]:
                        argument["derived"] = True
                    arguments.append(argument)
                entry["arguments"] = arguments
            entries.append(entry)
    return entries


# The `@viewer(...)` keywords each argument of the exported `viewer`
# annotation comes from; one not listed (`source`, `path`, `kind`) wfpy
# works out.
_VIEWER_KEYWORDS: dict[str, tuple[str, ...]] = {
    "action": ("action_name",),
    "inputs": ("inputs",),
    "viewType": ("viewType",),
    "command": ("command", "command_name"),
    "args": ("args", "command_args"),
}


def _mark_viewer_arguments(
    viewer_args: list[dict[str, Any]], written: dict[str, dict[str, Any]] | None
) -> bool:
    """Mark the arguments of a written `@viewer(...)` it does not write;
    True when no `@viewer` is written on the class at all."""
    if written is None:
        return False
    decorator = written.get("viewer")
    if decorator is None:
        return True
    if decorator["starred"]:
        return False
    for argument in viewer_args:
        keywords = _VIEWER_KEYWORDS.get(str(argument.get("name")), ())
        if not any(k in decorator["keywords"] for k in keywords):
            argument["derived"] = True
    return False


def _parameter_entries(rec: Any) -> list[dict[str, Any]]:
    """A task node's parameters: each with the value it received (``value``)
    and, where the call that made the node writes it, that text
    (``expression``)."""
    cls = getattr(rec.meta, "cls", None)
    expressions = _source_text.call_expressions(
        _source_text.instantiation_call(
            getattr(rec.instance, "_wfpy_source", None),
            getattr(cls, "__name__", None),
        )
    )
    entries: list[dict[str, Any]] = []
    for name, tp in rec.meta.parameters.items():
        entry: dict[str, Any] = {
            "name": name,
            "kind": "value",
            "type": _display_type(tp),
            "value": repr(getattr(rec.instance, name, None)),
        }
        if name in expressions:
            entry["expression"] = expressions[name]
        entries.append(entry)
    return entries


def _factory_parameter_entries(
    rec: Any,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]] | None:
    """A node of a workflow a factory builds (`x = factory(...)()`): its
    parameters -- the factory's, with the value the factory received where
    wfpy knows it and the call's text where the call writes it -- and its
    definition's parameters, the factory's signature (``defaultValue`` only
    where it declares one)."""
    wf_def: WorkflowDef = rec.meta
    if not wf_def.factory_name:
        return None
    signature = _source_text.factory_signature(getattr(rec.instance, "_wfpy_definition", None))
    received = {
        str(item.get("name")): item
        for item in getattr(rec.instance, "_wfpy_factory_parameters", None) or []
        if isinstance(item, dict)
    }
    if signature is None:
        signature = [{"name": name} for name in received]
    expressions = _source_text.call_expressions(
        _source_text.instantiation_call(
            getattr(rec.instance, "_wfpy_source", None), wf_def.factory_name, factory=True
        ),
        _source_text.factory_positional_names(getattr(rec.instance, "_wfpy_definition", None)),
    )
    parameters: list[dict[str, Any]] = []
    definition_params: list[dict[str, Any]] = []
    for declared in signature:
        name = declared["name"]
        known = received.get(name)
        known_type = str(known["type"]) if known and known.get("type") else "Any"
        type_name = declared.get("type") or known_type
        definition_param: dict[str, Any] = {"name": name, "kind": "value", "type": type_name}
        if "defaultValue" in declared:
            definition_param["defaultValue"] = declared["defaultValue"]
        definition_params.append(definition_param)
        parameter: dict[str, Any] = {"name": name, "kind": "value", "type": type_name}
        if known is not None:
            parameter["value"] = repr(known.get("value"))
        if name in expressions:
            parameter["expression"] = expressions[name]
        parameters.append(parameter)
    return parameters, definition_params


def _workflow_parameter_entries(
    rec: Any,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]] | None:
    """A node of a nested function workflow whose ``def`` takes parameters
    (``c = child(k=5)``): its named parameters as a task's are said -- the value
    its body was given (``value``), the call's text where the call writes it
    (``expression``) -- and its definition's, the ``def``'s signature
    (``defaultValue`` only where it declares one); third, its ``*args`` and
    ``**kwargs`` with what the body ran with, which no name sets. None when
    it takes none."""
    wf_def: WorkflowDef = rec.meta
    fn = wf_def.builder_fn
    if fn is None:
        return None
    try:
        signature = inspect.signature(fn)
    except (TypeError, ValueError):
        return None
    params = list(signature.parameters.values())
    if not params:
        return None
    from wfpy.runner import nested_workflow_arguments

    args, kwargs = nested_workflow_arguments(rec.instance)
    try:
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        values: dict[str, Any] = dict(bound.arguments)
    except TypeError:
        values = {}
    definition = getattr(rec.instance, "_wfpy_definition", None)
    written: dict[str, dict[str, str]] = {}
    found = _source_text.function_at(definition)
    if found is not None:
        text, node = found
        written = {p["name"]: p for p in _source_text.signature_parameters(text, node)}
    positional = [p.name for p in params if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)]
    call = _source_text.instantiation_call(getattr(rec.instance, "_wfpy_source", None), wf_def.name)
    expressions = _source_text.call_expressions(call, positional)
    # `*rest` and `**extra` as the call writes them (`2, 3`, `z=9`), where
    # the source says which arguments they take.
    spread = _source_text.variadic_expressions(signature, call)
    parameters: list[dict[str, Any]] = []
    definition_params: list[dict[str, Any]] = []
    variadics: list[dict[str, Any]] = []
    for p in params:
        declared = written.get(p.name, {})
        type_name = declared.get("type") or (
            "Any" if p.annotation is p.empty else _display_type(p.annotation)
        )
        # `*rest` and `**extra` take what the named parameters leave: the
        # body runs with them, so the node says them, as the tuple and the
        # dict they are (`variadic` says which).
        variadic: str | None = None
        if p.kind is p.VAR_POSITIONAL:
            variadic = "positional"
        elif p.kind is p.VAR_KEYWORD:
            variadic = "keyword"
        if variadic is not None:
            type_name = "tuple" if variadic == "positional" else "dict"
        if variadic is not None:
            # Not a parameter given by its name: no `parameters` or
            # `definitionParams` entry, whose every name an editor offers to
            # set (`updateNodeParameter`, which refuses it).
            said: dict[str, Any] = {"name": p.name, "variadic": variadic, "type": type_name}
            if p.name in values:
                said["value"] = repr(values[p.name])
            if p.name in spread:
                said["expression"] = spread[p.name]
            variadics.append(said)
            continue
        definition_param: dict[str, Any] = {"name": p.name, "kind": "value", "type": type_name}
        if "defaultValue" in declared:
            definition_param["defaultValue"] = declared["defaultValue"]
        elif p.default is not p.empty:
            definition_param["defaultValue"] = _source_text.python_literal(p.default)
        definition_params.append(definition_param)
        parameter: dict[str, Any] = {"name": p.name, "kind": "value", "type": type_name}
        if p.name in values:
            parameter["value"] = repr(values[p.name])
        if p.name in expressions:
            parameter["expression"] = expressions[p.name]
        parameters.append(parameter)
    return parameters, definition_params, variadics


def _build_task_meta(
    rec: Any,
    node_id: str,
    ports: list[dict[str, Any]],
) -> dict[str, Any]:
    """Build the meta dict for a task actor node."""
    meta: dict[str, Any] = {"taskKind": rec.meta.kind}
    written = _source_text.class_decorators(rec.meta.cls)

    if rec.meta.annotations:
        meta["definitionAnnotations"] = _annotation_entries(rec.meta.annotations, written)
    if rec.meta.schedule is not None:
        schedule_args: list[dict[str, Any]] = [
            {"name": "initial", "value": _wf_string_literal(rec.meta.schedule.initial)}
        ]
        for idx, transition in enumerate(rec.meta.schedule.transitions):
            schedule_args.append(
                {
                    "name": f"transitions[{idx}]",
                    "value": _wf_string_literal(
                        f"({transition.state}, {transition.action}, {transition.next_state})"
                    ),
                }
            )
        _upsert_definition_annotation(meta, "schedule", schedule_args)
    if rec.meta.priority is not None:
        priority_args: list[dict[str, Any]] = []
        for idx, rule in enumerate(rec.meta.priority.rules):
            priority_args.append(
                {
                    "name": f"rules[{idx}]",
                    "value": _wf_string_list_expr(rule),
                }
            )
        _upsert_definition_annotation(meta, "priority", priority_args)
    # NOT gated on kind == "viewer". The IDE keys the double-click on this
    # annotation, not on the node's kind, and welding the two together meant a
    # node that is openable in an editor had to also be a runtime sink. A
    # StreamBlocks node is openable and emits.
    if rec.meta.annotations.get("viewer"):
        viewer_cfg = rec.meta.annotations.get("viewer")
        viewer_args: list[dict[str, Any]] = []
        if isinstance(viewer_cfg, dict):
            action = viewer_cfg.get("action")
            if action:
                viewer_args.append(
                    {"name": "action", "value": _wf_string_literal(str(action))}
                )
            inputs = viewer_cfg.get("inputs")
            if isinstance(inputs, list):
                viewer_args.append(
                    {
                        "name": "inputs",
                        "value": _wf_string_list_expr([str(i) for i in inputs]),
                    }
                )
            view_type = viewer_cfg.get("viewType")
            if isinstance(view_type, str) and view_type.strip():
                viewer_args.append(
                    {"name": "viewType", "value": _wf_string_literal(view_type)}
                )
            # Where the target comes from, and the target itself when it is a
            # declared path rather than a produced token. Easy to miss, because
            # the GENERIC annotation exporter above already emitted both and
            # this block then replaces its entry wholesale — so anything not
            # repeated here is silently dropped on the way out.
            source = viewer_cfg.get("source")
            if isinstance(source, str) and source.strip():
                viewer_args.append(
                    {"name": "source", "value": _wf_string_literal(source)}
                )
            declared_path = viewer_cfg.get("path")
            if isinstance(declared_path, str) and declared_path.strip():
                viewer_args.append(
                    {"name": "path", "value": _wf_string_literal(declared_path)}
                )
            # A source declares its target as a PARAMETER, so the value is
            # per instance while `viewer_cfg` is the class's own dict, shared
            # by every instance of it. Read the instance and never write back:
            # mutating the annotation here would leak one node's path onto its
            # siblings.
            # Likewise a StreamBlocks instance whose network is its own
            # `network` parameter rather than the decorator's `network=`.
            per_node_attr = None
            if rec.meta.kind == "source":
                per_node_attr = "path"
            elif rec.meta.kind == "streamblocks" and not (
                isinstance(declared_path, str) and declared_path.strip()
            ):
                per_node_attr = "network"
            if per_node_attr is not None:
                instance_path = getattr(rec.instance, per_node_attr, None)
                locator = "" if instance_path is None else str(instance_path)
                # Both conditions, though the second implies the first: the
                # narrowing has to be on the value that gets passed on, not on
                # the string derived from it.
                if instance_path is not None and locator:
                    viewer_args.append(
                        {"name": "path", "value": _wf_string_literal(locator)}
                    )
                    # What the target IS, settled here because this is where the
                    # filesystem is visible. The diagram cannot tell a folder
                    # from a file by looking at the string.
                    resource_kind = infer_resource_kind(instance_path)
                    # A locator with a scheme is not a local file whatever the
                    # port type says: `File` pins kind="file" as a class
                    # default, so it describes the port, not this value.
                    locator_kind = infer_resource_kind(locator)
                    if locator_kind in {"http", "url"}:
                        resource_kind = locator_kind
                    if resource_kind:
                        viewer_args.append(
                            {"name": "kind", "value": _wf_string_literal(resource_kind)}
                        )
            command = viewer_cfg.get("command")
            if isinstance(command, str) and command.strip():
                viewer_args.append(
                    {"name": "command", "value": _wf_string_literal(command)}
                )
            command_args = viewer_cfg.get("args")
            if isinstance(command_args, list) and command_args:
                viewer_args.append(
                    {
                        "name": "args",
                        "value": _wf_string_list_expr([str(item) for item in command_args]),
                    }
                )
        derived = _mark_viewer_arguments(viewer_args, written)
        _upsert_definition_annotation(meta, "viewer", viewer_args, derived=derived)
    meta["parameters"] = _parameter_entries(rec)
    meta["definitionParams"] = [
        {"name": name, "kind": "value", "type": _display_type(tp)}
        for name, tp in rec.meta.parameters.items()
    ]
    if rec.meta.kind == "viewer":
        meta["viewer"] = True
    if rec.meta.kind == "source":
        # Say what this node IS. The double-click is only read on an external
        # node, and a source stands for something outside the graph by
        # definition — the resource it hands in.
        meta["external"] = True
        meta["source"] = dict(rec.meta.annotations.get("source") or {})
    if rec.meta.kind == "streamblocks":
        annotation = rec.meta.annotations.get("streamblocks") or {}
        meta["streamblocks"] = dict(annotation)
        # Say what this node IS, rather than relying on the platform to
        # recognise the word "streamblocks". The platform renders and treats a
        # node as external when the producer says so; a kind list it would have
        # to extend for every product is not neutral. Without this the node
        # draws as an ordinary actor AND cannot be opened by double-click,
        # because the annotation is only read on an external-actor node.
        meta["external"] = True
        # An instance with no network cannot compile, run or open. That is wrong
        # in the source whether or not anything has run, so it goes out as a
        # static diagnostic — which the diagram keeps across run-overlay
        # cleanup, unlike a run marker. The network is the decorator's
        # `network=` or the node's own `network` parameter.
        network = annotation.get("network") or getattr(rec.instance, "network", None)
        if annotation.get("facade") == "instance" and not str(network or "").strip():
            diagnostics = list(meta.get("diagnostics") or [])
            diagnostics.append(
                {
                    "severity": "error",
                    "message": (
                        "StreamBlocks instance has no network= to compile, run or open."
                    ),
                }
            )
            meta["diagnostics"] = diagnostics
    if rec.meta.annotations:
        meta["annotations"] = rec.meta.annotations
    if rec.meta.schedule is not None:
        meta["schedule"] = {
            "initial": rec.meta.schedule.initial,
            "transitions": [
                {
                    "state": t.state,
                    "action": t.action,
                    "nextState": t.next_state,
                }
                for t in rec.meta.schedule.transitions
            ],
        }
    if rec.meta.priority is not None:
        meta["priority"] = {"rules": rec.meta.priority.rules}
    drawn: set[int] = set()
    for attr, pd in rec.meta.ports.items():
        if id(pd) in drawn:
            continue  # `Input = In`: a second attribute of one port
        drawn.add(id(pd))
        port_name = pd.name or attr
        ports.append(
            {
                "id": "",  # `name_ports` gives it
                "name": port_name,
                "direction": pd.direction,
                "type": _display_type(pd.port_type),
                **_ext_field(pd.ext),
                "role": "data",
                "source": {
                    "file": pd.source_file,
                    "line": pd.source_line,
                }
                if pd.source_file and pd.source_line
                else None,
            }
        )
    if rec.meta.tool_spec:
        tool_args: list[dict[str, Any]] = []
        meta["tool"] = {
            "cmd": rec.meta.tool_spec.cmd,
            "args": rec.meta.tool_spec.args,
        }
        if rec.meta.tool_spec.cmd:
            tool_args.append(
                {"name": "cmd", "value": _wf_string_literal(rec.meta.tool_spec.cmd)}
            )
        if rec.meta.tool_spec.args:
            tool_args.append(
                {"name": "args", "value": _wf_string_list_expr(rec.meta.tool_spec.args)}
            )
        tool_args.append(
            {
                "name": "inheritStdio",
                "value": "true" if rec.meta.tool_spec.inherit_stdio else "false",
            }
        )
        _upsert_definition_annotation(meta, "tool", tool_args)
    if rec.meta.agent_spec:
        _build_agent_meta(meta, rec)
    return meta


def _json_text(value: Any) -> str:
    """``value`` as JSON text, which an editor parses: non-ASCII as itself.
    A value JSON cannot carry (a float that is not finite), which the
    decorator refuses in every option that holds a number, is written as
    Python (`_source_text.python_literal`) rather than as a JSON it is not."""
    import json

    try:
        return json.dumps(value, ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError):
        return _source_text.python_literal(value)


def _generation_agent_meta(rec: Any) -> dict[str, Any] | None:
    """What ``meta.agent`` says of a generation agent beside its prompt and
    model (`_agent_source.static_agent_meta` says the same from the
    source): its transport, the kind of what it makes, its options, the
    limit in force and whether the decorator was given it (``timeoutFrom``,
    which the decorator records), and which fields the source writes in a
    way an edit would replace (``expressions``). Those are read from the
    ``class`` statement the decorator was applied at (``meta.agent_site``),
    and only under a decorator bound to wfpy's ``agent``: another one takes
    what it likes and gives wfpy's what it likes. They are read from the
    file as it is when the graph is exported: a file changed on disk after
    its import gives the new text's (``{"model": "MODEL"}`` beside a class
    in force with ``model="m2"``), as every reading of the source here does
    (`_source_text.parsed`). None for an agent on another transport, whose
    ``meta.agent`` is unchanged."""
    from wfpy._agent_source import read_agent
    from wfpy._generation_runtime import generation_transport, output_medium

    spec = rec.meta.agent_spec
    transport = generation_transport(spec.transport)
    if transport is None:
        return None
    found: dict[str, Any] = {
        "transport": transport,
        "kind": output_medium(rec.meta.output_ports),
        "options": spec.options,
        "timeoutMs": spec.timeout_ms,
    }
    if getattr(rec.meta, "agent_timeout_from", None):
        found["timeoutFrom"] = rec.meta.agent_timeout_from
    site = getattr(rec.meta, "agent_site", None)
    source = _source_text.class_at(site, rec.meta.cls.__name__) if site else None
    reading = read_agent(*source) if source is not None else None
    if reading is not None and reading.unread is None and reading.expressions:
        found["expressions"] = dict(reading.expressions)
    return found


def _build_agent_meta(meta: dict[str, Any], rec: Any) -> None:
    """Build agent-specific meta fields and definition annotations."""
    meta["agent"] = {
        "prompt": rec.meta.agent_spec.prompt,
        "model": rec.meta.agent_spec.model,
    }
    generation = _generation_agent_meta(rec)
    if generation is not None:
        meta["agent"].update(generation)
    agent_args: list[dict[str, Any]] = []
    if rec.meta.agent_spec.prompt:
        agent_args.append(
            {"name": "prompt", "value": _wf_string_literal(rec.meta.agent_spec.prompt)}
        )
    if rec.meta.agent_spec.claude_agent:
        agent_args.append(
            {
                "name": "claudeAgent",
                "value": _wf_string_literal(rec.meta.agent_spec.claude_agent),
            }
        )
    if rec.meta.agent_spec.skill:
        agent_args.append(
            {"name": "skill", "value": _wf_string_literal(rec.meta.agent_spec.skill)}
        )
    if rec.meta.agent_spec.model:
        agent_args.append(
            {"name": "model", "value": _wf_string_literal(rec.meta.agent_spec.model)}
        )
    if rec.meta.agent_spec.provider:
        agent_args.append(
            {
                "name": "provider",
                "value": _wf_string_literal(rec.meta.agent_spec.provider),
            }
        )
    if rec.meta.agent_spec.endpoint:
        agent_args.append(
            {
                "name": "endpoint",
                "value": _wf_string_literal(rec.meta.agent_spec.endpoint),
            }
        )
    if rec.meta.agent_spec.timeout_ms:
        agent_args.append(
            {"name": "timeoutMs", "value": str(rec.meta.agent_spec.timeout_ms)}
        )
    if rec.meta.agent_spec.context_budget:
        agent_args.append(
            {"name": "contextBudget", "value": str(rec.meta.agent_spec.context_budget)}
        )
    if rec.meta.agent_spec.use_claude_agent is not None:
        agent_args.append(
            {
                "name": "useClaudeAgent",
                "value": "true" if rec.meta.agent_spec.use_claude_agent else "false",
            }
        )
    # Always emit useSkill so the GUI reliably reflects the state.
    _skill_active = (
        bool(rec.meta.agent_spec.use_skill)
        if rec.meta.agent_spec.use_skill is not None
        else bool(rec.meta.agent_spec.skill)
    )
    agent_args.append(
        {
            "name": "useSkill",
            "value": "true" if _skill_active else "false",
        }
    )
    # Always emit usePrompt so the GUI reliably reflects the state: a prompt
    # the agent is told not to use (`use_prompt=False`) is off.
    _prompt_active = bool(rec.meta.agent_spec.prompt) and rec.meta.agent_spec.use_prompt is not False
    agent_args.append(
        {
            "name": "usePrompt",
            "value": "true" if _prompt_active else "false",
        }
    )
    # Only emit useSkillHooks when it overrides the default (true)
    if (
        rec.meta.agent_spec.use_skill_hooks is not None
        and not rec.meta.agent_spec.use_skill_hooks
    ):
        agent_args.append(
            {
                "name": "useSkillHooks",
                "value": "false",
            }
        )
    agent_args.append(
        {
            "name": "stateful",
            "value": "true" if rec.meta.agent_spec.stateful else "false",
        }
    )
    if getattr(rec.meta.agent_spec, "ask_user", False):
        agent_args.append(
            {
                "name": "askUser",
                "value": "true",
            }
        )
    if getattr(rec.meta.agent_spec, "ask_permissions", False):
        agent_args.append(
            {
                "name": "askPermissions",
                "value": "true",
            }
        )
    if rec.meta.agent_spec.truncation_strategy:
        agent_args.append(
            {
                "name": "truncationStrategy",
                "value": _wf_string_literal(rec.meta.agent_spec.truncation_strategy),
            }
        )
    # Invocation backend transport + CLI tooling — emitted when non-default so the GUI
    # can show/edit them (http/wfpy-none default to absent).
    if rec.meta.agent_spec.transport and rec.meta.agent_spec.transport != "http":
        agent_args.append(
            {
                "name": "transport",
                "value": _wf_string_literal(rec.meta.agent_spec.transport),
            }
        )
    # A generation agent's options, as JSON: an editor shows and edits them as
    # one JSON object, and `merge_definition_annotation_args` reads JSON back
    # (`true`, `false` and `null` at any depth). Only a generation agent has
    # them: the decorator refuses `options=` on any other transport.
    if rec.meta.agent_spec.options is not None:
        agent_args.append({"name": "options", "value": _json_text(rec.meta.agent_spec.options)})
    # The ACP agent and its session mode, when the decorator names them.
    if getattr(rec.meta.agent_spec, "connector", ""):
        agent_args.append(
            {
                "name": "connector",
                "value": _wf_string_literal(rec.meta.agent_spec.connector),
            }
        )
    if getattr(rec.meta.agent_spec, "mode", ""):
        agent_args.append(
            {
                "name": "mode",
                "value": _wf_string_literal(rec.meta.agent_spec.mode),
            }
        )
    if rec.meta.agent_spec.cli_tools_mode and rec.meta.agent_spec.cli_tools_mode != "wfpy-none":
        agent_args.append(
            {
                "name": "cliToolsMode",
                "value": _wf_string_literal(rec.meta.agent_spec.cli_tools_mode),
            }
        )
    if rec.meta.agent_spec.variant:
        agent_args.append(
            {
                "name": "reasoningEffort",
                "value": _wf_string_literal(rec.meta.agent_spec.variant),
            }
        )
    if rec.meta.agent_spec.fireable_without_input:
        agent_args.append(
            {
                "name": "fireableWithoutInput",
                "value": str(rec.meta.agent_spec.fireable_without_input),
            }
        )
    # MCP servers — serialize for GUI display
    if rec.meta.agent_spec.mcp_servers or rec.meta.agent_spec.mcp_server_configs:
        agent_args.append(
            {
                "name": "useMcp",
                "value": "true",
            }
        )
    if rec.meta.agent_spec.mcp_servers:
        agent_args.append(
            {
                "name": "mcpServers",
                "value": _wf_string_list_expr(rec.meta.agent_spec.mcp_servers),
            }
        )
    # Emit inline MCP server configs as JSON for rich GUI display. A server's
    # env is named, not given: its values are often secrets, and an IDE that
    # writes the server back leaves env to the file
    # (`merge_definition_annotation_args` keeps it). `envKeys` is there for
    # every server, so an IDE can tell a wfpy that keeps it. args and url are
    # given as they are: a secret belongs in env.
    if rec.meta.agent_spec.mcp_server_configs:
        import json as _json

        _mcp_cfgs = []
        for _cfg in rec.meta.agent_spec.mcp_server_configs:
            _mcp_cfgs.append(
                {
                    "name": _cfg.name,
                    "transport": _cfg.transport,
                    "url": _cfg.url,
                    "command": _cfg.command,
                    "args": [str(_a) for _a in (_cfg.args or [])],
                    "envKeys": sorted(str(_k) for _k in (_cfg.env or {})),
                }
            )
        agent_args.append(
            {
                "name": "mcpServerConfigs",
                "value": _json.dumps(_mcp_cfgs),
            }
        )
    # LSP — serialize full config for GUI display
    if rec.meta.agent_spec.lsp_command:
        agent_args.append(
            {
                "name": "lspCommand",
                "value": _wf_string_literal(rec.meta.agent_spec.lsp_command),
            }
        )
        # Shorthand scalars accompanying lsp_command — emitted when non-default so the
        # GUI can show/edit the single-command LSP form.
        if rec.meta.agent_spec.lsp_args:
            agent_args.append(
                {
                    "name": "lspArgs",
                    "value": _wf_string_list_expr(rec.meta.agent_spec.lsp_args),
                }
            )
        if rec.meta.agent_spec.lsp_language_id and rec.meta.agent_spec.lsp_language_id != "cpp":
            agent_args.append(
                {
                    "name": "lspLanguageId",
                    "value": _wf_string_literal(rec.meta.agent_spec.lsp_language_id),
                }
            )
        if rec.meta.agent_spec.lsp_extra_flags:
            agent_args.append(
                {
                    "name": "lspExtraFlags",
                    "value": _wf_string_list_expr(rec.meta.agent_spec.lsp_extra_flags),
                }
            )
        if rec.meta.agent_spec.lsp_severity_threshold and rec.meta.agent_spec.lsp_severity_threshold != "error":
            agent_args.append(
                {
                    "name": "lspSeverityThreshold",
                    "value": _wf_string_literal(rec.meta.agent_spec.lsp_severity_threshold),
                }
            )
        if rec.meta.agent_spec.lsp_max_repair_attempts and rec.meta.agent_spec.lsp_max_repair_attempts != 2:
            agent_args.append(
                {
                    "name": "lspMaxRepairAttempts",
                    "value": str(rec.meta.agent_spec.lsp_max_repair_attempts),
                }
            )
    if rec.meta.agent_spec.lsp_servers:
        agent_args.append(
            {
                "name": "useLsp",
                "value": "true",
            }
        )
        commands = [cfg.command for cfg in rec.meta.agent_spec.lsp_servers]
        agent_args.append(
            {
                "name": "lspServers",
                "value": _wf_string_list_expr(commands),
            }
        )
        # Emit full LSP server configs as JSON for rich GUI display
        import json as _json

        _lsp_cfgs = []
        for _lsp_cfg in rec.meta.agent_spec.lsp_servers:
            _lsp_cfgs.append(
                {
                    "name": _lsp_cfg.command,
                    "command": _lsp_cfg.command,
                    "args": _lsp_cfg.args,
                    "languageId": _lsp_cfg.language_id,
                    "extraFlags": _lsp_cfg.extra_flags or [],
                    "ports": _lsp_cfg.ports or [],
                    "maxRepairAttempts": _lsp_cfg.max_repair_attempts,
                    "severityThreshold": _lsp_cfg.severity_threshold,
                }
            )
        agent_args.append(
            {
                "name": "lspServerConfigs",
                "value": _json.dumps(_lsp_cfgs),
            }
        )
    # Output validators (cmd / lsp mode) — emitted as JSON for the GUI. Unlike the MCP/LSP
    # configs this round-trips to source: validator configs contain no booleans/None, so the
    # JSON is also a valid Python literal the @agent decorator can re-parse.
    if rec.meta.agent_spec.output_validators:
        import json as _json_ov

        _ov_cfgs: list[dict[str, Any]] = []
        for _ov in rec.meta.agent_spec.output_validators:
            _ov_cfg: dict[str, Any] = {
                "kind": _ov.kind,
                "cmd": _ov.cmd,
                "args": _ov.args,
                "maxRepairAttempts": _ov.max_repair_attempts,
                "severityThreshold": _ov.severity_threshold,
            }
            if _ov.ports:
                _ov_cfg["ports"] = _ov.ports
            if _ov.kind == "lsp":
                if _ov.language_id:
                    _ov_cfg["languageId"] = _ov.language_id
                if _ov.extra_flags:
                    _ov_cfg["extraFlags"] = _ov.extra_flags
            _ov_cfgs.append(_ov_cfg)
        agent_args.append(
            {
                "name": "outputValidators",
                "value": _json_ov.dumps(_ov_cfgs),
            }
        )
    _upsert_definition_annotation(meta, "agent", agent_args)


def names_on_both_sides(ports: Iterable[Mapping[str, Any]]) -> frozenset[str]:
    """The names an input and an output of one node share, of its ``ports``
    as the export writes them. A workflow's ``inputs=`` and ``outputs=`` may
    have a name in common (an image in, an image out), and a class's two
    ports one ``name=``; `connect()` reads which is meant from the end the
    port is at."""
    sides: dict[str, set[str]] = {}
    for port in ports:
        sides.setdefault(port["name"], set()).add(_side_of(port))
    return frozenset(name for name, held in sides.items() if len(held) > 1)


def _side_of(port: Mapping[str, Any]) -> str:
    return port_side(port["name"], str(port["direction"]))


def port_id(node_id: str, name: str, side: str, both: Collection[str]) -> str:
    """The id of the port ``name`` on ``side`` (``in``, ``out``) of a node:
    ``port:<node id>:<name>``, and where ``name`` is one of ``both``, the
    names the node has on both sides (`names_on_both_sides`),
    ``port:<side>:<node id>:<name>``: an id is one port's alone, and an
    editor refuses a graph where it is not. The side stands before the node:
    a reader that takes the last part of an id for the port's name still
    reads the name."""
    return f"port:{side}:{node_id}:{name}" if name in both else f"port:{node_id}:{name}"


def name_ports(node_id: str, ports: list[dict[str, Any]]) -> frozenset[str]:
    """Give each of a node's ``ports`` its id (`port_id`), in place, and give
    back the names it has on both sides, which an edge's end needs."""
    both = names_on_both_sides(ports)
    for port in ports:
        port["id"] = port_id(node_id, port["name"], _side_of(port), both)
    return both


def _control_ports(graph: Any, node_id: str, kind: str) -> list[dict[str, Any]]:
    """The ports of an `if_` or a `loop`, and, marked, each that it does not have
    and that a connection of a workflow refused for it names: the ``out`` it had
    before 1.5.0, a branch."""
    from wfpy.graph import ControlPortInstance

    ports: list[dict[str, Any]] = [
        {
            "id": f"port:{node_id}:{name}",
            "name": name,
            "direction": direction,
            "type": type_name,
            "role": "control",
        }
        for name, direction, type_name in CONTROL_PORTS[kind]
    ]
    named = {port["name"] for port in ports}
    for conn in graph.connections:
        for end, direction in ((conn.from_port, "out"), (conn.to_port, "in")):
            if not isinstance(end, ControlPortInstance) or end.control_node_id != node_id:
                continue
            if end.port_name not in named:
                named.add(end.port_name)
                ports.append(
                    {
                        "id": f"port:{node_id}:{end.port_name}",
                        "name": end.port_name,
                        "direction": "out" if end.port_name == "out" else direction,
                        "type": "any",
                        "role": "control",
                        "isErrored": True,
                    }
                )
    return ports


def export_graph_json(graph: Any) -> dict[str, Any]:
    """Export a WorkflowGraph as a JSON-serializable dict (diagram IR)."""
    from wfpy.graph import ControlPortInstance

    nodes: list[dict[str, Any]] = []
    edges: list[dict[str, Any]] = []
    scopes: list[dict[str, Any]] = []
    node_scope_map: dict[str, str] = {}
    edge_scope_map: dict[str, str] = {}
    scope_children: dict[str, list[str]] = {}
    scope_nodes: dict[str, list[str]] = {}
    scope_edges: dict[str, list[str]] = {}

    # Every declared boundary port, connected or not, and any port that is
    # only connected by name.
    wf_inputs: set[str] = set(graph.input_names)
    wf_outputs: set[str] = set(graph.output_names)

    for conn in graph.connections:
        if isinstance(conn.from_port, str):
            wf_inputs.add(conn.from_port)
        if isinstance(conn.to_port, str):
            wf_outputs.add(conn.to_port)

    def boundary_port(node_id: str, name: str, direction: str, declared: dict[str, Any]) -> dict[str, Any]:
        # The workflow's own input is where tokens come out of, inside it.
        side = "in" if direction == "out" else "out"
        port: dict[str, Any] = {
            "id": f"port:{node_id}:{direction}",
            "name": name,
            "direction": direction,
            # the `@workflow(inputs=, outputs=)` type, shown as a task port's
            # is; a port only connected by name has none
            "type": _display_type(declared[name]) if name in declared else "any",
            **_ext_field(getattr(graph, "port_exts", {}).get((side, name))),
            "role": "data",
        }
        source = graph.port_sources.get((side, name))
        if source:
            port["source"] = source
        return port

    # Workflow I/O nodes
    for name in sorted(wf_inputs):
        node_id = f"wf:input:{name}"
        node_scope_map[node_id] = "scope:root"
        nodes.append(
            {
                "id": node_id,
                "kind": "wf-input",
                "label": name,
                "scope": "scope:root",
                "ports": [boundary_port(node_id, name, "out", graph.input_names)],
            }
        )
        _place_node(nodes[-1], nodes[-1]["ports"][0].get("source"))

    for name in sorted(wf_outputs):
        node_id = f"wf:output:{name}"
        node_scope_map[node_id] = "scope:root"
        nodes.append(
            {
                "id": node_id,
                "kind": "wf-output",
                "label": name,
                "scope": "scope:root",
                "ports": [boundary_port(node_id, name, "in", graph.output_names)],
            }
        )
        _place_node(nodes[-1], nodes[-1]["ports"][0].get("source"))

    # The nodes and the `if_` and `loop` constructs, each listed after the
    # workflow's own inputs and outputs in the order the body made them
    # (`_creation_order`, which the plan follows too), whatever it is named.
    made_nodes: dict[tuple[str, str], dict[str, Any]] = {}

    # Control nodes. The value of one is there where its call writes it: an
    # editor shows it beside the name.
    for record in graph.control_nodes.values():
        control_meta: dict[str, Any] = {"controlKind": record.kind}
        for key, value in (("condition", record.condition), ("iterable", record.iterable)):
            if value is not None:
                control_meta[key] = repr(value)
        if record.source:
            control_meta["source"] = dict(record.source)
        if record.notices:
            control_meta["diagnostics"] = [dict(notice) for notice in record.notices]
        if record.kind == "if":
            made_nodes["control", record.node_id] = (
                {
                    "id": record.node_id,
                    "kind": "if",
                    "label": record.name,
                    "scope": record.parent_scope_id,
                    "ports": _control_ports(graph, record.node_id, "if"),
                    "branches": dict(record.scopes),
                    "meta": control_meta,
                }
            )
        elif record.kind == "loop":
            made_nodes["control", record.node_id] = (
                {
                    "id": record.node_id,
                    "kind": "loop",
                    "label": record.name,
                    "scope": record.parent_scope_id,
                    "ports": _control_ports(graph, record.node_id, "loop"),
                    "body": record.scopes.get("body"),
                    "meta": control_meta,
                }
            )
        _place_node(made_nodes["control", record.node_id], record.source)

    # Actor nodes, and the names each has on both sides.
    both_sides: dict[str, Collection[str]] = {}
    for name, rec in graph.actors.items():
        node_id = f"node:{rec.scope_id}:{name}"
        ports: list[dict[str, Any]] = []
        meta: dict[str, Any] = {}
        source_map: dict[str, Any] | None = None

        if isinstance(rec.meta, TaskMeta):
            meta = _build_task_meta(rec, node_id, ports)
        elif isinstance(rec.meta, WorkflowDef):
            meta["taskKind"] = "workflow"
            # An instance answers from a past run: the annotation is what the
            # IDE draws it by, and the run is what it names.
            run_path = getattr(rec.instance, "_wfpy_workflow_instance_path", None)
            if run_path is not None:
                meta["workflowInstance"] = {"run": run_path}
                recorded = getattr(rec.instance, "_wfpy_workflow_instance", None)
                run_dir = getattr(recorded, "run_dir", None)
                if run_dir is not None:
                    # A run was read: name it where it is. An IDE reads `run`
                    # from the folder of the file it opened (it draws the
                    # instance's insides from that run), and the path as
                    # written may not reach it from there: a run in another
                    # checkout, a folder reached through a link, a call in a
                    # helper of another folder. The annotation below keeps
                    # the path as written.
                    meta["workflowInstance"]["run"] = str(run_dir)
                found_under = getattr(recorded, "root", None)
                if found_under is not None:
                    # Found in another checkout: say which.
                    meta["workflowInstance"]["root"] = str(found_under)
                if isinstance(recorded, UnresolvedWorkflowInstance):
                    # The run could not be read: a run refuses the node, so
                    # the diagram says why, on it.
                    meta["workflowInstance"]["error"] = recorded.error
                    meta["diagnostics"] = [
                        *(meta.get("diagnostics") or []),
                        {"severity": "error", "message": recorded.error},
                    ]
                meta["definitionAnnotations"] = [
                    {
                        "name": "instance",
                        "arguments": [{"name": "run", "value": _wf_string_literal(run_path)}],
                    }
                ]
            # Its own parameters where its `def` takes some, else a
            # factory's: `factory(...)()` gives the factory's alone.
            own = _workflow_parameter_entries(rec)
            if own is not None:
                meta["parameters"], meta["definitionParams"], variadics = own
                if variadics:
                    # `*rest` and `**extra`, read only: what the body ran with.
                    meta["variadicParameters"] = variadics
            factory_entries = (
                (own[0], own[1]) if own is not None else _factory_parameter_entries(rec)
            )
            if factory_entries is not None:
                meta["parameters"], meta["definitionParams"] = factory_entries
            exts = declared_port_exts(rec.meta)
            for port_name, port_type in rec.meta.input_names.items():
                ports.append(
                    {
                        "id": "",  # `name_ports` gives it
                        "name": port_name,
                        "direction": "in",
                        "type": _display_type(port_type),
                        **_ext_field(exts.get(("in", port_name))),
                        "role": "data",
                    }
                )
            for port_name, port_type in rec.meta.output_names.items():
                ports.append(
                    {
                        "id": "",  # `name_ports` gives it
                        "name": port_name,
                        "direction": "out",
                        "type": _display_type(port_type),
                        **_ext_field(exts.get(("out", port_name))),
                        "role": "data",
                    }
                )
        both_sides[node_id] = name_ports(node_id, ports) or getattr(rec.meta, "both_sides", ())

        node_entry = {
            "id": node_id,
            "kind": getattr(rec.meta, "kind", "workflow"),
            "label": name,
            "type": _instance_type_name(rec.instance),
            "scope": rec.scope_id,
            "ports": ports,
            "meta": meta,
        }
        if getattr(rec.instance, "_wfpy_source", None):
            source_map = rec.instance._wfpy_source
        if source_map:
            meta["source"] = source_map
            _place_node(node_entry, source_map)
        # What the node names -- its task class, its workflow -- which the
        # diagram opens for "go to definition" and a drill-down.
        definition = getattr(rec.instance, "_wfpy_definition", None)
        if definition:
            meta["referencedSource"] = definition
        made_nodes["actor", name] = node_entry

    made_order = [tuple(entry) for entry in getattr(graph, "_creation_order", ())]
    listed = dict.fromkeys(entry for entry in made_order if entry in made_nodes)
    listed.update(dict.fromkeys(made_nodes))
    for entry in listed:
        nodes.append(made_nodes[entry])
        node_scope_map[str(made_nodes[entry]["id"])] = str(made_nodes[entry]["scope"])

    # Scopes
    for scope in graph.scopes.values():
        scope_children.setdefault(scope.id, [])
        if scope.parent_id:
            scope_children.setdefault(scope.parent_id, []).append(scope.id)
        scope_nodes.setdefault(scope.id, [])
        scope_edges.setdefault(scope.id, [])
        scopes.append(
            {
                "id": scope.id,
                "kind": scope.kind,
                "parent": scope.parent_id,
                "controlNodeId": scope.control_node_id,
            }
        )

    # Edges
    for conn in graph.connections:
        from_node = ""
        to_node = ""
        if isinstance(conn.from_port, str):
            from_node = f"wf:input:{conn.from_port}"
            from_port = f"port:{from_node}:out"
        elif isinstance(conn.from_port, ControlPortInstance):
            from_node = conn.from_port.control_node_id
            from_port = f"port:{conn.from_port.control_node_id}:{conn.from_port.port_name}"
        else:
            inst_name = conn.from_port.actor_instance._wfpy_instance_name
            node_id = f"node:{graph.actors[inst_name].scope_id}:{inst_name}"
            from_node = node_id
            from_port = port_id(node_id, conn.from_port.port_name, "out", both_sides[node_id])

        if isinstance(conn.to_port, str):
            to_node = f"wf:output:{conn.to_port}"
            to_port = f"port:{to_node}:in"
        elif isinstance(conn.to_port, ControlPortInstance):
            to_node = conn.to_port.control_node_id
            to_port = f"port:{conn.to_port.control_node_id}:{conn.to_port.port_name}"
        else:
            inst_name = conn.to_port.actor_instance._wfpy_instance_name
            node_id = f"node:{graph.actors[inst_name].scope_id}:{inst_name}"
            to_node = node_id
            to_port = port_id(node_id, conn.to_port.port_name, "in", both_sides[node_id])

        edges.append(
            {
                "id": f"edge:{from_port}->{to_port}",
                "from": from_port,
                "to": to_port,
                "scope": conn.scope_id,
                "fromNode": from_node,
                "toNode": to_node,
                "source": conn.source,
            }
        )
        edge_scope_map[f"edge:{from_port}->{to_port}"] = conn.scope_id

    for node_id, scope_id in node_scope_map.items():
        scope_nodes.setdefault(scope_id, []).append(node_id)

    for edge_id, scope_id in edge_scope_map.items():
        scope_edges.setdefault(scope_id, []).append(edge_id)

    scopes = [
        {
            **scope,
            "children": scope_children.get(scope["id"], []),
            "nodes": scope_nodes.get(scope["id"], []),
            "edges": scope_edges.get(scope["id"], []),
        }
        for scope in scopes
    ]

    graph_payload: dict[str, Any] = {
        "id": f"wf:{graph.name}",
        "nodes": nodes,
        "edges": edges,
        "subgraphs": scopes,
    }
    if graph.factory_name or graph.factory_parameters:
        graph_payload["meta"] = {
            **({"factoryName": graph.factory_name} if graph.factory_name else {}),
            **(
                {"parameters": _graph_factory_parameters(graph)}
                if graph.factory_parameters
                else {}
            ),
        }

    return {
        "version": "1.1",
        "graph": graph_payload,
    }


def _graph_factory_parameters(graph: Any) -> list[dict[str, Any]]:
    """The values the factory that built this workflow received ({name,
    value, type}), each with ``defaultValue``, the text of the default its
    signature declares, only where it declares one: a value is what this
    instance was given, not a default. One the signature declares with no
    default says so (``required``): a reader cannot tell a parameter with
    none from a producer that does not say."""
    builder = getattr(graph, "factory_builder", None)
    definition = None
    if builder is not None:
        from wfpy.graph import _definition_location

        try:
            definition = _definition_location(builder)
        except (OSError, TypeError):
            definition = None
    signature = _source_text.factory_signature(definition) or []
    defaults = {p["name"]: p["defaultValue"] for p in signature if "defaultValue" in p}
    declared = {p["name"] for p in signature}
    entries: list[dict[str, Any]] = []
    for item in graph.factory_parameters:
        entry = dict(item)
        if entry.get("name") in defaults:
            entry["defaultValue"] = defaults[entry["name"]]
        elif entry.get("name") in declared:
            entry["required"] = True
        entries.append(entry)
    return entries
