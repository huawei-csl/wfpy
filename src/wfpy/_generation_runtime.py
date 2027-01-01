"""Generation agents: an ``@agent`` whose transport runs a generation model.

A generation model (an image, a video or a sound model) is an agent: the actor that
owns the model across firings (docs/proposals/generation-agents.md). It does
not converse. Its prompt is a template filled from its text inputs, its image
inputs reach the model by their paths, and each output port gets one file per
firing, written by the transport and returned as its path, which the agent
step copies to the run's usual file name. ``_invoke_agent``'s 4-tuple is kept:
the reply is ``{"outputs": {port: path}}``, the firing messages are empty (no
history to keep), and the debug meta says what was generated and how.

What is in one place here, so that a change of the design is a change of one
line: the transports (``GENERATION_TRANSPORTS``), the options and which
transport and medium take each (``OPTIONS``), the fields a generation agent
refuses (``_REFUSED``), the default limits (``DEFAULT_TIMEOUT_MS``) and the
seeds (``firing_seed``).
"""

from __future__ import annotations

import contextlib
import dataclasses
import hashlib
import json
import math
import os
import re
import shlex
import time
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from wfpy._action_keys import name_in
from wfpy._failure_fields import FailedGeneration, in_parts, saying
from wfpy._file_names import output_file
from wfpy._generation_progress import PROGRESS_LINE_S, Progress
from wfpy._stdio_runtime import remove_status_line, say, status_line
from wfpy.connectors import HUB_ID, SettingRefused, Told

if TYPE_CHECKING:
    from wfpy import connectors
    from wfpy._engine_look import Look
    from wfpy._engines import Ask, Engine, NotInstalled
    from wfpy._model_host import InParts
    from wfpy._model_host_client import HostSpec
    from wfpy._secret_pairs import HeldBack
    from wfpy._stdio_runtime import LineWriter
    from wfpy.connectors import LoraTable, ModelTable

#: The transports that run a generation model: ``local``, on a model host of
#: wfpy's, and ``http-media``, on a server's model (``_http_media_runtime``).
GENERATION_TRANSPORTS = ("local", "http-media")
LOCAL_TRANSPORT = "local"
HTTP_MEDIA_TRANSPORT = "http-media"
#: Transports whose name is taken and which run nothing yet: an agent that
#: names one is refused (none in this version).
_NOT_BUILT: tuple[str, ...] = ()


@dataclasses.dataclass(frozen=True)
class Kind:
    """What a generation agent makes, decided by its output ports'
    extensions: one kind an agent (`output_medium`)."""

    #: The output ports' extensions that make an agent of this kind.
    exts: tuple[str, ...]
    #: ``timeout_ms`` when the agent gives none.
    timeout_ms: int
    #: What the kind's agents make, in a sentence: "this one makes {made}".
    made: str
    #: What an engine of this version makes of it from a real model
    #: (`agent_transports`' ``status``): ``available``, or ``notBuilt`` with
    #: ``note``, what a run says.
    status: dict[str, str]


#: The kinds, in the order a message lists them: the decorator's checks,
#: the feature (`agent_transports`), the static reading of a class
#: (`_agent_source.output_kind`) and the documents' tests read this table,
#: so that a new kind is an entry here and its options' ``media``.
KINDS: dict[str, Kind] = {
    "image": Kind((".png", ".jpg", ".jpeg", ".webp"), 600_000, "images", {"status": "available"}),
    "video": Kind((".mp4", ".gif"), 3_600_000, "videos", {"status": "available"}),
    "audio": Kind((".wav", ".flac", ".mp3", ".ogg"), 600_000, "sounds", {"status": "available"}),
}
IMAGE_EXTS = KINDS["image"].exts
VIDEO_EXTS = KINDS["video"].exts
AUDIO_EXTS = KINDS["audio"].exts
#: The roles of a picture an agent gives its model.
ROLES = ("reference", "mask", "control")
#: The roles of the other files a ``local`` agent can give, each known by the
#: input's extension; ``options["roles"]`` gives one to any extension.
FILE_ROLES = {"video": VIDEO_EXTS, "sound": AUDIO_EXTS}
#: The longest side ``size`` takes: eight times the 1024 of the largest image
#: of the models the proposal names, so that a mistyped size is refused when
#: the class is made, not when it asks a model for more memory than a device
#: has.
MAX_SIDE = 8192

#: ``timeout_ms`` when the agent gives none: a conversing agent's is unchanged.
CONVERSING_TIMEOUT_MS = 120_000
DEFAULT_TIMEOUT_MS = {name: kind.timeout_ms for name, kind in KINDS.items()}

_BOTH = GENERATION_TRANSPORTS
_LOCAL = (LOCAL_TRANSPORT,)
_HTTP = ("http-media",)
_MEDIA = tuple(KINDS)
#: The kinds that make pictures, whose options (a size, roles of image
#: inputs) a sound has no use for.
_PICTURES = ("image", "video")


@dataclasses.dataclass(frozen=True)
class OptionRule:
    """What one key of ``options=`` takes."""

    kind: str  # int | number | bool | str | size | roles | table | sampler | loras
    transports: tuple[str, ...]
    media: tuple[str, ...] = _MEDIA
    low: float | None = None
    high: float | None = None
    #: ``low`` itself refused: a value must be more than it.
    low_exclusive: bool = False


#: The keys of ``options=``, by transport and medium (the proposal's table).
#: What a value of a key may be beyond its type and wfpy's widest bounds (the
#: names of the samplers) is an engine's to say, in its data file, and so are
#: the names of ``extra`` that it sets itself (``_engines.misfits``).
OPTIONS: dict[str, OptionRule] = {
    "size": OptionRule("size", _BOTH, media=_PICTURES),
    "seed": OptionRule("int", _BOTH, low=0),
    "steps": OptionRule("int", _BOTH, low=1),
    "guidance": OptionRule("number", _BOTH, low=0),
    "negative_prompt": OptionRule("str", _BOTH),
    "roles": OptionRule("roles", _BOTH),
    "frames": OptionRule("int", _BOTH, media=("video",), low=1),
    "fps": OptionRule("int", _BOTH, media=("video",), low=1),
    "strength": OptionRule("number", _LOCAL, media=_PICTURES, low=0, high=1),
    "revision": OptionRule("str", _LOCAL),
    "variant": OptionRule("str", _LOCAL),
    "sampler": OptionRule("sampler", _LOCAL, media=("image",)),
    # A flow-matching scheduler's shift of its noise schedule, read under
    # the key its class reads (``driver.SHIFTS``); more than 0.
    "shift": OptionRule("number", _LOCAL, low=0, low_exclusive=True),
    "loras": OptionRule("loras", _LOCAL, media=("image",)),
    "vae_tiling": OptionRule("bool", _LOCAL, media=("video",)),
    # A sound's length in seconds, more than 0; without it, the pipeline's
    # own (`driver._SECONDS_ARGUMENTS`).
    # at most the longest sound wfpy writes (`driver.SOUND_MAX_SECONDS`).
    "seconds": OptionRule(
        "number", _LOCAL, media=("audio",), low=0, low_exclusive=True, high=600
    ),
    "quality": OptionRule("str", _HTTP),
    "background": OptionRule("str", _HTTP),
    "moderation": OptionRule("str", _HTTP),
    "output_compression": OptionRule("int", _HTTP, low=0, high=100),
    "api": OptionRule("str", _HTTP),
    "extra": OptionRule("table", _BOTH),
}

#: The weights ``options["loras"]`` takes, each end included: a LoRA's
#: weight is about 1 (0.5 to 1.5 in the libraries' examples, a negative
#: weight turns its effect round), and one past 4 is more likely a mistyped
#: number (40 for 0.4) than meant.
LORA_WEIGHTS = (-4.0, 4.0)
#: A hub id as ``model=`` and ``options["loras"]`` take one without a
#: table: ``org/name``.
_HUB_ID = HUB_ID

#: Why an option is not for a kind, by kind, where the kind alone does not
#: say it: the decorator's refusal adds it (`_check_options`).
_ONE_KIND_WHY: dict[str, dict[str, str]] = {"video": {
    "sampler": (
        "a video model takes no sampler of wfpy's table in this version: Wan's, LTX's and "
        "Sana's schedulers are of flow matching, and CogVideoX's shifts its noise schedule "
        "(snr_shift_scale), which every scheduler of the table drops"
    ),
    "loras": (
        "the engine loads LoRAs into image models only in this version: its check that a LoRA "
        "is taken whole (the layers its file has weights for, counted against the layers that "
        "took it) is held to image pipelines, and to no video model's transformer"
    ),
}}  # fmt: skip

#: Fields that say the agent converses or uses tools, which a model would not
#: do: refused when given a value other than their default, all in one message.
_REFUSED = (
    "claude_agent",
    "use_claude_agent",
    "skill",
    "ask_user",
    "ask_permissions",
    "mcp_servers",
    "mcp_server_configs",
    "lsp_servers",
    "lsp_command",
    "lsp_args",
    "lsp_extra_flags",
    "connector",
    "mode",
    "variant",
    "mock_outputs",
)
#: A local model is loaded by wfpy: no provider, no endpoint. On
#: ``http-media`` the two say which server (`_HTTP_USED`).
_REFUSED_ON_LOCAL = ("provider", "endpoint")
_HTTP_USED = _REFUSED_ON_LOCAL
#: The values of ``cli_tools_mode`` a generation agent takes: those
#: ``_agent_cli_runtime._normalize_cli_tools_mode`` reads as the default,
#: ``wfpy-none`` (nothing given is the default). Any other value is refused:
#: ``native`` says the model runs tools, and a value that is no mode would
#: fail a conversing agent's run.
_CLI_TOOLS_DEFAULT = ("wfpy-none", "none", "disabled", "off")
#: An .mp4 file's frames are a multiple of this each way (the writer's
#: macro block): a size that is not is refused rather than scaled up.
_MP4_MULTIPLE = 16
#: The fields a generation agent acts on, and those it ignores: each acts
#: only through a history, a skill or an LSP, which a model has none of.
#: With `_REFUSED`, ``cli_tools_mode`` (refused unless it is its default,
#: `_CLI_TOOLS_DEFAULT`), `_REFUSED_ON_LOCAL` and ``stateful`` (forced to
#: False) they are every field of ``AgentSpec``, which the sidecar tells an
#: editor (`agent_transports`) and `tests/test_agent_transports_feature.py`
#: holds to the decorator and to runs.
_USED = (
    "prompt",
    "use_prompt",
    "model",
    "timeout_ms",
    "fireable_without_input",
    "output_validators",
    "transport",
    "options",
)
_IGNORED = (
    "use_skill",
    "use_skill_hooks",
    "context_budget",
    "truncation_strategy",
    "lsp_language_id",
    "lsp_severity_threshold",
    "lsp_max_repair_attempts",
)
_FORCED = {"stateful": False}


def generation_transport(transport: Any) -> str | None:
    """The generation transport ``transport`` names, or None for any other."""
    name = str(transport or "").strip().lower()
    return name if name in GENERATION_TRANSPORTS else None


# ── What an editor is told ────────────────────────────────────────────────

#: The version of `agent_transports`'s content: a change of its shape (not
#: of its values) is a new version.
AGENT_TRANSPORTS_VERSION = 1

#: What each option is beside its type, range and kind: ``negative_prompt``
#: is a template, as the prompt is; ``strength`` needs an image input with
#: the role ``reference`` (`_check_inputs`, `_check_template`). The value in
#: force when an agent gives none is the default engine's (its data file).
_OPTION_NOTES: dict[str, dict[str, Any]] = {
    "negative_prompt": {"template": True},
    "strength": {"needsRole": "reference"},
}
#: The roles a picture can have in this version: ``control`` is a name only
#: (it needs a ControlNet), and ``mask`` needs a ``reference``. A ``local``
#: agent gives a video and a sound too (``FILE_ROLES``), to an engine that
#: takes them (``engines``, ``kinds``, ``inputs``).
_BUILT_ROLES = ("reference", "mask")


def _export_name(field: str) -> str:
    """The name the graph export gives a field of ``AgentSpec``, which is
    the name an editor knows it by (``variant`` is ``reasoningEffort``)."""
    from wfpy.core import _camel_name

    return "reasoningEffort" if field == "variant" else _camel_name(field)


#: The kinds each transport makes: ``http-media`` makes images in this
#: version (`_http_media_runtime.check_class` refuses a video agent).
_TRANSPORT_KINDS = {LOCAL_TRANSPORT: _MEDIA, HTTP_MEDIA_TRANSPORT: ("image",)}


def _option_schema(transport: str) -> dict[str, dict[str, Any]]:
    """What each option takes: of wfpy's closed list, and for ``local`` what
    the default engine's data file says of an option's values, of its default
    and of the names of ``extra`` it refuses."""
    from wfpy import _engines

    kinds = _TRANSPORT_KINDS[transport]
    engine = None
    if transport == LOCAL_TRANSPORT:
        # Not installed, or its data file not right: the closed list alone.
        with contextlib.suppress(_engines.EngineRefused):
            engine = _engines.driver()
    engines_own = engine.data["options"] if engine is not None else {}
    schema: dict[str, dict[str, Any]] = {}
    for key, rule in OPTIONS.items():
        media = [m for m in rule.media if m in kinds]
        if transport not in rule.transports or not media:
            continue
        entry: dict[str, Any] = {"type": rule.kind, "kinds": media}
        its = engines_own.get(key, {})
        if rule.kind == "sampler":
            entry["type"] = "str"
        if "values" in its:
            entry["values"] = list(its["values"])
        if rule.kind == "loras":
            # A table an editor knows, of LoRA names to weights: each name a
            # [loras.*] table, a hub id or a folder or file, resolved at the
            # firing; each value a number within the bounds said.
            entry["type"] = "table"
            entry["keys"] = "lora"
            entry["valueType"] = {
                "type": "number",
                "min": LORA_WEIGHTS[0],
                "max": LORA_WEIGHTS[1],
            }
        if key == "extra" and engine is not None:
            # The arguments of the pipeline's call that the engine sets
            # itself, which the check before a run refuses.
            entry["refusedKeys"] = list(engine.refused_extra())
        if transport == HTTP_MEDIA_TRANSPORT:
            from wfpy._http_media_runtime import DEFAULT_API, DIALECTS, OWNED_FIELDS

            if key == "extra":
                # The fields of a request the transport writes itself, on
                # every dialect; a dialect's own are in `dialects`.
                entry["refusedKeys"] = list(OWNED_FIELDS)
            if key == "api":
                entry["values"] = list(DIALECTS)
                entry["default"] = DEFAULT_API
        if rule.low is not None:
            entry["min"] = rule.low
            if rule.low_exclusive:
                # The bound itself refused (shift's 0): an editor that reads
                # only `min` takes 0, which the decorator refuses in words.
                entry["minExclusive"] = True
        if rule.high is not None:
            entry["max"] = rule.high
        if rule.kind == "size":
            entry["maxSide"] = MAX_SIDE
            if "video" in kinds:
                entry["multipleOf"] = {".mp4": _MP4_MULTIPLE}
        if rule.kind == "roles":
            others = FILE_ROLES if transport == LOCAL_TRANSPORT else {}
            entry["roles"] = [*_BUILT_ROLES, *others]
            entry["needs"] = {"mask": "reference"}
            # The role an input has by its port's extension, with none given.
            entry["byExtension"] = {
                ext: role for role, exts in {"reference": IMAGE_EXTS, **others}.items()
                for ext in exts
            }  # fmt: skip
        entry.update(_OPTION_NOTES.get(key, {}))
        if "default" in its:
            entry["default"] = its["default"]
        schema[key] = entry
    return schema


#: What of each kind an engine of this version makes from a real model:
#: ``available``, or ``notBuilt`` with what a run says (`Kind.status`).
_KIND_STATUS: dict[str, dict[str, str]] = {name: kind.status for name, kind in KINDS.items()}


def agent_transports() -> dict[str, Any]:
    """The transports an ``@agent`` takes and what each takes, for an editor
    to draw an agent's form without knowing wfpy's code: the sidecar's
    feature ``agentTransports`` (`sidecar.features`).

    - ``transports``: each transport by its canonical name. ``generation``
      says whether it runs a generation model, whose form is the one below;
      ``status`` is ``available`` or ``reserved``: a reserved transport is
      refused by the decorator (``refusal`` is its message), so an editor
      does not offer it. ``fields.refused`` is, on every transport, what an
      editor must not write: a conversing transport says only that it
      refuses ``options``, for its other fields are those an editor knows
      today.
    - for ``local``: ``required`` (``model``, without which the class is
      refused); ``fields``, every field of the agent by the name the graph
      export gives it, as ``used``, ``forced`` (to the value given: the
      decorator sets it, whatever the file writes), ``ignored`` (a run does
      not act on it, whatever value the class takes; a camelCase
      ``contextBudget`` or ``lspMaxRepairAttempts`` that is not an integer
      is refused by the decorator's conversion, on every agent) or
      ``refused`` (refused when the class is made if given a value other
      than its default); ``defaultValues``, the spellings of a refused
      field's default that are taken, in any case (``cliToolsMode``
      ``"none"`` is ``"wfpy-none"``); ``refusedValues``, the values of a used
      field that are refused; ``prompt``: the prompt is a template of the
      text inputs (``template``), and with no template (a prompt that is
      empty or spaces, or ``usePrompt`` false) the prompt is the text inputs,
      in the order of the ports, separated by commas (``withoutTemplate``:
      ``textInputs``), which an agent with no text input does not have: it
      is refused when the class is made (``refusedWithoutTemplate``:
      ``noTextInput``); ``kinds``, what the output ports' extensions make
      the agent (image, video or audio: `KINDS`), the limit each has when
      ``timeoutMs`` is
      not given, and its ``status``: ``available``, or ``notBuilt`` when no
      engine of this version makes that kind from a model (``note`` says
      what a run does), which an editor does not offer; ``options``, each
      key it takes with its ``type`` (``int``, ``number``, ``bool``, ``str``,
      ``size`` as ``"WIDTHxHEIGHT"``, ``roles``, ``table``; ``loras`` is a
      ``table`` whose ``keys`` are ``lora`` names, each a ``[loras.*]``
      table, a hub id or a folder, which the firing resolves, and whose
      values are of its ``valueType``, a number within its ``min`` and
      ``max``), the ``kinds``
      it is for, and its bounds and notes: ``default``, the value in force
      when the agent gives none (``vae_tiling``: true, for a video), ``values``,
      the only strings a
      ``str`` takes (``sampler``), and ``refusedKeys``, the keys a ``table``
      refuses (``extra``: the arguments of the pipeline's call that the
      engine sets itself). ``local``'s default, values and refused keys are
      those of the default engine's data file. A bound is what the decorator
      takes; an engine may refuse a value within it that its model or the
      machine cannot make, and the run says so.
    - ``aliases``: every name ``transport=`` takes, to its canonical name.
    - ``engines``: what each engine of a ``local`` agent takes, for those
      inside wfpy and the installed packages' (`_engines.Engine.described`),
      by name. One that cannot be used takes nothing, and its ``fault`` says
      why. ``transports.local`` says what a class takes, whatever its engine.
      A project's own engines (``[engines.*]``) are not here: the feature is
      made before a project is known.

    An option's integer is exact (a seed may be above 2**53): an editor
    that reads JSON numbers as doubles, as JavaScript does, keeps such a
    value as the text it was given, or writes another seed back.

    Whether a model's engine is installed is not here: it is the host's to
    say (``wfpy models list --check``), on the machine that runs it."""
    from wfpy import _engines
    from wfpy._agent_cli_runtime import TRANSPORT_ALIASES

    transports: dict[str, dict[str, Any]] = {}
    for name in dict.fromkeys(TRANSPORT_ALIASES.values()):
        if name in GENERATION_TRANSPORTS:
            continue
        transports[name] = {
            "generation": False,
            "status": "available",
            "fields": {"refused": ["options"]},
        }
    for name in GENERATION_TRANSPORTS:
        where = f"transport={name!r}"
        if name in _NOT_BUILT:
            transports[name] = {
                "generation": True,
                "status": "reserved",
                "refusal": str(not_built(where)),
            }
            continue
        local = name == LOCAL_TRANSPORT
        refused = list(_REFUSED) + ["cli_tools_mode"] + (list(_REFUSED_ON_LOCAL) if local else [])
        used = list(_USED) + ([] if local else list(_HTTP_USED))
        transports[name] = {
            "generation": True,
            "status": "available",
            "required": ["model"],
            "fields": {
                "used": [_export_name(f) for f in used],
                "forced": {_export_name(f): v for f, v in _FORCED.items()},
                "ignored": [_export_name(f) for f in _IGNORED],
                "refused": [_export_name(f) for f in refused],
            },
            "defaultValues": {_export_name("cli_tools_mode"): list(_CLI_TOOLS_DEFAULT)},
            "refusedValues": {_export_name("output_validators"): {"kind": ["lsp"]}},
            "prompt": {
                "template": True,
                "withoutTemplate": "textInputs",
                "refusedWithoutTemplate": "noTextInput",
            },
            "kinds": {
                kind: {
                    "extensions": list(KINDS[kind].exts),
                    "timeoutMs": DEFAULT_TIMEOUT_MS[kind],
                    **_KIND_STATUS[kind],
                }
                for kind in _TRANSPORT_KINDS[name]
            },
            "options": _option_schema(name),
        }
        if not local:
            from wfpy._http_media_runtime import dialects_said

            transports[name]["dialects"] = dialects_said()
    return {
        "version": AGENT_TRANSPORTS_VERSION,
        "transports": transports,
        "aliases": dict(TRANSPORT_ALIASES),
        "engines": {
            name: _engines.described_fault(found)
            if isinstance(found, _engines.EngineRefused)
            else found.described()
            for name, found in _engines.shipped().items()
        },
    }


# ── The class ─────────────────────────────────────────────────────────────


def _placeholders() -> re.Pattern[str]:
    """The placeholders of a tool's arguments: one spelling across wfpy, and
    one that prose never writes by accident. Imported when first used, as that
    module imports ``wfpy.core``."""
    from wfpy._step_external_runtime import _PLACEHOLDER_RE

    return _PLACEHOLDER_RE


def _is_file_port(pd: Any) -> bool:
    from wfpy._agent_validation_runtime import _is_resource_type

    return bool(_is_resource_type(pd.port_type))


def _ext(pd: Any) -> str:
    return str(getattr(pd, "ext", "") or "").strip().lower()


def kind_of(exts: Any) -> str | None:
    """The kind (`KINDS`) whose extensions hold every one of ``exts``, or
    None: none given, or two kinds'."""
    given = set(exts)
    if not given:
        return None
    return next((name for name, kind in KINDS.items() if given <= set(kind.exts)), None)


def output_medium(output_ports: dict[str, Any]) -> str | None:
    """The kind (``image``, ``video``, ``audio``) when every output is a
    file of that kind."""
    if not output_ports or not all(_is_file_port(pd) for pd in output_ports.values()):
        return None
    return kind_of(_ext(pd) for pd in output_ports.values())


def default_timeout_ms(transport: Any, output_ports: dict[str, Any]) -> int:
    """``timeout_ms`` for an agent that gives none, by what it makes."""
    if generation_transport(transport) is None:
        return CONVERSING_TIMEOUT_MS
    return DEFAULT_TIMEOUT_MS.get(output_medium(output_ports) or "image", CONVERSING_TIMEOUT_MS)


def _roles(input_ports: dict[str, Any], options: dict[str, Any]) -> dict[str, Any]:
    """``options["roles"]`` by the names of the ports: a key may be a port's
    attribute, as in an action's ``consumes``."""
    return {name_in(word, input_ports): r for word, r in (options.get("roles") or {}).items()}


def in_names(spec: Any, input_ports: dict[str, Any]) -> Any:
    """``spec`` with each ``{in.<port>}`` of its prompt and its negative
    prompt that is written by the port's attribute written by its name."""

    def named(match: re.Match[str]) -> str:
        kind, word = match.group(1), match.group(2)
        name = name_in(word, input_ports) if kind == "in" and word else ""
        # A placeholder holds a word: `_check_template` says it of another.
        return f"{{in.{name}}}" if re.fullmatch(r"\w+", name) else match.group(0)

    if all(pd.attr_name == name and not pd.aliases for name, pd in input_ports.items()):
        return spec
    changes: dict[str, Any] = {}
    if isinstance(spec.prompt, str):
        changes["prompt"] = _placeholders().sub(named, spec.prompt)
    negative = (spec.options or {}).get("negative_prompt")
    if isinstance(negative, str):
        changes["options"] = {
            **spec.options,
            "negative_prompt": _placeholders().sub(named, negative),
        }
    return dataclasses.replace(spec, **changes)


def image_roles(input_ports: dict[str, Any], options: dict[str, Any]) -> dict[str, str]:
    """The image inputs and their roles: a single one is the reference."""
    roles = _roles(input_ports, options)
    images = [
        name
        for name, pd in input_ports.items()
        if _is_file_port(pd) and (_ext(pd) in IMAGE_EXTS or name in roles)
    ]
    if len(images) == 1 and images[0] not in roles:
        return {images[0]: "reference"}
    return {name: str(roles.get(name, "")) for name in images}


def given_roles(
    input_ports: dict[str, Any],
    options: dict[str, Any],
    transport: str = LOCAL_TRANSPORT,
    takes: list[str] | None = None,
) -> dict[str, str]:
    """The file inputs that reach the model by their path, and the role of
    each: on ``local`` the pictures (`image_roles`), a video and a sound
    (``FILE_ROLES``), whatever the agent makes: its engine says which it
    takes (``_engines.misfits``). ``takes`` is what it takes, where the engine
    is known: a ``.gif`` is a video to an engine that takes one, and to every
    other a picture whose role must be written, as the firing says
    (`_image_hint`). On ``http-media`` the pictures only."""
    if transport != LOCAL_TRANSPORT:
        return image_roles(input_ports, options)
    roles = _roles(input_ports, options)
    others: dict[str, str] = {}
    for name, pd in input_ports.items():
        if not _is_file_port(pd):
            continue
        if roles.get(name) in FILE_ROLES:
            others[name] = str(roles[name])
        elif name not in roles:
            for role, exts in FILE_ROLES.items():
                picture = _ext(pd) == ".gif" and takes is not None and role not in takes
                if _ext(pd) in exts and not picture:
                    others[name] = role
    pictures = image_roles({n: pd for n, pd in input_ports.items() if n not in others}, options)
    given = {**pictures, **others}
    return {name: given[name] for name in input_ports if name in given}


def text_ports(
    input_ports: dict[str, Any],
    options: dict[str, Any],
    transport: str = LOCAL_TRANSPORT,
    takes: list[str] | None = None,
) -> list[str]:
    given = given_roles(input_ports, options, transport, takes)
    return [name for name in input_ports if name not in given]


def prompt_template(spec: Any) -> str:
    """The template a firing fills: the prompt, or nothing when ``use_prompt``
    drops it. With no template (nothing but spaces counts as none), the prompt
    is the text inputs, in the order of the ports (``render``)."""
    return str(spec.prompt or "") if spec.use_prompt else ""


def inputs_named(template: str, texts: list[str]) -> set[str]:
    """The text inputs a template names: ``{in.Port}``, and ``{in}`` for the
    one text input. A template checked when its class was made names no
    other."""
    named: set[str] = set()
    for match in _placeholders().finditer(template):
        if match.group(1) != "in":
            continue
        if match.group(2) is None:
            named.update(texts[:1] if len(texts) == 1 else [])
        elif match.group(2) in texts:
            named.add(match.group(2))
    return named


def negative_inputs(options: dict[str, Any], texts: list[str]) -> set[str]:
    """The text inputs the negative prompt names: they are used by it, and
    are not added to a prompt that names no input."""
    negative = options.get("negative_prompt")
    return inputs_named(str(negative), texts) if negative else set()


@contextlib.contextmanager
def refusal_of(argument: str, option: Any = None) -> Iterator[None]:
    """A refusal raised inside is of this argument of the decorator, as the
    file spells it, and of this option of ``options``: said on the exception,
    for an editor to show it beside that field (`_agent_source.Verdict`). One
    inside another says it nearer."""
    try:
        yield
    except (TypeError, ValueError, AttributeError) as exc:
        if not hasattr(exc, "refused_argument"):
            exc.refused_argument = argument  # type: ignore[union-attr]
            exc.refused_option = option if isinstance(option, str) else None  # type: ignore[union-attr]
        raise


def check_agent_class(
    class_name: str, spec: Any, meta: Any, written: dict[str, str] | None = None
) -> None:
    """What a generation agent's decorator refuses, when the class is made.
    ``written`` maps a field to the camelCase spelling the file gave it, which
    is the one a refusal names."""
    spelled = written or {}
    transport = generation_transport(spec.transport)
    assert transport is not None
    where = f"{class_name}: transport={transport!r}"
    if transport in _NOT_BUILT:
        with refusal_of("transport"):
            raise not_built(where)

    refused = [
        f"{spelled.get(name, name)}=" for name in _REFUSED if _given(getattr(spec, name, None))
    ]
    if str(spec.cli_tools_mode or "wfpy-none").strip().lower() not in _CLI_TOOLS_DEFAULT:
        refused.append(f"{spelled.get('cli_tools_mode', 'cli_tools_mode')}=")
    if any(getattr(v, "kind", "cmd") == "lsp" for v in spec.output_validators or []):
        refused.append(f"{spelled.get('output_validators', 'output_validators')} of kind 'lsp'")
    on_local = [
        f"{name}="
        for name in _REFUSED_ON_LOCAL
        if transport == LOCAL_TRANSPORT and _given(getattr(spec, name, None))
    ]
    if refused or on_local:
        reason = "a generation model, which takes no conversation and no tools"
        if on_local:
            reason += ", and loads its model itself"
        with refusal_of((refused + on_local)[0].partition("=")[0]):
            raise TypeError(f"{where} runs {reason}: remove {' and '.join(refused + on_local)}.")

    if not str(spec.model or "").strip():
        with refusal_of("model"):
            if transport == HTTP_MEDIA_TRANSPORT:
                raise TypeError(
                    f'{where} needs model=: a [models.<name>] table with engine = "http", '
                    "'openai/<model>', or the server's model name with endpoint="
                )
            raise TypeError(
                f"{where} needs model=: a [models.<name>] table, 'fake', a Hugging Face id or a "
                "folder"
            )

    medium = output_medium(meta.output_ports)
    if medium is None:
        raise no_medium(where)
    if transport == HTTP_MEDIA_TRANSPORT and medium != "image":
        with refusal_of("transport"):
            raise TypeError(
                f"{where} makes images in this version of wfpy: a video or audio agent runs on "
                "transport='local'"
            )

    spec = in_names(spec, meta.input_ports)
    options = spec.options or {}
    with refusal_of("options"):
        _check_options(where, transport, medium, options, meta)
    with refusal_of("options", "roles"):
        _check_inputs(where, transport, options, meta)
    if transport == HTTP_MEDIA_TRANSPORT:
        from wfpy._http_media_runtime import check_class

        check_class(where, spec, options, meta)
    _check_template(where, transport, spec, options, meta)
    _check_a_prompt_is_given(where, transport, spec, options, meta, spelled)


def not_built(where: str) -> TypeError:
    """The refusal of a transport that is reserved (`_NOT_BUILT`)."""
    return TypeError(f"{where} is reserved for a later version of wfpy and runs nothing yet")


def no_medium(where: str) -> TypeError:
    """The refusal of a class whose outputs say no one kind."""
    kinds = [
        f"{'an' if name[0] in 'aeiou' else 'a'} {name} extension ({', '.join(kind.exts)})"
        for name, kind in KINDS.items()
    ]
    return TypeError(
        f"{where}: every output port must be a File port with {kinds[0]}, "
        + "".join(f"or every one a File port with {k}, " for k in kinds[1:-1])
        + f"or every one a File port with {kinds[-1]}"
    )


def options_on_another_transport(class_name: str, transport: Any) -> TypeError:
    """The refusal of ``options=`` on an agent that is no generation agent: of
    the transport, where wfpy has none of that name."""
    from wfpy._agent_cli_runtime import TRANSPORT_ALIASES

    name = str(transport or "http").strip().lower()
    if name in TRANSPORT_ALIASES:
        argument, said = "options", (
            f"options= is for a generation agent (transport={GENERATION_TRANSPORTS[0]!r}); "
            f"transport={transport!r} takes none"
        )
    else:
        argument, said = "transport", (
            f"wfpy has no transport {transport!r}. The transports are "
            f"{', '.join(dict.fromkeys(TRANSPORT_ALIASES.values()))}"
        )
    exc = TypeError(f"{class_name}: {said}")
    exc.refused_argument = argument  # type: ignore[attr-defined]
    return exc


def _given(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    if isinstance(value, (str, list, tuple, dict)):
        return bool(value)
    return True


def _check_options(where: str, transport: str, medium: str, options: Any, meta: Any) -> None:
    if not isinstance(options, dict):
        raise TypeError(f"{where}: options= must be a dict, not {type(options).__name__}")
    for key, value in options.items():
        with refusal_of("options", key):
            _check_option(where, transport, medium, key, value)
    if transport == LOCAL_TRANSPORT and "extra" in options:
        with refusal_of("options", "extra"):
            _check_extra(where, options["extra"])
    size = _parse_size(options["size"]) if "size" in options else None
    if size and any(_ext(pd) == ".mp4" for pd in meta.output_ports.values()):
        width, height = size
        if width % _MP4_MULTIPLE or height % _MP4_MULTIPLE:
            with refusal_of("options", "size"):
                raise TypeError(
                    f"{where}: an .mp4 file's size must be a multiple of {_MP4_MULTIPLE} each "
                    f"way, not {options['size']!r} (the writer would scale it up)"
                )


def _check_option(where: str, transport: str, medium: str, key: str, value: Any) -> None:
    taken = [name for name, rule in OPTIONS.items() if transport in rule.transports]
    rule = OPTIONS.get(key)
    if rule is None and key == "residency" and transport == LOCAL_TRANSPORT:
        raise TypeError(
            f"{where}: residency is not an option of the agent: it is set in the model's "
            "table ([models.<name>] residency = ...) or the host's ([hosts.<name>]) of "
            "connectors.toml, since it is a choice of the host's memory, which every agent "
            "on the host shares"
        )
    if rule is None or transport not in rule.transports:
        raise TypeError(
            f"{where}: no option {key!r}; the options it takes are {', '.join(taken)}"
        )
    if medium not in rule.media:
        made = KINDS[medium].made
        why = _ONE_KIND_WHY.get(medium, {}).get(key)
        why = f": {why}" if why else ""
        raise TypeError(
            f"{where}: option {key!r} is for {' or '.join(rule.media)} agents, and this one "
            f"makes {made}{why}"
        )
    _check_value(where, key, rule, value, transport)


def _check_value(
    where: str, key: str, rule: OptionRule, value: Any, transport: str = LOCAL_TRANSPORT
) -> None:
    def wrong(expected: str) -> TypeError:
        return TypeError(f"{where}: option {key!r} must be {expected}, not {value!r}")

    if rule.kind == "int":
        if isinstance(value, bool) or not isinstance(value, int):
            raise wrong("an integer")
    elif rule.kind == "bool":
        if not isinstance(value, bool):
            raise wrong("true or false")
        return
    elif rule.kind == "number":
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise wrong("a number")
        if not math.isfinite(value):
            raise wrong("a finite number")
    elif rule.kind in ("str", "sampler"):
        # A sampler's name is its engine's to know (``_engines.misfits``).
        if not isinstance(value, str):
            raise wrong("a string")
    elif rule.kind == "size":
        if not isinstance(value, str) or _parse_size(value) is None:
            raise wrong("'WIDTHxHEIGHT', two positive integers")
        if max(_parse_size(value) or (0, 0)) > MAX_SIDE:
            raise wrong(f"at most {MAX_SIDE} on a side")
    elif rule.kind == "roles":
        roles = (*ROLES, *FILE_ROLES) if transport == LOCAL_TRANSPORT else ROLES
        if not isinstance(value, dict) or not all(
            isinstance(k, str) and v in roles for k, v in value.items()
        ):
            raise wrong(f"a dict of input port to {', '.join(roles)}")
    elif rule.kind == "table":
        if not isinstance(value, dict):
            raise wrong("a dict")
    elif rule.kind == "loras":
        _check_loras(where, value)
        return
    if rule.low is not None and rule.low_exclusive and value <= rule.low:
        raise wrong(f"more than {rule.low:g}")
    if rule.low is not None and value < rule.low:
        raise wrong(f"at least {rule.low:g}")
    if rule.high is not None and value > rule.high:
        raise wrong(f"at most {rule.high:g}")


def _check_loras(where: str, loras: Any) -> None:
    """``options["loras"]``: a dict of LoRA names to weights. A name is
    resolved at the firing (``resolve_loras``), as ``model=`` is: here only
    its shape and its weight are checked."""
    low, high = LORA_WEIGHTS
    if not isinstance(loras, dict):
        raise TypeError(
            f"{where}: option 'loras' must be a dict of LoRA names to weights, not {loras!r}"
        )
    for name, weight in loras.items():
        said = f"options['loras'][{name!r}]"
        if not isinstance(name, str) or not name.strip() or name != name.strip():
            raise TypeError(
                f"{where}: {said} is not the name of a LoRA: a [loras.*] table, a hub id or a "
                "folder, without spaces around it"
            )
        if (
            isinstance(weight, bool)
            or not isinstance(weight, (int, float))
            or not math.isfinite(weight)
            or not low <= weight <= high
        ):
            raise TypeError(
                f"{where}: {said} must be a number from {low:g} to {high:g}, the LoRA's weight, "
                f"not {weight!r}"
            )


def _check_extra(where: str, extra: dict[str, Any]) -> None:
    """``options["extra"]`` on the local transport: the engine's own options,
    given as written. A key that is no option's name, and a value that cannot
    cross the host's protocol as JSON, are refused here; one the engine sets
    itself or does not have, before the run (``_engines.misfits``), since the
    class does not know its engine."""
    for key, value in extra.items():
        said = f"options['extra'][{key!r}]"
        if not isinstance(key, str) or not key.isidentifier():
            raise TypeError(f"{where}: {said} is not the name of an argument")
        bad = _not_json(value)
        if bad is not None:
            raise TypeError(
                f"{where}: {said} holds {bad}, which is not a JSON value (a string, a finite "
                "number, a boolean, None, or a list or dict of those)"
            )


def _not_json(value: Any) -> str | None:
    """What of ``value`` is not a JSON value, or None."""
    if value is None or isinstance(value, (str, bool, int)):
        return None
    if isinstance(value, float):
        return None if math.isfinite(value) else repr(value)
    if isinstance(value, list):
        for item in value:
            bad = _not_json(item)
            if bad is not None:
                return bad
        return None
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                return f"the key {key!r}"
            bad = _not_json(item)
            if bad is not None:
                return bad
        return None
    return f"a {type(value).__name__}"


def _parse_size(text: Any) -> tuple[int, int] | None:
    match = re.fullmatch(r"\s*(\d+)\s*x\s*(\d+)\s*", str(text))
    if match is None or not int(match.group(1)) or not int(match.group(2)):
        return None
    return int(match.group(1)), int(match.group(2))


def _check_inputs(where: str, transport: str, options: dict[str, Any], meta: Any) -> None:
    for port in options.get("roles") or {}:
        pd = meta.input_ports.get(name_in(port, meta.input_ports))
        if pd is None or not _is_file_port(pd):
            raise TypeError(f"{where}: options['roles'] names {port!r}, which is not a File input")
    files = given_roles(meta.input_ports, options, transport)
    images = {name: role for name, role in files.items() if role not in FILE_ROLES}
    unnamed = sorted(name for name, role in images.items() if not role)
    if unnamed:
        raise TypeError(
            f"{where}: {len(images)} image inputs need a role each in options['roles'] "
            f"({', '.join(ROLES)}); {', '.join(unnamed)} has none"
        )
    given = list(files.values())
    for role in (*ROLES, *FILE_ROLES):
        if given.count(role) > 1:
            what = "" if role in FILE_ROLES else " image"
            raise TypeError(f"{where}: two{what} inputs have the role {role!r}")
    if "mask" in given and "reference" not in given:
        raise TypeError(f"{where}: an image input with the role 'mask' needs one with 'reference'")
    if "control" in given:
        raise TypeError(
            f"{where}: the role 'control' needs a ControlNet, which this version cannot load"
        )
    if "strength" in options and "reference" not in given:
        with refusal_of("options", "strength"):
            raise TypeError(
                f"{where}: option 'strength' is how far a result goes from its reference image, "
                "and the agent has no image input"
            )


#: A brace group whose head is ``in``, ``param`` or ``out``, in any case and
#: with spaces around it, followed by a dot or by the closing brace: what a
#: placeholder written wrong looks like (``{IN.Subject}``, ``{ in.Subject }``,
#: ``{param}``). Any other brace group is prose, and passes through: a dynamic
#: prompt's ``{in a forest|on a beach}``, ``{in focus}``, ``{{in the rain}}``.
_LIKE_A_PLACEHOLDER = re.compile(r"\{\s*(in|param|out)\s*(?:\.[^{}]*)?\}", re.IGNORECASE)
#: A brace group that reads ``in`` or ``param``, then a separator that is not
#: a period (or none), then a name: ``{in Subject}``, ``{in:Subject}``,
#: ``{in_Subject}``, ``{inSubject}``. A placeholder mistyped when the name is
#: one the class declares, an input port or a parameter; prose when it is not
#: (``{in focus}``, ``{inside}``).
_SEPARATED = re.compile(r"\{\s*(in|param)((?:[^\w.{}]|_)*)(\w+)\s*\}", re.IGNORECASE)
#: ``{in.<name>`` or ``{param.<name>`` whose brace is not closed before the
#: next one opens, or the text ends.
_UNCLOSED = re.compile(r"\{\s*(in|param)\s*\.\s*(\w+)(?=[^{}]*(?:\{|$))", re.IGNORECASE)
_VALID_FORM = {
    "in": "write {in.<port>}, or {in} for the one text input",
    "param": "write {param.<name>}",
    "out": "a model does not read its outputs, so remove it",
}


def _check_template(
    where: str, transport: str, spec: Any, options: dict[str, Any], meta: Any
) -> None:
    texts = text_ports(meta.input_ports, options, transport)
    files = given_roles(meta.input_ports, options, transport)
    templates = [("prompt", spec.prompt or "")] if spec.use_prompt else []
    if options.get("negative_prompt"):
        templates.append(("negative_prompt", str(options["negative_prompt"])))
    for label, template in templates:
        of = ("prompt",) if label == "prompt" else ("options", label)
        with refusal_of(*of):
            _check_placeholders(where, label, template, meta, texts, files)
    # An input the negative prompt names is used. A prompt that names some
    # inputs must name every other one; a prompt that names none is followed
    # by the inputs the negative prompt does not name (``render``).
    named = inputs_named(prompt_template(spec), texts)
    negative = negative_inputs(options, texts)
    unused = set(texts) - named - negative
    if named and unused:
        missing = ", ".join(sorted(unused))
        nor = ", and neither does the negative prompt" if negative else ""
        with refusal_of("prompt"):
            raise TypeError(
                f"{where}: the prompt names some text inputs and not {missing}{nor}: an input "
                "that is never used is a mistake; name it, or remove the port"
            )


def _check_placeholders(
    where: str, label: str, template: str, meta: Any, texts: list[str], files: dict[str, str]
) -> None:
    """The placeholders of a template: each written right, and of an input or
    a parameter that the class has."""
    params = set(meta.parameters)
    for near in _LIKE_A_PLACEHOLDER.finditer(template):
        if _placeholders().fullmatch(near.group(0)) is None:
            raise TypeError(
                f"{where}: the {label} has {near.group(0)}, which is not a placeholder: "
                f"{_VALID_FORM[near.group(1).lower()]}"
            )
    for typo in _SEPARATED.finditer(template):
        head, name = typo.group(1).lower(), typo.group(3)
        if name in (params if head == "param" else meta.input_ports):
            raise TypeError(
                f"{where}: the {label} has {typo.group(0)}, which is not a placeholder: "
                f"write {{{head}.{name}}}"
            )
    for unclosed in _UNCLOSED.finditer(template):
        head, name = unclosed.group(1).lower(), unclosed.group(2)
        raise TypeError(
            f"{where}: the {label} has {unclosed.group(0)} with no closing brace: "
            f"write {{{head}.{name}}}"
        )
    for match in _placeholders().finditer(template):
        kind, name = match.group(1), match.group(2)
        if kind == "out":
            raise TypeError(
                f"{where}: the {label} names {match.group(0)}; a model writes its "
                "outputs and does not read their paths"
            )
        if kind == "param":
            if name is None:
                raise TypeError(
                    f"{where}: the {label} names {{param}}; a parameter needs a name: "
                    "{param.<name>}"
                )
            if name not in params:
                raise TypeError(
                    f"{where}: the {label} names {match.group(0)}, and the class has no "
                    f"parameter {name!r}"
                )
            continue
        if name is None:
            if len(texts) != 1:
                raise TypeError(
                    f"{where}: the {label} names {{in}}, which needs exactly one text "
                    f"input; there are {len(texts)}: write {{in.<port>}}"
                )
        elif name in files:
            what = f"a {files[name]}" if files[name] in FILE_ROLES else "an image"
            raise TypeError(
                f"{where}: the {label} names {match.group(0)}, {what} input, which is "
                "not text"
            )
        elif name_in(name, meta.input_ports) != name:
            raise TypeError(
                f"{where}: the {label} names {match.group(0)}, whose port is named "
                f"{name_in(name, meta.input_ports)!r}: a placeholder needs a name of "
                "letters, digits and _"
            )
        elif name not in texts:
            raise TypeError(
                f"{where}: the {label} names {match.group(0)}, and no text input is "
                f"called {name!r}"
            )


def gives_text(spec: Any, options: dict[str, Any], texts: list[str]) -> bool:
    """Whether an agent gives its model a prompt: a template, or a text input
    the negative prompt does not name."""
    return bool(prompt_template(spec).strip() or set(texts) - negative_inputs(options, texts))


def _check_a_prompt_is_given(
    where: str, transport: str, spec: Any, options: dict[str, Any], meta: Any,
    spelled: dict[str, str],
) -> None:  # fmt: skip
    """An agent with no template takes its prompt from its text inputs that
    the negative prompt does not name; one with neither would give the model
    no prompt at any firing: a negative prompt is not a prompt. A ``local``
    agent that gives its model a file may have none: whether its engine needs
    a text is the engine's to say (``_engines.misfits``)."""
    texts = text_ports(meta.input_ports, options, transport)
    if gives_text(spec, options, texts):
        return
    if transport == LOCAL_TRANSPORT and given_roles(meta.input_ports, options):
        return
    written = str(spec.prompt or "").strip()
    name = "prompt"
    if spec.use_prompt:
        said, fix = "the prompt is blank", "write a prompt"
    else:
        name = spelled.get("use_prompt", "use_prompt")
        said = f"{name}=False drops the prompt"
        fix = f"remove {name}=False" if written else f"write a prompt and remove {name}=False"
    if texts:
        has = "every text input of the agent is in the negative prompt"
        other = "a text input the negative prompt does not name"
    else:
        has, other = "the agent has no text input", "a text input"
    with refusal_of(name):
        raise TypeError(
            f"{where}: {said} and {has}, so the model would be given no prompt: {fix}, or give "
            f"the agent {other}, whose text is then the prompt"
        )


# ── The firing ────────────────────────────────────────────────────────────


def firing_seed(base: int, instance_path: str, fire_count: int, attempt: int, port: str) -> int:
    """A firing's seed for one output port: the same in every run of the
    graph, its own for each instance, firing, attempt and port. Derived from
    the instance's path (``child/leaf``), which two instances of one nested
    workflow do not share, as they share their local name. Thirty-one bits fit
    any signed 32-bit seed a server takes."""
    text = json.dumps([base, instance_path, fire_count, attempt, port])
    return int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:4], "big") & 0x7FFFFFFF


def render(
    template: str,
    texts: dict[str, str],
    params: dict[str, Any],
    *,
    append: bool,
    leave_out: set[str] | frozenset[str] = frozenset(),
) -> str:
    """``template`` with its placeholders filled. A template that names no
    text input gets the text inputs after it, comma separated, in port order,
    when ``append``: ``"watercolor"`` and ``"a fox"`` give ``"watercolor, a fox"``.
    The inputs of ``leave_out`` (those the negative prompt names) are not
    added."""
    names_an_input = any(m.group(1) == "in" for m in _placeholders().finditer(template))

    def fill(match: re.Match[str]) -> str:
        kind, name = match.group(1), match.group(2)
        if kind == "param" and name is not None:
            value = params.get(name)
            return value if isinstance(value, str) else json.dumps(value)
        if kind == "in":
            # An input with no token (an agent fireable without input) is the
            # empty string: a placeholder never reaches a model as text.
            if name is None:
                return next(iter(texts.values()), "")
            return texts.get(name, "")
        return match.group(0)

    filled = _placeholders().sub(fill, template).strip()
    if names_an_input or not append:
        return filled
    added = (text.strip() for name, text in texts.items() if name not in leave_out)
    parts = [filled, *added]
    return ", ".join(part for part in parts if part)


def _text_values(
    payload: dict[str, Any], ports: list[str], input_ports: dict[str, Any]
) -> dict[str, str]:
    inputs = payload.get("inputs") or {}
    files = payload.get("fileInputs") or {}
    values: dict[str, str] = {}
    for port in ports:
        if port in files:
            entry = files[port]
            if entry.get("binary") or "content" not in entry:
                media = str(entry.get("mediaType") or "")
                hint = (
                    _image_hint(_ext(input_ports.get(port))) if media.startswith("image/") else ""
                )
                raise InputRefused(
                    f"input {port!r} is a text input of the prompt, and its file is binary "
                    f"({media or 'not text'}){hint}"
                )
            values[port] = str(entry.get("content") or "")
        elif port in inputs:
            value = inputs[port]
            values[port] = value if isinstance(value, str) else json.dumps(value, default=str)
    return values


def _image_hint(ext: str) -> str:
    """What makes a port an image input, for an image on a text input."""
    exts = ", ".join(IMAGE_EXTS)
    if ext:
        return (
            f": its port's extension, {ext}, is not one of an image input's ({exts}); give "
            "the port one of those, or a role in options['roles'], to pass it to the model "
            "as an image"
        )
    return (
        f": give the port one of the extensions of an image input ({exts}), or a role in "
        "options['roles'], to pass it to the model as an image"
    )


def _image_paths(payload: dict[str, Any], roles: dict[str, str]) -> dict[str, str]:
    files = payload.get("fileInputs") or {}
    inputs = payload.get("inputs") or {}
    paths: dict[str, str] = {}
    for port, role in roles.items():
        entry = files.get(port)
        path = entry.get("path") if isinstance(entry, dict) else None
        if not path:
            the_input = f"the {role if role in FILE_ROLES else 'image'} input {port!r}"
            if port not in inputs:
                raise InputRefused(f"no token reached {the_input}")
            raise InputRefused(_no_file(the_input, inputs[port]))
        paths[role] = str(Path(str(path)).resolve())
    return paths


def _no_file(the_input: str, value: Any) -> str:
    """Why the staging gave ``the_input`` no file: the token is no path, or
    its path is missing, a directory, or a file that cannot be read. The path
    last, for it can hide what is wrong."""
    path = value.get("path") if isinstance(value, dict) else value
    if not isinstance(path, str) or not path:
        said = repr(value)
        said = said if len(said) <= 200 else f"{said[:200]} [cut]"
        return f"the token of {the_input} is not the path of a file: {said}"
    where = Path(path)
    if not where.exists():
        return f"the file of {the_input} does not exist: {path}"
    if where.is_dir():
        return f"{the_input} was given a folder, not a file: {path}"
    try:
        with open(where, "rb"):
            pass
    except OSError as exc:
        return f"the file of {the_input} cannot be read ({exc.strerror or exc}): {path}"
    return f"the file of {the_input} could not be read when the firing began: {path}"


@dataclasses.dataclass(frozen=True)
class Resolved:
    """What a firing runs on: the model's table and its host, and what the
    host does with the model between firings (``residency``: the model
    table's, else its host table's) with the file and table that set it."""

    model: ModelTable
    host: HostSpec
    residency: str = "auto"
    residency_where: str = ""

    def residency_said(self) -> str:
        """``residency = "auto"`` and where it was set, for a line."""
        where = f", set in {self.residency_where}" if self.residency_where else ", wfpy's default"
        return f'residency = "{self.residency}"{where}'


class InputRefused(ValueError):
    """What reached an input of a generation agent that no model can be given:
    a file that is not there, a picture on a text input. wfpy's message to the
    person, about their input."""

    code = "bad-input"


class UnfitForItsEngine(ValueError):
    """What an agent asks that its model's engine does not do
    (`_engines.misfits`), found at the firing of a plan run without
    ``run()``, which refuses it before the run."""

    code = "bad-options"

    def __init__(self, text: str, unfit: list[dict[str, Any]] | None = None) -> None:
        self.unfit = unfit or []
        super().__init__(text)


class UnknownLora(SettingRefused):
    """A name of ``options["loras"]`` that is no LoRA wfpy can read."""

    code = "bad-options"

    def __init__(self, text: str, lora: str = "") -> None:
        self.lora = lora
        super().__init__(text)


class UnknownModel(Told):
    """A model name of a ``local`` agent that is no table that defines a
    model, no folder and no hub id: ``LocalModels.refuse_unknown`` refuses
    the run with it before anything fires (and a firing of a plan run
    without ``run()`` fails with it): wfpy's message to the person."""


def _unknown_model(name: str, tables: Any, source: Any) -> UnknownModel:
    """Any other name would be asked of the hub as a repository the person
    never wrote as one: a table's name written wrong, or a table that only
    grants (``connectors.model_grants``)."""
    from wfpy import _engines, connectors

    key = name if _BARE_KEY.fullmatch(name) else json.dumps(name)
    has = f"The models here are {', '.join(sorted(tables))}." if tables else "There is none yet."
    file = _engines._shown(connectors.file_to_write(source))
    granted = _granted_only("models", name, connectors.model_grants(source)).removeprefix("; ")
    return UnknownModel(
        f"There is no model called '{name}'.",
        f"{has} To add this one, say which model it is, in {file}:\n"
        f"  [models.{key}]\n"
        '  model = "org/name"\n'
        "Or name a model of Hugging Face (org/name), or a folder of this machine, in the agent.",
        detail=f"wfpy read {connectors.files_read(source)}{f'; {granted}' if granted else ''}",
    )


def resolve(spec: Any, options: dict[str, Any]) -> Resolved:
    """The model an agent names, and the host it runs on, from the
    ``[models.*]`` and ``[hosts.*]`` tables the run sees."""
    from wfpy import _engines, connectors

    source = options.get("source_path")
    name = str(spec.model or "").strip()
    tables = connectors.load_models(source)
    table = tables.get(name)
    if table is not None and table.engine == "http":
        raise SettingRefused(
            f'model {name!r} is the [models.{name}] table of engine = "http" '
            f"({table.origin or 'default'}), a server's model: an agent asks for it with "
            "transport='http-media'"
        )
    if table is None:
        folder = Path(name).expanduser()
        if name == "fake" or name.startswith("fake:"):
            fake = _engines.fake()
            table = connectors.ModelTable(name=name, engine="fake", model=name, runs_on=fake)
        elif folder.is_dir():
            table = _untabled(name, str(folder.resolve()), source)
        elif _HUB_ID.fullmatch(name):
            table = _untabled(name, name, source)
        else:
            raise _unknown_model(name, tables, source)
    if table.engine_fault is not None:
        raise table.engine_fault
    hosts = connectors.load_hosts(source)
    host = hosts.get(table.host)
    if host is None:
        if table.host != "default":
            raise SettingRefused(
                f"[models.{table.name}] runs on host {table.host!r}, which no [hosts.*] table "
                "declares"
            )
        host = connectors.HostTable(name="default")
    if table.residency is not None:
        residency, where = table.residency, table.residency_where
    else:
        residency, where = host.residency, host.residency_where
    return Resolved(model=table, host=_host_spec(host), residency=residency, residency_where=where)


def _granted_only(kind: str, name: str, grants: list[connectors.Grant]) -> str:
    """The clause of a refusal that names the table of ``name`` that only
    grants or limits (empty where there is none)."""
    for grant in grants:
        if grant.name == name:
            what = "model = or engine =" if kind == "models" else "model ="
            thing = "model" if kind == "models" else "LoRA"
            return (
                f"; [{kind}.{name}] of {grant.origin} {grant.gives()}, and with no {what} it "
                f"defines no {thing}: it counts only for a {thing} of that name that "
                "a table of the project defines"
            )
    return ""


def _host_spec(host: connectors.HostTable) -> HostSpec:
    """The host a ``[hosts.*]`` table describes, as the client starts it."""
    from wfpy._model_host_client import HostSpec, host_python, host_python_source

    return HostSpec(
        name=host.name,
        python=host_python(host.python),
        device=host.device,
        env=host.env,
        max_concurrent=host.max_concurrent,
        load_timeout_s=host.load_timeout_s,
        download_stall_s=host.download_stall_s,
        cancel_grace_s=host.cancel_grace_s,
        wait_timeout_s=host.wait_timeout_s,
        threads=host.threads,
        memory_mb=host.memory_mb,
        headroom_mb=host.headroom_mb,
        python_source=host_python_source(host.python, host.python_where),
        limits_where=host.limits_where,
    )


def _model_id(table: ModelTable) -> str:
    return table.model or table.name


#: What names a LoRA in a run, as its refusal says it.
_LORAS_OF_A_RUN = "options['loras'] names"


def resolve_loras(
    options: dict[str, Any], source: Any, asked: str = _LORAS_OF_A_RUN
) -> list[tuple[LoraTable, float]]:
    """The LoRAs of ``options["loras"]``, in the order written, each with its
    weight. A name is a ``[loras.*]`` table of the run's connectors files;
    without one, a folder or a ``.safetensors`` file on this machine, or a
    hub id (``org/name``), as ``model=`` takes a model without a table, so
    that a workflow can name a LoRA without a connectors file. Any other
    name is refused: a table's name written wrong would otherwise be looked
    for on the hub. ``asked`` says what named it, in a refusal."""
    from wfpy import connectors

    given = options.get("loras") or {}
    if not given:
        return []
    tables = connectors.load_loras(source)
    found: list[tuple[LoraTable, float]] = []
    for name, weight in given.items():
        table = tables.get(name)
        if table is None:
            path = Path(name).expanduser()
            if path.is_dir() or (path.is_file() and path.suffix == ".safetensors"):
                table = connectors.LoraTable(name=name, model=str(path.resolve()))
            elif path.exists():
                raise UnknownLora(
                    f"{asked} a file that is not a .safetensors file, and wfpy reads no other "
                    f"kind of weights: {name}",
                    name,
                )
            elif _HUB_ID.fullmatch(name):
                table = connectors.LoraTable(name=name, model=name)
            else:
                known = ", ".join(sorted(tables)) or "none"
                raise UnknownLora(
                    f"{asked} {name!r}, which is no [loras.*] table of the "
                    + ("run's " if asked == _LORAS_OF_A_RUN else "")
                    + f"connectors files (they declare {known}), no folder or .safetensors "
                    "file on this machine, and no hub id (org/name)"
                    + _granted_only("loras", name, connectors.lora_grants(source)),
                    name,
                )
        found.append((table, float(weight)))
    return found


def _lora_id(table: LoraTable) -> str:
    return table.model or table.name


def describe_lora(table: LoraTable, asked: str | None = None) -> str:
    """As `describe_model` a model."""
    return _described(table.name, _lora_id(table), asked or table.revision)


def describe_model(table: ModelTable, asked: str | None = None) -> str:
    """A model as a line names it, at the revision ``asked`` of it, the
    command line's or an agent's own, or at its table's."""
    return _described(table.name, _model_id(table), asked or table.revision)


def _described(name: str, its_id: str, revision: str | None) -> str:
    at = f"@{revision[:7]}" if revision else ""
    return name if its_id == name and not at else f"{name} ({its_id}{at})"


def start_summary(spec: Any, options: dict[str, Any]) -> str:
    """The start line's account of a generation agent. One line of a log: it
    does not fail the firing; a table that cannot be read is reported by it."""
    transport = generation_transport(spec.transport) or str(spec.transport)
    if transport == HTTP_MEDIA_TRANSPORT:
        from wfpy._http_media_runtime import start_summary as http_summary

        return http_summary(spec, options)
    try:
        resolved = resolve(spec, options)
    except Exception:
        return f"transport={transport}, model={spec.model}"
    return (
        f"transport={transport}, model={describe_model(resolved.model)}, "
        f"engine={resolved.model.engine}, host={resolved.host.name} ({resolved.host.device})"
    )


def _untabled(name: str, model: str, source: Any) -> ModelTable:
    """A model an agent names by a folder or a hub id, with no table: the
    default engine's, which a project may keep a copy of."""
    from wfpy import _engines, connectors

    engine = connectors.DEFAULT_ENGINE
    runs_on, fault = connectors._engine_of(_engines.Finder(source), name, engine)
    return connectors.ModelTable(
        name=name, engine=engine, model=model, runs_on=runs_on, engine_fault=fault
    )


def _table_in_force(table: ModelTable, revision: Any, variant: Any) -> dict[str, Any]:
    """What an engine is given as its table: its values, with the ``revision``
    and the ``variant`` that whoever asks found in force (the command line's,
    the table's, or an agent's own where the table has none), which come before
    a default of the engine's data file. An empty one is as none written."""
    from wfpy._engines import engine_of

    engine = engine_of(table)
    values = engine.table_with_defaults(json.loads(table.values or "{}"))
    for key, value in (("revision", revision), ("variant", variant)):
        if value:
            values[key] = value
        elif not values.get(key) and key not in engine.table_with_defaults({}):
            values.pop(key, None)
    return values


def _model_key(table: ModelTable, medium: str, revision: Any, variant: Any) -> str:
    """What makes two loaded models different. A call's options (prompt, size,
    steps, seed) are not in it: two agents that differ only by them share one."""
    from wfpy._engines import engine_of

    # The folder's real path: two projects may give one name to two folders.
    # Every value of the table is what is loaded, but the name of the token's
    # variable, which only a download reads.
    values = _table_in_force(table, revision, variant)
    values.pop("token_env", None)
    folder = engine_of(table).folder
    return json.dumps([table.engine, folder, _model_id(table), medium, values], sort_keys=True)


def ask_of(
    agent: str,
    spec: Any,
    input_ports: dict[str, Any],
    output_ports: dict[str, Any],
    engine: Engine,
) -> Ask:
    """What a ``local`` agent asks of its model, run by ``engine``, whatever
    the firing: its kind, the roles of what it gives, its outputs and its
    options."""
    from wfpy._engines import Ask

    spec = in_names(spec, input_ports)
    options = dict(spec.options or {})
    kind = output_medium(output_ports) or "image"
    takes = _taken_by(engine, kind)
    texts = text_ports(input_ports, options, takes=takes)
    inputs = {"text": ""} if gives_text(spec, options, texts) else {}
    given = given_roles(input_ports, options, takes=takes)
    inputs.update((role, port) for port, role in given.items())
    return Ask(
        agent=agent,
        kind=kind,
        inputs=inputs,
        outputs={name: _ext(pd) for name, pd in output_ports.items()},
        options=options,
    )


def _taken_by(engine: Engine, kind: str) -> list[str]:
    """What an engine takes to make ``kind``: ``inputs`` of its data file."""
    return list(engine.data["makes"].get(kind, {}).get("inputs", []))


def load_request(
    resolved: Resolved,
    medium: str,
    revision: Any,
    variant: Any,
    download: bool,
    asks: list[Ask] | None = None,
) -> dict[str, Any]:
    """The ``load`` request of a model, whatever its engine: what a firing
    sends, and what the run's estimate sends of each model it can ask for.
    ``asks`` (`ask_of`), by which the engine refuses what the model does not
    do before any weight is read, are not in the model's key: agents that ask
    different things of a model share one load."""
    from wfpy._engines import engine_of

    table = resolved.model
    return {
        "op": "load",
        "key": _model_key(table, medium, revision, variant),
        "engine": engine_of(table).host_said(_model_id(table)),
        "name": table.name,
        "model": _model_id(table),
        "kind": medium,
        "table": _table_in_force(table, revision, variant),
        "asks": [ask.said() for ask in asks or []],
        **_download_said(table, resolved.host, download),
        "residency": resolved.residency,
    }


def listed_files(table: ModelTable) -> dict[str, Any]:
    """The files the table's engine lists of its model, which wfpy fetches
    itself; {} for the hub's models, and for an engine that lists none."""
    if table.runs_on is None:
        return {}  # a server's, or one whose engine cannot be used
    files: dict[str, Any] = table.runs_on.host_said(_model_id(table))["files"]
    return files


def _download_said(
    table: ModelTable | LoraTable, host: Any, download: bool, **of: Any
) -> dict[str, Any]:
    """What every request that may download says of it: whether it may, the
    variable of the token and, for the files an engine lists, the one server
    the token is for. A token that may not go there is not named, and
    nothing is downloaded without it (`token_held_back`, which takes
    ``of``)."""
    if token_held_back(table, host, **of):
        return {"download": False, "tokenEnv": None}
    engine = getattr(table, "runs_on", None)
    origin = engine.data["token_origin"] if engine is not None else None
    return {
        "download": download,
        "tokenEnv": table.token_env,
        **({"tokenOrigin": origin} if origin else {}),
    }


def fetch_fault(table: ModelTable, host: Any) -> list[str]:
    """Why wfpy fetches none of the files the table's engine lists, whatever
    lets it download, and what to do, a line each: its token may not be sent
    (`token_held_back`), or the environment of its host says to use no
    network, or names a cache that cannot be written. Of what an engine
    fetches itself the last two are its own to say."""
    from wfpy._model_host import no_network_said

    held = token_held_back(table, host)
    if held:
        return held.lines(not_downloaded(table), _shut_too(table, host))
    if not listed_files(table):
        return []
    offline = no_network_said({**os.environ, **dict(host.env)})
    return [offline] if offline else _shut_fault(table, host)


def _shut_fault(table: ModelTable, host: Any) -> list[str]:
    """The same of a cache that cannot be written, or is not there: why, and
    what to do."""
    if not listed_files(table):
        return []
    store = _store_of(table, host.env)
    return [*store.shut_said()] if store.looks_shut() else []


def _shut_too(table: ModelTable, host: Any) -> str:
    """Why the cache takes nothing either, for the refusal of a token, which
    comes first and says what to do: a fetch that is let go would meet it
    next. "" where it takes the files."""
    return "".join(_shut_fault(table, host)[:1])


def token_held_back(table: ModelTable | LoraTable, host: Any, **of: Any) -> HeldBack | None:
    """Why the token a table's ``token_env`` names may not be sent by
    ``host``, or None (`_secret_pairs.held_back`; ``of``, as
    `_secret_pairs.token` takes it)."""
    from wfpy import _secret_pairs

    return _secret_pairs.held_back(_secret_pairs.token(table, host, **of))


def not_downloaded(table: ModelTable | LoraTable) -> str:
    """What a refusal to send a token says first."""
    from wfpy._secret_pairs import shown
    from wfpy.connectors import LoraTable

    what = "LoRA" if isinstance(table, LoraTable) else "model"
    return f"The {what} '{shown(table.name)}' was not downloaded"


def _never_fetched(model: str, host: Any) -> str:
    """Why a model or a LoRA of the hub is not here, where the cache of
    ``host`` has nothing of it, or empty: what wfpy can tell with no host, so
    that none is started for one whose token is held back
    (`_model_host.never_fetched`)."""
    from wfpy._model_host import hub_cache_of, never_fetched

    if Path(model).is_absolute():
        return ""  # a folder, loaded where it is
    return never_fetched(hub_cache_of({**os.environ, **dict(host.env)}), model)


class LocalModels:
    """The models a run's ``local`` generation agents can ask for, by host:
    those of every workflow the run holds, nested ones and the bodies of
    ``if_`` and ``loop`` included, whether or not a firing reaches them.
    Before a host's first load in the run, the host is asked what they take
    and whether they fit together (``estimate``), and the run says it once:
    nothing is loaded by that, and a model of a branch not taken is never
    loaded. A host with one model of the run is not asked: nothing is
    released for room there, and nothing is said. The firings of the run
    that reach a host while its estimate is asked wait for it, as long as
    it may take: their loads come after it. One for the run, shared by its
    nested workflows, which also counts the models loaded again."""

    def __init__(self) -> None:
        from wfpy._model_host_client import _Guard

        # Taken inside a firing, which runs on the main thread when
        # `execute_plan` is called there without `run()`: the client's rule
        # for a lock a Ctrl-C can land in.
        self._guard = _Guard()
        self.by_host: dict[Any, dict[str, tuple[dict[str, Any], Resolved]]] = {}
        #: Each host's estimate once it is asked for: set when it is said.
        self._said: dict[Any, Any] = {}
        #: An agent left out of the estimates, with the reason, said once.
        self.unread: list[str] = []
        #: The agents whose model is no name the run can load, by it
        #: (``UnknownModel``): each refuses the run before it starts
        #: (`refuse_unknown`).
        self.unknown: dict[str, tuple[UnknownModel, list[str]]] = {}
        #: Why a model's engine cannot be used: it is not there, its data file
        #: has a mistake, or it was written for a newer wfpy
        #: (``_engines.EngineRefused``). Each refuses the run too.
        self.no_engine: list[str] = []
        #: Of an engine that is not installed, one for every model.
        self.not_installed: NotInstalled | None = None
        #: What an agent asks that its engine does not do (`_engines.misfits`).
        self.unfit: list[dict[str, Any]] = []
        #: An engine that runs in the place of another of its name
        #: (`_engines.Engine.replacing`), said once.
        self.replacing: list[str] = []
        #: The models loaded again in the run, by host's name: how many, and
        #: their loads' time in milliseconds.
        self.reloads: dict[str, list[int]] = {}
        self._noted: set[tuple[str, str]] = set()

    @classmethod
    def of_plan(cls, plan: Any, options: dict[str, Any] | None = None) -> LocalModels:
        """The run's local models, resolved with the plan's options, or with
        *options* where given (``run()`` refuses an unknown model before the
        plan's options are set)."""
        found = cls()
        # A nested workflow's agents read the options of the run's plan
        # (``runner._nested_options`` copies them as it fires): the models
        # are resolved with those, not with the sub-plan's own, which are
        # set only when it runs.
        held = options if options is not None else getattr(plan, "options", {})
        found._walk(plan, set(), dict(held or {}))
        return found

    def _walk(
        self, plan: Any, seen: set[int], options: dict[str, Any], within: str = ""
    ) -> None:
        """Each local agent of *plan* and of its nested plans, said by its
        instance path (``nested/paint``, as a stop's line says a firing)."""
        from wfpy._engines import EngineRefused, NotInstalled, engine_of, misfits_of

        if id(plan) in seen:
            return
        seen.add(id(plan))
        for actor in getattr(plan, "actors", []):
            sub = getattr(actor, "sub_plan", None)
            if sub is not None:
                self._walk(sub, seen, options, f"{within}{actor.name}/")
            spec = getattr(actor.meta, "agent_spec", None)
            if actor.kind != "agent" or spec is None:
                continue
            if generation_transport(spec.transport) != LOCAL_TRANSPORT:
                continue
            try:
                agent_options = dict(spec.options or {})
                resolved = resolve(spec, options)
                medium = output_medium(actor.meta.output_ports) or "image"
                revision = resolved.model.revision or agent_options.get("revision")
                variant = resolved.model.variant or agent_options.get("variant")
                path = f"{within}{actor.name}"
                replacing = engine_of(resolved.model).replacing()
                if replacing and replacing not in self.replacing:
                    self.replacing.append(replacing)
                ins, outs = actor.meta.input_ports, actor.meta.output_ports
                ask = ask_of(path, spec, ins, outs, engine_of(resolved.model))
                self.unfit += misfits_of(resolved.model, ask)
                load = load_request(resolved, medium, revision, variant, False, [ask])
            except UnknownModel as exc:
                _, agents = self.unknown.setdefault(exc.reason, (exc, []))
                agents.append(f"'{within}{actor.name}'")
                continue
            except NotInstalled as exc:
                self.not_installed = exc.also(self.not_installed)
                continue
            except EngineRefused as exc:
                if str(exc) not in self.no_engine:
                    self.no_engine.append(str(exc))
                continue
            except Exception as exc:  # noqa: BLE001 - said once; its firing fails with it
                self.unread.append(f"agent '{within}{actor.name}' ({spec.model}): {exc}")
                continue
            models = self.by_host.setdefault(resolved.host, {})
            if load["key"] in models:
                # Two agents of one model: what both ask of it.
                load["asks"] = [*models[load["key"]][0]["asks"], *load["asks"]]
            models[load["key"]] = (load, resolved)

    def refuse_unknown(self) -> None:
        """Refuse the run, before anything fires, when an agent of it names
        a model no table defines (or one that only a grant names), one whose
        engine cannot be used, or asks its engine for what it does not do:
        every agent of every workflow the run holds, whether or not a firing
        would reach it, as the estimate reads them, all said together. One
        text for each model of no table, and for each engine."""
        from wfpy import _engines, connectors

        texts: list[str] = []
        no_engine = [*self.no_engine, *([str(self.not_installed)] if self.not_installed else [])]
        if self.unknown or no_engine:
            unknown = [
                exc.said(f"Agent {who[0]} uses it." if len(who) == 1 else
                         f"Agents {_engines._listed(who)} use it.")
                for exc, who in self.unknown.values()
            ]  # fmt: skip
            texts = [*unknown, *no_engine]
        if self.unfit:
            whole = [line for text in texts for line in (text[0].upper() + text[1:]).splitlines()]
            head = "this run cannot start. Nothing was downloaded or loaded."
            texts = [head, *(f"  {line}" for line in [*whole, *_engines.lines(self.unfit)])]
        if texts:
            raise connectors.Refusal("\n".join(texts))

    def say_once(
        self,
        host: Any,
        generations: Any,
        prefix: str,
        timeout_s: float,
        progress: Progress | None = None,
    ) -> None:
        """Ask ``host`` what the run's models of it take, and print it, the
        first time a firing of the run reaches the host; a firing that comes
        while it is asked waits for it, within the estimate's own bound."""
        from wfpy._model_host_client import ModelHostInterrupted, _Latch, estimate

        with self._guard:
            unread, self.unread = self.unread, []
            replacing, self.replacing = self.replacing, []
            models = self.by_host.get(host.spec) or {}
            latch = self._said.get(host.spec)
            first = latch is None and len(models) > 1
            if first:
                latch = self._said[host.spec] = _Latch()
        for line in replacing:
            say(f"{prefix} {line}")
        for line in unread:
            say(f"{prefix} not in the estimate of the run's local models: {line}")
        if latch is None:
            return
        if progress is not None and not latch.is_set():
            progress.starting("look")
        if not first:
            # Its load comes after the estimate, as the run says it does.
            latch.wait(timeout_s + host.spec.cancel_grace_s)
            return
        try:
            loads = [load for load, _ in models.values()]
            try:
                reply = estimate(host, loads, timeout_s=timeout_s, generations=generations)
            except ModelHostInterrupted:
                raise
            except Exception as exc:  # noqa: BLE001 - one line of a log: the load says the rest
                if progress is not None:
                    progress.quiet()
                say(f"{prefix} no estimate of the run's local models: {exc}")
                return
            if progress is not None:
                progress.quiet()
            on = {key: resolved for key, (_, resolved) in models.items()}
            for line in estimate_lines(reply, host.spec, on, loads):
                say(f"{prefix} {line}")
        finally:
            latch.set()

    def first_time(self, agent: str, note: str) -> bool:
        """Whether the run has not said ``note`` of ``agent`` yet."""
        with self._guard:
            if (agent, note) in self._noted:
                return False
            self._noted.add((agent, note))
            return True

    def note_reload(self, host: str, load_ms: int) -> None:
        """A model of the run was loaded again on ``host``, in ``load_ms``."""
        with self._guard:
            counted = self.reloads.setdefault(host, [0, 0])
            counted[0] += 1
            counted[1] += int(load_ms)

    def reload_lines(self) -> list[str]:
        """At the run's end, a line for each host a model was loaded again
        on: what alternating cost, and what a person can set instead."""
        lines = []
        for host, (count, ms) in sorted(self.reloads.items()):
            times = (
                "a model was loaded again once"
                if count == 1
                else (f"models were loaded again {count} times")
            )
            lines.append(
                f"model host '{host}': {times} in this run, {_seconds(ms)} of loading in all; "
                f"to keep them loaded, give the host more room (memory_mb in [hosts.{host}]), "
                'set residency = "run" in a model\'s table, or order the firings so that each '
                "model's come together"
            )
        return lines


def _seconds(ms: Any) -> str:
    """A time as the run's lines say it, always in seconds: one decimal, and
    two figures of a time under a second."""
    value = int(ms or 0)
    return f"{value / 1000:.1f} s" if value >= 1000 else f"{value / 1000:.2g} s"


def estimate_lines(
    reply: dict[str, Any],
    spec: Any,
    resolved: dict[str, Resolved],
    asked: Sequence[dict[str, Any]] = (),
) -> list[str]:
    """The two lines a run prints of a host's estimate of the loads ``asked``:
    the models with their figures and the room, then the verdict and what it
    costs. A model with no figure is named by its table, then why: not by its
    repository or its folder first, as a host's words of it are."""
    from wfpy._model_host import _model_label

    labels = {
        load["key"]: _model_label({**load, "revision": load["table"].get("revision")}) + ": "
        for load in asked
    }
    items = list(reply.get("models") or [])
    figures = []
    for item in items:
        name = str(item.get("name"))
        if item.get("weightsMb") is None:
            why = str(item.get("why") or "its weights are not known")
            figures.append(f"{name} ({why.removeprefix(labels.get(str(item.get('key')), ''))})")
            continue
        parts = []
        if item.get("offload") not in (None, "none"):
            parts.append(
                f'offload = "{item["offload"]}": its weights stay in the CPU\'s memory, not counted'
            )
        else:
            parts.append(f"{int(item['weightsMb']):,} MB of weights")
        if item.get("callMb") is not None:
            parts.append(f"{int(item['callMb']):,} MB more at its largest generation")
        elif item.get("offload") not in (None, "none"):
            parts.append("its generation not measured")
        else:
            parts.append("no generation seen yet")
        if item.get("loadMs"):
            parts.append(f"loaded in {_seconds(item['loadMs'])}")
        figures.append(f"{name} ({', '.join(parts)})")
    device = reply.get("device")
    capacity = reply.get("capacityMb")
    if capacity is None:
        room = (
            f"the device{f' ({device})' if device else ''} gives no memory figures, and "
            "memory_mb is not set: nothing is checked before a load"
        )
    elif spec.memory_mb is not None:
        room = f"room {int(capacity):,} MB (memory_mb{spec.source('memory_mb')})"
    else:
        room = f"room {int(capacity):,} MB ({reply.get('capacity')})"
    on = f" ({device})" if device else ""
    head = f"model host '{spec.name}'{on}, the run's local models: {'; '.join(figures)}; {room}"
    kinds = sorted({r.residency for r in resolved.values()})
    said = sorted({r.residency_said() for r in resolved.values()})
    residency = (
        said[0]
        if len(said) == 1
        else "; ".join(f"{r.model.name}: {r.residency_said()}" for r in resolved.values())
    )
    need = int(reply.get("needMb") or 0)
    fits = reply.get("fits")
    loads = [
        f"{item['name']}'s load took {_seconds(item['loadMs'])}"
        for item in items
        if item.get("loadMs")
    ]
    cost = "; ".join(loads) if loads else "the time of a load is known once the model has loaded"
    room = f"{need:,} MB in {int(capacity or 0):,}"
    if kinds == ["firing"]:
        verdict = (
            "each model is released once its firing ends, so they need not fit together, and "
            f"each firing loads its model ({cost})"
        )
    elif fits is None:
        unknown = [str(item["name"]) for item in items if item.get("weightsMb") is None]
        verdict = "whether they fit together is not known: " + (
            f"the weights of {', '.join(unknown)} are not known"
            if unknown
            else "the device gives no figures, and memory_mb is not set"
        )
    elif fits and any(
        item.get("callMb") is None and item.get("offload") in (None, "none") for item in items
    ):
        # The room of a generation is known once one has run: the weights
        # fit, and what the generations take is not counted yet.
        then = (
            "a load that does not fit is refused"
            if kinds == ["run"]
            else "an idle model is released when another needs its room"
        )
        verdict = (
            f"their weights fit together ({room}), but a generation not seen yet is not "
            f"counted: if the generations do not fit beside them, {then}"
        )
    elif fits:
        verdict = f"they fit together ({room}), and stay loaded together"
    elif kinds == ["run"]:
        verdict = (
            f"they do not fit together ({room}), and a load that does not fit is refused, "
            'since no model is released before the run ends; residency = "auto" releases '
            "an idle model for it"
        )
    else:
        verdict = (
            f"they do not fit together ({room}): an idle model is released when another needs "
            f"its room, and loaded again at its next firing ({cost})"
        )
    verdict += f"; {residency}"
    return [head, f"model host '{spec.name}': {verdict}"]


def _room_line(event: dict[str, Any], host: str) -> str:
    """A ``waiting`` event of the host's room, as the run says it. Its
    ``holders`` are the models the wait is for, each with what it does
    (``_model_host.HOLDS``)."""
    said = {
        "in-use": "{} in use, to be released once idle",
        "loading": "{} being loaded",
        "releasing": "{} being released",
        "turn": "the load of '{}' first",
        "same-model-load": "the load of '{}' (the same model), which waits for room",
    }
    parts: list[str] = []
    for holder in event.get("holders") or []:
        name = str(holder.get("name") or "a model")
        how = said.get(str(holder.get("holds") or ""), "{} in use")
        parts.append(how.format(name if how.startswith("the load") else f"'{name}'"))
    if not parts:
        parts = ["a model in use"]
    return f"waiting for room on host '{host}': {'; '.join(parts)}"


def invoke_generation(
    spec: Any,
    payload_text: str,
    *,
    plan_options: dict[str, Any],
    output_ports: dict[str, Any],
    work_dir: str | None = None,
) -> tuple[str, list[Any], Exception | None, dict[str, Any]]:
    """One generation, as ``_invoke_agent``'s 4-tuple."""
    transport = generation_transport(spec.transport) or ""
    if transport == HTTP_MEDIA_TRANSPORT:
        from wfpy._http_media_runtime import invoke

        return invoke(
            spec,
            payload_text,
            plan_options=plan_options,
            output_ports=output_ports,
            work_dir=work_dir,
        )
    from wfpy import _engines

    debug_meta: dict[str, Any] = {"transport": transport}
    instance = ""
    name = str(spec.model or "")
    host_name = ""
    outputs: list[dict[str, Any]] = []
    table: ModelTable | None = None
    revision: Any = None
    variant: Any = None
    progress: Progress | None = None
    loras: list[tuple[LoraTable, float]] = []
    to_get_it: list[str] = []
    try:
        payload = json.loads(payload_text)
        instance = str(plan_options.get("_wf_instance_path") or payload.get("instance") or "")
        actor_name = str(payload.get("instance") or instance.rsplit("/", 1)[-1])
        spec = in_names(spec, plan_options.get("_wf_input_ports") or {})
        options: dict[str, Any] = dict(spec.options or {})
        resolved = resolve(spec, plan_options)
        table = resolved.model
        name = table.name
        host_name = resolved.host.name
        input_ports = plan_options.get("_wf_input_ports") or {}
        engine = _engines.engine_of(table)
        ask = ask_of(instance, spec, input_ports, output_ports, engine)
        # Refused before the run already: a plan run without `run()` was not.
        unfit = _engines.misfits_of(table, ask)
        if unfit:
            raise UnfitForItsEngine("\n".join(_engines.lines(unfit)), unfit)
        loras = resolve_loras(options, plan_options.get("source_path"))
        medium, takes = ask.kind, _taken_by(engine, ask.kind)
        fire_count = int(plan_options.get("_wf_fire_count", 0) or 0)
        attempt = int(plan_options.get("_wf_attempt", 0) or 0)
        base = int(options.get("seed", 0))
        names = text_ports(input_ports, options, takes=takes)
        texts = _text_values(payload, names, input_ports)
        params = payload.get("parameters") or {}
        avoided = negative_inputs(options, names)
        prompt = render(prompt_template(spec), texts, params, append=True, leave_out=avoided)
        negative = options.get("negative_prompt")
        negative_text = render(str(negative), texts, params, append=False) if negative else None
        images = _image_paths(payload, given_roles(input_ports, options, takes=takes))
        out_dir = Path(str(plan_options.get("_wf_out_dir") or work_dir or ".")) / "generated"
        out_dir.mkdir(parents=True, exist_ok=True)
        seeds: dict[str, int] = {}
        for port, pd in output_ports.items():
            ext = _ext(pd)
            seed = firing_seed(base, instance, fire_count, attempt, port)
            seeds[port] = seed
            file = output_file(out_dir, actor_name, port, fire_count, f"__a{attempt}{ext}")
            path = file.resolve()
            outputs.append({"port": port, "path": str(path), "ext": ext, "seed": seed})
        revision = table.revision or options.get("revision")
        variant = table.variant or options.get("variant")
        # What the transport has used already, or the load: not the call's.
        used = ("seed", "roles", "negative_prompt", "revision", "variant", "loras")
        call_options = {k: v for k, v in options.items() if k not in used}
        debug_meta.update(
            engine=table.engine,
            model=_model_id(table),
            modelName=table.name,
            revision=revision,
            prompt=prompt,
            negativePrompt=negative_text,
            seeds=seeds,
            attempt=attempt,
            options=options,
        )

        from wfpy._engine_look import found_missing
        from wfpy._model_host_client import REGISTRY, ModelHostError, generate

        _refuse_what_is_held_back(table, loras, resolved.host)
        generations = plan_options.get("_wf_generations")
        progress = stages = Progress(
            instance, name, plan_options.get("_wf_event_publish"), generations
        )
        host, started = REGISTRY.host_for(
            resolved.host, generations, on_wait=lambda: stages.starting("host")
        )
        progress.quiet()
        debug_meta["host"] = {
            "name": host.spec.name,
            "python": host.spec.python,
            "device": host.spec.device,
            "pid": host.pid,
        }
        if started:
            say(
                f"[wfpy][agent] model host '{host.spec.name}' started "
                f"(python {host.python_version}, pid {host.pid})"
            )
        # A download needs one of three permissions: the table's, this run's,
        # or a `wfpy models pull` before the run (which leaves nothing to do).
        download = bool(table.download or plan_options.get("allow_model_download"))
        load = load_request(resolved, medium, revision, variant, download, [ask])
        key = str(load["key"])
        local = plan_options.get("_wf_local_models")
        if isinstance(local, LocalModels):
            # Once per host in the run, before its first load.
            timeout_s = float(spec.timeout_ms) / 1000.0
            local.say_once(host, generations, "[wfpy][agent]", timeout_s, progress)
        if loras:
            # The load makes sure each LoRA's file is in the host's cache, with
            # the permission to download it that a model has; the generation
            # loads it into the model, once, and runs with it at its weight.
            allowed = bool(plan_options.get("allow_model_download"))
            load["loras"] = [
                {
                    "name": lora.name,
                    "model": _lora_id(lora),
                    "revision": lora.revision,
                    "weightName": lora.weight_name,
                    **_download_said(
                        lora, resolved.host, bool(lora.download or allowed), within=table
                    ),
                }
                for lora, _ in loras
            ]
        request = {
            "op": "generate",
            "key": key,
            "label": instance,
            "name": table.name,
            "model": _model_id(table),
            "kind": medium,
            "prompt": prompt,
            "negativePrompt": negative_text,
            "options": call_options,
            "inputs": images,
            "outputs": outputs,
            "parameters": {"instance": instance, "fireCount": fire_count, "attempt": attempt},
        }
        if table.runs_on is not None:
            debug_meta["engineVersion"] = table.runs_on.data["version"]
        if loras:
            request["loras"] = [
                {
                    "name": lora.name,
                    "model": _lora_id(lora),
                    "revision": lora.revision,
                    "weightName": lora.weight_name,
                    "weight": weight,
                }
                for lora, weight in loras
            ]

        def on_event(event: dict[str, Any]) -> None:
            kind = event.get("event")
            if kind == "waiting" and event.get("for") == "room":
                say(f"[wfpy][agent] {instance} {_room_line(event, host.spec.name)}")
            elif kind == "waiting":
                holder = event.get("holder")
                held = f"{holder} is generating" if holder else "another generation holds it"
                if event.get("for") == "model":
                    what = f"model {name}"
                else:
                    what = f"the device of host '{host.spec.name}'"
                say(f"[wfpy][agent] {instance} waiting for {what} ({held})")
            stages.event(event)

        timeout_s = float(spec.timeout_ms) / 1000.0
        said = _DownloadLines(
            f"[wfpy][agent] {instance}", table, host.spec.name, {t.name: t for t, _ in loras}
        )

        def on_load_event(event: dict[str, Any]) -> None:
            if event.get("joined") and event.get("event") != "loading":
                return  # the download of another agent's load, which says it
            said.event(event)
            if event.get("event") == "waiting" and event.get("for") == "room":
                say(f"[wfpy][agent] {instance} {_room_line(event, host.spec.name)}")
            # Each stage of a load is said in the stream too: a firing that
            # waits for another model's generation is not one that hangs.
            stages.load_event(event)

        def on_loaded(loaded: dict[str, Any]) -> None:
            stages.loaded(loaded)
            for out in loaded.get("leftOut") or []:
                say(f"[wfpy][agent] {instance}: {_left_out(out, name)}")
            for ended in loaded.get("endedEmpty") or []:
                say(f"[wfpy][agent] {instance}: {_ended_empty(ended, name)}")
            links = str(loaded.get("linksIn") or "")
            # Once a run: each of its models loaded there would say it.
            if links and (generations is None or generations.is_first("linksIn", links)):
                say(f"[wfpy][agent] {instance}: {_links_said(links)}")
            for made in loaded.get("madeRoom") or []:
                say(f"[wfpy][agent] {instance}: {_made_room(made, name)}")
            start_ms = int(loaded.get("startMs") or 0)
            if start_ms >= 1000:
                # Its own time, not the load's: its libraries are imported.
                say(
                    f"[wfpy][agent] {instance}: started the process of {name} in "
                    f"{_seconds(start_ms)}"
                )
            load_ms = int(loaded.get("loadMs") or 0)
            if load_ms:
                took = _seconds(load_ms)
                details = _load_details(loaded)
                again = loaded.get("reload")
                if isinstance(again, dict):
                    if isinstance(local, LocalModels):
                        local.note_reload(host.spec.name, load_ms)
                    say(
                        f"[wfpy][agent] {instance}: loaded {name} again in {took}{details}; "
                        f"it had been released {again.get('why')}, {again.get('agoS')} s before"
                    )
                else:
                    say(f"[wfpy][agent] {instance}: loaded {name} in {took}{details}")
                for note in loaded.get("notes") or []:
                    say(f"[wfpy][agent] {instance}: {note}")

        def on_released(said: str, times: int) -> None:
            # Another firing's error released the model this one waited for.
            again = "again" if times == 1 else f"again ({times} times)"
            say(f"[wfpy][agent] {instance}: {said}; loading it {again}")

        try:
            loaded, reply = generate(
                host,
                load,
                request,
                timeout_s=timeout_s,
                on_event=on_event,
                on_loaded=on_loaded,
                generations=generations,
                on_load_event=on_load_event,
                on_released=on_released,
            )
        except ModelHostError as exc:
            to_get_it = found_missing(exc, resolved, load, [lora for lora, _ in loras])
            raise
        finally:
            said.close()
        # The lines of what it made take the place of the line of its steps.
        progress.close()
        load_ms = int(loaded.get("loadMs") or 0)
        # A LoRA loaded by this firing, before what the firing made: its load
        # is its own time, not the call's.
        adapters = list(reply.get("adaptersLoaded") or [])
        for adapter in adapters:
            say(
                f"[wfpy][agent] {instance}: loaded LoRA {adapter.get('name')} into {name} in "
                f"{_seconds(adapter.get('loadMs'))} ({int(adapter.get('weightsMb') or 0):,} MB)"
            )
        written = {str(item["port"]): item for item in reply.get("outputs") or []}
        facts = reply.get("record") or {}  # what its engine says of it
        for port in output_ports:
            item = written.get(port) or {}
            frames = ""
            if medium == "video":
                frames = _video_figures(item, facts.get("framesAsked"), facts.get("framesRule"))
            # A video's each port is a call of its own, with its own time.
            took = item.get("ms", reply.get("inferenceMs", 0))
            if medium == "audio":
                made = _sound_figures(item)
            else:
                size = f"{item['width']}x{item['height']}" if _has(item, "width", "height") else ""
                made = f"{size}{frames}".removeprefix(", ")
            # The file's size, of an engine that did not say what it wrote.
            made = made or _size(item.get("sizeBytes"))
            say(
                f"[wfpy][agent] {instance} generated {port}: {made}, seed {seeds[port]}, "
                f"{_seconds(took)} (waited {_seconds(reply.get('waitMs'))})"
            )
        debug_meta.update(
            loadMs=load_ms,
            waitMs=reply.get("waitMs"),
            inferenceMs=reply.get("inferenceMs"),
            steps=reply.get("steps"),
            outputs=[
                _with_its_length(item) if medium == "video" else item for item in written.values()
            ],
        )
        for field in (
            "pipeline", "weightsMb", "device", "dtype", "dtypeParts", "offload", "packages"
        ):
            if field in loaded:
                debug_meta[field] = loaded[field]
        # What an engine of a folder says for the record (``job.record``), under
        # a name of its own or one of those above, never over what wfpy says.
        for said_of in (loaded.get("record") or {}, facts):
            for field, value in said_of.items():
                if field in RUNNERS_FACTS:
                    field = f"engine{field[:1].upper()}{field[1:]}"
                debug_meta.setdefault(str(field), value)
        if "peakMb" in reply:
            debug_meta["peakMb"] = reply["peakMb"]
        for note in reply.get("notes") or []:
            say(f"[wfpy][agent] {instance}: {note}")
        for note in reply.get("notesOnce") or []:
            if not isinstance(local, LocalModels) or local.first_time(instance, note):
                say(f"[wfpy][agent] {instance}: {note}")
        if adapters:
            debug_meta["adaptersLoaded"] = adapters
        if loras:
            debug_meta["loras"] = reply.get("loras") or [
                {"name": lora.name, "weight": weight} for lora, weight in loras
            ]
        past = reply.get("overBudget")
        if isinstance(past, dict):
            say(f"[wfpy][agent] {instance}: {_over_budget(past, host.spec, name)}")
        after = reply.get("releasedAfter")
        if isinstance(after, dict):
            now = f"; {after['memoryNow']}" if after.get("memoryNow") else ""
            say(
                f"[wfpy][agent] {instance}: released {name} after its firing "
                f"({resolved.residency_said()}){now}"
            )
            debug_meta["releasedAfter"] = after
        response = {"outputs": {port: str(written[port]["path"]) for port in written}}
        return json.dumps(response), [], None, debug_meta
    except Exception as exc:  # noqa: BLE001 - the 4-tuple carries it
        # A generation that failed, was cancelled or was killed leaves no file,
        # whole or in part, in the run's folders: by now its host has ended it,
        # or is dead.
        _remove_outputs(outputs)
        # An engine that looks for its files itself says what is not here, and
        # what to do; wfpy's own fake one, told to fail so, plays a model of
        # the hub.
        ours = table is not None and (
            table.runs_on is None or table.runs_on.name == "fake" or table.runs_on.fetches()
        )
        source = plan_options.get("source_path")
        fetch_to = resolved.host if ours else None
        error = _with_context(
            exc, instance, table, revision, loras, host_name, source, fetch_to, name, to_get_it,
            variant,
        )  # fmt: skip
        return "", [], error, debug_meta
    except BaseException:
        # An interrupt raised in this thread (a program that fires an agent on
        # its main thread): the generation was ended as above, and the
        # interrupt goes on to the run.
        _remove_outputs(outputs)
        raise
    finally:
        if progress is not None:
            progress.closed = True  # an interrupt may keep this from `close`
            progress.close()


#: What the runner reads of an agent's reply by these names (a chat model's
#: tokens, its session): a fact that an engine records under one of them is
#: kept as ``engineUsage`` and so on.
RUNNERS_FACTS = frozenset((
    "agentSession", "error", "opencodeSessionID", "outputs", "replyEnd", "replyTimeMs", "requests",
    "responseNormalized", "thinking", "usage",
))  # fmt: skip


def _remove_outputs(outputs: list[dict[str, Any]]) -> None:
    """Remove what a generation that was not delivered left at its outputs'
    paths: each file, the hidden file an engine of a folder writes in its
    place (`_model_host.engine_part`), and the hidden parts a sound is
    written through (`_model_host.sound_parts`), which a worker killed while
    it wrote them leaves (its ffmpeg, on Linux, is killed with it). The names
    are wfpy's and in the run's folder; what an engine left there may be a
    folder."""
    from wfpy._model_host import _remove_whatever, engine_part, sound_parts

    for output in outputs:
        path = str(output["path"])
        part = engine_part(path)
        for each in (path, *sound_parts(path), part, *sound_parts(part)):
            _remove_whatever(each)


def parse_reply(response_text: str, output_ports: dict[str, Any]) -> dict[str, str]:
    """The file of each output port, from a generation transport's reply.

    Strict where a conversing agent's reply is read leniently: the transport
    wrote the reply, so one that is not ``{"outputs": {port: path}}`` with a
    file for every port is a fault, and no text of it may reach a port."""
    reply = json.loads(response_text)
    outputs = reply.get("outputs") if isinstance(reply, dict) else None
    if not isinstance(outputs, dict):
        raise ValueError('a generation reply must be {"outputs": {port: path}}')
    files: dict[str, str] = {}
    for port in output_ports:
        path = outputs.get(port)
        if not isinstance(path, str) or not Path(path).is_file():
            raise ValueError(f"the generation reply has no file for output {port!r}")
        files[port] = path
    return files


def cancelled_by_an_interrupt(error: BaseException) -> bool:
    """Whether a generation agent's firing ended because its run's interrupt
    cancelled it: a local generation's ``ModelHostInterrupted``, or an
    ``http-media`` request's ``Interrupted`` kept as the error's cause."""
    from wfpy._model_host_client import ModelHostInterrupted

    if isinstance(error, ModelHostInterrupted):
        return True
    cause = error.__cause__
    return (
        cause is not None
        and type(cause).__module__ == "wfpy._http_media_client"
        and type(cause).__name__ == "Interrupted"
    )


def _host_before(text: str, host: str) -> tuple[str, str] | None:
    """What a message has before its reason of the host it is of: ``host 'x': ``,
    or ``host 'x' (<its interpreter>): ``, whose path may hold parentheses. The
    interpreter, in its parentheses after a space, and what comes after."""
    named = f"host '{host}'"
    if not text.startswith(named):
        return None
    end = len(named)
    if text.startswith(" (", end):
        depth = 0
        for end in range(end + 1, len(text)):
            depth += {"(": 1, ")": -1}.get(text[end], 0)
            if depth == 0:
                break
        end += 1
    if not text.startswith(": ", end):
        return None
    return text[len(named) : end], text[end + 2 :]


def _reason_first(
    text: str,
    instance: str,
    table: ModelTable,
    revision: Any,
    loras: list[tuple[LoraTable, float]],
    host: str,
    released: bool,
) -> FailedGeneration:
    """A host's error with its reason first (`FailedGeneration.line`): what
    the message has before its reason (the engine's failure, the repository
    of the model or of a LoRA, the host with its interpreter) is taken from
    it here, and said behind it."""
    from wfpy._model_host import _lora_label, _model_label

    reason, interpreter, model_label = text.strip(), "", ""
    model = {"name": table.name, "id": _model_id(table), "revision": revision or None}
    its_label = _model_label({"model": _model_id(table), "revision": revision})
    failed = f"the engine '{table.engine}' failed: "
    while True:
        of_host = _host_before(reason, host)
        if of_host is not None:
            interpreter += of_host[0]
            reason = of_host[1]
        elif reason.startswith(f"{its_label}: "):
            model_label = its_label if its_label != table.name else ""
            reason = reason[len(its_label) + 2 :]
        elif reason.startswith(failed):
            reason = reason[len(failed) :]
        else:
            break
    lora, lora_label = None, ""
    for each, _ in loras:
        its_label = _lora_label(
            {"model": _lora_id(each), "revision": each.revision, "weightName": each.weight_name}
        )
        if reason.startswith(f"{its_label}: "):
            lora, lora_label = {"name": each.name, "id": _lora_id(each)}, its_label
            reason = reason[len(its_label) + 2 :]
            break
    return FailedGeneration(
        instance=instance,
        said=reason,
        engine=table.engine,
        model=model,
        host=host,
        lora=lora,
        model_label=model_label,
        lora_label=lora_label,
        interpreter=interpreter,
        released=released,
    )


def _words_of(exc: Exception) -> str | InParts:
    """What an error that no host said says went wrong: wfpy's own sentence,
    in its parts where it has them, or the type and the text of any other."""
    if isinstance(exc, UnfitForItsEngine) and exc.unfit:
        return in_parts(exc.unfit)
    if isinstance(exc, Told):
        return _parts_of(exc)
    if isinstance(exc, SettingRefused):
        # The file that a setting is in, behind what is wrong with it.
        folder, file, wrong = str(exc).partition("connectors.toml: ")
        if file and os.path.isabs(folder) and "\n" not in wrong:
            wrong += "" if wrong.endswith(".") else "."
            return f"{wrong} The file is {folder}connectors.toml"
    if type(exc) in (ValueError, RuntimeError) or isinstance(
        exc, (InputRefused, SettingRefused, UnfitForItsEngine)
    ):
        return str(exc) or type(exc).__name__
    from wfpy._model_host import _error_words

    return _error_words(exc)


def _parts_of(told: Told) -> InParts:
    """A refusal in plain words as a failure says it, after the agent's name."""
    reason = told.reason
    if reason.startswith(("The ", "There ")):
        reason = reason[:1].lower() + reason[1:]
    asked = {"fix": told.fix, "command": told.command, "detail": told.detail}
    return in_parts([{"reason": reason, **asked}])


def _table_named(name: str, source: Any) -> ModelTable | None:
    """The table of a model whose firing failed before it was resolved."""
    from wfpy import connectors

    try:
        return connectors.load_models(source).get(name)
    except Exception:  # noqa: BLE001 - a connectors file refused: the failure itself, perhaps
        return None


def failed_firing(
    exc: Exception,
    instance: str,
    name: str,
    table: ModelTable | None = None,
    revision: Any = None,
    host: str = "",
    source: Any = None,
) -> Exception:
    """The failure of a generation agent's firing that no model host said,
    with the agent in its line and the fields that a host's failure has:
    wfpy's own refusal (an input, a setting, an option), or a fault. ``name``
    is the agent's ``model=``, all that is known of its model before its table
    is found."""
    table = table or _table_named(name, source)
    model = {"name": name, "id": name, "revision": revision or None}
    if table is not None:
        model.update(name=table.name, id=_model_id(table), revision=revision or table.revision)
    lora = getattr(exc, "lora", None) if isinstance(exc, UnknownLora) else None
    failure = FailedGeneration(
        instance=instance,
        said=_words_of(exc),
        engine=table.engine if table is not None else None,
        model=model,
        host=host or (table.host if table is not None and table.engine != "http" else None),
        code=getattr(type(exc), "code", None)
        if isinstance(exc, (InputRefused, UnknownLora, UnfitForItsEngine))
        else None,
        lora={"name": lora, "id": lora} if lora else None,
        says_which=False,
    )
    return saying(exc, failure)


def _with_context(
    exc: Exception,
    instance: str,
    table: ModelTable | None,
    revision: Any,
    loras: list[tuple[LoraTable, float]],
    host: str,
    source: Any = None,
    fetch_to: Any = None,
    name: str = "",
    to_get_it: list[str] | None = None,
    variant: Any = None,
) -> Exception:
    """The same error, in the words a person reads and in the fields an
    editor reads: both of one `FailedGeneration`, which the error keeps as
    ``failure``. ``fetch_to``: the host whose cache a model or a LoRA that is
    not on this machine goes into, where it is wfpy's to fetch: the ways to
    have it fetched are said. ``to_get_it``: what to do where it is its engine's.
    ``name`` is the agent's ``model=``."""
    from wfpy._model_host_client import (
        ModelHostDied,
        ModelHostError,
        ModelHostInterrupted,
        ModelHostStartError,
        ModelHostTimeout,
    )

    hosts = (ModelHostTimeout, ModelHostDied, ModelHostStartError, ModelHostInterrupted)
    if table is None or not isinstance(exc, (ModelHostError, *hosts)):
        return failed_firing(exc, instance, name, table, revision, host, source)
    if not isinstance(exc, ModelHostError):
        failure = _reason_first(str(exc), instance, table, revision, loras, host, False)
        failure = dataclasses.replace(failure, parts=getattr(exc, "parts", {}))
        error: Exception = type(exc)(failure.line())
    else:
        failure = _reason_first(str(exc), instance, table, revision, loras, host, exc.released)
        failure = dataclasses.replace(
            failure, code=exc.code, engine_code=exc.engine_code, parts=exc.parts
        )
        fields = failure.fields()
        python = fields.get("python") or {}
        of_a_file = fields.get("case") in ("engine-code", "wfpy-file")
        its_own = python.get("path") and not of_a_file
        if its_own and python["path"] not in f"{failure.said}{failure.interpreter}":
            # What is missing is that Python's, and no command names it.
            its = f" ({python['path']}, Python {python.get('version')})"
            failure = dataclasses.replace(failure, interpreter=its)
        if exc.lora:
            ids = {lora.name: _lora_id(lora) for lora, _ in loras}
            lora = {"name": exc.lora, "id": ids.get(exc.lora, exc.lora)}
            failure = dataclasses.replace(failure, lora=lora)
        if to_get_it:
            why = {"reason": f"{str(failure.said).removesuffix('.')}.", "fix": "\n".join(to_get_it)}
            failure = dataclasses.replace(failure, said=in_parts([why]))
        elif fetch_to is not None and exc.code == "not-cached":
            said, more = (
                _lora_not_cached(exc, exc.lora, fetch_to, source, table)
                if exc.lora
                else _not_cached(exc, table, revision, variant, fetch_to, source)
            )
            failure = dataclasses.replace(failure, said=said, parts=more, says_which=False)
        error = ModelHostError(
            exc.code, failure.line(), lora=exc.lora, where=exc.where, released=exc.released,
            engine_code=exc.engine_code, parts=exc.parts,
        )  # fmt: skip
    error.failure = failure  # type: ignore[attr-defined]
    error.__cause__ = exc
    return error


# ── Downloads: what a run says of them, and `wfpy models` ─────────────────

#: What a progress line's figure is where the hub could not say what it
#: would fetch (a huggingface_hub without ``dry_run``): the bytes of the
#: repository's files on disk (``_model_host._blob_bytes``). The hub's Xet
#: downloader (``hf_xet``) holds a file in memory and writes it when it is
#: whole, so the figure can stay near 0 for minutes and then jump; said
#: once, on the first such line.
ON_DISK_NOTE = (
    "the figures are the bytes on disk, and the hub's downloader can hold a file "
    "in memory until it is whole"
)
_BARE_KEY = re.compile(r"[A-Za-z0-9_-]+")


def _megabytes(count: Any) -> str:
    return f"{int(count or 0) / (1024 * 1024):,.0f} MB"


def _size(count: Any) -> str:
    """A size as a person reads it (`_model_host.size_said`)."""
    from wfpy._model_host import size_said

    return size_said(int(count or 0))


def _speed(per_second: Any) -> str:
    per_second = float(per_second or 0)
    if per_second >= 1024**2:
        return f"{per_second / 1024**2:,.1f} MB/s"
    return f"{per_second / 1024:,.0f} KB/s"


def _duration(seconds: Any) -> str:
    seconds = int(round(float(seconds or 0)))
    if seconds < 60:
        return f"{seconds} s"
    if seconds < 3600:
        return f"{seconds // 60} min {seconds % 60:02d} s"
    return f"{seconds // 3600} h {seconds % 3600 // 60:02d} min"


def download_plan_said(event: dict[str, Any], listed: bool = False) -> str:
    """What a download will fetch, said once the hub has answered: its
    files and their size, those in the cache already, what is left. A size
    the hub did not give is said, and no total is made up for it."""
    if event.get("engine"):
        return _engines_plan_said(event)
    files, total = int(event.get("filesTotal") or 0), int(event.get("bytesTotal") or 0)
    unknown = int(event.get("sizesUnknown") or 0)
    said = f"{files} {'file' if listed and files == 1 else 'files'}, {_size(total)}"
    if unknown:
        said = (
            f"{files} files, {unknown} of them of a size the hub does not give; "
            f"{_size(total)} for the others"
        )
    cached = int(event.get("filesCached") or 0)
    if cached:
        said += f"; {cached} of them, {_size(event.get('bytesCached'))}, in the cache already"
    said += _kept_said(event)
    left = max(0, total - int(event.get("bytesCached") or 0) - int(event.get("bytesKept") or 0))
    return said + f"; {'at least ' if unknown else ''}{_size(left)} to fetch"


def _kept_said(event: dict[str, Any]) -> str:
    """What a download goes on from, behind what else its first line says."""
    kept, partials = int(event.get("bytesKept") or 0), int(event.get("partialsKept") or 0)
    if not kept:
        return ""
    of = f" of {partials} file{'s' if partials != 1 else ''} in flight" if partials else ""
    return f"; {_size(kept)}{of} kept from the last download"


def _engines_plan_said(event: dict[str, Any]) -> str:
    """What an engine that downloads itself says it will fetch: as much of it
    as it knows."""
    files, here = event.get("filesTotal"), int(event.get("bytesCached") or 0)
    said = [] if files is None else [f"{files} file{'' if files == 1 else 's'}"]
    if not event.get("sizesUnknown"):
        said.append(_size(event.get("bytesTotal")))
    said = [", ".join(said) or "the engine does not say how much"]
    if here:
        said.append(f"{_size(here)} here already")
    return "; ".join(said) + _kept_said(event)


def _engines_progress_said(event: dict[str, Any]) -> str:
    """How far a download is that an engine makes itself, by what it says."""
    done, files = int(event.get("bytesDone") or 0), event.get("filesTotal")
    said = []
    if event.get("bytesTotal") is None:
        said.append(f"{_duration(event.get('seconds'))}, and the engine has not said how far it is")
    elif not event.get("sizesUnknown"):
        said.append(f"{_size(done)} of {_size(event['bytesTotal'])}")
        if event.get("percent") is not None:
            said[0] += f" ({float(event['percent']):.1f}%)"
    elif done:
        said.append(_size(done))
    if files is not None:
        said.append(f"{event.get('filesDone')} of {files} file{'' if files == 1 else 's'}")
    elif event.get("filesDone"):
        said.append(f"{event['filesDone']} file{'' if event['filesDone'] == 1 else 's'}")
    if event.get("bytesPerSecond"):
        said.append(_speed(event["bytesPerSecond"]))
    if event.get("secondsLeft") is not None:
        said.append(f"{_duration(event['secondsLeft'])} left")
    whole = ", ".join(said) or f"{_duration(event.get('seconds'))} so far"
    checking = event.get("checking")
    return whole + (_checking_said(checking) if isinstance(checking, dict) else "")


def _checking_said(checking: dict[str, Any]) -> str:
    """A file continued from the last download, read whole for its hash before
    it is used: no byte arrives meanwhile."""
    return f"; checking {checking.get('name')} against its hash: {_read_said(checking)}"


def _read_said(checking: dict[str, Any]) -> str:
    return f"{_size(checking.get('bytesChecked'))} of {_size(checking.get('bytes'))}"


def download_progress_said(event: dict[str, Any]) -> str:
    """How far a download is: done of the total, the percentage, the files,
    the speed over the last seconds and the time left, each where known;
    the bytes on disk where the hub could not say what it would fetch."""
    if event.get("engine"):
        return _engines_progress_said(event)
    if event.get("filesTotal") is None:
        return f"{_megabytes(event.get('bytes'))} on disk so far, in {event.get('seconds')} s"
    said = f"{_size(event.get('bytesDone'))} of {_size(event.get('bytesTotal'))}"
    if event.get("percent") is not None:
        said += f" ({float(event['percent']):.1f}%)"
    said += f", {event.get('filesDone')} of {event.get('filesTotal')} files"
    if event.get("bytesPerSecond") is not None:
        said += f", {_speed(event['bytesPerSecond'])}"
    if event.get("secondsLeft") is not None:
        said += f", {_duration(event['secondsLeft'])} left"
    checking, waiting = event.get("checking"), event.get("waiting")
    if isinstance(checking, dict):
        said += (
            f"; another wfpy is checking {waiting} ({_read_said(checking)}), and this one waits "
            "for it"
            if waiting
            else _checking_said(checking)
        )
    if event.get("saving"):
        said += f"; the disk is writing {event['saving']}"
    if waiting and not isinstance(checking, dict):
        said += f"; another wfpy is downloading {waiting}, and this one waits for it"
    return said


def download_end_said(event: dict[str, Any]) -> str:
    """A download's end: what it fetched, in how long, and its mean speed,
    without what an earlier download had kept of its files (``bytesKept``)."""
    if event.get("engine") and not event.get("bytesDone"):
        return f"done in {_duration(event.get('seconds'))}"  # it said no bytes
    if event.get("bytesTotal") is None:
        return f"{_megabytes(event.get('bytes'))} in {event.get('seconds')} s"
    done, cached, kept = (
        int(event.get(key) or 0) for key in ("bytesDone", "bytesCached", "bytesKept")
    )
    fetched = max(0, done - cached - kept)
    said = f"{_size(fetched)} in {_duration(event.get('seconds'))}"
    if event.get("bytesPerSecond"):
        said += f", {_speed(event['bytesPerSecond'])} on average"
    if event.get("filesCached") and not event.get("engine"):
        said += f"; {_size(event.get('bytesDone'))} in the cache in all"
    return said


class _DownloadLines:
    """The lines a download writes: one before it starts, naming the model
    and the host, one with what it will fetch once the hub has said, how far
    it is (one line rewritten in place at each event where the terminal has
    one, in turn with the run's others, `_stdio_runtime.status_line`; else a
    line every ``PROGRESS_LINE_S``), and one at its end. A run's lines
    (``prefix`` its agent's) name the model on each; ``wfpy models pull``'s
    (no prefix) are indented under the first. ``in_place`` False: never a line
    rewritten in place, for lines that do not go to stdout."""

    def __init__(
        self,
        prefix: str,
        table: ModelTable | LoraTable,
        host: str,
        loras: dict[str, LoraTable] | None = None,
        *,
        lora: bool = False,
        say_line: Any = None,
        in_place: bool = True,
    ) -> None:
        self.prefix = prefix
        self.may_rewrite = in_place
        self.table = table
        self.host = host
        self.loras = loras or {}
        self.lora = lora
        self.say = say_line or say
        self.began: str | None = None
        self.planned: str | None = None
        self.noted = False
        self.restarts = 0
        self.last = 0.0
        self.closed = False

    def close(self) -> None:
        """No more of it, whether it ended or not: its words are taken from
        the terminal's line, and its turn goes to the next."""
        self.closed = True
        remove_status_line(self)

    def _lead(self, verb: str, named: str) -> str:
        return f"{self.prefix}: {verb} {named}: " if self.prefix else "  "

    def event(self, event: dict[str, Any]) -> None:
        """A download's event: of the model, or of the LoRA its ``lora``
        names, whose download comes after the model's. A dry look's
        (``dryRun``) fetches nothing and is not said."""
        if event.get("dryRun"):
            return
        kind = event.get("event")
        lora = self.loras.get(str(event.get("lora"))) if event.get("lora") else None
        named = lora.name if lora is not None else self.table.name
        of_a_lora = lora is not None or self.lora
        listed = not of_a_lora and bool(listed_files(self.table))  # type: ignore[arg-type]
        its_own = bool(event.get("engine"))
        if event.get("checkOnly"):
            self._checking(event, named)
            return
        if kind == "downloading" and "cache" in event and self.began != named:
            self.began = named
            self.planned = None
            self.noted = False
            self.last = time.monotonic()
            at = event.get("revision")
            if of_a_lora:
                what = f"LoRA {describe_lora(lora or self.table, at)}"  # type: ignore[arg-type]
            elif self.prefix:
                what = f"model {describe_model(self.table, at)}"  # type: ignore[arg-type]
            else:
                what = describe_model(self.table, at)  # type: ignore[arg-type]
            lead = f"{self.prefix}: " if self.prefix else ""
            into = f"the Hugging Face cache of host '{self.host}' ({event.get('cache')})"
            if listed or its_own:
                into = str(event.get("cache") or "")
            into = f" into {into}" if into else ""
            self.say(f"{lead}downloading {what}{into}")
        elif (
            kind == "downloading"
            and event.get("bytesTotal" if its_own else "filesTotal") is not None
            and (self.planned != named)
        ):
            self.planned = named
            self.say(f"{self._lead('downloading', named)}{download_plan_said(event, listed)}")
        elif kind == "downloading" and len(event.get("restarted") or []) > self.restarts:
            self._say_restarts(event, self._lead("downloading", named))
        elif kind == "downloading":
            said = download_progress_said(event)
            if event.get("filesTotal") is None and not self.noted and not its_own:
                self.noted = True
                said += f"; {ON_DISK_NOTE}"
            if self.closed:
                pass  # an event that was on its way as its firing ended
            elif status_line(
                f"downloading {named}: {said}" if self.prefix else f"  {said}",
                self,
                lead=f"{self.prefix}: " if self.prefix else "",
            ):
                pass
            elif time.monotonic() - self.last >= PROGRESS_LINE_S:
                self.last = time.monotonic()
                self.say(f"{self._lead('downloading', named)}{said}")
        elif kind == "downloaded":
            remove_status_line(self)
            # A restart after the last progress event (a fast download has
            # none after it) is said before the end.
            self._say_restarts(event, self._lead("downloading", named))
            self.say(f"{self._lead('downloaded', named)}{download_end_said(event)}")
            if event.get("left"):
                from wfpy._model_host import left_said

                lead = f"{self.prefix}: " if self.prefix else "  "
                self.say(f"{lead}{left_said(event)}")

    def _checking(self, event: dict[str, Any], named: str) -> None:
        """An event of a check of files placed by hand, which downloads
        nothing (``checkOnly``). Its lines name the model or the agent once."""
        lead = f"{self.prefix}: " if self.prefix else "  "
        if event.get("cache") is not None:
            self.last, self.restarts = time.monotonic(), 0
            again = "wfpy does this once"
            if event.get("notesIn"):
                again = (
                    "wfpy cannot write in that folder, so it keeps its notes in "
                    f"{event['notesIn']}"
                )
            elif event.get("notKept"):
                again = (
                    "wfpy can write neither in that folder nor in your own cache folder, so "
                    "every run checks them again"
                )
            self.say(
                f"{self.prefix or named}: checking {_size(event.get('bytesToCheck'))} of files "
                f"placed by hand, in {os.path.join(str(event['cache']), 'files')}. {again}"
            )
            return
        self._say_restarts(event, lead)
        if event.get("event") == "downloaded":
            remove_status_line(self)
            self.say(
                f"{lead}checked {_size(event.get('bytesChecked'))} "
                f"in {_duration(event.get('seconds'))}"
            )
            # A download of what was not right has lines of its own.
            self.restarts = 0
            return
        if event.get("bytesToCheck") is None:
            return
        read, total = int(event.get("bytesChecked") or 0), int(event["bytesToCheck"])
        said = f"{_size(read)} of {_size(total)} checked"
        if total:
            said += f" ({min(99.9, int(1000 * read / total) / 10):.1f}%)"
        if event.get("waiting"):
            does = "checking" if event.get("checking") else "downloading"
            said += f"; another wfpy is {does} {event['waiting']}, and this one waits for it"
        if self.closed or (self.may_rewrite and status_line(said, self, lead=lead)):
            return
        if time.monotonic() - self.last >= PROGRESS_LINE_S:
            self.last = time.monotonic()
            self.say(f"{lead}{said}")

    def _say_restarts(self, event: dict[str, Any], lead: str) -> None:
        """Each file that could not go on and was fetched from its start,
        said once."""
        for restart in (event.get("restarted") or [])[self.restarts :]:
            self.say(f"{lead}{restart.get('name')}: {restart.get('why')}")
        self.restarts = max(self.restarts, len(event.get("restarted") or []))


def _sound_figures(item: dict[str, Any]) -> str:
    """What a sound's line says of it: its length, rate and channels, those
    of them the reply gives (``seconds``, ``sampleRate``, ``channels``)."""
    said: list[str] = []
    if _has(item, "seconds"):
        seconds = float(item["seconds"])
        # Two decimals, but for a sound shorter than they can say.
        said.append(f"{round(seconds, 2) or seconds:g} s")
    if _has(item, "sampleRate"):
        said.append(f"{item['sampleRate']} Hz")
    if _has(item, "channels"):
        channels = int(item["channels"])
        said.append({1: "mono", 2: "stereo"}.get(channels, f"{channels} channels"))
    return ", ".join(said)


def _has(item: dict[str, Any], *facts: str) -> bool:
    """Whether an output's engine, or wfpy, said each of these ``facts``."""
    return all(item.get(fact) is not None for fact in facts)


def _with_its_length(item: dict[str, Any]) -> dict[str, Any]:
    """A video's facts with its length in ``seconds``, so that a reader of
    the run's events tells it from a picture: as its engine said it, else of
    the frames it made and their rate, where it said both."""
    frames = item.get("framesMade", item.get("frames"))
    rate = item.get("fileFps", item.get("fps"))
    if "seconds" in item or not frames or not rate:
        return item
    return {**item, "seconds": round(frames / rate, 3)}


def _video_figures(item: dict[str, Any], asked: Any, rule: Any) -> str:
    """The figures of a video on its run line, as its file holds them: the
    frames (a GIF's read back, which Pillow merges where two that follow are
    equal), the rate (a GIF's from its frame time in hundredths of a second,
    and wfpy's own default said as such), and a count asked that the
    pipeline changed, with the rule where one holds for every count."""
    if item.get("frames") is None:
        # An engine that said no count: its length, where it said that.
        return f", {item['seconds']:g} s" if item.get("seconds") else ""
    said = f", {item.get('frames')} frames"
    made = item.get("framesMade", item.get("frames"))
    if made != item.get("frames"):
        said += f" in the file ({made} made; a GIF merges a frame equal to the one before it)"
    if item.get("fileFps"):
        said += (
            f" at {item['fileFps']} fps ({item.get('fps')} asked; a GIF holds a frame's time in "
            "hundredths of a second)"
        )
    elif item.get("fps"):
        said += f" at {item.get('fps')} fps"
    if item.get("fpsFrom") == "wfpy":
        said += (
            " (wfpy's default rate: the model's card names the rate it was made for; set "
            "options['fps'])"
        )
    if asked is not None and made != asked:
        # A count the model does not make is changed by its pipeline: said,
        # never silent.
        said += f" (asked for {asked}{'; ' + rule if rule else ''})"
    return said


def _over_budget(past: dict[str, Any], spec: Any, model: str) -> str:
    """The line of a generation that took its host past its memory budget:
    the host's message, with the file that set the setting."""
    setting = str(past.get("setting") or "")
    source = spec.source(setting) if setting in ("memory_mb", "headroom_mb") else ""
    return (
        f"the generation with model '{model}' took host '{spec.name}' past its memory budget "
        f"({setting}{source}): {past.get('message')}. It generated; a larger generation, or "
        "another model loaded beside it, may run out of the device's memory"
    )


def _made_room(made: dict[str, Any], name: str) -> str:
    """A model a load released to make room, as the run says it."""
    figures = f"{int(made.get('weightsMb') or 0):,} MB of weights"
    if made.get("callMb") is not None:
        figures += f", {int(made['callMb']):,} MB more at its largest generation"
    now = f"; {made['memoryNow']}" if made.get("memoryNow") else ""
    return (
        f"released {made.get('name')} to make room for {name} ({figures}; idle "
        f"{made.get('idleS')} s){now}"
    )


def _left_out(out: dict[str, Any], name: str) -> str:
    """A model process the room of a load read the device without, as the
    run says it."""
    return (
        f"the process of {out.get('name')} (pid {out.get('pid')}) did not say what it holds "
        f"of the device within {out.get('boundS')} s: the room for {name} was read without "
        "it, which only makes the room smaller"
    )


def _ended_empty(ended: dict[str, Any], name: str) -> str:
    """An empty model process a load ended to make room, as the run says it."""
    if ended.get("device") == "mps":
        # No context on a Mac: what the Metal driver had allocated for it.
        held = "of the Mac's memory (mps): what PyTorch kept in it"
    else:
        held = "of the device: its CUDA context and what PyTorch kept in it"
    return (
        f"ended the process of {ended.get('name')}, which held no model, to make room for "
        f"{name} ({int(ended.get('heldMb') or 0):,} MB {held}; idle {ended.get('idleS')} s)"
    )


def _load_details(loaded: dict[str, Any]) -> str:
    """What a load reply says of the model beyond its time: its pipeline, its
    dtype and device, and the first two of the packages its engine names."""
    details = []
    loaded = {**(loaded.get("record") or {}), **loaded}
    if loaded.get("pipeline"):
        details.append(str(loaded["pipeline"]))
    if loaded.get("device"):
        offload, parts = loaded.get("offload"), loaded.get("dtypeParts")
        dtypes = str(loaded.get("dtype") or "")
        if isinstance(parts, dict):
            dtypes += "".join(f", {part} at {dtype}" for part, dtype in sorted(parts.items()))
        placed = f"{dtypes} on {loaded['device']}".strip()
        details.append(placed + (f", offload {offload}" if offload not in (None, "none") else ""))
    if loaded.get("weightsMb"):
        details.append(f"{int(loaded['weightsMb']):,} MB of weights")
    packages = list((loaded.get("packages") or {}).items())[:2]
    if packages:
        details.append(", ".join(f"{k} {v}" for k, v in packages))
    return f" ({'; '.join(details)})" if details else ""


def _shown_path(path: str) -> str:
    """A workflow's path as a command line would give it: relative to the
    working folder when it is under it."""
    try:
        return str(Path(path).resolve().relative_to(Path.cwd()))
    except ValueError:
        return str(path)


def _home_path(path: Path) -> str:
    """A path under the home folder as ``~/...``."""
    try:
        return str(Path("~") / path.relative_to(Path.home()))
    except ValueError:
        return str(path)


def _refuse_what_is_held_back(
    table: ModelTable, loras: list[tuple[LoraTable, float]], host: Any
) -> None:
    """Refuse a firing whose model or LoRA is not here and whose token may
    not be sent, before its host is started: what a run's check refuses
    before the run. Asked only of the hub's, and of the files an engine
    lists: what another engine keeps is its own look's to say. One whose
    cache has something of it is its host's to look at, which is given no
    token. `_not_cached` and `_lora_not_cached` say why, for this as for what
    the host answers."""
    from wfpy._model_host_client import ModelHostError

    if not table.of_the_hub:
        if listed_files(table) and token_held_back(table, host) is not None:
            found = on_disk(table, host)
            if found is not None and found["state"] == "not-cached":
                raise ModelHostError("not-cached", "")
        return
    if token_held_back(table, host) is not None and _never_fetched(_model_id(table), host):
        raise ModelHostError("not-cached", "")
    for lora, _ in loras:
        held = token_held_back(lora, host, within=table)
        if held is not None and _never_fetched(_lora_id(lora), host):
            raise ModelHostError("not-cached", "", lora=lora.name)


def _no_token_sent(
    held: HeldBack, table: ModelTable | LoraTable, exc: Exception, shut: str = ""
) -> InParts:
    """A model or a LoRA whose token may not be sent: why, then what to do
    (`_secret_pairs`), and what the host that looked for it said, with
    ``shut`` (`_shut_too`)."""
    return _parts_of(held.told(not_downloaded(table), " ".join(filter(None, [str(exc), shut]))))


def _not_fetched(exc: Exception, what: str, shut: list[str]) -> InParts:
    """A model that wfpy fetches for no run, whatever allows it, since its
    cache cannot be written: why, then what to do (`_shut_fault`)."""
    from wfpy._model_host import InParts

    why, *ways = shut
    reason = f"the {what} is not on this machine: {exc}\n  {why}"
    return InParts(("reason", reason), *(("fix", f"\n  {way}") for way in ways))


def _ways(pull: str, source: Any, allow: str) -> list[tuple[str, str]]:
    """The three ways to have a model or a LoRA fetched, a line each: the
    line aligns them, the field does not."""
    workflow = _shown_path(str(source)) if source else "<workflow>.py"
    pieces: list[tuple[str, str]] = []
    for what, how in (
        ("Fetch it first:", pull),
        ("Or let this run download it:", f"wfpy run {workflow} --allow-model-download"),
        ("Or allow it on this machine:", allow),
    ):
        pieces += [("fix", f"\n  {what}"), ("", " " * (30 - len(what))), ("fix", f" {how}")]
    return pieces


def _not_cached(
    exc: Exception, table: ModelTable, revision: Any, variant: Any, host: Any, source: Any
) -> tuple[InParts, dict[str, Any]]:
    """A model this run may not download, with the three ways to allow it,
    and beside them ``pull``, the first as ``models needed --json`` gives it,
    and ``store``, what keeps the model's files: the hub's cache, wfpy's own
    of the files an engine lists, or an engine's that fetches them itself."""
    from wfpy import connectors
    from wfpy._model_host import InParts
    from wfpy._models_needed import pull_argv

    of_the_hub = table.of_the_hub or table.engine == "fake"
    kept = "hub" if of_the_hub else "listed-files" if listed_files(table) else "engine"
    listed, store = not of_the_hub, {"store": kept}
    held = token_held_back(table, host)
    if held:
        return _no_token_sent(held, table, exc, _shut_too(table, host)), store
    shut = _shut_fault(table, host)
    if shut:
        return _not_fetched(exc, f"model '{table.name}'", shut), store
    at = f" at {str(revision)[:7]}" if revision else ""
    # The name resolves as the agent's model= does: the table, or the hub id.
    its = {"model": table, "revision": revision, "variant": variant}
    command = shlex.join(pull_argv("", **its))
    table_name = table.name if _BARE_KEY.fullmatch(table.name) else json.dumps(table.name)
    where = "on this machine" if listed else f"in the Hugging Face cache of host '{host.name}'"
    allow = f"download = true in [models.{table_name}] of {_home_path(connectors.user_file())}"
    said = InParts(
        ("reason", f"model '{table.name}' ({_model_id(table)}{at}) is not {where}, and this run "
         "may not download it."),
        *_ways(command, source, allow),
        ("", "\n  Detail: " if listed else "\nThe host looked: "),
        ("detail", str(exc)),
        ("", "." if listed else ""),
        command=command,
    )  # fmt: skip
    return said, {**store, "pull": pull_argv(str(source or ""), **its)}


def _lora_not_cached(
    exc: Exception, name: str, host: Any, source: Any, within: ModelTable
) -> tuple[InParts, dict[str, Any]]:
    """A LoRA this run may not download into the cache of the model it is
    for (``within``), as `_not_cached` says a model. That model's engine may
    find its LoRAs itself."""
    from wfpy import connectors
    from wfpy._model_host import InParts
    from wfpy._models_needed import pull_argv

    of_the_hub = within.of_the_hub or within.engine == "fake"
    store = {"store": "hub" if of_the_hub else "engine"}
    table = connectors.load_loras(source).get(name)
    held = token_held_back(table, host, within=within) if table is not None else None
    if table is not None and held:
        return _no_token_sent(held, table, exc), store
    key = name if _BARE_KEY.fullmatch(name) else json.dumps(name)
    file = _home_path(connectors.user_file())
    allow = (
        f"download = true in [loras.{key}] of {file}"
        if table is not None
        else f"a [loras.{key}] table with download = true in {file}"
    )
    its = None if within.engine == "fake" else within
    pull = pull_argv(str(source or ""), lora=name, model=its, host=host.name)
    short = pull[: pull.index("--workspace")] if "--workspace" in pull else pull
    command = shlex.join(short)
    said = InParts(("reason", str(exc)), *_ways(command, source, allow), command=command)
    return said, {**store, "pull": pull}


def nothing_to_pull(table: ModelTable) -> str | None:
    """Why ``wfpy models pull`` has nothing to do for a model of an engine of
    a folder that downloads nothing; None for every other, and for one that
    can say whether its model is here (`_engine_look.looks`)."""
    from wfpy._engine_look import looks

    if table.runs_on is None or table.runs_on.fetches() or looks(table):
        return None
    return f"the {table.engine} engine downloads nothing"


def _store_of(table: ModelTable, env: Any) -> Any:
    """The store of the files the table's engine lists (`listed_files`), in
    the cache its host keeps them in (``env``, of the host's table)."""
    from wfpy import _listed_files
    from wfpy._model_host_client import REGISTRY

    environ = {**os.environ, **dict(env)}
    cache = _listed_files.cache_root(environ)
    return _listed_files.Listed(
        table.engine, _model_id(table), listed_files(table), cache, environ, REGISTRY.unwritten
    )


def on_disk(table: ModelTable, host: Any) -> dict[str, Any] | None:
    """Whether a model of an engine of a folder is on this machine, read from
    the disk, its ``host`` not started, and none of the engine's code
    asked: the fields of ``wfpy models list --check`` (``state``, ``ready``,
    ``cached``, ``reason``), the files' count and bytes, ``unfinished`` where a
    download of it kept a part of a file, and ``fix`` (what to do, a line each)
    where nothing lets wfpy fetch it (`fetch_fault`). Files placed by hand that
    nobody read for their hash yet are ``unchecked``, with ``placed`` (bytes):
    `check_placed` has them read. Files that are here, of a model that no run
    can load for want of a place for its folder of links
    (``Listed.no_place``), are ``refused``, with ``misfits``. None where
    the disk says nothing: an engine that lists no files of the model needs
    none, or finds them itself (`_engine_look.looks`)."""
    from wfpy import _listed_files
    from wfpy._model_host import listed_missing

    engine, model = table.runs_on, _model_id(table)
    if engine is None:
        return None

    def said(state: str, reason: str, here: bool | None, **more: Any) -> dict[str, Any]:
        return {"state": state, "ready": state == "ready", "cached": here, "reason": reason, **more}

    if Path(model).is_absolute():
        if Path(model).is_dir():
            return said("ready", "a folder, loaded where it is", True,
                        path=model, filesTotal=None, bytesTotal=None)  # fmt: skip
        return said("not-cached", "a folder that does not exist", False)
    if not listed_files(table):
        return None
    try:
        store = _store_of(table, host.env)
        found = store.look()
    except _listed_files.Refused as exc:
        return said("unchecked", exc.message, None)
    more: dict[str, Any] = {k: found[k] for k in ("filesTotal", "bytesTotal")}
    # Before a check, which can take minutes and would change nothing of it.
    nowhere = "" if found["missing"] else store.no_place()
    if nowhere:
        no = {
            "kind": "links", "agent": None, "model": table.name, "of_whom": True,
            "reason": _listed_files.NO_PLACE, "fix": _listed_files.NO_PLACE_FIX, "command": None,
            "check": None, "detail": nowhere, "message": nowhere,
        }  # fmt: skip
        return said("refused", "", True, path=store.where(), misfits=[no], **more)
    if found["here"]:
        # Its folder is made at its pull or its load. Every file can be here
        # before it, fetched for another model that lists them too.
        return said("ready", "", True, path=store.where(), **more)
    if not found["missing"]:
        placed = int(found["bytesUnchecked"])
        return said("unchecked", f"{_size(placed)} of files placed by hand are not checked yet",
                    None, placed=placed, **more)  # fmt: skip
    if found["partialsKept"]:
        keys = ("filesTotal", "filesHave", "bytesTotal", "bytesHave", "sizesUnknown",
                "partialsKept", "bytesKept")  # fmt: skip
        more["unfinished"] = {key: found[key] for key in keys}
    fault = fetch_fault(table, host)
    if fault:
        more["fix"] = fault
    return said("not-cached", listed_missing(found), False, **more)


def _listed_pull(table: ModelTable, host: Any, download: bool) -> dict[str, Any]:
    """The ``pull`` of a model whose files its engine lists: those placed by
    hand are read for their hash, whatever ``download`` says."""
    from wfpy._model_host_client import REGISTRY

    assert table.runs_on is not None
    notes = dict(REGISTRY.unwritten)
    return {
        **({"unwritten": notes} if notes else {}),
        "op": "pull",
        "engine": table.runs_on.host_said(_model_id(table)),
        "name": table.name,
        "model": _model_id(table),
        **_download_said(table, host, download),
    }


def check_placed(
    table: ModelTable, host: Any, generations: Any, *, prefix: str, say_line: Any = None
) -> dict[str, Any]:
    """Have the host of a model read its files placed by hand for their hash,
    in its download process, said by the lines of a download (``prefix``;
    ``say_line`` for another stream than stdout). Its answer to a ``pull``
    that downloads nothing. The caller holds a count of runs."""
    from wfpy._model_host_client import REGISTRY, pull

    lines = _DownloadLines(prefix, table, host.name, say_line=say_line, in_place=say_line is None)
    started, _ = REGISTRY.host_for(host, generations)
    try:
        reply: dict[str, Any] = pull(
            started, _listed_pull(table, host, False), on_event=lines.event, generations=generations
        )
    finally:
        lines.close()
    # What could be written nowhere, for `on_disk`.
    REGISTRY.unwritten.update(reply.pop("unwritten", {}))
    return reply


def _discard_listed(table: ModelTable, env: Any) -> dict[str, Any]:
    """``wfpy models pull NAME --discard`` of a model whose files its engine
    lists: from the disk, with no host."""
    from wfpy import _listed_files
    from wfpy._model_host_client import ModelHostError

    try:
        gone = _store_of(table, env).discard()
    except _listed_files.Refused as exc:
        raise ModelHostError(exc.code, exc.message) from None
    return {"discarded": gone if gone["partialsKept"] else None, "listed": True}


def _links_said(folder: str) -> str:
    """Where the links to a model's files are when neither their cache nor
    the person's own folder takes them."""
    return (
        f"the links to the model's files are in {folder} for this run, because wfpy can make them "
        "neither beside the files nor in your own cache folder. It removes them when it ends"
    )


def _not_pulled(
    table: ModelTable | LoraTable, reply: dict[str, Any], held: HeldBack | None, asked: bool
) -> dict[str, Any]:
    """Refuse a pull (``asked``) whose token may not be sent, of what is not
    here; a check (``wfpy models list --check``) says what to do in ``fix``."""
    if held is None or reply.get("cached"):
        return {}
    if asked:
        raise held.told(not_downloaded(table))
    return {"fix": held.lines(not_downloaded(table))}


def _never_pulled(look: Look, never: str, asked: bool) -> dict[str, Any]:
    """The pull of what is not here and whose token is held back, with no
    host started (`Look.never_fetched`)."""
    assert look.table is not None
    reply = {"cached": False, "reason": never}
    no = _not_pulled(look.table, reply, look.held, asked)
    return {**reply, **no, "engine": look.engine.name, "host": look.host.name}


def _pull_events(
    said: Any, writer: LineWriter | None, watch: Any, kept: dict[str, Any] | None = None
) -> Any:
    """What a pull does with each event of its download, on the thread that
    reads the host: ``watch`` at once (``kept`` beside the event's own
    fields), and ``said``, which writes its lines, by ``writer`` where the
    command has one, so that a reader that has stopped reading does not hold
    that thread."""

    def on_event(event: dict[str, Any]) -> None:
        if watch is not None:
            watch({**event, **(kept or {})})
        if event.get("event") == "partials":
            return  # no line is made of it, and it would keep two lines apart
        if writer is None:
            said(event)
            return
        # How far the download is, not that it begins or has ended: a later
        # one says all of it again.
        progress = event.get("event") == "downloading" and "cache" not in event
        writer.put(lambda: said(event), replaces=progress)

    return on_event


def _pull_lines_end(lines: _DownloadLines, writer: LineWriter | None) -> None:
    """A pull's download has ended, or was stopped: its words are taken from
    the terminal's line, by the thread that writes them, so that they do not
    come back under the command's next line."""
    if writer is None:
        lines.close()
    else:
        writer.put(lines.close)


def pull_model(
    name: str,
    *,
    workspace: str,
    revision: str | None = None,
    variant: str | None = None,
    download: bool = True,
    say: Any = print,
    progress: Any = None,
    discard: bool = False,
    watch: Any = None,
    writer: LineWriter | None = None,
) -> dict[str, Any]:
    """``wfpy models pull``: the model an agent's ``model=name`` would load,
    put in its host's cache (or, with ``download`` false, whether it is
    there), at the ``revision`` and of the ``variant`` asked, or its table's.
    The host is started and ended here. A folder is not pulled: it is loaded
    where it is. ``progress``, where given, gets each event of the
    download (``downloading``, ``downloaded``) in place of the lines;
    ``writer``, where given, writes them (`_pull_events`)."""
    import types

    from wfpy import _listed_files, connectors
    from wfpy._engine_look import DISCARD_S, looks, of_table
    from wfpy._model_host_client import REGISTRY, Generations, ModelHostError, pull

    served = connectors.load_models(workspace).get(name)
    if served is not None and served.engine == "http":
        raise ValueError(
            f"model {name!r} is served by {served.endpoint or 'the endpoint its agents name'} "
            '(engine = "http"): the server keeps its own model, and there is nothing to pull'
        )
    resolved = resolve(types.SimpleNamespace(model=name), {"source_path": workspace})
    table = resolved.model
    if nothing_to_pull(table):
        return {"cached": True, "engine": table.engine, "files": 0, "bytes": 0,
                "downloaded": False, "nothingToPull": True}  # fmt: skip
    model_id = _model_id(table)
    if Path(model_id).is_absolute():
        raise ValueError(
            f"model {name!r} is the folder {model_id}, which a run loads where it is: a folder is "
            "not pulled"
        )
    look: Look | None = None
    listed, late = False, None
    if looks(table):
        look = of_table(name, workspace, revision, variant)
        takes = {**look.engine.data["options"], **look.engine.data["table"]}
        for key, asked_for in (("revision", revision), ("variant", variant)):
            if asked_for and key not in takes:
                raise ValueError(
                    f"the engine '{table.engine}' takes no {key}: run the command without --{key}"
                )
        late = (DISCARD_S, _can_discard(look.engine)) if discard else look.late()
        request = look.pull(download, discard)
    else:
        listed = True
        for key, asked_for in (("revision", revision), ("variant", variant)):
            if asked_for:
                raise ValueError(
                    f"--{key} is for a model of the Hugging Face hub, and the engine "
                    f"'{table.engine}' lists the files of '{name}' itself: run the command "
                    "without it"
                )
        if discard:
            return {**_discard_listed(table, resolved.host.env), "engine": table.engine}
        found = on_disk(table, resolved.host)
        assert found is not None
        if found["ready"]:
            return {"cached": True, "engine": table.engine, "downloaded": False, "listed": True,
                    "path": found["path"], "files": found["filesTotal"],
                    "bytes": found["bytesTotal"]}  # fmt: skip
        if found["state"] == "unchecked" and "placed" not in found:
            raise ValueError(str(found["reason"]))
        if found["state"] == "refused":
            raise ValueError(
                f"the model '{name}' is in the cache, but no run can load it. "
                f"{_listed_files.NO_PLACE} {_listed_files.NO_PLACE_FIX}\n"
                f"  Detail: {found['misfits'][0]['detail']}"
            )
        if found.get("fix"):
            held = token_held_back(table, resolved.host)
            if held:
                raise held.told(not_downloaded(table), _shut_too(table, resolved.host))
            why = f"the model '{name}' is not on this machine: {found['reason']}"
            raise ValueError("\n  ".join([why, *found["fix"]]))
        request = _listed_pull(table, resolved.host, download)
    if look is not None and not discard and (never := look.never_fetched()):
        return _never_pulled(look, never, download)
    lines = _DownloadLines("", table, resolved.host.name, say_line=say)
    # What a stop keeps of listed files is read from their store.
    kept = {"look": _store_of(table, resolved.host.env).look} if watch and listed else {}
    on_event = _pull_events(progress or lines.event, writer, watch, kept)
    generations = Generations()
    asked = look.question() if look is not None else None
    held = look.held if look is not None else token_held_back(table, resolved.host)
    reply: dict[str, Any] = {}
    REGISTRY.run_started()
    try:
        host, _ = REGISTRY.host_for(resolved.host, generations)
        reply = pull(host, request, on_event=on_event, generations=generations, late=late)
        REGISTRY.unwritten.update(reply.pop("unwritten", {}))
    except ModelHostError as exc:
        if look is not None:
            look.say_whose(exc)
        raise
    finally:
        _pull_lines_end(lines, writer)
        REGISTRY.run_finished()
        if look is not None and asked is not None and not discard:
            look.pulled(asked, reply)
    of_the_hub = look is not None and look.of_the_hub
    if of_the_hub:
        reply.update(_size_of_a_copy(reply.get("path")))
    elif not discard:
        fix = look.fix if look is not None else []
        _pulled(table, reply, held, fix, _shut_too(table, resolved.host))
    return {
        **reply,
        **_not_pulled(table, reply, held, download and not discard),
        "engine": table.engine,
        "host": resolved.host.name,
        **({"listed": True} if listed else {} if of_the_hub else {"byItsEngine": True}),
    }


def _size_of_a_copy(path: str | None) -> dict[str, int]:
    """The files of a copy in the hub's cache, a folder or a LoRA's file, and
    their bytes, as a pull says them."""
    if not path:
        return {}
    files = [path] if os.path.isfile(path) else [
        os.path.join(root, name)
        for root, _, names in os.walk(path, followlinks=True)
        for name in names
    ]  # fmt: skip
    sizes = [os.path.getsize(file) for file in files if os.path.exists(file)]
    return {"files": len(sizes), "bytes": sum(sizes)}


def _can_discard(engine: Engine) -> str:
    """What is said of an engine that took too long to remove what a stopped
    download of its left; refuses one that cannot."""
    if "discard" not in engine.data["answers"]:
        raise ValueError(
            f"the engine '{engine.name}' cannot remove what a stopped download left. Its author "
            "can say where it is"
        )
    return f"the engine '{engine.name}' took longer than 180 s to remove what a download left"


def _pulled(
    table: ModelTable | LoraTable,
    reply: dict[str, Any],
    held: HeldBack | None,
    fix: list[str],
    shut: str = "",
) -> None:
    """Refuse a pull of what is still not here: a token that may not be sent
    (``held``, with ``shut``, `_shut_too`), files placed by hand that are not
    the listed ones, where nothing may be downloaded in their place, an
    engine that downloads nothing (``fix``), or one that cannot tell."""
    from wfpy.connectors import LoraTable

    if reply.get("cached"):
        return
    what = f"{'LoRA' if isinstance(table, LoraTable) else 'model'} '{table.name}'"
    if reply.get("unknown"):
        why = f"its engine cannot tell whether the {what} is here: {reply['unknown']}"
    else:
        why = f"the {what} is not on this machine: {reply.get('reason')}"
    if held:
        raise held.told(not_downloaded(table), shut or (why if reply.get("unknown") else ""))
    raise ValueError("\n  ".join([why, *fix]))


def _may_take_a_lora(workspace: str, host: str | None = None) -> list[ModelTable]:
    """The models of the project whose engine takes LoRAs and looks for them,
    on ``host`` where one is named, and the hub's where their engine is not
    installed. Where there is none, those whose engine has a mistake: what is
    wrong is said then, and the hub is not asked."""
    from wfpy import connectors
    from wfpy._engine_look import looks

    models = [table for _, table in sorted(connectors.load_models(workspace).items())
              if host in (None, table.host)]  # fmt: skip
    may = [
        table
        for table in models
        if _of_the_hub(table)
        or (looks(table) and table.runs_on and "loras" in table.runs_on.data["options"])
    ]
    return may or [table for table in models if table.engine_fault is not None]


def _of_the_hub(table: ModelTable) -> bool:
    """Whether a model and its LoRAs are the hub's, its engine installed or not."""
    from wfpy._engines import NotInstalled

    return table.of_the_hub or isinstance(table.engine_fault, NotInstalled)


def loras_are_the_hubs(workspace: str, host: str | None = None) -> bool:
    """Whether a LoRA that the command names with no model is the hub's: every
    model that can take one is, or there is none."""
    return all(_of_the_hub(table) for table in _may_take_a_lora(workspace, host))


def model_of_a_lora(lora: str, workspace: str, host: str | None = None) -> str | None:
    """The model that ``lora`` is for, where the command names none
    (``--model``): a LoRA's table does not say it, and its engine is that of
    its model, as in a run. None where it is the hub's, as in a project whose
    models are all the hub's; the one model here where there is one. Of
    several, whose engines look in different places, the person has to say."""
    if loras_are_the_hubs(workspace, host):
        return None
    its = _may_take_a_lora(workspace, host)
    if len(its) == 1:
        return its[0].name
    named = " or ".join(f"--model {shlex.quote(table.name)}" for table in its)
    raise ValueError(
        f"name the model that the LoRA '{lora}' is for, with {named}: the engine of a model is "
        "what finds its LoRAs"
    )


def _engine_of_a_lora(workspace: str) -> dict[str, Any]:
    """Of a LoRA's row in ``wfpy models list``: the engine that finds it, None
    where the models here have several, and the model it is for, None where it
    is the hub's or may be for several (`model_of_a_lora`)."""
    from wfpy import _engines

    its = _may_take_a_lora(workspace)
    if loras_are_the_hubs(workspace):
        return {"engine": _engines.DEFAULT, "forModel": None}
    engines = {table.engine for table in its}
    return {
        "engine": engines.pop() if len(engines) == 1 else None,
        "forModel": its[0].name if len(its) == 1 else None,
    }


def lora_host(
    workspace: str, host: str | None = None, model: str | None = None
) -> connectors.HostTable:
    """The host whose cache ``wfpy models pull --lora`` fills: that of the
    ``model`` it is for, ``host``, or the one host the diffusers models of the
    ``[models.*]`` tables run on (``default`` when they name none). A LoRA has
    no host of its own: it is loaded into a model, on the model's host."""
    from wfpy import connectors

    hosts = connectors.load_hosts(workspace)
    if model is not None:
        of = connectors.load_models(workspace).get(model)
        its = of.host if of is not None else "default"
        if host not in (None, its):
            raise ValueError(
                f"the model '{model}' runs on the host '{its}': run the command without --host"
            )
        host = its
    if host is None:
        # A server's model (engine = "http") runs on no host of wfpy's.
        models = connectors.load_models(workspace).values()
        named = sorted({table.host for table in models if table.of_the_hub})
        if len(named) > 1:
            raise ValueError(
                f"the [models.*] tables run on the hosts {', '.join(named)}: say into which "
                "host's cache the LoRA goes with --host"
            )
        host = named[0] if named else "default"
    table = hosts.get(host)
    if table is None:
        if host != "default":
            raise ValueError(f"no [hosts.*] table declares host {host!r}")
        table = connectors.HostTable(name="default")
    return table


def pull_lora(
    name: str,
    *,
    workspace: str,
    revision: str | None = None,
    download: bool = True,
    host: str | None = None,
    say: Any = print,
    progress: Any = None,
    discard: bool = False,
    watch: Any = None,
    model: str | None = None,
    writer: LineWriter | None = None,
) -> dict[str, Any]:
    """``wfpy models pull --lora``: the LoRA ``options["loras"]`` would name
    by ``name``, put in the cache of its host (``lora_host``), or with
    ``download`` false whether it is there. A folder or a file is not
    pulled: it is loaded where it is. ``model`` is the one it is for
    (``model_of_a_lora`` where none is given): its host's cache, and its
    engine where that finds its LoRAs itself."""
    from wfpy._engine_look import DISCARD_S, of_a_hub_lora
    from wfpy._model_host_client import REGISTRY, Generations, ModelHostError, pull

    ((table, _),) = resolve_loras(
        {"loras": {name: 1.0}}, workspace, "wfpy models pull --lora names"
    )
    lora_id = _lora_id(table)
    if Path(lora_id).is_absolute():
        raise ValueError(
            f"LoRA {name!r} is {lora_id}, which a run loads where it is: a folder or a file is "
            "not pulled"
        )
    look, of = None, dict[str, Any](chosen=host is not None)
    if model is None:
        model = model_of_a_lora(table.name, workspace, host)
    spec = _host_spec(lora_host(workspace, host, model))
    if model is not None:
        its, look = look_for_a_lora(model, table, workspace, revision)
        if look is not None and not look.fetches:
            raise ValueError(_downloads_no_lora(its))
        of["within"] = its
    if look is None:
        its_table = dataclasses.replace(table, revision=revision or table.revision)
        look = of_a_hub_lora(spec, its_table, **of)
    late = (DISCARD_S, _can_discard(look.engine)) if discard else look.late()
    if not discard and (never := look.never_fetched()):
        return _never_pulled(look, never, download)
    lines = _DownloadLines("", table, look.host.name, lora=True, say_line=say)
    on_event = _pull_events(progress or lines.event, writer, watch)
    generations = Generations()
    asked = look.question()
    reply: dict[str, Any] = {}
    REGISTRY.run_started()
    try:
        started, _ = REGISTRY.host_for(look.host, generations)
        reply = pull(started, look.pull(download, discard), on_event=on_event,
                     generations=generations, late=late)  # fmt: skip
    except ModelHostError as exc:
        look.say_whose(exc)
        raise
    finally:
        _pull_lines_end(lines, writer)
        REGISTRY.run_finished()
        if not discard:
            look.pulled(asked, reply)
    said = {"engine": look.engine.name, "host": look.host.name}
    if not look.of_the_hub:
        if not discard:
            _pulled(table, reply, look.held, look.fix)
        return {**reply, **said, "byItsEngine": True}
    reply.update(_size_of_a_copy(reply.get("path")))
    no = _not_pulled(table, reply, look.held, download and not discard)
    return {**reply, **no, **said}


def look_for_a_lora(
    model: str, lora: LoraTable, workspace: str, revision: str | None = None
) -> tuple[ModelTable, Look | None]:
    """The table of ``model``, and the look of its engine for a LoRA; None for a
    model whose LoRAs are the hub's."""
    import types

    from wfpy._engine_look import looks, of_lora

    resolved = resolve(types.SimpleNamespace(model=model), {"source_path": workspace})
    if resolved.model.engine == "http":
        raise ValueError(
            f"the model '{model}' is a server's (engine = \"http\"), which keeps its own LoRAs"
        )
    if resolved.model.of_the_hub:
        return resolved.model, None
    if not looks(resolved.model):
        raise ValueError(_downloads_no_lora(resolved.model))
    load = load_request(resolved, "", None, None, False)
    look = of_lora(resolved, load, lora)
    if revision:
        # The command line's, in the request alone: what the files say is what
        # the token's rule reads (`_secret_pairs`), as it is for a model.
        look.request["revision"] = revision
    return resolved.model, look


def _downloads_no_lora(table: ModelTable) -> str:
    return f"the engine '{table.engine}' of '{table.name}' downloads no LoRA"


def model_tables(workspace: str) -> dict[str, Any]:
    """The ``[models.*]``, ``[hosts.*]`` and ``[loras.*]`` tables a run from
    ``workspace`` sees, each with the file that set it (``wfpy models list``),
    and in ``grants`` the tables that define nothing here: a model's or a
    LoRA's grants, a host's limits, for one of that name no table defines
    (``connectors.Grant``)."""
    from wfpy import connectors

    models = connectors.load_models(workspace)
    grants = [
        *connectors.model_grants(workspace),
        *connectors.lora_grants(workspace),
        *connectors.unused_hosts(workspace),
    ]
    unused = {grant.name for grant in grants if grant.kind == "hosts"}
    hosts = {
        name: table
        for name, table in connectors.load_hosts(workspace).items()
        if name not in unused
    }
    loras = connectors.load_loras(workspace)
    of_loras = _engine_of_a_lora(workspace) if loras else {}
    return {
        "models": [
            {
                "name": t.name,
                "engine": t.engine,
                "model": _model_id(t),
                "revision": t.revision,
                "variant": t.variant,
                "dtype": t.dtype,
                "dtypeParts": dict(t.dtype_parts),
                "offload": t.offload,
                "host": t.host,
                "download": t.download,
                "file": t.origin,
                # A server's model (engine = "http"): where, in which
                # dialect, and the variable of its key (never the key).
                **(
                    {"endpoint": t.endpoint, "api": t.api, "apiKeyEnv": t.api_key_env}
                    if t.engine == "http"
                    else {}
                ),
                # Its engine cannot be used, and why.
                **(
                    {
                        "engineMissing": True,
                        "reason": str(t.engine_fault),
                        "install": getattr(t.engine_fault, "command", None),
                    }
                    if t.engine_fault is not None
                    else {}
                ),
            }
            for t in sorted(models.values(), key=lambda t: t.name)
        ],
        "hosts": [
            {
                "name": h.name,
                "python": h.python,
                "device": h.device,
                "file": h.origin,
            }
            for h in sorted(hosts.values(), key=lambda h: h.name)
        ],
        "loras": [
            {
                "name": t.name,
                "model": _lora_id(t),
                "revision": t.revision,
                "weightName": t.weight_name,
                "download": t.download,
                "file": t.origin,
                **of_loras,
            }
            for t in sorted(loras.values(), key=lambda t: t.name)
        ],
        "grants": [
            {
                "kind": g.kind,
                "name": g.name,
                "keys": list(g.keys),
                "file": g.origin,
                # The keys it sets to false, which grant nothing.
                **({"off": list(g.off)} if g.off else {}),
            }
            for g in grants
        ],
    }
