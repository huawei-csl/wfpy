"""``transport="http-media"``: a generation agent whose model is a server's.

A firing sends one image request, or one per output port, to a server that
keeps its own model (docs/proposals/generation-agents.md, The HTTP media
transport): a hosted API, or an image server on this machine or the network.
It is a generation agent like ``local``: the same template, seeds, output
paths, attempts and 4-tuple (``_generation_runtime``); only where the image
is made differs.

What a server takes is its dialect (``api``), a small table here
(`DIALECTS`): the field of each option, or none; how an edit is sent; the
formats it makes. A new dialect is an entry of `DIALECTS`, read from the
server's own documentation and source, with the date and the version read
in the proposal's table, and a stand-in server in
``tests/test_http_media.py``: nothing else changes.

Money: a request that may have reached the server is never sent again by
wfpy. Only a request that did not reach it (a connect error) or that the
server refused before any work (429 that is no billing limit, 503) is tried
again, three attempts at most. A read timeout, a broken connection, 500, 502
and 504 end the firing: the server may have made, and billed, the image. A
cancelled request may still be finished, and billed, by the server.

The key: read from the variable a ``[models.*]`` table names
(``api_key_env``), or the provider's (``OPENAI_API_KEY``) when the endpoint
is that provider's own; sent as ``Authorization: Bearer`` to the endpoint's
origin only (`_http_media_client.Session`), never on a redirect (none is
followed) nor to a URL of the reply on another origin; and only where the
file that names it points (`resolve_server`). Every text that leaves this
module goes through one `_Said` of the firing or the check: a printed line
by `_Said.line` (the module calls ``print`` nowhere else), the 4-tuple of
`invoke` and the reason of `check_served` at their one return. It writes
``[key]`` for the key, so no line, error, debug meta or file of a run
holds it, whatever a server echoes; a server's text is cut only after
that, so a key a cut would end inside is never half shown.

``httpx`` (the ``agent`` extra) is imported by the firing only: a class on
this transport is made, planned and exported without it.
"""

from __future__ import annotations

import base64
import binascii
import dataclasses
import json
import os
import re
import time
import urllib.parse
from pathlib import Path
from typing import TYPE_CHECKING, Any

from wfpy import _generation_runtime as gen
from wfpy._agent_text import any_form
from wfpy._failure_fields import FailedGeneration
from wfpy._file_names import output_file
from wfpy._generation_progress import Progress
from wfpy._stdio_runtime import say
from wfpy.connectors import SettingRefused

if TYPE_CHECKING:
    from wfpy._http_media_client import Reply, Session

HTTP_MEDIA = "http-media"
DEFAULT_API = "openai"

#: The options whose field is the dialect's: the common ones, and OpenAI's.
DIALECT_OPTIONS = (
    "size",
    "steps",
    "seed",
    "negative_prompt",
    "guidance",
    "quality",
    "background",
    "moderation",
    "output_compression",
)

#: The format of each image extension, as a server names it.
FORMATS = {".png": "png", ".jpg": "jpeg", ".jpeg": "jpeg", ".webp": "webp"}
_FORMAT_NAMES = {"png": "PNG", "jpeg": "JPEG", "webp": "WebP", "gif": "GIF", "mp4": "MP4"}
_MEDIA_TYPES = {"png": "image/png", "jpeg": "image/jpeg", "webp": "image/webp"}

#: The most bytes an image of a reply may have, decoded or fetched, and an
#: image input sent in an edit: eight times a 4096x4096 PNG of 16 MB is
#: past any image the servers read make (OpenAI's largest side is 3840).
MAX_IMAGE_BYTES = 128 * 1024 * 1024
#: The attempts of one request, the first one included, and the waits
#: between them when the server gives no ``Retry-After``.
ATTEMPTS = 3
BACKOFF_S = (2.0, 4.0)
#: The longest wait a server's ``Retry-After`` is followed for.
RETRY_AFTER_CAP_S = 60.0
#: 429 codes that are a limit of money or quota: tried again, the request
#: would be refused again (OpenAI's error codes guide, read 2026-12-22).
BILLING_CODES = frozenset(
    {
        "credit_balance_exhausted",
        "organization_spend_limit_exceeded",
        "project_spend_limit_exceeded",
        "api_key_spend_limit_exceeded",
        "organization_usage_limit_exceeded",
        "insufficient_quota",
        "billing_hard_limit_reached",
    }
)
#: The longest text of a server's error a message quotes.
_QUOTED_CHARS = 400

#: The providers whose endpoint is known: ``model="openai/<model>"`` names
#: the endpoint and the dialect (``_agent_tools_runtime._PROVIDER_DEFAULTS``
#: holds the chat endpoints beside it).
MEDIA_PROVIDER_DEFAULTS: dict[str, dict[str, str]] = {
    "openai": {"endpoint": "https://api.openai.com/v1", "api": "openai"},
}
_PROVIDERS_SAID = ", ".join(f"{p}/<model>" for p in MEDIA_PROVIDER_DEFAULTS)


@dataclasses.dataclass(frozen=True)
class Route:
    """One route of a dialect: where it is, how a request is written, and
    what it takes. A field is the server's name of an option; empty, the
    route does not take the option; ``prompt:a.b`` is inside the prompt's
    extra arguments (sd-server), at that path."""

    path: str
    multipart: bool
    fields: dict[str, str]
    formats: tuple[str, ...]  # the formats it makes
    output_format: bool  # whether it is told the format
    response_format: bool  # whether it is asked for b64_json
    one_image: bool = False  # one image a request, whatever n says
    image: str = ""  # the field of the reference image (edits)
    mask: str = ""  # the field of the mask, empty if not taken
    #: What a 404 of this route may mean, said with it (a server older than
    #: the route), or empty.
    missing: str = ""

    def takes(self, option: str) -> bool:
        return bool(self.fields.get(option))


@dataclasses.dataclass(frozen=True)
class Dialect:
    name: str
    generations: Route
    edits: Route
    #: Where it was read, for the proposal's table and the messages.
    read: str


def _fields(**given: str) -> dict[str, str]:
    return {option: given.get(option, "") for option in DIALECT_OPTIONS}


_OPENAI_FIELDS = _fields(
    size="size",
    quality="quality",
    background="background",
    moderation="moderation",
    output_compression="output_compression",
)
_ALL_FORMATS = ("png", "jpeg", "webp")
_SD_EXTRA = {
    "steps": "prompt:sample_params.sample_steps",
    "seed": "prompt:seed",
    "negative_prompt": "prompt:negative_prompt",
    "guidance": "prompt:sample_params.guidance.txt_cfg",
}
_OMNI_FIELDS = {
    "size": "size",
    "steps": "num_inference_steps",
    "seed": "seed",
    "negative_prompt": "negative_prompt",
    "guidance": "guidance_scale",
    "output_compression": "output_compression",
}

#: Each dialect, as read from the server's documentation and source on
#: 2026-12-22 (the proposal's table names the pages and versions).
DIALECTS: dict[str, Dialect] = {
    "openai": Dialect(
        "openai",
        Route("/images/generations", False, _OPENAI_FIELDS, _ALL_FORMATS, True, False),
        Route(
            "/images/edits",
            False,
            _OPENAI_FIELDS,
            _ALL_FORMATS,
            True,
            False,
            image="images",
            mask="mask",
        ),
        "OpenAI Images API reference",
    ),
    "localai": Dialect(
        "localai",
        Route(
            "/images/generations",
            False,
            _fields(size="size", steps="step", seed="seed", negative_prompt="negative_prompt"),
            ("png",),
            False,
            True,
        ),
        Route(
            "/images/edits",
            True,
            _fields(size="size", steps="steps"),
            ("png",),
            False,
            True,
            one_image=True,
            image="image",
            mask="mask",
            missing=(
                "LocalAI serves /images/edits from 5.3.0 on, and 5.0 to 5.2 only "
                "/images/inpainting, which wfpy does not send: an edit needs LocalAI 5.3.0 "
                "or later"
            ),
        ),
        "LocalAI 5.3.0",
    ),
    "vllm-omni": Dialect(
        "vllm-omni",
        Route("/images/generations", False, _fields(**_OMNI_FIELDS), _ALL_FORMATS, True, True),
        # Its edits read `background` only to choose a format when none is
        # named, and wfpy always names one: not taken.
        Route(
            "/images/edits",
            True,
            _fields(**_OMNI_FIELDS),
            _ALL_FORMATS,
            True,
            True,
            image="image",
        ),
        "vLLM-Omni 0.34.0",
    ),
    "sd-server": Dialect(
        "sd-server",
        Route(
            "/images/generations",
            False,
            _fields(size="size", output_compression="output_compression", **_SD_EXTRA),
            _ALL_FORMATS,
            True,
            False,
        ),
        Route(
            "/images/edits",
            True,
            _fields(size="size", output_compression="output_compression", **_SD_EXTRA),
            ("png", "jpeg"),
            True,
            False,
            image="image[]",
            mask="mask",
        ),
        "stable-diffusion.cpp sd-server",
    ),
    "sglang": Dialect(
        "sglang",
        # `background` only chooses a format when none is named, and wfpy
        # always names one: not taken. `n` is clamped to 1 to 10 without a
        # word; wfpy sends 1 (one request a port, each with its seed).
        Route(
            "/images/generations",
            False,
            _fields(**_OMNI_FIELDS),
            _ALL_FORMATS,
            True,
            True,
        ),
        Route(
            "/images/edits",
            True,
            _fields(**_OMNI_FIELDS),
            _ALL_FORMATS,
            True,
            True,
            image="image",
        ),
        "SGLang 1.0.1",
    ),
}

#: Fields of a request the transport writes itself, which ``options["extra"]``
#: may not set, each with what to use in its place (empty: nothing).
OWNED_FIELDS = {
    "model": "model=",
    "prompt": "the agent's prompt=",
    "n": "one output port for each image",
    "output_format": "the output port's extension",
    "image": "an image input with the role 'reference'",
    "images": "an image input with the role 'reference'",
    "image[]": "an image input with the role 'reference'",
    "mask": "an image input with the role 'mask'",
    "mask_image": "an image input with the role 'mask'",
    "stream": "",
    "partial_images": "",
}


# ── The class ─────────────────────────────────────────────────────────────


def check_class(where: str, spec: Any, options: dict[str, Any], meta: Any) -> None:
    """What the decorator refuses of an ``http-media`` agent beyond the
    common checks: a video, an endpoint that is no base URL, a dialect it
    does not know, a field of ``extra`` the transport writes, and, when the
    decorator names the dialect, what that dialect does not take."""
    medium = gen.output_medium(meta.output_ports)
    if medium == "video":
        with gen.refusal_of("transport"):
            raise TypeError(
                f"{where} makes images in this version of wfpy: a video agent runs on "
                "transport='local'"
            )
    endpoint = str(getattr(spec, "endpoint", "") or "").strip()
    if endpoint:
        fault = endpoint_fault(endpoint)
        if fault:
            with gen.refusal_of("endpoint"):
                raise TypeError(f"{where}: endpoint={said_endpoint(endpoint)!r} {fault}")
    api = options.get("api")
    if api is not None and api not in DIALECTS:
        with gen.refusal_of("options", "api"):
            raise TypeError(
                f"{where}: option 'api' must be one of {', '.join(DIALECTS)}, not {api!r}"
            )
    extra = options.get("extra")
    if isinstance(extra, dict):
        fault = extra_fault(extra)
        if fault:
            with gen.refusal_of("options", "extra"):
                raise TypeError(f"{where}: {fault}")
    if api is not None:
        misfit = _dialect_misfit(str(api), options, meta.input_ports, meta.output_ports)
        if misfit:
            with gen.refusal_of("options", misfit[0]):
                raise TypeError(f"{where}: {misfit[1]}")


def said_endpoint(endpoint: str) -> str:
    """An endpoint the user wrote, as a message says it: without a user
    name and password, nor a query or fragment, which may carry a secret
    (``?...`` says that one was there). Everything from the scheme's ``//``
    to the last ``@`` goes, whatever a parser would make of it: a password
    can hold a ``/``, a ``?`` or a ``#``, and an ``@`` in a query costs only
    a host the message does not name. An endpoint with none of them is said
    as it is written."""
    text = str(endpoint)
    scheme_end = text.find("://")
    start = scheme_end + 3 if scheme_end >= 0 else 0
    at = text.rfind("@", start)
    if at >= 0:
        text = text[:start] + text[at + 1 :]
    cut = min((i for i in (text.find("?"), text.find("#")) if i >= 0), default=len(text))
    return text[:cut] + ("?..." if cut < len(text) else "")


def endpoint_fault(endpoint: str) -> str | None:
    """Why ``endpoint`` is no base URL of an image server, or None."""
    parsed = urllib.parse.urlsplit(endpoint)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        return "is not an http:// or https:// URL with a host"
    if parsed.username is not None or parsed.password is not None:
        return (
            "holds a user name or a password, which would be written wherever the endpoint "
            "is: name the variable of the key with api_key_env in a [models.*] table"
        )
    if parsed.query or parsed.fragment:
        return "has a query or a fragment: an endpoint is a base URL, such as http://host:8080/v1"
    try:
        parsed.port
    except ValueError:
        return "has a port that is not a number"
    return None


def extra_fault(extra: dict[str, Any]) -> str | None:
    for key, value in extra.items():
        said = f"options['extra'][{key!r}]"
        if not isinstance(key, str) or not key:
            return f"{said} is not the name of a field"
        if key in OWNED_FIELDS:
            instead = OWNED_FIELDS[key]
            return f"{said} is a field the transport writes itself" + (
                f": use {instead}" if instead else ""
            )
        bad = gen._not_json(value)
        if bad is not None:
            return (
                f"{said} holds {bad}, which is not a JSON value (a string, a finite number, "
                "a boolean, None, or a list or dict of those)"
            )
    return None


def _route(dialect: Dialect, input_ports: dict[str, Any], options: dict[str, Any]) -> Route:
    roles = gen.image_roles(input_ports, options)
    return dialect.edits if "reference" in roles.values() else dialect.generations


def dialect_fault(
    api: str, options: dict[str, Any], input_ports: dict[str, Any], output_ports: dict[str, Any]
) -> str | None:
    """What of an agent the dialect ``api`` does not take, or None: an
    option with no field, a mask its edits do not take, a format it does
    not make, a field of ``extra`` that is an option's."""
    misfit = _dialect_misfit(api, options, input_ports, output_ports)
    return misfit[1] if misfit else None


def _dialect_misfit(
    api: str, options: dict[str, Any], input_ports: dict[str, Any], output_ports: dict[str, Any]
) -> tuple[str, str] | None:
    """`dialect_fault`, after the option it is of."""
    dialect = DIALECTS[api]
    route = _route(dialect, input_ports, options)
    kind = "edits" if route is dialect.edits else "generations"
    other = dialect.generations if route is dialect.edits else dialect.edits
    for option in DIALECT_OPTIONS:
        if option in options and not route.takes(option):
            beside = (
                f" (its {'generations' if kind == 'edits' else 'edits'} do)"
                if other.takes(option)
                else ""
            )
            return option, (
                f"option {option!r} is not taken by api={api!r}: the server's {kind} have no "
                f"such field{beside}, and wfpy does not drop an option"
            )
    roles = gen.image_roles(input_ports, options)
    if "mask" in roles.values() and not route.mask:
        return (
            "roles",
            f"api={api!r} takes no mask in an edit: remove the input with the role 'mask'",
        )
    formats = {FORMATS.get(gen._ext(pd), "") for pd in output_ports.values()}
    for fmt in sorted(formats):
        if fmt not in route.formats:
            makes = " or ".join(_FORMAT_NAMES[f] for f in route.formats)
            return "api", (
                f"api={api!r} {kind} make {makes} only, and an output port asks for "
                f"{_FORMAT_NAMES.get(fmt, fmt or 'another format')}"
            )
    if len(formats) > 1 and not _per_port(route):
        return "api", (
            f"api={api!r} makes a firing's images in one request, of one format: give every "
            "output port the same extension"
        )
    extra = options.get("extra")
    if isinstance(extra, dict):
        owned = {
            field: option
            for either in (dialect.generations, dialect.edits)
            for option, field in either.fields.items()
            if field and ":" not in field
        }
        for key in extra:
            if key in owned:
                return "extra", (
                    f"options['extra'][{key!r}] is the field api={api!r} gives "
                    f"options[{owned[key]!r}]: use that option"
                )
    return None


def _per_port(route: Route) -> bool:
    """Whether a firing sends one request per output port: the route takes
    a seed (each port its own), or makes one image a request."""
    return route.takes("seed") or route.one_image


def dialects_said() -> dict[str, Any]:
    """What an editor is told of each dialect (the feature
    ``agentTransports``): for its generations and its edits, the options it
    does not take, the formats it makes, whether it takes a mask, and
    whether it is given a seed (one request per output port) or makes the
    firing's images in one request."""
    said: dict[str, Any] = {}
    for name, dialect in DIALECTS.items():
        entry: dict[str, Any] = {}
        for kind, route in (("generations", dialect.generations), ("edits", dialect.edits)):
            entry[kind] = {
                "notTaken": [o for o in DIALECT_OPTIONS if not route.takes(o)],
                "extensions": [ext for ext, f in FORMATS.items() if f in route.formats],
                "seed": route.takes("seed"),
                "oneRequestPerPort": _per_port(route),
            }
            if kind == "edits":
                entry[kind]["mask"] = bool(route.mask)
        entry["ownedFields"] = sorted(
            {f for f in dialect.generations.fields.values() if f and ":" not in f}
            | {f for f in dialect.edits.fields.values() if f and ":" not in f}
        )
        said[name] = entry
    return said


# ── The server ────────────────────────────────────────────────────────────


@dataclasses.dataclass(frozen=True)
class Server:
    """Where a firing's requests go, and with which key (never shown)."""

    endpoint: str
    api: str
    model: str
    provider: str | None
    table: str | None
    key_env: str | None
    key: str = dataclasses.field(default="", repr=False, compare=False)

    def describe(self) -> str:
        by = self.provider or (f"[models.{self.table}]" if self.table else "")
        return f"endpoint={self.endpoint}" + (f" ({by})" if by else "")


def resolve_server(spec: Any, options: dict[str, Any], plan_options: dict[str, Any]) -> Server:
    """The server an agent names (docs/proposals/generation-agents.md,
    Endpoint, key and model): a ``[models.*]`` table of ``engine = "http"``,
    else ``provider/model`` of a provider with a default endpoint, else the
    model's name as written with ``endpoint=``. What it refuses is a
    ``SettingRefused``: wfpy's message to the person, which the firing's
    error keeps (`invoke`), said by ``wfpy run`` in one line."""
    from wfpy import connectors
    from wfpy._agent_tools_runtime import _API_KEY_ENV

    name = str(spec.model or "").strip()
    table = connectors.load_models(plan_options.get("source_path")).get(name)
    provider = str(spec.provider or "").strip() or None
    model = name
    if table is not None:
        if table.engine != "http":
            raise connectors.SettingRefused(
                f"model {name!r} is the [models.{name}] table of engine = {table.engine!r} "
                f"({table.origin or 'default'}), which runs on transport='local': a table of "
                "transport='http-media' says engine = \"http\""
            )
        model = table.model or table.name
    elif provider is None and "/" in name and name.split("/", 1)[0] in MEDIA_PROVIDER_DEFAULTS:
        provider, model = name.split("/", 1)
    default = MEDIA_PROVIDER_DEFAULTS.get(provider or "", {})
    endpoint = str(spec.endpoint or "").strip() or (table.endpoint if table else None)
    # Where the endpoint in force comes from, when it is not the table's
    # (`key_fault`); a provider's default endpoint is wfpy's own.
    endpoint_by: str | None = None
    providers_own = not endpoint and bool(default.get("endpoint"))
    if str(spec.endpoint or "").strip():
        source = plan_options.get("source_path")
        endpoint_by = "the agent's own endpoint=" + (
            f" (in the workflow's code, run from {source})" if source else ""
        )
    endpoint = (endpoint or default.get("endpoint") or "").rstrip("/")
    if not endpoint:
        raise connectors.SettingRefused(
            f"model {name!r} names no server: give endpoint= on the decorator, a "
            f'[models.{name}] table with engine = "http" and its endpoint, or a provider '
            f"with a default endpoint ({_PROVIDERS_SAID})"
            + gen._granted_only(
                "models", name, connectors.model_grants(plan_options.get("source_path"))
            )
        )
    fault = endpoint_fault(endpoint)
    if fault:
        raise connectors.SettingRefused(f"the endpoint {said_endpoint(endpoint)!r} {fault}")
    api = str(
        options.get("api") or (table.api if table else None) or default.get("api") or DEFAULT_API
    )
    if api not in DIALECTS:
        raise connectors.SettingRefused(f"api {api!r} is none of {', '.join(DIALECTS)}")
    key, key_env = "", None
    if table is not None and table.api_key_env:
        fault = None if providers_own else key_fault(table, endpoint_by, endpoint)
        if fault:
            raise connectors.SettingRefused(fault)
        key_env = table.api_key_env
        key = os.environ.get(key_env, "")
        if not key:
            raise connectors.SettingRefused(
                f"[models.{name}] reads its key from {key_env} (api_key_env, "
                f"{table.origin}), which is not set"
            )
    elif provider and default and _origin_of(endpoint) == _origin_of(default["endpoint"]):
        # A provider's key goes to the provider's own server only: an
        # endpoint= elsewhere gets a key from a table's api_key_env.
        for variable in _API_KEY_ENV.get(provider, [f"{provider.upper()}_API_KEY"]):
            if os.environ.get(variable):
                key, key_env = os.environ[variable], variable
                break
        else:
            names = " or ".join(_API_KEY_ENV.get(provider, [f"{provider.upper()}_API_KEY"]))
            raise connectors.SettingRefused(
                f"{default['endpoint']} needs a key, and {names} is not set"
            )
    return Server(
        endpoint=endpoint,
        api=api,
        model=model,
        provider=provider,
        table=table.name if table is not None else None,
        key_env=key_env,
        key=key,
    )


def key_fault(table: Any, endpoint_by: str | None, endpoint: str | None = None) -> str | None:
    """Why the key a ``[models.*]`` table's ``api_key_env`` names is not
    sent to the endpoint in force, or None (docs/proposals/generation-
    agents.md, Endpoint, key and model). A key the user's file names goes
    only to an endpoint the user's file names: a project's file, or a
    project's code, cannot point the user's key at another server by
    setting the endpoint alone. A key the workspace's file names is the
    project's own choice, and goes to the endpoint in force wherever it
    comes from. ``endpoint_by`` says where the endpoint in force comes from
    when it is not the table's (None: the table's)."""
    user = table.user_file
    if table.api_key_env_file is None or table.api_key_env_file != user:
        return None
    endpoint = endpoint or table.endpoint
    if endpoint_by is None:
        if table.endpoint_file == user:
            return None
        endpoint_by = f"set by the workspace's ({table.endpoint_file})"
    return (
        f"[models.{table.name}] names its key's variable {table.api_key_env} in the user's "
        f"connectors file ({user}), and its endpoint {said_endpoint(str(endpoint))} is "
        f"{endpoint_by}: a key the "
        "user's file names goes only to an endpoint the user's file names, so no key is sent "
        "and no request is made; write the endpoint in the user's table, or api_key_env in "
        "the workspace's"
    )


def _origin_of(url: str) -> tuple[str, str, int]:
    parsed = urllib.parse.urlsplit(url)
    scheme = parsed.scheme.lower()
    return (
        scheme,
        (parsed.hostname or "").lower(),
        parsed.port or (443 if scheme == "https" else 80),
    )


def start_summary(spec: Any, options: dict[str, Any]) -> str:
    """The start line: ``endpoint=... (openai), model=..., api=...``. One
    line of a log: a server that cannot be resolved is said as written."""
    said = _Said()
    try:
        server = resolve_server(spec, dict(spec.options or {}), options)
    except Exception:
        return said.text(f"transport={HTTP_MEDIA}, model={spec.model}")
    said.key(server.key)
    key = f", key from {server.key_env}" if server.key_env else ""
    return said.text(f"{server.describe()}, model={server.model}, api={server.api}{key}")


# ── A firing ──────────────────────────────────────────────────────────────


@dataclasses.dataclass
class _Call:
    """One request: the outputs it makes, in order, and what it sends."""

    outputs: list[dict[str, Any]]
    body: dict[str, Any]
    files: list[tuple[str, tuple[str, bytes, str]]]


def image_format(head: bytes) -> str | None:
    """The format a file's first bytes say (the proposal's table)."""
    if head.startswith(b"\x89PNG\r\n\x1a\n"):
        return "png"
    if head.startswith(b"\xff\xd8\xff"):
        return "jpeg"
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return "webp"
    if head.startswith(b"GIF8"):
        return "gif"
    if head[4:8] == b"ftyp":
        return "mp4"
    return None


def image_size(data: bytes) -> tuple[int, int] | None:
    """Width and height from a PNG's, JPEG's or WebP's header, or None."""
    fmt = image_format(data[:16])
    try:
        if fmt == "png" and data[12:16] == b"IHDR":
            return int.from_bytes(data[16:20], "big"), int.from_bytes(data[20:24], "big")
        if fmt == "webp":
            chunk = data[12:16]
            if chunk == b"VP8 ":
                return (
                    int.from_bytes(data[26:28], "little") & 0x3FFF,
                    int.from_bytes(data[28:30], "little") & 0x3FFF,
                )
            if chunk == b"VP8L":
                bits = int.from_bytes(data[21:25], "little")
                return (bits & 0x3FFF) + 1, ((bits >> 14) & 0x3FFF) + 1
            if chunk == b"VP8X":
                return (
                    int.from_bytes(data[24:27], "little") + 1,
                    int.from_bytes(data[27:30], "little") + 1,
                )
        if fmt == "jpeg":
            at = 2
            while at + 9 < len(data):
                if data[at] != 0xFF:
                    return None
                marker = data[at + 1]
                length = int.from_bytes(data[at + 2 : at + 4], "big")
                if marker in (
                    0xC0,
                    0xC1,
                    0xC2,
                    0xC3,
                    0xC5,
                    0xC6,
                    0xC7,
                    0xC9,
                    0xCA,
                    0xCB,
                    0xCD,
                    0xCE,
                    0xCF,
                ):
                    return (
                        int.from_bytes(data[at + 7 : at + 9], "big"),
                        int.from_bytes(data[at + 5 : at + 7], "big"),
                    )
                at += 2 + length
    except (IndexError, ValueError):
        return None
    return None


def _read_image(role: str, path: str) -> tuple[bytes, str]:
    """An image input's bytes and media type, refused when it is no PNG,
    JPEG or WebP or is past `MAX_IMAGE_BYTES`."""
    where = Path(path)
    size = where.stat().st_size
    if size > MAX_IMAGE_BYTES:
        raise ValueError(
            f"the {role} image {path} has {size:,} bytes, more than the {MAX_IMAGE_BYTES:,} "
            "an http-media request sends"
        )
    data = where.read_bytes()
    fmt = image_format(data[:16])
    if fmt not in _MEDIA_TYPES:
        raise ValueError(
            f"the {role} image {path} is {_FORMAT_NAMES.get(fmt or '', 'not an image')}, and an "
            "image request takes a PNG, JPEG or WebP file"
        )
    return data, _MEDIA_TYPES[fmt or "png"]


def _set_path(target: dict[str, Any], dotted: str, value: Any) -> None:
    parts = dotted.split(".")
    for part in parts[:-1]:
        target = target.setdefault(part, {})
    target[parts[-1]] = value


def build_calls(
    server: Server,
    route: Route,
    *,
    prompt: str,
    negative: str | None,
    options: dict[str, Any],
    outputs: list[dict[str, Any]],
    images: dict[str, str],
) -> list[_Call]:
    """The requests of one firing: one per output port where the route
    takes a seed or makes one image a request, else one with ``n``."""
    values: dict[str, Any] = {
        option: options[option] for option in DIALECT_OPTIONS if option in options
    }
    values.pop("seed", None)
    if negative:
        values["negative_prompt"] = negative
    groups = [[out] for out in outputs] if _per_port(route) else [outputs]
    uploads: list[tuple[str, tuple[str, bytes, str]]] = []
    json_images: dict[str, Any] = {}
    for role, field in (("reference", route.image), ("mask", route.mask)):
        if role not in images or not field:
            continue
        data, media = _read_image(role, images[role])
        if route.multipart:
            uploads.append((field, (f"{role}{_suffix(media)}", data, media)))
        else:
            url = f"data:{media};base64,{base64.b64encode(data).decode('ascii')}"
            json_images[field] = [{"image_url": url}] if field == "images" else {"image_url": url}
    calls = []
    for group in groups:
        body: dict[str, Any] = {"model": server.model}
        in_prompt: dict[str, Any] = {}
        given = dict(values)
        if route.takes("seed"):
            given["seed"] = group[0]["seed"]
        for option, value in given.items():
            field = route.fields.get(option, "")
            if not field:
                continue
            if field.startswith("prompt:"):
                _set_path(in_prompt, field[len("prompt:") :], value)
            else:
                body[field] = value
        text = prompt
        if in_prompt:
            # One line: the server's pattern reads no line end inside.
            args = json.dumps(in_prompt, separators=(",", ":"), ensure_ascii=True)
            text = f"{prompt} <sd_cpp_extra_args>{args}</sd_cpp_extra_args>"
        body["prompt"] = text
        body["n"] = len(group)
        if route.output_format:
            body["output_format"] = FORMATS[group[0]["ext"]]
        if route.response_format:
            body["response_format"] = "b64_json"
        body.update(json_images)
        body.update(options.get("extra") or {})
        calls.append(_Call(outputs=group, body=body, files=uploads))
    return calls


def _suffix(media: str) -> str:
    return {"image/png": ".png", "image/jpeg": ".jpg", "image/webp": ".webp"}[media]


def _form(body: dict[str, Any]) -> dict[str, str]:
    """A body's fields as a multipart form's: text, JSON for the rest."""
    form: dict[str, str] = {}
    for key, value in body.items():
        if isinstance(value, str):
            form[key] = value
        else:
            form[key] = json.dumps(value)
    return form


@dataclasses.dataclass
class _ServerError:
    status: int
    code: str
    kind: str
    message: str
    details: Any = None


def _server_error(reply: Reply, said: _Said) -> _ServerError:
    """The error a reply says, in each dialect's shape: OpenAI's
    ``{"error": {...}}``, sd-server's ``{"error": "text"}``, FastAPI's
    ``{"detail": ...}``, or its text; the key left out before the text is
    cut."""
    code = kind = ""
    details = None
    message = ""
    try:
        doc = json.loads(reply.body)
    except ValueError:
        doc = None
    if isinstance(doc, dict):
        error = doc.get("error")
        if isinstance(error, dict):
            code = str(error.get("code") or "")
            kind = str(error.get("type") or "")
            message = str(error.get("message") or "")
            details = error.get("moderation_details")
        elif isinstance(error, str):
            code = error if " " not in error else ""
            message = str(doc.get("message") or error)
            if doc.get("code"):
                code = str(doc["code"])
        elif "detail" in doc:
            detail = doc["detail"]
            message = detail if isinstance(detail, str) else json.dumps(detail)
        elif doc.get("message"):
            message = str(doc["message"])
    if not message:
        message = reply.body.decode("utf-8", "replace").strip()
    return _ServerError(reply.status, code, kind, said.quoted(message, _QUOTED_CHARS), details)


def _retry_wait(reply: Reply, error: _ServerError, attempt: int) -> float | None:
    """How long to wait before the next attempt, or None if the request is
    not sent again: only a refusal before any work is."""
    if reply.status == 429:
        if error.code in BILLING_CODES or error.kind in BILLING_CODES:
            return None
    elif reply.status == 503:
        if reply.headers.get("x-should-retry", "").strip().lower() == "false":
            return None
    else:
        return None
    return (
        _after(reply)
        if _after(reply) is not None
        else BACKOFF_S[min(attempt - 1, len(BACKOFF_S) - 1)]
    )


def _after(reply: Reply) -> float | None:
    """The server's ``Retry-After-Ms`` or ``Retry-After`` (seconds or a
    date), capped at `RETRY_AFTER_CAP_S`."""
    import email.utils

    ms = reply.headers.get("retry-after-ms")
    seconds: float | None = None
    if ms:
        try:
            seconds = float(ms) / 1000.0
        except ValueError:
            seconds = None
    text = reply.headers.get("retry-after")
    if seconds is None and text:
        try:
            seconds = float(text)
        except ValueError:
            try:
                when = email.utils.parsedate_to_datetime(text)
                seconds = when.timestamp() - time.time()
            except (TypeError, ValueError, IndexError):
                seconds = None
    if seconds is None or seconds != seconds:
        return None
    return max(0.0, min(seconds, RETRY_AFTER_CAP_S))


def _answered(error: _ServerError, server: Server) -> str:
    code = f" {error.code}" if error.code else ""
    text = f"the {server.api} server at {server.endpoint} answered {error.status}{code}"
    if error.message:
        text += f": {error.message}"
    if error.code == "moderation_blocked" and error.details:
        text += f" (moderation: {json.dumps(error.details, sort_keys=True)})"
    return text


class Failure(RuntimeError):
    """A firing's request that failed: the message says whether it may have
    reached the server."""


def _unverified(where: str, exc: Exception) -> Failure:
    """A server whose certificate this machine does not trust: nothing was
    sent, and nothing is sent again, since a second handshake meets the same
    certificate."""
    return Failure(
        f"the certificate of {where} could not be verified ({exc}); nothing was sent, and it "
        "is not tried again: the server needs a certificate that the bundle wfpy reads "
        "trusts (certifi's, or the file SSL_CERT_FILE names)"
    )


def _send(
    session: Session,
    server: Server,
    route: Route,
    call: _Call,
    *,
    limit: int,
    instance: str,
    counts: dict[str, int],
    said: _Said,
) -> Reply:
    """One request, tried again only where it cannot have been paid for."""
    from wfpy import _http_media_client as client

    url = f"{server.endpoint}{route.path}"
    for attempt in range(1, ATTEMPTS + 1):
        counts["requests"] += 1
        try:
            if route.multipart:
                reply = session.exchange(
                    "POST", url, limit=limit, data=_form(call.body), files=call.files
                )
            else:
                reply = session.exchange("POST", url, limit=limit, json=call.body)
        except client.Interrupted:
            raise
        except client.Unverified as exc:
            raise _unverified(server.endpoint, exc) from None
        except client.NOT_SENT as exc:
            why = f"could not connect to {server.endpoint} ({exc})"
            if attempt == ATTEMPTS:
                raise Failure(f"{why}, in {ATTEMPTS} attempts") from None
            pause = BACKOFF_S[attempt - 1]
            said.line(
                f"[wfpy][agent] {instance}: {why}; trying again in {pause:g} s "
                f"(attempt {attempt + 1} of {ATTEMPTS})"
            )
            session.wait(pause)
            continue
        except client.TooLarge:
            raise Failure(
                f"the reply of {url} was larger than {limit:,} bytes, and was not read further"
            ) from None
        except client.TIMED_OUT:
            raise Failure(
                f"{url} gave no reply within timeout_ms ({session.timeout_s:g} s); the request is "
                "not sent again, since the server may have made, and billed, the image"
            ) from None
        except client.MAY_HAVE_RUN as exc:
            raise Failure(
                f"the connection to {server.endpoint} broke after the request was sent ({exc}); "
                "it is not sent again, since the server may have made, and billed, the image"
            ) from None
        if 200 <= reply.status < 300:
            return reply
        if 300 <= reply.status < 400:
            location = reply.headers.get("location")
            raise Failure(
                f"{url} answered {reply.status}, a redirect to "
                f"{_shown(location) if location else '(no location)'}, which wfpy does not "
                "follow: give the endpoint the redirect names"
            )
        error = _server_error(reply, said)
        wait = _retry_wait(reply, error, attempt)
        if wait is None or attempt == ATTEMPTS:
            message = _answered(error, server)
            if reply.status == 404 and route.missing:
                message += f"; {route.missing}"
            if wait is not None:
                message += f", in {ATTEMPTS} attempts"
            elif reply.status in (500, 502, 504):
                message += "; not sent again, since the server may have made, and billed, the image"
            raise Failure(message)
        said.line(
            f"[wfpy][agent] {instance}: {_answered(error, server)}; trying again in {wait:g} s "
            f"(attempt {attempt + 1} of {ATTEMPTS})"
        )
        session.wait(wait)
    raise AssertionError("unreachable")


def _decode(text: str) -> bytes:
    try:
        return base64.b64decode(text, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise Failure(f"the server's b64_json is not base64 ({exc})") from None


def _keep(data: bytes, output: dict[str, Any], what: str) -> dict[str, Any]:
    """Write an image the reply gave to the output's path, its format first
    checked against the port's extension. Never re-encoded."""
    if len(data) > MAX_IMAGE_BYTES:
        raise Failure(f"{what} has {len(data):,} bytes, more than {MAX_IMAGE_BYTES:,}")
    _check_format(data[:16], output, what)
    path = Path(output["path"])
    path.write_bytes(data)
    return _written(output, data)


def _check_format(head: bytes, output: dict[str, Any], what: str) -> None:
    want = FORMATS[output["ext"]]
    got = image_format(head)
    if got != want:
        raise Failure(
            f"{what} is {_FORMAT_NAMES.get(got or '', 'no image format wfpy knows')}, and output "
            f"{output['port']!r} ({output['ext']}) asks for {_FORMAT_NAMES[want]}; wfpy does "
            "not convert a server's file"
        )


def _written(output: dict[str, Any], data: bytes) -> dict[str, Any]:
    size = image_size(data)
    return {
        "port": output["port"],
        "path": output["path"],
        "format": FORMATS[output["ext"]],
        "bytes": len(data),
        "width": size[0] if size else None,
        "height": size[1] if size else None,
    }


def _fetch(
    session: Session,
    server: Server,
    url: str,
    output: dict[str, Any],
    counts: dict[str, int],
    said: _Said,
) -> dict[str, Any]:
    """An image the reply gives by URL: ``data:``, or ``http``/``https``
    fetched with one GET within the request's own deadline, no redirect
    followed, the key sent only to the endpoint's origin, at most
    `MAX_IMAGE_BYTES`; from a public endpoint, never from an address of this
    machine or of a private network."""
    from wfpy import _http_media_client as client

    what = f"the image the server gave for output {output['port']!r}"
    if url.startswith("data:"):
        _, _, payload = url.partition(",")
        if ";base64" not in url.split(",", 1)[0]:
            raise Failure(f"{what} is a data: URL that is not base64")
        return _keep(_decode(payload), output, what)
    target = urllib.parse.urljoin(server.endpoint + "/", url)
    said.userinfo(target)
    scheme = urllib.parse.urlsplit(target).scheme.lower()
    if scheme not in ("http", "https"):
        raise Failure(
            f"{what} is at a {scheme or 'relative'}: URL, and wfpy fetches http and https only"
        )
    path = Path(output["path"])
    head = bytearray()
    written = 0
    with open(path, "wb") as handle:

        def sink(chunk: bytes) -> None:
            nonlocal written
            if len(head) < 16:
                head.extend(chunk[: 16 - len(head)])
                if len(head) >= 16:
                    _check_format(bytes(head), output, what)
            handle.write(chunk)
            written += len(chunk)

        counts["fetches"] += 1
        try:
            reply = session.exchange(
                "GET",
                target,
                limit=MAX_IMAGE_BYTES,
                public_only=session.endpoint_is_public(),
                sink=sink,
                deadline_from_now=False,
            )
        except client.TooLarge:
            raise Failure(
                f"{what} at {_shown(target)} is larger than {MAX_IMAGE_BYTES:,} bytes"
            ) from None
        except client.RefusedAddress as exc:
            raise Failure(
                f"{what} is at {_shown(target)}: {exc}, and wfpy does not fetch it"
            ) from None
        except client.Unverified as exc:
            raise _unverified(f"{what} at {_shown(target)}", exc) from None
        except client.TIMED_OUT:
            raise Failure(
                f"{what} at {_shown(target)} did not come within the request's timeout_ms"
            ) from None
        except client.NOT_SENT + client.MAY_HAVE_RUN as exc:
            raise Failure(f"{what} at {_shown(target)} could not be fetched ({exc})") from None
    if 300 <= reply.status < 400:
        raise Failure(
            f"{what} at {_shown(target)} answered {reply.status}, a redirect, which wfpy does "
            "not follow"
        )
    if not 200 <= reply.status < 300:
        raise Failure(f"{what} at {_shown(target)} answered {reply.status}")
    if len(head) < 16:
        _check_format(bytes(head), output, what)
    with open(path, "rb") as reading:
        start = reading.read(64 * 1024)
    result = _written(output, start)
    result["bytes"] = written
    return result


def _shown(url: str) -> str:
    """A URL a server gave, as a message or a record says it: without its
    user name and password, nor its query and fragment, which may carry a
    signature."""
    parts = urllib.parse.urlsplit(url)
    host = parts.netloc.rpartition("@")[2]
    return urllib.parse.urlunsplit((parts.scheme, host, parts.path, "", ""))


#: A pattern of a secret in the forms `_Said` names: the one reading of a
#: printed value, shared with the ACP client's door (`_agent_text`).
_any_form = any_form


class _Said:
    """What a firing or a check gives out, the key left out: the one way a
    text leaves this module (see the module's docstring). A key is said as
    ``[key]`` in every form a text may hold it: each of its characters as
    written, percent-encoded (in either case of hex, ``+`` for a space) or
    JSON-escaped (``\\/``, ``\\uXXXX``), mixed as an encoder mixes them. The
    user name and password of a URL a server gave are left out the same
    way."""

    #: The part of a server's text that ``quoted`` reads: a reply's body can
    #: be of any size, and a line says its first characters only.
    WINDOW = 1 << 20
    #: The most characters one character of a secret is written as
    #: (percent-encoded, four bytes of UTF-8: ``%F0%9F%98%80``).
    _WIDEST = 12

    def __init__(self) -> None:
        self._hidden: list[tuple[re.Pattern[str], str]] = []
        self._longest = 0

    def key(self, key: str) -> None:
        """Leave ``key`` out of everything said from now on."""
        self._hide(key, "[key]")

    def userinfo(self, url: str) -> None:
        """Leave the ``user:password@`` of ``url`` out of everything said."""
        netloc = urllib.parse.urlsplit(url).netloc
        if "@" in netloc:
            written = netloc.rpartition("@")[0]
            for secret in {written, urllib.parse.unquote(written)}:
                self._hide(secret + "@", "")

    def _hide(self, secret: str, shown: str) -> None:
        if secret:
            self._hidden.append((_any_form(secret), shown))
            self._longest = max(self._longest, self._WIDEST * len(secret))
            # The longest first: a secret inside another goes after it.
            self._hidden.sort(key=lambda item: -len(item[0].pattern))

    def text(self, text: str) -> str:
        for pattern, shown in self._hidden:
            text = pattern.sub(shown, text)
        return text

    def quoted(self, text: str, limit: int) -> str:
        """A server's text, on one line, at most ``limit`` characters: the
        secrets replaced before any cut. Only the first ``WINDOW``
        characters are read, and of them what comes before `_cut`."""
        if len(text) > self.WINDOW:
            text = text[: self._cut(text)]
        return " ".join(self.text(text).split())[:limit]

    def _cut(self, text: str) -> int:
        """Where a text longer than ``WINDOW`` is cut: at ``WINDOW`` less
        the widest spelling of a secret, moved forward to the end of each
        secret that spans it, for as long as one does.

        Before the cut every secret is whole, so the replacement takes it
        all: one that starts before ``WINDOW - _longest`` ends within the
        window, where it is found whole. What lies after the cut is never
        said."""
        cut = max(0, self.WINDOW - self._longest)
        # A secret that spans the cut starts at most `_longest` before it.
        # Each start up to the cut is tried once, the cut moving as it goes
        # (a second secret that touches or overlaps the first counts too):
        # all of them lie in the last `2 * _longest` characters of the window.
        start = max(0, cut - self._longest)
        while start < cut:
            for pattern, _shown in self._hidden:
                found = pattern.match(text, start, self.WINDOW)
                if found:
                    cut = max(cut, found.end())
            start += 1
        return cut

    def value(self, value: Any) -> Any:
        """A debug meta or a reply: its texts said, keys included."""
        if isinstance(value, str):
            return self.text(value)
        if isinstance(value, dict):
            return {self.value(k): self.value(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [self.value(v) for v in value]
        return value

    def error(self, error: Exception | None) -> Exception | None:
        if error is None:
            return None
        said = type(error)(self.text(str(error)))
        failure = getattr(error, "failure", None)
        if isinstance(failure, FailedGeneration):  # its fields leave with it
            said.failure = failure.masked(self.value)  # type: ignore[attr-defined]
        if type(error.__cause__).__name__ == "Interrupted":
            from wfpy import _http_media_client as client

            if isinstance(error.__cause__, client.Interrupted):
                # A request the run's interrupt cancelled: the runner says it stopped.
                said.__cause__ = client.Interrupted(self.text(str(error.__cause__)))
        return said

    def line(self, text: str) -> None:
        """A line of the run's output."""
        say(self.text(text))


def invoke(
    spec: Any,
    payload_text: str,
    *,
    plan_options: dict[str, Any],
    output_ports: dict[str, Any],
    work_dir: str | None = None,
) -> tuple[str, list[Any], Exception | None, dict[str, Any]]:
    """One firing of an ``http-media`` agent, as ``_invoke_agent``'s
    4-tuple: each of its parts said by the firing's `_Said`, here and
    nowhere else."""
    said = _Said()
    response, messages, error, debug_meta = _fire(
        said,
        spec,
        payload_text,
        plan_options=plan_options,
        output_ports=output_ports,
        work_dir=work_dir,
    )
    return said.text(response), said.value(messages), said.error(error), said.value(debug_meta)


def _fire(
    said: _Said,
    spec: Any,
    payload_text: str,
    *,
    plan_options: dict[str, Any],
    output_ports: dict[str, Any],
    work_dir: str | None,
) -> tuple[str, list[Any], Exception | None, dict[str, Any]]:
    debug_meta: dict[str, Any] = {"transport": HTTP_MEDIA, "engine": "http"}
    instance = ""
    outputs: list[dict[str, Any]] = []
    counts = {"requests": 0, "fetches": 0}
    session: Session | None = None
    progress: Progress | None = None
    server: Server | None = None
    generations = plan_options.get("_wf_generations")
    try:
        payload = json.loads(payload_text)
        instance = str(plan_options.get("_wf_instance_path") or payload.get("instance") or "")
        actor_name = str(payload.get("instance") or instance.rsplit("/", 1)[-1])
        spec = gen.in_names(spec, plan_options.get("_wf_input_ports") or {})
        options: dict[str, Any] = dict(spec.options or {})
        server = resolve_server(spec, options, plan_options)
        said.key(server.key)
        fault = dialect_fault(
            server.api, options, plan_options.get("_wf_input_ports") or {}, output_ports
        )
        if fault:
            raise ValueError(fault)
        dialect = DIALECTS[server.api]
        input_ports = plan_options.get("_wf_input_ports") or {}
        route = _route(dialect, input_ports, options)
        fire_count = int(plan_options.get("_wf_fire_count", 0) or 0)
        attempt = int(plan_options.get("_wf_attempt", 0) or 0)
        base = int(options.get("seed", 0))
        names = gen.text_ports(input_ports, options, gen.HTTP_MEDIA_TRANSPORT)
        texts = gen._text_values(payload, names, input_ports)
        params = payload.get("parameters") or {}
        avoided = gen.negative_inputs(options, names)
        prompt = gen.render(
            gen.prompt_template(spec), texts, params, append=True, leave_out=avoided
        )
        negative = options.get("negative_prompt")
        negative_text = gen.render(str(negative), texts, params, append=False) if negative else None
        images = gen._image_paths(payload, gen.image_roles(input_ports, options))
        out_dir = Path(str(plan_options.get("_wf_out_dir") or work_dir or ".")) / "generated"
        out_dir.mkdir(parents=True, exist_ok=True)
        seeds: dict[str, int] = {}
        for port, pd in output_ports.items():
            ext = gen._ext(pd)
            seed = gen.firing_seed(base, instance, fire_count, attempt, port)
            seeds[port] = seed
            made = output_file(out_dir, actor_name, port, fire_count, f"__a{attempt}{ext}")
            path = made.resolve()
            outputs.append({"port": port, "path": str(path), "ext": ext, "seed": seed})
        debug_meta.update(
            api=server.api,
            endpoint=server.endpoint,
            provider=server.provider,
            modelTable=server.table,
            model=server.model,
            modelName=server.table or str(spec.model),
            keyFrom=server.key_env,
            route=route.path,
            prompt=prompt,
            negativePrompt=negative_text,
            seeds=seeds,
            seedsSent=route.takes("seed"),
            attempt=attempt,
            options=options,
        )
        calls = build_calls(
            server,
            route,
            prompt=prompt,
            negative=negative_text,
            options=options,
            outputs=outputs,
            images=images,
        )
        try:
            from wfpy import _http_media_client as client
        except ImportError:
            raise RuntimeError(
                "transport='http-media' needs httpx, from wfpy's agent extra: "
                "pip install 'wfpy[agent]'"
            ) from None

        session = client.Session(server.endpoint, server.key, float(spec.timeout_ms) / 1000.0)
        if generations is not None:
            generations.add_cancel(id(session), session.cancel)
        started = time.monotonic()
        written: list[dict[str, Any]] = []
        usages: list[Any] = []
        revised: dict[str, str] = {}
        progress = Progress(
            instance, server.model, plan_options.get("_wf_event_publish"), generations
        )
        progress.requested(server.api)
        for call in calls:
            limit = len(call.outputs) * (MAX_IMAGE_BYTES * 4 // 3 + 4096) + 1024 * 1024
            reply = _send(
                session,
                server,
                route,
                call,
                limit=limit,
                instance=instance,
                counts=counts,
                said=said,
            )
            try:
                doc = json.loads(reply.body)
            except ValueError:
                body = said.quoted(reply.body.decode("utf-8", "replace"), 200)
                raise Failure(
                    f"the reply of {server.endpoint}{route.path} is not JSON: {body!r}"
                ) from None
            data = doc.get("data") if isinstance(doc, dict) else None
            if not isinstance(data, list) or len(data) < len(call.outputs):
                count = len(data) if isinstance(data, list) else 0
                raise Failure(
                    f"the reply of {server.endpoint}{route.path} gave {count} image(s) in "
                    f"'data', for {len(call.outputs)} output port(s)"
                )
            if isinstance(doc.get("usage"), dict):
                usages.append(doc["usage"])
            for item, output in zip(data, call.outputs):
                what = f"the image the server gave for output {output['port']!r}"
                if not isinstance(item, dict):
                    raise Failure(f"{what} is not an object of 'data'")
                if isinstance(item.get("b64_json"), str) and item["b64_json"]:
                    written.append(_keep(_decode(item["b64_json"]), output, what))
                elif isinstance(item.get("url"), str) and item["url"]:
                    written.append(_fetch(session, server, item["url"], output, counts, said))
                else:
                    raise Failure(f"{what} has neither b64_json nor url")
                if isinstance(item.get("revised_prompt"), str):
                    revised[output["port"]] = item["revised_prompt"]
        took_ms = int((time.monotonic() - started) * 1000)
        progress.close()
        for item in written:
            seed = seeds[item["port"]]
            said_seed = (
                f"seed {seed}"
                if route.takes("seed")
                else f"seed not sent (api={server.api!r} takes none)"
            )
            said.line(
                f"[wfpy][agent] {instance} generated {item['port']}: {item['width']}x"
                f"{item['height']}, {said_seed}, {gen._seconds(took_ms)}, "
                f"{counts['requests']} request(s)"
            )
        if usages:
            usage = usages[0] if len(usages) == 1 else usages
            said.line(f"[wfpy][agent] {instance}: usage {json.dumps(usage, sort_keys=True)}")
            debug_meta["serverUsage"] = usage
        if revised:
            debug_meta["revisedPrompts"] = revised
        debug_meta.update(
            inferenceMs=took_ms,
            requests=counts["requests"],
            fetches=counts["fetches"],
            outputs=written,
        )
        response = {"outputs": {item["port"]: item["path"] for item in written}}
        return json.dumps(response), [], None, debug_meta
    except Exception as exc:  # noqa: BLE001 - the 4-tuple carries it
        for output in outputs:
            Path(output["path"]).unlink(missing_ok=True)
        from_client = type(exc).__module__ == "wfpy._http_media_client"
        if from_client and type(exc).__name__ == "Interrupted":
            message = (
                "interrupted: the request was cancelled (a server may still finish, and bill, it)"
            )
        else:
            its_own = from_client or isinstance(exc, Failure)
            message = str(exc) if its_own else str(gen._words_of(exc))
        error_type: type[Exception] = ValueError if isinstance(exc, ValueError) else RuntimeError
        if isinstance(exc, Failure) or from_client:
            # wfpy's own message, whole in the run's line
            # (`_validation_runtime.told_to_the_person`).
            error_type = Failure
        elif isinstance(exc, SettingRefused):
            # The server the agent names, refused (`resolve_server`): wfpy's
            # message to the person, about their files or the decorator.
            error_type = SettingRefused
        elif isinstance(exc, gen.InputRefused):
            error_type = gen.InputRefused
        debug_meta.update(requests=counts["requests"], fetches=counts["fetches"])
        name = str(spec.model or "")
        failure = FailedGeneration(
            instance=instance,
            said=message,
            engine="http",
            model={"name": name, "id": server.model if server else name, "revision": None},
            code=exc.code if isinstance(exc, gen.InputRefused) else None,
            # wfpy's own refusal of an input or a setting is about them.
            says_which=error_type is Failure and server is not None,
            ran_on=f"the image server {server.endpoint}" if server else "",
        )
        error = error_type(failure.line())
        error.failure = failure  # type: ignore[attr-defined]
        if from_client and type(exc).__name__ == "Interrupted":
            # What tells the run's line a cancel by its stop from a failure.
            error.__cause__ = exc
        return "", [], error, debug_meta
    except BaseException:
        # An interrupt raised in this thread (a firing of a control body
        # runs on the scheduler's): the sockets are shut below, the outputs
        # removed, and the interrupt goes on to the run.
        for output in outputs:
            Path(output["path"]).unlink(missing_ok=True)
        raise
    finally:
        if progress is not None:
            progress.closed = True  # an interrupt may keep this from `close`
            progress.close()
        if session is not None:
            if generations is not None:
                generations.remove_cancel(id(session))
            session.close()


# ── `wfpy models list --check` ────────────────────────────────────────────

#: The bound on the check's one request.
CHECK_TIMEOUT_S = 10.0
_CHECK_LIMIT = 4 * 1024 * 1024


def check_served(name: str, workspace: str) -> tuple[str, bool, str]:
    """What ``wfpy models list --check`` says of a ``[models.<name>]`` table
    with ``engine = "http"``, without spending money: one GET of the
    server's list of models (``<endpoint>/models``, which no server read
    bills and none generates for), with the table's key. It says whether
    the server answers, takes the key, and lists the model; a server with
    no such list (404) is taken as answering. ``(state, ready, reason)``,
    the state a key of ``cli._CHECK_SAID``; the reason said by the check's
    `_Said`."""
    said = _Said()
    state, ready, reason = _check(said, name, workspace)
    return state, ready, said.text(reason)


def _check(said: _Said, name: str, workspace: str) -> tuple[str, bool, str]:
    from wfpy import connectors

    table = connectors.load_models(workspace)[name]
    if not table.endpoint:
        return "unchecked", False, "the table names no endpoint: each agent's endpoint= does"
    key = ""
    if table.api_key_env:
        fault = key_fault(table, None)
        if fault:
            return "no-key", False, fault
        key = os.environ.get(table.api_key_env, "")
        if not key:
            return "no-key", False, f"{table.api_key_env} (api_key_env) is not set"
        said.key(key)
    try:
        from wfpy import _http_media_client as client
    except ImportError:
        return "unchecked", False, "the check needs httpx, from wfpy's agent extra"
    url = f"{table.endpoint}/models"
    session = client.Session(table.endpoint, key, CHECK_TIMEOUT_S)
    try:
        reply = session.exchange("GET", url, limit=_CHECK_LIMIT)
    except client.TooLarge:
        return "unlisted", True, f"{url} gave more than {_CHECK_LIMIT:,} bytes"
    except client.Unverified as exc:
        return "unreachable", False, str(_unverified(url, exc))
    except (*client.NOT_SENT, *client.MAY_HAVE_RUN, client.RefusedAddress) as exc:
        return "unreachable", False, f"{url}: {exc}"
    finally:
        session.close()
    model = table.model or table.name
    if reply.status in (401, 403):
        return "no-key", False, f"{url} answered {reply.status}: the key was refused"
    if reply.status in (404, 405, 501):
        return "unlisted", True, f"{url} answered {reply.status}"
    if not 200 <= reply.status < 300:
        return "unreachable", False, f"{url} answered {reply.status}"
    try:
        doc = json.loads(reply.body)
    except ValueError:
        return "unlisted", True, f"{url} answered with no JSON"
    listed = doc.get("data") if isinstance(doc, dict) else None
    if not isinstance(listed, list):
        return "unlisted", True, f"{url} answered with no list of models"
    ids = [str(item.get("id")) for item in listed if isinstance(item, dict) and item.get("id")]
    if model in ids:
        return "served", True, ""
    shown = ", ".join(ids[:10]) + (f" and {len(ids) - 10} more" if len(ids) > 10 else "")
    return "not-served", False, f"the server lists {shown or 'no model'}"
