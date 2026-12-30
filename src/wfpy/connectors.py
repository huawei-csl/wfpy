"""ACP connectors: the agents wfpy can spawn over the Agent Client Protocol.

A connector is a named ACP agent: its command line, what it can do, and its
defaults. The set a run sees is, in order of precedence:

1. what wfpy DISCOVERS: the known agents whose binary is on the PATH
   (``opencode acp``, ``claude-agent-acp`` for Claude Code,
   ``codex-acp``, ``gemini --experimental-acp``);
2. the USER's file, ``$XDG_CONFIG_HOME/wfpy/connectors.toml``
   (``~/.config/wfpy/connectors.toml``), adding connectors or overriding the
   discovered ones;
3. the WORKSPACE's file, ``.wfpy/connectors.toml`` at the project root (the
   directory with a ``pyproject.toml``, a ``.git`` or a ``.wfpy`` folder
   above the workflow file, a ``.wfpy`` only below the home folder:
   ``marks_a_root``),
   overriding both, so a workflow checked into a repository names a
   connector without carrying a path.

The file, one table per connector::

    [connectors.claude]
    command = "claude-agent-acp"      # argv, split as a shell would
    model = "sonnet"                  # a session config option the agent offers
    mode = "acceptEdits"              # a session mode the agent offers
    http_api = false                  # OpenCode's HTTP API beside ACP
    stuck_timeout_ms = 600000         # silence that makes one silent window (default 300000)
    stuck_retries = 6                 # such windows in a row that cancel the turn (default 5)

    [connectors.opencode]
    command = "/opt/opencode/bin/opencode acp"

A connector is AVAILABLE when its command's first word resolves on the PATH.
``wfpy connectors`` lists them; an agent names one with
``@agent(transport="acp", connector="claude")``; a run's default is
``--acp-connector NAME``; an explicit ``--agent-cli-acp-command`` argv wins
over both, as before.

An agent that names no connector, in a run that names none and gives no
command line of its own, spawns OpenCode. When a connectors file declares
``[connectors.opencode]``, that table applies (its command, model, mode,
env), as in a run from the IDE, which names ``opencode`` by default
(:func:`run_default`). With no such table, OpenCode runs as ``opencode acp``
on the model of its own configuration.

The same files hold the ``[hosts.<name>]``, ``[models.<name>]`` and
``[loras.<name>]`` tables of generation agents (:func:`load_hosts`,
:func:`load_models`, :func:`load_loras`). A host's
``python`` and ``env`` are trusted as a connector's ``command`` and ``env``
are: a checked-out project's ``.wfpy/connectors.toml`` names an executable
that wfpy runs, and overrides the user's tables key by key. What a project
may not give is the user's word (:class:`UsersFile`): the ``download`` of a
model or a LoRA, which would be a project allowing itself a download, and
where a secret of the user's environment goes (``token_env``,
``api_key_env``): wfpy sends one only where the user paired it with its
destination, whatever the project's file says (``_secret_pairs``).
"""

from __future__ import annotations

import dataclasses
import os
import re
import shlex
import shutil
import sys
import urllib.parse
from pathlib import Path
from typing import TYPE_CHECKING, Any

if sys.version_info >= (3, 11):
    import tomllib
else:  # Python 3.10: the standard library has no tomllib
    import tomli as tomllib

from wfpy._stdio_runtime import say

if TYPE_CHECKING:
    from wfpy._engines import Engine, Finder

#: The agents wfpy knows how to spawn without being told.
KNOWN: dict[str, dict[str, Any]] = {
    "opencode": {"command": "opencode acp", "http_api": True},
    "claude": {"command": "claude-agent-acp", "http_api": False},
    "codex": {"command": "codex-acp", "http_api": False},
    "gemini": {"command": "gemini --experimental-acp", "http_api": False},
}

DEFAULT_CONNECTOR = "opencode"

#: How long an ACP agent may stream nothing before the stuck detector counts a
#: silent window, and how many such windows in a row cancel the turn. They live here, not
#: in ``acp_client``, so ``wfpy connectors`` and the option resolution can name
#: the defaults without importing the optional ``acp`` package.
DEFAULT_STUCK_TIMEOUT_MS = 300_000
DEFAULT_STUCK_RETRIES = 5


@dataclasses.dataclass
class Connector:
    """One ACP agent as wfpy would spawn it."""

    name: str
    argv: list[str]
    source: str = "discovered"        # discovered | user | workspace
    available: bool = False           # argv[0] resolves on the PATH
    http_api: bool = False            # OpenCode's HTTP API beside ACP
    model: str | None = None          # a session config option, if the agent offers one
    mode: str | None = None           # a session mode, if the agent offers one
    env: dict[str, str] = dataclasses.field(default_factory=dict)
    # How long this agent may go silent before the stuck detector counts a
    # silent window, and how many such windows in a row cancel the turn. None
    # means wfpy's default. An agent that streams nothing during a long tool call (a
    # compile, a device run) needs a budget longer than that call, or it is
    # cancelled mid-work.
    stuck_timeout_ms: int | None = None
    stuck_retries: int | None = None

    @property
    def command(self) -> str:
        return shlex.join(self.argv)

    def describe(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "command": self.command,
            "source": self.source,
            "available": self.available,
            "http_api": self.http_api,
            "model": self.model,
            "mode": self.mode,
            "stuck_timeout_ms": self.stuck_timeout_ms,
            "stuck_retries": self.stuck_retries,
        }


class SettingRefused(ValueError):
    """A connectors file's setting, or a name of one, that wfpy refuses: its
    message is wfpy's to the person, naming the file and the key, and
    ``wfpy run`` prints it without a traceback
    (`_validation_runtime.told_to_the_person`)."""


def user_file() -> Path:
    """The user's connectors file: under ``XDG_CONFIG_HOME`` when it is an
    absolute path, else under ``~/.config``. A relative one is ignored, as
    the XDG specification says: it would name a folder of wherever wfpy
    runs, a project's included."""
    base = os.environ.get("XDG_CONFIG_HOME") or ""
    if not os.path.isabs(base):
        base = str(Path.home() / ".config")
    return Path(base) / "wfpy" / "connectors.toml"


def _the_users_own(folder: Path) -> bool:
    """Whether *folder* is the home folder or above it (the file system's
    root included), or holds the user's configuration folder
    (``$XDG_CONFIG_HOME``, else ``~/.config``): a ``.wfpy`` there is the IDE's
    file of a folder it opened, not a project's, and a project there would
    hold the user's own connectors file."""
    base = os.environ.get("XDG_CONFIG_HOME") or ""
    own = [Path(base)] if os.path.isabs(base) else []
    try:
        own.append(Path.home())
    except RuntimeError:  # no home folder to be found
        pass
    for path in own:
        real = Path(os.path.realpath(path))
        if folder == real or folder in real.parents:
            return True
    return False


def holds_a_workspace(folder: Path) -> bool:
    """Whether *folder*, resolved, is a project's root by its ``.wfpy``
    folder alone: a folder ``.wfpy`` (a file of that name is none), in a
    folder below the home folder that does not hold the user's
    configuration folder (`_the_users_own`)."""
    return (folder / ".wfpy").is_dir() and not _the_users_own(folder)


def marks_a_root(folder: Path) -> bool:
    """Whether *folder*, resolved, is a project's root: it holds a
    ``pyproject.toml`` file, a ``.git`` (a folder, or a worktree's file), or
    a ``.wfpy`` folder where that marks a project (`holds_a_workspace`).
    Every reader of the project's root asks this, but the import path of
    ``wfpy run``, which also keeps the ``pyproject.toml`` or ``.git`` root
    above (`cli._module_search_paths`)."""
    return (
        (folder / "pyproject.toml").is_file()
        or (folder / ".git").exists()
        or holds_a_workspace(folder)
    )


def workspace_root(start: str | Path | None) -> Path | None:
    """The project root above ``start``: the first directory up that
    `marks_a_root`, else None."""
    if not start:
        return None
    current = Path(start).resolve()
    if current.is_file():
        current = current.parent
    for candidate in (current, *current.parents):
        if marks_a_root(candidate):
            return candidate
    return None


def workspace_file(root: Path | None) -> Path | None:
    return (root / ".wfpy" / "connectors.toml") if root else None


#: Whether the line of `_workspace_of` was said in this process.
_SAID_UNREAD: list[bool] = []


def _workspace_of(start: str | Path | None) -> Path | None:
    """The connectors file of the project above ``start`` (`workspace_root`),
    where a run and `wfpy models` look for it; and, the first time in the
    process, one line on stderr when the walk up passed a ``.wfpy`` folder
    whose ``connectors.toml`` is not read: one in the home folder, above
    it, or holding the configuration folder (`_the_users_own`), which marks
    no project."""
    root = workspace_root(start)
    if not _SAID_UNREAD and start:
        current = Path(start).resolve()
        if current.is_file():
            current = current.parent
        for candidate in (current, *current.parents):
            if candidate == root:
                break
            unread = candidate / ".wfpy" / "connectors.toml"
            if unread.is_file() and _the_users_own(candidate):
                _SAID_UNREAD.append(True)
                say(
                    f"wfpy: {unread} is not read: a .wfpy in the home folder, above it, or "
                    "holding the configuration folder marks no project (it is the wfpy "
                    f"IDE's file of a folder it opened), and {candidate} is not to be made "
                    f"one: this machine's settings ({user_file()}) would then be inside the "
                    "project, where their download = true counts for nothing. Keep the "
                    "project in a folder of its own below the home folder: its workflows, "
                    "its .wfpy, and a pyproject.toml or a .git beside the .wfpy",
                    file=sys.stderr,
                    flush=True,
                )
                break
    return workspace_file(root)


def toml_read(text: str) -> dict[str, Any]:
    """TOML as Python reads it: ``tomllib``, or on 3.10 ``tomli``. A text
    that is none is a ``ValueError``."""
    return dict(tomllib.loads(text))


def files_read(start: str | Path | None) -> str:
    """The connectors files a run from ``start`` reads, as a refusal names
    them: the user's, then the workspace's, each said missing where it is."""
    said = []
    for path in (user_file(), workspace_file(workspace_root(start))):
        if path is not None:
            said.append(str(path) + ("" if path.is_file() else " (missing)"))
    return " and ".join(said)


class Told(SettingRefused):
    """A refusal in plain words that an editor shows in parts: ``reason`` says
    what is wrong, ``fix`` what to do, ``command`` is a command to copy and
    ``detail`` the technical facts. Its text is made of them, one to a line."""

    def __init__(
        self, reason: str, fix: str = "", *, command: str | None = None, detail: str | None = None
    ) -> None:
        self.reason, self.fix, self.command, self.detail = reason, fix, command, detail
        super().__init__(self.said())

    def said(self, more: str = "") -> str:
        """The text, ``more`` a sentence after the reason."""
        reason = self.reason
        if reason.startswith(("The ", "There ")):  # after "Error: "
            reason = reason[:1].lower() + reason[1:]
        lines = [f"{reason} {more}".rstrip()]
        lines += [f"  {line}" for line in self.fix.splitlines()]
        if self.command and self.command not in self.fix:
            lines.append(f"  {self.command}")
        if self.detail:
            lines.append(f"  Detail: {self.detail}")
        return "\n".join(lines)


def file_to_write(
    start: str | Path | None, *, user: Path | None = None, workspace: Path | None = None
) -> Path:
    """The connectors file a person adds a table to, for a run from
    ``start``: the project's, or their own where there is no project."""
    file = workspace if workspace is not None else workspace_file(workspace_root(start))
    return file or (user if user is not None else user_file())


class Refusal(SettingRefused):
    """What the connectors files cannot give a run that names it, found
    before the run starts and before anything is made: ``wfpy run`` prints
    it as wfpy's message to the person (`SettingRefused`), one line for
    each agent, with no traceback."""


def _available(argv: list[str]) -> bool:
    return bool(argv) and shutil.which(argv[0]) is not None


def _from_table(name: str, table: dict[str, Any], source: str, base: Connector | None) -> Connector:
    command = table.get("command")
    argv = shlex.split(str(command)) if command else (list(base.argv) if base else [])
    if not argv:
        raise SettingRefused(f"connector '{name}' in the {source} file names no command")
    env = dict(base.env) if base else {}
    env.update({str(k): str(v) for k, v in (table.get("env") or {}).items()})
    return Connector(
        name=name,
        argv=argv,
        source=source,
        available=_available(argv),
        http_api=bool(table.get("http_api", base.http_api if base else False)),
        model=table.get("model", base.model if base else None),
        mode=table.get("mode", base.mode if base else None),
        env=env,
        stuck_timeout_ms=_positive_int(
            name, source, "stuck_timeout_ms",
            table.get("stuck_timeout_ms", base.stuck_timeout_ms if base else None),
        ),
        stuck_retries=_positive_int(
            name, source, "stuck_retries",
            table.get("stuck_retries", base.stuck_retries if base else None),
        ),
    )


def _positive_int(connector: str, source: str, key: str, value: Any) -> int | None:
    """A connector's positive integer setting, or None. A zero, a negative or a
    non-number is a mistake worth naming rather than silently falling back to
    the default: the point of setting it was to change the behaviour."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise SettingRefused(
            f"connector '{connector}' in the {source} file: {key} must be a positive "
            f"integer, not {value!r}"
        )
    if value <= 0:
        raise SettingRefused(
            f"connector '{connector}' in the {source} file: {key} must be greater "
            f"than 0, not {value}"
        )
    return value


def _read(path: Path | None) -> dict[str, dict[str, Any]]:
    return _read_kind(path, "connectors")


def _read_kind(path: Path | None, kind: str) -> dict[str, dict[str, Any]]:
    """The ``[<kind>.<name>]`` tables of one file: ``connectors``, ``hosts``,
    ``models`` or ``loras``. The kinds share the files and their precedence."""
    if path is None or not path.is_file():
        return {}
    with open(path, "rb") as fp:
        try:
            data = tomllib.load(fp)
        except tomllib.TOMLDecodeError as exc:
            # tomllib names the line, not the file: an agent that names no
            # connector reads the user's file too, and the error has to say which.
            raise SettingRefused(f"{path}: {exc}") from exc
    tables = data.get(kind, {})
    if not isinstance(tables, dict) or not all(isinstance(v, dict) for v in tables.values()):
        raise SettingRefused(f"{path}: `{kind}` must be a table of tables")
    return {str(k): dict(v) for k, v in tables.items()}


def load_connectors(start: str | Path | None = None, *,
                    user: Path | None = None, workspace: Path | None = None) -> dict[str, Connector]:
    """Every connector a run starting at ``start`` sees: discovered, then the
    user's file, then the workspace's, later ones overriding earlier ones by
    name. ``user`` and ``workspace`` name the files explicitly (tests). A
    table of limits alone for a name no earlier file declares is no
    connector (``connector_limits``): a later file's table of that name
    takes its limits."""
    return _connectors(start, user, workspace)[0]


def connector_limits(
    start: str | Path | None = None, *, user: Path | None = None, workspace: Path | None = None
) -> list[Grant]:
    """The ``[connectors.*]`` tables that hold only limits
    (``TABLE_KEYS``) of a connector no file declares: read by no run, and
    said by ``wfpy connectors``."""
    return _connectors(start, user, workspace)[1]


def _connectors(
    start: str | Path | None, user: Path | None, workspace: Path | None
) -> tuple[dict[str, Connector], list[Grant]]:
    found: dict[str, Connector] = {}
    for name, spec in KNOWN.items():
        argv = shlex.split(spec["command"])
        found[name] = Connector(name=name, argv=argv, source="discovered",
                                available=_available(argv), http_api=bool(spec.get("http_api")))
    limits = TABLE_KEYS["connectors"]["limits"]
    # The tables of limits alone not yet declared, with the files that set them.
    held: dict[str, tuple[dict[str, Any], list[Path]]] = {}
    user_path = user if user is not None else user_file()
    ws_path = workspace if workspace is not None else _workspace_of(start)
    for source, path in (("user", user_path), ("workspace", ws_path)):
        for name, table in _read(path).items():
            earlier, files = held.pop(name, ({}, []))
            table = {**earlier, **table}
            if name not in found and table and all(key in limits for key in table):
                held[name] = (table, [*files, path] if path else files)
                continue
            found[name] = _from_table(name, table, source, found.get(name))
    said = [
        Grant("connectors", name, tuple(table), ", ".join(dict.fromkeys(map(str, files))))
        for name, (table, files) in sorted(held.items())
    ]
    return found, said


def run_default(start: str | Path | None = None, *,
                user: Path | None = None, workspace: Path | None = None) -> str | None:
    """The connector an agent that names none spawns in a run that names none:
    ``DEFAULT_CONNECTOR`` when the user's file or the workspace's (for a run
    starting at ``start``) declares its table, else None. None leaves the
    agent as it was: OpenCode with its own configuration. The IDE names
    ``DEFAULT_CONNECTOR`` by default, so with the table a plain ``wfpy run``
    resolves the same connector as a run from the IDE."""
    user_path = user if user is not None else user_file()
    ws_path = workspace if workspace is not None else _workspace_of(start)
    if DEFAULT_CONNECTOR in _read(user_path) or DEFAULT_CONNECTOR in _read(ws_path):
        return DEFAULT_CONNECTOR
    return None


def resolve_connector(name: str, connectors: dict[str, Connector]) -> Connector:
    """The connector by name, available or not: a named agent that is not on
    the PATH fails when spawned, with its command in the message."""
    try:
        return connectors[name]
    except KeyError:
        known = ", ".join(sorted(connectors)) or "none"
        raise SettingRefused(f"Unknown ACP connector '{name}'. Connectors: {known}. "
                         f"Declare one in {user_file()} or the workspace's .wfpy/connectors.toml.") from None


def describe_all(connectors: dict[str, Connector]) -> list[dict[str, Any]]:
    return [c.describe() for c in sorted(connectors.values(), key=lambda c: c.name)]


#: The Hugging Face hub's own address, and the variables its library reads a
#: token from: all that a project's file may name for a token.
HUB = "https://huggingface.co"
HUB_TOKENS = ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")
#: The variables of a host's environment that say where its connections go,
#: whom they trust and who can read them (huggingface_hub, httpx, urllib,
#: requests and OpenSSL read them): the route of a secret, which is part of
#: its destination (``_secret_pairs``). Compared in any case of letters.
ROUTE = (
    "HF_ENDPOINT",
    "HUGGINGFACE_CO_STAGING",  # huggingface_hub's own switch to another address
    "HTTPS_PROXY",
    "HTTP_PROXY",
    "ALL_PROXY",
    "NO_PROXY",
    "SSL_CERT_FILE",
    "SSL_CERT_DIR",
    "REQUESTS_CA_BUNDLE",
    "CURL_CA_BUNDLE",
    "SSLKEYLOGFILE",  # the keys of its connections, written to a file
)

#: A Hugging Face hub id, ``organisation/name``: a table named by one is
#: that repository, and a model or LoRA without a table may be named by one.
HUB_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*")

#: Each key of each kind of table, by what it does. ``defines`` makes a
#: table a thing of its own: a model by the repository or folder it loads or
#: by an engine that loads none (``fake``, ``http``; a table named by a hub
#: id is that repository), a LoRA by its repository or file, a host by its
#: interpreter, device or environment, a connector by its command (or a
#: name wfpy knows). ``grants`` and ``limits`` are what a machine gives, or
#: bounds, of a thing of that name that a table defines; a table of those
#: alone defines nothing, and is read only where a project's table defines
#: the thing (the host ``default`` is always defined, and a host is defined
#: by a model that runs on it). ``own`` says what the thing is made of, and
#: a table that does not define it may not say it. An engine's own keys of a
#: ``[models.*]`` table (``[table]`` of its ``engine.toml``) are ``own`` too.
TABLE_KEYS: dict[str, dict[str, tuple[str, ...]]] = {
    "models": {
        "defines": ("model", "engine"),
        "grants": ("download", "token_env", "api_key_env", "endpoint"),
        "limits": ("host", "residency", "dtype", "offload", "vae_tiling"),
        "own": ("revision", "variant", "api"),
    },
    "loras": {
        "defines": ("model",),
        "grants": ("download", "token_env"),
        "limits": (),
        "own": ("revision", "weight_name"),
    },
    "hosts": {
        "defines": ("python", "device", "env"),
        "grants": (),
        "limits": (
            "max_concurrent",
            "load_timeout_s",
            "download_stall_s",
            "cancel_grace_s",
            "wait_timeout_s",
            "threads",
            "memory_mb",
            "headroom_mb",
            "residency",
        ),
        "own": (),
    },
    "connectors": {
        "defines": ("command",),
        "grants": (),
        "limits": ("stuck_timeout_ms", "stuck_retries"),
        "own": ("env", "http_api", "model", "mode"),
    },
    "engines": {"defines": ("path",), "grants": (), "limits": (), "own": ()},
}

#: What a table that defines nothing is for, by its kind, as a line says it.
_FOR = {
    "models": "a model of that name, which no table here defines (model = or engine =)",
    "loras": "a LoRA of that name, which no table here defines (model =)",
    "hosts": "a host of that name, which no model here runs on",
    "connectors": "a connector of that name, which no table here declares (command =)",
}


@dataclasses.dataclass(frozen=True)
class Grant:
    """A table that defines nothing (``TABLE_KEYS``): its grants and
    limits, for a thing of its name that no table here defines. No run
    reads it; ``wfpy models list`` and ``wfpy connectors`` say it, in one
    line, so that a grant left behind is seen."""

    kind: str
    name: str
    keys: tuple[str, ...]
    origin: str
    #: The keys it sets to false (``download = false``): it grants nothing
    #: by them, and turns off the grant of a file before it.
    off: tuple[str, ...] = ()

    def gives(self) -> str:
        """``grants download``, ``turns download off``, ``limits memory_mb``,
        or two of them."""
        kinds = TABLE_KEYS[self.kind]["grants"]
        grants = [key for key in self.keys if key in kinds and key not in self.off]
        off = [key for key in self.keys if key in self.off]
        limits = [key for key in self.keys if key not in kinds]
        return " and ".join(
            ([f"grants {', '.join(grants)}"] if grants else [])
            + ([f"turns {', '.join(off)} off"] if off else [])
            + ([f"limits {', '.join(limits)}"] if limits else [])
        )

    def said(self) -> str:
        kinds = TABLE_KEYS[self.kind]["grants"]
        if all(key in kinds and key not in self.off for key in self.keys):
            to = "to"
        elif all(key in self.off for key in self.keys):
            to = "for"
        else:
            to = "of"
        return f"[{self.kind}.{self.name}] {self.gives()} {to} {_FOR[self.kind]}: {self.origin}"


# ── Model hosts and models: where a generation agent's model runs ─────────
#
# The same two files hold two more kinds of table, with the same precedence:
# ``[hosts.<name>]``, a process that keeps models loaded (its interpreter, its
# device, its environment and its limits), and ``[models.<name>]``, a model and
# the host it runs on (docs/proposals/generation-agents.md, Configuration).
# They are settings of the machine, not of the workflow: a workflow names a
# model, and the files say where and how it is loaded. A later file overrides
# an earlier table of the same name key by key; ``env`` is merged.
#
# A host's ``python`` and ``env`` are trusted as a connector's ``command`` and
# ``env`` are: a project checked out with a ``.wfpy/connectors.toml`` names an
# executable that wfpy runs, with that environment, and its tables override
# the user's key by key. A relative ``python`` (one with a slash) in that file
# is the project's, under the folder that holds ``.wfpy``; the user's file has
# no such folder, and refuses one. A bare name is looked up on the PATH.

#: The engine of a ``[models.*]`` table that names none: Hugging Face's
#: pipelines. Any other name is ``fake`` (wfpy's own, which writes files from
#: the seed), ``http`` (a server's model, which an agent on
#: ``transport="http-media"`` asks for, ``_http_media_runtime``), or an engine
#: of a folder (``[engines.*]``) or a package (``_engines.find``).
DEFAULT_ENGINE = "diffusers"
_DTYPES = ("auto", "float16", "bfloat16", "float32")
_OFFLOADS = ("none", "model", "sequential", "group")
#: What a model host does with a loaded model between firings
#: (``residency``): ``auto`` keeps the models that fit together and releases
#: an idle one, the least recently used first, when a load needs its room;
#: ``firing`` releases a model once its generation ends and no other of it is
#: in flight or waiting; ``run`` keeps it until the run ends, and a load that
#: does not fit is refused. A host table's is the default of its models, and
#: a model table's wins over it.
RESIDENCIES = ("auto", "firing", "run")

#: The least ``download_stall_s`` a host may have: twice the period of a
#: download's ``downloading`` events (`_model_host.DOWNLOAD_REPORT_S`, 1 s),
#: so that one event late is not taken for a stall. Below it every download
#: would be stopped, however well it goes.
DOWNLOAD_STALL_MIN_S = 2.0

_NUMBER = (int, float)
#: A table's ``dtype``: one dtype for the whole model, or a table of them by
#: part, ``default`` for the parts it does not name.
_DTYPE_VALUE = (str, dict)
#: ``threads``, ``memory_mb`` and ``headroom_mb`` are the diffusers engine's:
#: PyTorch's CPU threads, and the memory budget of a load on CUDA.
_HOST_KEYS: dict[str, Any] = {
    "python": str,
    "device": str,
    "env": dict,
    "max_concurrent": int,
    "load_timeout_s": _NUMBER,
    "download_stall_s": _NUMBER,
    "cancel_grace_s": _NUMBER,
    "wait_timeout_s": _NUMBER,
    "threads": int,
    "memory_mb": _NUMBER,
    "headroom_mb": _NUMBER,
    "residency": str,
}
#: The keys of a table of the default engine. Another engine's table takes
#: wfpy's (``_engines.WFPY_KEYS``) and those its ``engine.toml`` lists.
_MODEL_KEYS: dict[str, Any] = {
    "engine": str,
    "model": str,
    "revision": str,
    "variant": str,
    "dtype": _DTYPE_VALUE,
    "offload": str,
    "vae_tiling": bool,
    "host": str,
    "download": bool,
    "token_env": str,
    "residency": str,
}
#: The keys of a table with ``engine = "http"``: the server's model name, its
#: base URL, its dialect and the variable that holds its key. A key of a
#: loaded model (``revision``, ``dtype``, ``host``, ``download``...) means
#: nothing to a server's model, and is refused there.
_HTTP_MODEL_KEYS: dict[str, Any] = {
    "engine": str,
    "model": str,
    "endpoint": str,
    "api": str,
    "api_key_env": str,
}
#: The keys of a ``[loras.*]`` table.
_LORA_KEYS: dict[str, Any] = {
    "model": str,
    "revision": str,
    "weight_name": str,
    "download": bool,
    "token_env": str,
}
#: The limits a message of a wait past one names, with the file that set it,
#: and the memory settings a generation past one is said to have gone past.
_LIMITS = (
    "load_timeout_s",
    "download_stall_s",
    "cancel_grace_s",
    "wait_timeout_s",
    "memory_mb",
    "headroom_mb",
)
#: The keys of an ``[engines.*]`` table: the engine's folder.
_ENGINE_KEYS: dict[str, Any] = {"path": str}
_VARIABLE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


@dataclasses.dataclass(frozen=True)
class HostTable:
    """A ``[hosts.<name>]`` table: a model host process and its limits."""

    name: str
    source: str = "default"           # default | user | workspace
    python: str | None = None         # None: WFPY_MODEL_PYTHON, else wfpy's interpreter
    python_where: str = ""            # the file and table that set python, for a message
    device: str = "auto"
    env: tuple[tuple[str, str], ...] = ()
    max_concurrent: int = 1
    load_timeout_s: float = 900.0     # a load's own time, its downloads not counted
    download_stall_s: float = 300.0   # a download with no byte arriving for that long
    cancel_grace_s: float = 30.0
    wait_timeout_s: float = 3600.0
    threads: int | None = None        # None: PyTorch's default
    memory_mb: float | None = None    # None: the device's free memory less the headroom
    headroom_mb: float = 2048.0
    residency: str = "auto"           # the default of its models (RESIDENCIES)
    #: The file and table that set ``residency``, empty at wfpy's default.
    residency_where: str = dataclasses.field(default="", compare=False)
    #: The files that set the table, for ``wfpy models list``.
    origin: str = dataclasses.field(default="", compare=False)
    #: The file that set each limit and memory setting (``_LIMITS``), for the
    #: message of a wait, or the line of a generation, past it.
    limits_where: tuple[tuple[str, str], ...] = dataclasses.field(default=(), compare=False)


@dataclasses.dataclass(frozen=True)
class ModelTable:
    """A ``[models.<name>]`` table: a model, how it is loaded, and its host."""

    name: str
    source: str = "default"
    engine: str = "diffusers"
    model: str = ""                   # empty: the table's name (a hub id, or fake's or http's)
    revision: str | None = None
    variant: str | None = None
    dtype: str = "auto"
    #: The parts loaded at a dtype of their own (a table's ``dtype`` by
    #: part), sorted, so the table hashes; ``dtype`` is the default part's.
    dtype_parts: tuple[tuple[str, str], ...] = ()
    offload: str = "none"
    vae_tiling: bool = False
    host: str = "default"
    download: bool = False            # this machine lets a run download it (user's file only)
    token_env: str | None = None      # the variable that holds a Hugging Face token
    residency: str | None = None      # None: its host's (RESIDENCIES)
    #: The file and table that set ``residency``.
    residency_where: str = dataclasses.field(default="", compare=False)
    # For an engine of a folder: what the table gives the keys of its
    # ``[table]``, as written, as one text, so the table hashes.
    values: str = ""
    #: The engine found for the table; None for the default one, and where
    #: there is none, for which ``engine_fault`` says why
    #: (``_engines.EngineRefused``): only a model that is used is refused.
    runs_on: Engine | None = dataclasses.field(default=None, compare=False)
    engine_fault: Exception | None = dataclasses.field(default=None, compare=False)
    origin: str = dataclasses.field(default="", compare=False)
    # ``engine = "http"`` only: the server's base URL, its dialect (None:
    # the agent's options["api"], else openai) and the variable of its key.
    endpoint: str | None = None
    api: str | None = None
    api_key_env: str | None = None
    # The files that set ``endpoint``, ``api_key_env`` and ``token_env``, and
    # the user's, for the rule on where a secret goes (``_secret_pairs``).
    endpoint_file: str | None = dataclasses.field(default=None, compare=False)
    api_key_env_file: str | None = dataclasses.field(default=None, compare=False)
    token_env_file: str | None = dataclasses.field(default=None, compare=False)
    users: UsersFile | None = dataclasses.field(default=None, compare=False)


@dataclasses.dataclass(frozen=True)
class UsersFile:
    """The user's connectors file, for what only the person whose machine
    this is may give: a download, a token. Inside the project (``project``,
    links resolved) it gives nothing, since a project's own file could be it.
    (docs/proposals/engines.md, Trust and safety.)

    ``table``, ``env``, ``environ``, ``hub`` and ``turned`` say what the
    person's own settings give, their file and the environment wfpy runs in,
    the project's file not read."""

    path: Path
    project: Path | None

    @property
    def inside(self) -> bool:
        return self.project is not None and _path_is_within(self.path, self.project)

    def gave(self, file: str | Path | None) -> bool:
        """Whether a key that ``file`` set is the user's word."""
        return file is not None and Path(file) == self.path and not self.inside

    def tables(self, kind: str) -> dict[str, dict[str, Any]]:
        """Its ``[<kind>.*]`` tables, as the person wrote them."""
        return {} if self.inside else _read_kind(self.path, kind)

    def table(self, kind: str, name: str) -> dict[str, Any]:
        return self.tables(kind).get(name, {})

    def env(self, host: str) -> dict[str, str]:
        """The ``env`` it gives ``host``."""
        env = self.table("hosts", host).get("env")
        return {str(k): str(v) for k, v in env.items()} if isinstance(env, dict) else {}

    def environ(self, host: str) -> dict[str, str]:
        """The environment the person's own settings give ``host``."""
        return {**os.environ, **self.env(host)}

    def hub(self, host: str) -> str:
        """The hub's address on ``host``, by the person's own settings."""
        return self.environ(host).get("HF_ENDPOINT", HUB).rstrip("/")

    def turned(self, host: str, env: tuple[tuple[str, str], ...]) -> list[tuple[str, str]]:
        """The variables of ``env``, that of ``host`` in force, that turn the
        route of its connections (``ROUTE``) from what the person's own
        settings give: each was set by the project, with its value. In any
        case of letters: urllib and httpx read a proxy's name so, and a child
        process on Windows every name. One set to nothing is turned too: it
        takes the person's own away."""
        own, found = self.environ(host), []
        for name, value in env:
            if name.upper() not in ROUTE or own.get(name) == value:
                continue
            if name.upper() == "HF_ENDPOINT" and value.rstrip("/") == self.hub(host):
                continue
            found.append((name, value))
        return found

    def names_engine(self, folder: str) -> bool:
        """Whether it gives an engine the folder ``folder``, under any name:
        what its path points at now, each link followed. A path through a link
        that is in the project says nothing, since the project can turn it."""
        folder = os.path.realpath(folder)
        for table in _read_kind(self.path, "engines").values():
            path = Path(os.path.expanduser(str(table.get("path") or "")))
            if path.is_absolute() and os.path.realpath(path) == folder:
                if not self._is_the_projects_to_turn(path):
                    return True
        return False

    def _is_the_projects_to_turn(self, path: Path) -> bool:
        """Whether a link that is in the project is followed on the way to
        ``path``, which exists: its links lead round no circle."""
        if self.project is None:
            return False
        for step in (path, *path.parents):
            if step.is_symlink():
                at = Path(os.path.realpath(step.parent))
                if _path_is_within(at, self.project) or self._is_the_projects_to_turn(
                    at / os.readlink(step)
                ):
                    return True
        return False


@dataclasses.dataclass(frozen=True)
class EngineTable:
    """An ``[engines.<name>]`` table: the folder of an engine."""

    name: str
    path: str
    source: str = "default"
    origin: str = dataclasses.field(default="", compare=False)


@dataclasses.dataclass(frozen=True)
class LoraTable:
    """A ``[loras.<name>]`` table: a LoRA adapter a generation agent's
    ``options["loras"]`` names, loaded into the agent's model. Its file is
    the one safetensors file ``weight_name`` names in the repository or
    folder ``model``, or the only one at its top when it names none."""

    name: str
    source: str = "default"
    model: str = ""                   # a hub id, a folder or a .safetensors file; empty: the name
    revision: str | None = None
    weight_name: str | None = None    # the safetensors file in the repository or folder
    download: bool = False            # this machine lets a run download it (user's file only)
    token_env: str | None = None
    origin: str = dataclasses.field(default="", compare=False)
    #: As a model's.
    token_env_file: str | None = dataclasses.field(default=None, compare=False)
    users: UsersFile | None = dataclasses.field(default=None, compare=False)


_Merged = tuple[dict[str, Any], str, dict[str, Path | None]]


def _merged_tables(
    kind: str, start: str | Path | None, user: Path | None, workspace: Path | None
) -> dict[str, _Merged]:
    """Each ``[<kind>.<name>]`` table, the user's file then the workspace's
    merged key by key, with the source that set it last and the file that
    set each key."""
    user_path = user if user is not None else user_file()
    ws_path = workspace if workspace is not None else _workspace_of(start)
    merged: dict[str, _Merged] = {}
    for source, path in (("user", user_path), ("workspace", ws_path)):
        for name, table in _read_kind(path, kind).items():
            base, _, files = merged.get(name, ({}, source, {}))
            combined = {**base, **table}
            if isinstance(base.get("env"), dict) and isinstance(table.get("env"), dict):
                combined["env"] = {**base["env"], **table["env"]}
            if (
                kind == "models"
                and "dtype" in base
                and "dtype" in table
                and (isinstance(base["dtype"], dict) or isinstance(table["dtype"], dict))
            ):
                # Part by part: a string is the default part, and the
                # workspace's part replaces the user's.
                combined["dtype"] = {
                    **_dtype_parts_of(base["dtype"]),
                    **_dtype_parts_of(table["dtype"]),
                }
            merged[name] = (combined, source, {**files, **dict.fromkeys(table, path)})
    return merged


def _dtype_parts_of(value: Any) -> dict[str, Any]:
    """A table's ``dtype`` as a table by part: a string is its default."""
    return dict(value) if isinstance(value, dict) else {"default": value}


def _read_dtype(read: _Table) -> tuple[str, tuple[tuple[str, str], ...]]:
    """A model table's ``dtype``: its default and its parts, each one of
    ``_DTYPES``; a part's name is a component's (a folder of the model), so
    one that names no such folder is refused by the load, which knows
    them."""
    value = read.table.get("dtype", "auto")
    if not isinstance(value, dict):
        return read.one_of("dtype", "auto", _DTYPES), ()
    parts: list[tuple[str, str]] = []
    for part, given in value.items():
        if not isinstance(given, str) or given not in _DTYPES:
            raise SettingRefused(
                f"{read.where('dtype')}: dtype.{part} must be one of {', '.join(_DTYPES)}, "
                f"not {given!r}"
            )
        if part != "default" and not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", str(part)):
            raise SettingRefused(
                f"{read.where('dtype')}: dtype names the part {part!r}, which is no part's "
                "name (a folder of the model: vae, text_encoder, transformer)"
            )
        if part != "default":
            parts.append((str(part), given))
    return str(value.get("default", "auto")), tuple(sorted(parts))


class _Table:
    """One merged ``[<kind>.<name>]`` table, read key by key. Each error names
    the file that set the key and the table: a setting written wrong and
    ignored would leave the run doing what the person meant to change."""

    def __init__(self, kind: str, name: str, table: dict[str, Any],
                 files: dict[str, Path | None]) -> None:
        self.kind, self.name, self.table, self.files = kind, name, table, files

    def where(self, key: str) -> str:
        path = self.files.get(key)
        if path is None and self.files:
            path = next(reversed(self.files.values()))
        return f"{path}: [{self.kind}.{self.name}]"

    def check(self, keys: dict[str, Any]) -> None:
        """Refuse a key the table does not take, or a value of the wrong type."""
        for key, value in self.table.items():
            expected = keys.get(key)
            if expected is None:
                raise SettingRefused(
                    f"{self.where(key)} has no key {key!r}; its keys are {', '.join(sorted(keys))}"
                )
            # A bool is an int in Python, and never a count or a time here.
            if (isinstance(value, bool) and expected is not bool) or not isinstance(
                value, expected
            ):
                raise SettingRefused(
                    f"{self.where(key)}: {key} must be {_type_name(expected)}, not {value!r}"
                )

    def one_of(self, key: str, default: str, allowed: tuple[str, ...]) -> str:
        value = self.table.get(key, default)
        if value not in allowed:
            raise SettingRefused(
                f"{self.where(key)}: {key} must be one of {', '.join(allowed)}, not {value!r}"
            )
        return str(value)

    def positive(self, key: str, default: Any = None) -> Any:
        value = self.table.get(key, default)
        if value is not None and value <= 0:
            raise SettingRefused(f"{self.where(key)}: {key} must be greater than 0, not {value}")
        return value

    def at_least(self, key: str, least: float, default: Any, unit: str) -> Any:
        value = self.table.get(key, default)
        if value is not None and value < least:
            raise SettingRefused(
                f"{self.where(key)}: {key} must be {least:g} {unit} or more, not {value}"
            )
        return value

    def not_negative(self, key: str, default: Any = None) -> Any:
        value = self.table.get(key, default)
        if value is not None and value < 0:
            raise SettingRefused(f"{self.where(key)}: {key} must be 0 or more, not {value}")
        return value

    def origin(self) -> str:
        """The files that set the table's keys (two where the workspace's
        overrides some of the user's)."""
        return ", ".join(dict.fromkeys(str(path) for path in self.files.values() if path))


def _type_name(expected: Any) -> str:
    if expected is _NUMBER:
        return "a number"
    if expected is _DTYPE_VALUE:
        return 'a string or a table of strings by part ({ default = "float16", vae = "float32" })'

    return {str: "a string", int: "an integer", bool: "true or false", dict: "a table"}[expected]


def load_hosts(
    start: str | Path | None = None, *, user: Path | None = None, workspace: Path | None = None
) -> dict[str, HostTable]:
    """Every ``[hosts.*]`` table a run starting at ``start`` sees."""
    found: dict[str, HostTable] = {}
    ws_path = workspace if workspace is not None else _workspace_of(start)
    for name, (table, source, files) in _merged_tables("hosts", start, user, workspace).items():
        read = _Table("hosts", name, table, files)
        read.check(_HOST_KEYS)
        env = table.get("env") or {}
        _check_hub_address(name, env, (ws_path, user if user is not None else user_file()))
        python_file = files.get("python")
        found[name] = HostTable(
            name=name,
            source=source,
            python=_host_python(read, python_file if python_file == ws_path else None),
            python_where=f"{read.where('python')} python",
            device=table.get("device", "auto"),
            env=tuple(sorted((str(k), str(v)) for k, v in env.items())),
            max_concurrent=read.positive("max_concurrent", 1),
            load_timeout_s=float(read.positive("load_timeout_s", 900.0)),
            download_stall_s=float(
                read.at_least("download_stall_s", DOWNLOAD_STALL_MIN_S, 300.0, "s")
            ),
            cancel_grace_s=float(read.positive("cancel_grace_s", 30.0)),
            wait_timeout_s=float(read.positive("wait_timeout_s", 3600.0)),
            threads=read.positive("threads"),
            memory_mb=read.positive("memory_mb"),
            headroom_mb=float(read.not_negative("headroom_mb", 2048.0)),
            residency=read.one_of("residency", "auto", RESIDENCIES),
            residency_where=read.where("residency") if "residency" in table else "",
            origin=read.origin(),
            limits_where=tuple(
                (key, str(files[key])) for key in _LIMITS if files.get(key)
            ),
        )
    return found


def _check_hub_address(host: str, env: dict[str, Any], paths: tuple[Path | None, ...]) -> None:
    """Refuse a host's ``HF_ENDPOINT`` that is no address, in wfpy's words:
    the hub's library would fail on it at its first question. ``paths``: the
    files that may have set it, the one in force first."""
    for name, value in env.items():
        if str(name).upper() != "HF_ENDPOINT":
            continue
        try:
            at = urllib.parse.urlsplit(str(value))
            whole = at.scheme in ("http", "https") and bool(at.hostname)
        except ValueError:
            whole = False
        if whole:
            continue
        given = ((path, _read_kind(path, "hosts").get(host, {}).get("env")) for path in paths)
        file = next((p for p, e in given if isinstance(e, dict) and name in e), paths[-1])
        from wfpy._secret_pairs import head, shown

        raise Told(
            f"The host '{shown(host)}' has no address for Hugging Face: {name} is "
            + ("empty." if not str(value).strip("/ ") else "not a web address."),
            f"Give it a whole address, or remove it, in the table {head('hosts', host)} of {file}:"
            f'\n  {name} = "{HUB}"',
        )


def _host_python(read: _Table, workspace_path: Path | None) -> str | None:
    """A host table's ``python``: absolute, a name on the PATH, or a path
    relative to the project of the workspace file that gave it
    (``workspace_path``, None when the user's file gave it)."""
    value = read.table.get("python")
    if value is None:
        return None
    text = os.path.expanduser(str(value))
    if os.path.isabs(text) or ("/" not in text and os.sep not in text):
        return text
    if workspace_path is None:
        raise SettingRefused(
            f"{read.where('python')}: python {value!r} is a relative path, which would depend "
            "on the folder wfpy runs in: give an absolute path, or a name on the PATH"
        )
    folder = workspace_path.parent
    # The folder that holds `.wfpy`: the project's root.
    root = folder.parent if folder.name == ".wfpy" else folder
    return str(root / text)


def load_engines(
    start: str | Path | None = None, *, user: Path | None = None, workspace: Path | None = None
) -> dict[str, EngineTable]:
    """Every ``[engines.*]`` table a run starting at ``start`` sees: the
    folder of an engine (``_engines``). A relative path in the workspace's
    file is the project's, under the folder that holds ``.wfpy``, as a host's
    ``python`` is; the user's file has no such folder, and refuses one. A
    workspace may name an engine: its workflows are code wfpy runs already."""
    from wfpy._engines import RESERVED

    found: dict[str, EngineTable] = {}
    ws_path = workspace if workspace is not None else _workspace_of(start)
    for name, (table, source, files) in _merged_tables("engines", start, user, workspace).items():
        read = _Table("engines", name, table, files)
        if name in RESERVED:
            its = {
                "fake": "wfpy's own engine, for tests and examples",
                "http": "the engine of a model that a server runs",
            }[name]
            raise SettingRefused(
                f"{read.where('path')}: '{name}' is {its}. Give yours another name"
            )
        read.check(_ENGINE_KEYS)
        text = os.path.expanduser(str(table.get("path") or ""))
        if not text:
            raise SettingRefused(
                f'{read.where("path")} must say where the engine is: path = "engines/{name}"'
            )
        if not os.path.isabs(text):
            if files.get("path") != ws_path or ws_path is None:
                raise SettingRefused(
                    f"{read.where('path')}: path {table['path']!r} would depend on the folder "
                    "wfpy runs in. Give the whole path, or one that starts with ~"
                )
            folder = ws_path.parent
            text = str((folder.parent if folder.name == ".wfpy" else folder) / text)
        found[name] = EngineTable(name=name, path=text, source=source, origin=read.origin())
    return found


def _project_of(workspace_path: Path | None) -> Path | None:
    """The folder that holds, or would hold, a workspace's ``.wfpy``: the
    project's root, whether or not its ``.wfpy`` folder exists."""
    if workspace_path is None:
        return None
    folder = workspace_path.parent
    return folder.parent if folder.name == ".wfpy" else None


def _path_is_within(path: Path, folder: Path) -> bool:
    """Whether ``path``, its links resolved, is ``folder`` or under it."""
    try:
        Path(os.path.realpath(path)).relative_to(os.path.realpath(folder))
    except ValueError:
        return False
    return True


def load_models(
    start: str | Path | None = None, *, user: Path | None = None, workspace: Path | None = None
) -> dict[str, ModelTable]:
    """Every ``[models.*]`` table a run starting at ``start`` sees that
    defines a model (``TABLE_KEYS``); the others are ``model_grants``.

    ``download`` counts in the user's file only: it is the permission of the
    person whose machine runs the download, and a project's file that gave
    it would be a project allowing itself one. ``download = true`` in a
    workspace's file is refused, with the three ways that are the machine's,
    and so is the user's file's when that file is inside the project (the
    run's project root, ``workspace_root``, whether or not it has a
    ``.wfpy`` folder, links resolved). A
    workspace may say ``download = false``: it denies itself the download,
    and wins over the user's ``true``, as a workspace's value does over the
    user's for every key but ``token_env``, where the user's wins: which of
    their variables is sent is theirs to say. A workspace's is kept, to be
    sent where it may be (the hub's own variable, to the hub) and refused in
    words where not (``_secret_pairs``).
    """
    return _models(start, user, workspace)[0]


def model_grants(
    start: str | Path | None = None, *, user: Path | None = None, workspace: Path | None = None
) -> list[Grant]:
    """The ``[models.*]`` tables that define no model: each grants or limits
    one of its name that no table here defines, and is said by ``wfpy
    models list`` only. Its name is never a repository: the user's
    ``[models.vega32]`` with ``download = true`` alone is asked of no hub."""
    return _models(start, user, workspace)[1]


def _defines_model(name: str, table: dict[str, Any]) -> bool:
    """Whether a merged ``[models.*]`` table says which model it is: the
    repository or folder it loads, an engine other than the default one,
    which knows its models, or a name that is a hub id."""
    return (
        "model" in table
        or table.get("engine", DEFAULT_ENGINE) != DEFAULT_ENGINE
        or bool(HUB_ID.fullmatch(name))
    )


def _grant(read: _Table, keys: dict[str, Any], what: str) -> Grant:
    """A table that defines nothing, its keys checked as the kind's are;
    refused where it says what is loaded (``own`` of ``TABLE_KEYS``), which
    only a table that defines the thing may say. ``what`` names the key
    that would define it, for the message."""
    read.check(keys)
    parts = TABLE_KEYS[read.kind]
    own = [key for key in read.table if key not in parts["grants"] + parts["limits"]]
    if own:
        raise SettingRefused(
            f"{read.where(own[0])} gives {', '.join(own)} and no {what}: a table that does "
            f"not say which {read.kind[:-1]} it is may only grant or limit one of that name "
            f"that another table defines ({', '.join(parts['grants'] + parts['limits'])})"
        )
    off = tuple(key for key in read.table if key == "download" and read.table[key] is False)
    return Grant(read.kind, read.name, tuple(read.table), read.origin(), off)


def _models(
    start: str | Path | None, user: Path | None, workspace: Path | None
) -> tuple[dict[str, ModelTable], list[Grant]]:
    from wfpy import _engines

    found: dict[str, ModelTable] = {}
    grants: list[Grant] = []
    engines = _engines.Finder(start, user=user, workspace=workspace)
    users = _users_file(start, user, workspace)
    given = _read_kind(users.path, "models")
    for name, (table, source, files) in _merged_tables("models", start, user, workspace).items():
        read = _Table("models", name, table, files)
        engine = table.get("engine", DEFAULT_ENGINE)
        if not isinstance(engine, str) or not engine:
            raise SettingRefused(
                f"{read.where('engine')}: engine must be an engine's name, not {engine!r}"
            )
        if not _defines_model(name, table):
            # Its values are checked as a model's are: a key written wrong
            # is refused wherever it is, never left to the model it joins.
            read.check({**_MODEL_KEYS, **_HTTP_MODEL_KEYS})
            for key, allowed in (
                ("offload", _OFFLOADS),
                ("residency", RESIDENCIES),
            ):
                if key in table:
                    read.one_of(key, allowed[0], allowed)
            if "dtype" in table:
                _read_dtype(read)
            grants.append(
                _grant(
                    read,
                    {**_MODEL_KEYS, **_HTTP_MODEL_KEYS},
                    "model = (a hub id, organisation/name, or a folder)",
                )
            )
            _check_download(read, users, "model")
            _token_env(read)
            _server_keys(read)
            continue
        if engine == "http":
            found[name] = _http_model(read, source, users)
            continue
        runs_on, fault = _engine_of(engines, name, engine)
        model, values = table.get("model", ""), ""
        if runs_on is not None:
            model, values = _held_to_its_engine(read, runs_on)
        _check_download(read, users, "model")
        if runs_on is None and fault is None:
            read.check(_MODEL_KEYS)
        elif runs_on is None:
            # Its engine cannot say its keys: wfpy's own are held to it.
            _Table("models", name, {k: v for k, v in table.items() if k in _MODEL_KEYS}, files
                   ).check(_MODEL_KEYS)  # fmt: skip
        token_env, token_env_file = _token_env_in_force(read, users, given.get(name, {}))
        dtype, dtype_parts = _read_dtype(read)
        found[name] = ModelTable(
            name=name,
            source=source,
            engine=engine,
            model=model,
            revision=table.get("revision"),
            variant=table.get("variant"),
            dtype=dtype,
            dtype_parts=dtype_parts,
            offload=read.one_of("offload", "none", _OFFLOADS),
            vae_tiling=bool(table.get("vae_tiling", False)),
            host=table.get("host", "default"),
            download=bool(table.get("download", False)),
            token_env=token_env,
            residency=(
                read.one_of("residency", "auto", RESIDENCIES) if "residency" in table else None
            ),
            residency_where=read.where("residency") if "residency" in table else "",
            values=values,
            runs_on=runs_on,
            engine_fault=fault,
            origin=read.origin(),
            token_env_file=token_env_file,
            users=users,
        )
    return found, grants


def _engine_of(
    engines: Finder, model: str, engine: str
) -> tuple[Engine | None, Exception | None]:
    """The engine of the table ``model``, or why there is none to use; None
    and None for the default one, whose keys are ``_MODEL_KEYS``."""
    from wfpy import _engines

    try:
        return engines.find(engine, model), None
    except _engines.EngineRefused as exc:
        return None, exc


def _held_to_its_engine(read: _Table, engine: Engine) -> tuple[str, str]:
    """A table of an engine of a folder, held to what its ``engine.toml``
    says it reads: the model it names and the values of the engine's keys, as
    one text. A key the engine does not read is refused, as one nobody reads
    is."""
    from wfpy import _engines

    table, rules = read.table, engine.data["table"]
    if not engine.fetches():
        for key in ("download", "token_env"):
            if key in table and key not in rules:
                raise SettingRefused(
                    f"{read.where(key)}: {key} is for a model that is downloaded, and the "
                    f"{engine.name} engine downloads nothing: remove it"
                )
    types = {"int": int, "number": _NUMBER, "str": str, "bool": bool, "table": dict}
    keys = {key: _MODEL_KEYS[key] for key in _engines.WFPY_KEYS}
    keys.update((key, types[rule["type"]]) for key, rule in rules.items())
    if rules.get("dtype", {}).get("parts"):
        keys["dtype"] = _DTYPE_VALUE
    read.check(keys)
    for key, rule in rules.items():
        if key not in table:
            continue
        given = table[key]
        for value in given.values() if key == "dtype" and isinstance(given, dict) else (given,):
            fault = _engines.value_fault(rule, value)
            if fault is not None:
                raise SettingRefused(f"{read.where(key)}: {key} must be {fault}, not {value!r}")
    model, listed = table.get("model", ""), engine.listed_models()
    if listed and not model:
        if len(listed) > 1:
            raise SettingRefused(
                f"{read.where('engine')} must say which model: model = one of {', '.join(listed)}"
            )
        model = listed[0]
    elif listed and model not in listed:
        raise SettingRefused(
            f"{read.where('model')}: the engine '{engine.name}' has no model {model!r}. It has "
            f"{', '.join(listed)}"
        )
    return str(model), _engines.table_as_text({k: v for k, v in table.items() if k in rules})


def unused_hosts(
    start: str | Path | None = None, *, user: Path | None = None, workspace: Path | None = None
) -> list[Grant]:
    """The ``[hosts.*]`` tables of limits alone (``TABLE_KEYS``) for a host
    that no model here runs on, and that is not the host ``default``: no
    host, said by ``wfpy models list`` in one line. A run reads a host only
    by the name a model gives, so it reads none of them."""
    models = load_models(start, user=user, workspace=workspace)
    used = {"default"} | {table.host for table in models.values() if table.engine != "http"}
    defines = TABLE_KEYS["hosts"]["defines"]
    return [
        Grant("hosts", name, tuple(table), _Table("hosts", name, table, files).origin())
        for name, (table, _, files) in sorted(
            _merged_tables("hosts", start, user, workspace).items()
        )
        if name not in used and not any(key in table for key in defines)
    ]


def _http_model(read: _Table, source: str, users: UsersFile) -> ModelTable:
    """A ``[models.<name>]`` table with ``engine = "http"``: a server's
    model. The table's keys merge from the two files key by key, as every
    table's do. A workspace's table may name the endpoint and the variable of
    the key, and the key is sent only where the user's own file names both,
    or where the two are a provider's own (``_secret_pairs``)."""
    from wfpy._http_media_runtime import DIALECTS

    read.check(_HTTP_MODEL_KEYS)
    table = read.table
    endpoint, key_env = _server_keys(read)
    api = table.get("api")
    if api is not None:
        read.one_of("api", "openai", tuple(DIALECTS))
    return ModelTable(
        name=read.name,
        source=source,
        engine="http",
        model=table.get("model", ""),
        host="",
        endpoint=endpoint.rstrip("/") if endpoint else None,
        api=api,
        api_key_env=key_env,
        origin=read.origin(),
        endpoint_file=_file_of(read, "endpoint"),
        api_key_env_file=_file_of(read, "api_key_env"),
        users=users,
    )


def _server_keys(read: _Table) -> tuple[Any, Any]:
    """A table's ``endpoint`` and ``api_key_env``, refused where the one is
    no base URL or the other no variable's name."""
    from wfpy._http_media_runtime import endpoint_fault, said_endpoint

    endpoint, key_env = read.table.get("endpoint"), read.table.get("api_key_env")
    if endpoint is not None:
        fault = endpoint_fault(endpoint)
        if fault:
            raise SettingRefused(
                f"{read.where('endpoint')}: endpoint {said_endpoint(endpoint)!r} {fault}"
            )
    if key_env is not None and not _VARIABLE.fullmatch(key_env):
        raise SettingRefused(
            f"{read.where('api_key_env')}: api_key_env names the environment variable that "
            f"holds the server's key, not {key_env!r}"
        )
    return endpoint, key_env


def _file_of(read: _Table, key: str) -> str | None:
    path = read.files.get(key) if key in read.table else None
    return str(path) if path is not None else None


def _users_file(
    start: str | Path | None, user: Path | None, workspace: Path | None
) -> UsersFile:
    ws_path = workspace if workspace is not None else _workspace_of(start)
    return UsersFile(user if user is not None else user_file(), _project_of(ws_path))


def _check_download(read: _Table, users: UsersFile, what: str) -> None:
    """Refuse ``download = true`` that is not the user's word (``UsersFile``):
    it would be a project allowing itself a download. ``what`` is ``model`` or
    ``LoRA``, for the message."""
    table, files, name = read.table, read.files, read.name
    if table.get("download") is not True or users.gave(files.get("download")):
        return
    pull = f"wfpy models pull {'--lora ' if read.kind == 'loras' else ''}{name}"
    if files.get("download") != users.path:
        raise SettingRefused(
            f"{read.where('download')}: download = true is read from the user's connectors "
            f"file only ({users.path}), since a project may not allow itself a download. "
            f"Allow it on this machine with download = true in [{read.kind}.{name}] of the "
            f"user's connectors file, for one run with wfpy run --allow-model-download, or "
            f"download the {what} first with {pull}"
        )
    raise SettingRefused(
        f"{read.where('download')}: the user's connectors file is inside the project "
        f"at {users.project}, where a project's own file would allow it a download, and its "
        f"download = true does not count. Keep the user's file outside every project "
        f"(XDG_CONFIG_HOME names its folder; ~/.config is inside the project when the "
        f"home folder is), allow the download for one run with wfpy run "
        f"--allow-model-download, or download the {what} first with {pull}"
    )


def _token_env(read: _Table) -> str | None:
    token_env = read.table.get("token_env")
    if token_env is not None and not _VARIABLE.fullmatch(str(token_env)):
        raise SettingRefused(
            f"{read.where('token_env')}: token_env names the environment variable that "
            f"holds a Hugging Face token, not {token_env!r}"
        )
    return token_env


def _token_env_in_force(
    read: _Table, users: UsersFile, given: dict[str, Any]
) -> tuple[str | None, str | None]:
    """A table's ``token_env``, the user's own (``given``, their file's table)
    before a workspace's, and the file that set it."""
    if "token_env" in given:
        read = _Table(read.kind, read.name, given, {"token_env": users.path})
    token_env = _token_env(read)
    return token_env, str(read.files.get("token_env")) if token_env else None


def load_loras(
    start: str | Path | None = None, *, user: Path | None = None, workspace: Path | None = None
) -> dict[str, LoraTable]:
    """Every ``[loras.*]`` table a run starting at ``start`` sees, read as
    the ``[models.*]`` tables are: ``download`` from the user's file only,
    and outside the project only, and ``token_env`` from the user's first
    (``load_models``). ``weight_name`` is a
    ``.safetensors`` file of the repository or folder, by a path inside it:
    wfpy reads no other kind of weights."""
    return _loras(start, user, workspace)[0]


def lora_grants(
    start: str | Path | None = None, *, user: Path | None = None, workspace: Path | None = None
) -> list[Grant]:
    """The ``[loras.*]`` tables that name no LoRA (no ``model``, and a name
    that is no hub id): grants for a LoRA of that name that no table here
    defines, as ``model_grants`` are for models."""
    return _loras(start, user, workspace)[1]


def _loras(
    start: str | Path | None, user: Path | None, workspace: Path | None
) -> tuple[dict[str, LoraTable], list[Grant]]:
    found: dict[str, LoraTable] = {}
    grants: list[Grant] = []
    users = _users_file(start, user, workspace)
    given = _read_kind(users.path, "loras")
    for name, (table, source, files) in _merged_tables("loras", start, user, workspace).items():
        read = _Table("loras", name, table, files)
        read.check(_LORA_KEYS)
        _check_download(read, users, "LoRA")
        weight_name = table.get("weight_name")
        if weight_name is not None:
            parts = Path(weight_name).parts
            if (
                not weight_name.endswith(".safetensors")
                or Path(weight_name).is_absolute()
                or ".." in parts
            ):
                raise SettingRefused(
                    f"{read.where('weight_name')}: weight_name names a .safetensors file inside "
                    f"the repository or folder, by a relative path, not {weight_name!r}: wfpy "
                    "reads no other kind of weights"
                )
        if "model" not in table and not HUB_ID.fullmatch(name):
            grants.append(_grant(read, _LORA_KEYS, "model = (a hub id, a folder or a file)"))
            _token_env(read)
            continue
        token_env, token_env_file = _token_env_in_force(read, users, given.get(name, {}))
        found[name] = LoraTable(
            name=name,
            source=source,
            model=table.get("model", ""),
            revision=table.get("revision"),
            weight_name=weight_name,
            download=bool(table.get("download", False)),
            token_env=token_env,
            origin=read.origin(),
            token_env_file=token_env_file,
            users=users,
        )
    return found, grants
