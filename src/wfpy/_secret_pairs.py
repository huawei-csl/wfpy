"""Where wfpy sends a secret of the person's environment (docs/proposals/
generation-agents.md, Trust and safety).

One rule, for every transport: **a secret goes only where the person paired
it.** A pair is a variable of their environment and a destination. It is one
of wfpy's own (``Secret.paired``: the Hugging Face hub's variables with the
hub, a provider's with that provider's server), or the person's: what their
own connectors file, outside the project, says for the table, with the
destination that file and their shell give it, the project's file not read
(``connectors.UsersFile``). A project's file names a variable only inside one
of wfpy's own pairs, and changes neither half of a pair of the person's.

The route is part of the destination: a variable of a host's environment that
says where its connections go, or whom they trust (``connectors.ROUTE``). No
secret goes by a host whose route the project's file changed.

Each sender says what it is about to send, a `Secret` (`token`, `question`,
`key`), and asks `held_back` before any request; a new sender does the same.
What this does not hold is a project's own code (its workflows, the engines
it brings, a host's ``python`` and the rest of its ``env``), which runs with
the person's environment: a project not trusted is not run.
"""

from __future__ import annotations

import dataclasses
import json
import os
import re
import shlex
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from wfpy.connectors import LoraTable, ModelTable, UsersFile

#: A line of the person's own file: the kind of table, its name, and the line
#: (of a host, one of its ``env``).
_Line = tuple[str, str, str]

_COUNTS = {2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight"}
_BARE_KEY = re.compile(r"[A-Za-z0-9_-]+")


@dataclasses.dataclass(frozen=True)
class Turn:
    """One part of a pair that is not the person's word: who said it, in a
    sentence, and what makes it theirs, lines of their own file or, where no
    line does, a command."""

    why: str
    lines: tuple[_Line, ...] = ()
    command: str | None = None


@dataclasses.dataclass(frozen=True)
class Secret:
    """A secret that is about to be sent: the variable that holds it, whether
    wfpy itself pairs that variable with the destination, whether the
    person's own settings name it for this, and each part of its destination
    that those settings do not give."""

    users: UsersFile
    variable: str
    paired: bool
    named: bool
    turns: tuple[Turn, ...]
    #: Who names the variable, where it is neither ``paired`` nor ``named``.
    unnamed: Turn
    word: str = "token"


class HeldBack:
    """Why a secret is not sent, and what to do, in plain words. No text of
    it holds a value of the person's environment."""

    def __init__(self, secret: Secret, turns: list[Turn]) -> None:
        self.word = secret.word
        lines = [line for turn in turns for line in turn.lines]
        why = [turn.why for turn in turns if turn.why]
        why.append(
            f"Only your own settings may say where your {secret.word} ({secret.variable}) goes."
        )
        hosts = [f"'{shown(name)}'" for kind, name, _ in lines if kind == "hosts"]
        if hosts:
            why.append(
                f"What they say of the host {hosts[0]} counts for every project that uses it."
            )
        self.why = " ".join(why)
        self.fix = _own_lines(secret.users, lines)
        self.command = next((turn.command for turn in turns if turn.command), None)
        if self.command and not secret.users.inside:
            self.fix += ["If you trust this, name the host yourself:", f"  {self.command}"]

    def lines(self, lead: str) -> list[str]:
        """``lead``, which says who and what was not done, with the reason
        after it, then what to do, a line each."""
        return [f"{lead}, to keep your {self.word} safe. {self.why}", *self.fix]

    def told(self, lead: str) -> Exception:
        """The same as a refusal (``connectors.Told``)."""
        from wfpy.connectors import Told

        reason, *fix = self.lines(lead)
        return Told(reason, "\n".join(fix), command=self.command)


def held_back(secret: Secret | None) -> HeldBack | None:
    """Why ``secret`` may not be sent, or None: it goes where the person, or
    wfpy itself, paired it, or there is none."""
    if secret is None:
        return None
    turns = list(secret.turns)
    if not (secret.paired or secret.named):
        turns.insert(0, secret.unnamed)
    return HeldBack(secret, turns) if turns else None


# ── What each sender sends ────────────────────────────────────────────────


def token(
    table: ModelTable | LoraTable,
    host: Any,
    *,
    within: ModelTable | None = None,
    chosen: bool = False,
) -> Secret | None:
    """The token of a table's ``token_env``, sent by ``host`` (a host's table
    or spec): to the Hugging Face hub, at the address that host has for it,
    or to the server an engine names for the files it lists. A LoRA goes by
    the host of the model it is loaded into (``within``), or by the one the
    command line named (``chosen``). None where the table names none."""
    from wfpy import connectors

    variable, users = table.token_env, _users(table)
    if not variable:
        return None
    kind = "loras" if isinstance(table, connectors.LoraTable) else "models"
    own, engine = users.table(kind, table.name), getattr(table, "runs_on", None)
    turns = _turned(users, host)
    if engine is not None:
        origin = engine.data["token_origin"]
        to = shown(origin) if origin else "a server that the engine chooses"
        paired = variable in connectors.HUB_TOKENS and origin == connectors.HUB
        paired = paired and users.hub(host.name) == connectors.HUB
        if not paired:
            turns += _engine_turns(users, table, engine, own, to)
    else:
        to, paired = _hub_said(users, host), variable in connectors.HUB_TOKENS
        if not paired and own.get("engine", connectors.DEFAULT_ENGINE) != connectors.DEFAULT_ENGINE:
            line = f'engine = "{connectors.DEFAULT_ENGINE}"'
            turns.append(Turn(
                f"This project gets the model '{shown(table.name)}' from Hugging Face, and your "
                "own settings get it from another server.",
                ((kind, table.name, line),),
            ))  # fmt: skip
        if not chosen:
            turns += _host_turns(users, host, table, within)
    unnamed = _names(table.token_env_file, variable, to, (kind, table.name, "token_env"))
    named = own.get("token_env") == variable
    return Secret(users, variable, paired, named, tuple(turns), unnamed)


def question(variable: str, host: Any, users: UsersFile) -> Secret:
    """The token a command's ``--token-env`` names, for a question to the hub:
    the command line is the person's word, on the variable and on the host."""
    return Secret(users, variable, False, True, tuple(_turned(users, host)), Turn(""))


def key(table: ModelTable, endpoint: str, provider: bool, by: str | None = None) -> Secret | None:
    """The key of a server's model (``api_key_env``), for the ``endpoint`` in
    force, which ``by`` gives where the table does not; ``provider``: the two
    are a provider's own. None where the table names no key."""
    variable, users = table.api_key_env, _users(table)
    if not variable:
        return None
    own, turns = users.table("models", table.name), []
    named = own.get("api_key_env") == variable
    if not provider and str(own.get("endpoint") or "").rstrip("/") != endpoint.rstrip("/"):
        by = by or f"this project's settings ({table.endpoint_file}) say"
        # Where the variable is not the person's either, that sentence says
        # the address.
        why = f"What is asked of this model goes to {shown(endpoint)}, as {by}." if named else ""
        turns.append(Turn(why, (("models", table.name, f"endpoint = {_toml(endpoint)}"),)))
    at = ("models", table.name, "api_key_env")
    unnamed = _names(table.api_key_env_file, variable, shown(endpoint), at)
    return Secret(users, variable, provider, named, tuple(turns), unnamed, "key")


# ── What the person's own settings do not say ─────────────────────────────


def _users(table: ModelTable | LoraTable) -> UsersFile:
    """The person's own file, as the reading that made ``table`` found it."""
    from wfpy import connectors

    return table.users or connectors.UsersFile(connectors.user_file(), None)


def _names(file: str | None, variable: str, to: str, at: _Line) -> Turn:
    kind, table, name = at
    return Turn(
        f"This project's settings ({file}) ask for your variable {variable}, to send it to {to}.",
        ((kind, table, f'{name} = "{variable}"'),),
    )


def _hub_said(users: UsersFile, host: Any) -> str:
    """The hub's address on ``host`` as a message says it: one the project or
    the person's own file gives, and of the environment only its variable."""
    from wfpy import connectors

    for name, value in users.turned(host.name, host.env):
        if name.upper() == "HF_ENDPOINT":
            return shown(value)
    own = users.env(host.name).get("HF_ENDPOINT")
    if own is None and "HF_ENDPOINT" in os.environ:
        return "the address in your variable HF_ENDPOINT"
    return shown(own or connectors.HUB)


def _turned(users: UsersFile, host: Any) -> list[Turn]:
    """The turn of a host's route (``connectors.ROUTE``) the project made."""
    from wfpy import connectors

    turned = users.turned(host.name, host.env)
    if not turned:
        return []
    moved = [value for name, value in turned if name.upper() == "HF_ENDPOINT"]
    route = [name for name, _ in turned if name.upper() != "HF_ENDPOINT"]
    said, where = [], f"on the host '{shown(host.name)}'"
    if moved:
        another = users.hub(host.name) != connectors.HUB
        said.append(
            f"This project sends what is asked of Hugging Face {where} to {shown(moved[0])}"
            + (", and your own settings give another address." if another else ".")
        )
    if route:
        these = "It says" if len(route) == 1 else "They say"
        named = " and ".join(filter(None, [", ".join(route[:-1]), route[-1]]))
        said.append(
            f"This project sets {named} {where}. {these} where a connection goes and who can "
            "read it."
        )
    return [Turn(" ".join(said), tuple(("hosts", host.name, _env_line(*one)) for one in turned))]


def _host_turns(
    users: UsersFile, host: Any, table: ModelTable | LoraTable, within: ModelTable | None
) -> list[Turn]:
    """The turn of a host the project chose, where the person's settings give
    the hub another address there than on the host those settings choose."""
    from wfpy import connectors

    model, name = within if within is not None else table, shown(host.name)
    if isinstance(model, connectors.LoraTable):
        # `wfpy models pull --lora`: the hosts of the person's own models.
        default = connectors.DEFAULT_ENGINE
        ours = [t for t in users.tables("models").values() if t.get("engine", default) == default]
        theirs = {str(one.get("host", "default")) for one in ours} or {"default"}
        pull = ["wfpy", "models", "pull", "--lora", table.name, "--host", host.name]
        turn = Turn(f"This project runs its models on the host '{name}'", (), shlex.join(pull))
    else:
        theirs = {str(users.table("models", model.name).get("host", "default"))}
        turn = Turn(
            f"This project runs the model '{shown(model.name)}' on the host '{name}'",
            (("models", model.name, f"host = {_toml(host.name)}"),),
        )
    if all(users.hub(one) == users.hub(host.name) for one in theirs):
        return []
    why = f"{turn.why}, where your own settings give Hugging Face another address."
    return [dataclasses.replace(turn, why=why)]


def _engine_turns(
    users: UsersFile, table: Any, engine: Any, own: dict[str, Any], to: str
) -> list[Turn]:
    """The turns of an engine whose server the person did not choose for the
    model: the project's table names the engine, or the project holds it."""
    turns, name = [], shown(engine.name)
    if own.get("engine") != engine.name:
        lines = [f"engine = {_toml(engine.name)}"]
        if table.model:
            # Without it, the person's table would be refused in every other
            # project where the engine has more than one model.
            lines.append(f"model = {_toml(table.model)}")
        turns.append(Turn(
            f"This project uses the engine '{name}' for the model '{shown(table.name)}', and "
            f"that engine sends the token to {to}.",
            tuple(("models", table.name, line) for line in lines),
        ))  # fmt: skip
    if engine.source in ("project", "user") and not users.names_engine(engine.folder):
        turns.append(Turn(
            f"The engine '{name}' says which server gets it, and "
            + ("your settings name its folder by a link in this project, which the project can "
               "turn to another folder."
               if engine.source == "user"
               else "that engine belongs to this project and not to you."),
            (("engines", engine.name, f"path = {_toml(engine.folder)}"),),
        ))  # fmt: skip
    return turns


# ── The words ─────────────────────────────────────────────────────────────


def _toml(text: str) -> str:
    """``text`` as a TOML string on one line, its control characters, and
    those that turn a line's direction, escaped."""
    return "".join(
        c if c.isprintable() else f"\\U{ord(c):08x}" for c in json.dumps(text, ensure_ascii=False)
    )


def head(kind: str, name: str) -> str:
    """The first line of a table of a connectors file."""
    return f"[{kind}.{name if _BARE_KEY.fullmatch(name) else _toml(name)}]"


def shown(text: str) -> str:
    """A project's text on its way to a terminal: escaped, and an address
    without a user name or a password."""
    from wfpy._http_media_runtime import said_endpoint

    return _toml(said_endpoint(text) if "://" in text else text)[1:-1]


#: In place of a value that may hold a user name and a password.
_UNSHOWN = '"..."'


def _env_line(name: str, value: str) -> str:
    """A variable's line of a host's ``env``, with the project's value."""
    shown = _UNSHOWN if "@" in value else _toml(value)
    return f"{name if _BARE_KEY.fullmatch(name) else _toml(name)} = {shown}"


def _own_lines(users: UsersFile, wanted: list[_Line]) -> list[str]:
    """What to write in the person's own file, a line each, by table."""
    from wfpy import connectors
    from wfpy._generation_runtime import _home_path

    file = _home_path(users.path)
    if users.inside:
        return [
            f"Your own settings, {file}, are inside this project, which could have written them, "
            "so they do not count. Keep them outside every project: the variable "
            "XDG_CONFIG_HOME names the folder that holds wfpy/connectors.toml."
        ]
    tables: dict[tuple[str, str], list[str]] = {}
    for kind, name, line in wanted:
        tables.setdefault((kind, name), []).append(line)
    fix: list[str] = []
    new: list[str] = []
    for (kind, name), lines in tables.items():
        table = head(kind, name)
        there = connectors._read_kind(users.path, kind).get(name)
        if kind == "hosts" and not (there and "env" in there):
            lines = ["env = { " + ", ".join(lines) + " }"]
        elif kind == "hosts":
            table += ", in its env,"
        if there is None:
            new += [table, *lines]
            continue
        these = "this line" if len(lines) == 1 else f"these {_count(lines)} lines"
        fix.append(f"If you trust this, set {these} in the table {table} of {file}:")
        fix += [f"  {line}" for line in lines]
    if new:
        fix.append(f"If you trust this, add these {_count(new)} lines to {file}:")
        fix += [f"  {line}" for line in new]
    if any(_UNSHOWN in line for _, _, line in wanted):
        fix.append(
            f"In place of {_UNSHOWN}, write the value that this project's settings give it. It "
            "may hold a password, so wfpy does not show it."
        )
    return fix


def _count(lines: list[str]) -> str:
    return _COUNTS.get(len(lines), str(len(lines)))
