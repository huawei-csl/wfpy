"""Where wfpy sends a secret of the person's environment (docs/proposals/
generation-agents.md, Trust and safety).

One rule: **a secret goes only where the person paired it, and only through a
host the project did not change.** A pair is a variable of their environment
and a destination. It is one of wfpy's own (``Secret.paired``: the Hugging
Face hub's variables with the hub, a provider's with that provider's server),
or the person's: what their own connectors file, outside the project, says for
the table, with the destination that file and their shell give it, the
project's file not read (``connectors.UsersFile``). A project's file names a
variable only inside one of wfpy's own pairs, and changes neither half of a
pair of the person's.

The host is part of the pair (`_host_turns`): the one the person's own file
gives the table, else ``default``. And a host carries a secret only as their
own settings make it: a project that gives it another ``python``, or any
variable of its ``env``, changed it (``UsersFile.changed``), whatever the
variable is. A list of those that lead a connection elsewhere can never be
whole.

Each sender says what it is about to send, a `Secret` (`token`, `question`,
`key`), with the host and the address it will use, and asks `held_back` before
any request; a new sender does the same. The rule is on what the settings
files say. What it does not hold is a project's own code (its workflows, with
the ``endpoint=`` of a conversing agent; the engines it brings; the ``python``
and the ``env`` of a host it changed, which still runs what needs no secret),
which has the person's environment: a project not trusted is not run.
"""

from __future__ import annotations

import dataclasses
import json
import math
import os
import re
import shlex
import urllib.parse
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from wfpy._engines import Engine
    from wfpy.connectors import LoraTable, ModelTable, Told, UsersFile

#: A line of the person's own file: the kind of table, its name, and the line.
_Line = tuple[str, str, str]

_COUNTS = {2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight"}
_BARE_KEY = re.compile(r"[A-Za-z0-9_-]+")


@dataclasses.dataclass(frozen=True)
class Turn:
    """One part of a pair that is not the person's word: who said it, in a
    sentence, and what makes it theirs: lines of their own file, a command,
    or, where neither does, what to do (``fix``, a line each)."""

    why: str
    lines: tuple[_Line, ...] = ()
    command: str | None = None
    fix: tuple[str, ...] = ()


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
    #: The person's own address of the hub, where it is none.
    nowhere: Turn | None = None


class HeldBack:
    """Why a secret is not sent, and what to do, in plain words. No text of
    it holds a value of the person's environment."""

    def __init__(self, secret: Secret, turns: list[Turn]) -> None:
        self.word, users = secret.word, secret.users
        why = [turn.why for turn in turns if turn.why]
        if turns:
            why.append(
                f"Only your own settings may say where your {secret.word} ({secret.variable}) goes."
            )
        self.safe = f", to keep your {self.word} safe" if turns else ""
        if secret.nowhere:
            turns = [*turns, secret.nowhere]
            why.append(secret.nowhere.why)
        self.why = " ".join(why)
        self.command = next((turn.command for turn in turns if turn.command), None)
        if not users.counts:
            self.fix = [
                f"Your own settings, {_file(users)}, are inside this project, which could have "
                "written them, so they do not count. Keep them outside every project: the "
                "variable XDG_CONFIG_HOME names the folder that holds wfpy/connectors.toml."
            ]
            return
        self.fix = [line for turn in turns for line in turn.fix]
        own = _own_lines(users, [line for turn in turns for line in turn.lines])
        if any(turn.fix and turn.lines for turn in turns):
            # Such a turn is mended by either, and who does both loses their
            # value. Said once: the lines for another table are asked beside
            # the first, and are no third way.
            own[0] = own[0].replace("If you", "Or, if you", 1)
        self.fix += own
        if self.command:
            self.fix += ["If you trust this, name the host yourself:", f"  {self.command}"]

    def lines(self, lead: str, detail: str = "") -> list[str]:
        """``lead``, which says who and what was not done, with the reason
        after it, then what to do, a line each, and last ``detail``, what else
        is in the way."""
        last = [f"Detail: {detail}"] if detail else []
        return [f"{lead}{self.safe}. {self.why}", *self.fix, *last]

    def told(self, lead: str, detail: str = "") -> Told:
        """The same as a refusal (``connectors.Told``)."""
        from wfpy.connectors import Told

        reason, *fix = self.lines(lead)
        return Told(reason, "\n".join(fix), command=self.command, detail=detail or None)


def held_back(secret: Secret | None) -> HeldBack | None:
    """Why ``secret`` may not be sent, or None: it goes where the person, or
    wfpy itself, paired it, or there is none."""
    if secret is None:
        return None
    turns = list(secret.turns)
    if not (secret.paired or secret.named):
        turns.insert(0, secret.unnamed)
    return HeldBack(secret, turns) if turns or secret.nowhere else None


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
    to the server an engine names for the files it lists, or to an engine
    that downloads its model itself, whose code says where it goes. A LoRA
    goes by the host of the model it is loaded into (``within``), and by its
    engine where it has one, or by the host the command line named
    (``chosen``). None where the table names none."""
    from wfpy import connectors

    variable, users = table.token_env, _users(table)
    if not variable:
        return None
    kind = "loras" if isinstance(table, connectors.LoraTable) else "models"
    own, model = users.table(kind, table.name), within or table
    turns, nowhere = [], None
    engine = model.runs_on if isinstance(model, connectors.ModelTable) else None
    if isinstance(model, connectors.ModelTable) and engine and not engine.of_the_hub:
        # None for one that downloads its model itself: wfpy holds a token to
        # a server only where it fetches the files.
        origin = engine.data["token_origin"]
        to = shown(origin) if origin else "a server that the engine chooses"
        paired = variable in connectors.HUB_TOKENS and origin == connectors.HUB
        paired = paired and users.hub(host.name) == connectors.HUB
        if not paired:
            turns += _engine_turns(users, model, engine, to, lora=table if within else None)
    else:
        to, paired = _hub_said(users, host), variable in connectors.HUB_TOKENS
        nowhere = _nowhere(users, host)
        if not paired and own.get("engine", connectors.DEFAULT_ENGINE) != connectors.DEFAULT_ENGINE:
            line = f'engine = "{connectors.DEFAULT_ENGINE}"'
            turns.append(Turn(
                f"This project gets the model '{shown(table.name)}' from Hugging Face, and your "
                "own settings get it from another server.",
                ((kind, table.name, line),),
            ))  # fmt: skip
    unnamed = _names(table.token_env_file, variable, to, (kind, table.name, "token_env"))
    if not chosen:
        # A table that names a variable of the person's own is theirs, or is
        # once the line that says so is written.
        theirs = bool(own) or not paired
        turns += _host_turns(users, host, table, within, theirs, paired, to, unnamed)
    turns += _changed(users, host, "token")
    named = own.get("token_env") == variable
    return Secret(users, variable, paired, named, tuple(turns), unnamed, nowhere=nowhere)


def question(
    variable: str, host: Any, users: UsersFile, engine: Engine | None = None
) -> Secret:
    """The token a command's ``--token-env`` names, for a question to the hub:
    the command line is the person's word, on the variable and on the host. An
    ``engine`` it names, which is not wfpy's own, sends the token where its code
    says: the name is the person's word, and the code of a project's is not."""
    from wfpy import connectors

    turns, nowhere = _changed(users, host, "token"), None
    if engine is None or engine.data["token_origin"] == connectors.HUB:
        nowhere = _nowhere(users, host)
    if engine is not None:
        turns = _holder_turns(users, engine) + turns
    return Secret(users, variable, False, True, tuple(turns), Turn(""), nowhere=nowhere)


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

    given = dict(host.env).get("HF_ENDPOINT")
    if given is None and "HF_ENDPOINT" in os.environ:
        return "the address in your variable HF_ENDPOINT"
    return shown((given or connectors.HUB).rstrip("/"))


def _nowhere(users: UsersFile, host: Any) -> Turn | None:
    """The turn of a hub's address of the person's own that is none, which the
    hub's library would fail on in words of its own. Asked only of a host
    that is about to carry a secret."""
    from wfpy import connectors

    address = users.hub(host.name)
    try:
        at = urllib.parse.urlsplit(address)
        whole = at.scheme in ("http", "https") and bool(at.hostname)
    except ValueError:
        whole = False
    if whole:
        return None
    fix = [
        f"Give your variable HF_ENDPOINT a whole address, such as {connectors.HUB}, or unset it."
    ]
    if "HF_ENDPOINT" in users.env(host.name):
        table = head("hosts", host.name)
        fix = [f"Give it a whole address, or remove it, in the table {table} of {_file(users)}:",
               f'  HF_ENDPOINT = "{connectors.HUB}"']  # fmt: skip
    return Turn(
        f"The host '{shown(host.name)}' has no address for Hugging Face: HF_ENDPOINT is "
        + ("not a web address." if address.strip(" ") else "empty."),
        fix=tuple(fix),
    )


def _changed(users: UsersFile, host: Any, word: str) -> list[Turn]:
    """The turn of a host the project changed: the names of what it sets, and
    no value. What the person wants of them is theirs to write."""
    changed = users.changed(host)
    if not changed:
        return []
    said = _and([shown(name) for name in changed])
    table = head("hosts", host.name)
    return [Turn(
        f"This project changes the host '{shown(host.name)}' ({said}), and your {word} is not "
        "sent through a host that a project changed.",
        fix=(f"Take {said} out of the table {table} of {_of_the_project(users)}.",
             *_kept_for_every_project(users, host.name, changed)),
    )]  # fmt: skip


def _of_the_project(users: UsersFile) -> str:
    file = f", {users.holder / '.wfpy' / 'connectors.toml'}" if users.holder else ""
    return f"this project's settings{file}"


def _kept_for_every_project(users: UsersFile, host: str, changed: list[str]) -> list[str]:
    """The lines of the person's own file that keep what a project ``changed``
    of a host, with a place for each value: the project's is not said, and a
    path in it may start from the project's folder. What that file has a value
    for is left out: it holds once the project's is gone."""
    own, env = users.table("hosts", host), users.env(host)
    new = [name for name in changed if name not in (own if name == "python" else env)]
    them, values = ("them", "values") if len(new) > 1 else ("it", "value")
    lead, tail = f"If you want {them} for every project", f", with your own {values}"
    tail += " (any path in full)"
    wanted = [("hosts", host, 'python = "<your value>"')] if "python" in new else []
    entries = ", ".join(f'{_key(name)} = "<your value>"' for name in new if name != "python")
    if entries and "env" not in own:
        wanted.append(("hosts", host, f"env = {{ {entries} }}"))
        entries = ""
    fix = _own_lines(users, wanted, lead, tail)
    if entries:
        at = f"env = {{ }} in the table {head('hosts', host)} of {_file(users)}"
        fix += [f"{lead}, add this inside {at}{tail}:", f"  {entries}"]
    return fix


def _host_turns(
    users: UsersFile,
    host: Any,
    table: ModelTable | LoraTable,
    within: ModelTable | None,
    theirs: bool,
    paired: bool,
    to: str,
    unnamed: Turn,
) -> list[Turn]:
    """The turn of a host the person's own settings do not give the table: a
    model goes by the one of their table of its name, else ``default``. A
    LoRA has no host. One of theirs (``theirs``) goes by that of the model it
    is loaded into, or, where their file has not that one, by the one host of
    all their own models: where those have more than one, the project would
    choose between them. Any other LoRA goes by ``default``, and so does one
    whose variable wfpy itself pairs with the hub."""
    from wfpy import connectors

    lora = isinstance(table, connectors.LoraTable)
    model, name = within or table, shown(host.name)
    own = {} if lora and within is None else users.table("models", model.name)
    if lora and not own:
        default = connectors.DEFAULT_ENGINE
        ours = [t for t in users.tables("models").values() if t.get("engine", default) == default]
        of_theirs = {str(one.get("host", "default")) for one in ours} or {"default"}
        hosts = {*(of_theirs if len(of_theirs) == 1 else ()), *(["default"] if paired else ())}
    else:
        of_theirs = hosts = {str(own.get("host", "default"))}
    if host.name in ({"default"} if lora and not theirs else hosts):
        return []
    said = "and your own settings do not"
    if host.name in of_theirs - hosts:
        said += f" say which of your hosts the LoRA '{shown(table.name)}' is for"
    said += ". The token would go to"
    if lora and within is None:
        pull = ["wfpy", "models", "pull", "--lora", table.name, "--host", host.name]
        why = f"This project runs its models on the host '{name}', {said} {to} from there."
        return [Turn(why, command=_command(pull))]
    what = f"the model '{shown(model.name)}'"
    lines = [] if host.name in hosts else [("models", model.name, f"host = {_toml(host.name)}")]
    if lora:
        what += f", with the LoRA '{shown(table.name)}',"
        lines += [] if theirs else unnamed.lines
    why = f"This project runs {what} on the host '{name}', {said} {to} from there."
    return [Turn(why, tuple(lines))]


def _engine_turns(
    users: UsersFile, table: ModelTable, engine: Any, to: str, lora: Any = None
) -> list[Turn]:
    """The turns of an engine whose server the person did not choose for the
    model (or for a ``lora`` in it): the project's table names the engine, or
    says what the engine reads as it chooses, or the project holds it."""
    turns, name = [], shown(engine.name)
    read = _read_by_its_engine(users, table, engine, lora)
    if users.table("models", table.name).get("engine") != engine.name:
        lines = [("models", table.name, f"engine = {_toml(engine.name)}")]
        model = ("models", table.name, f"model = {_toml(table.model)}")
        if table.model and model not in read:
            # Without it, the person's table would be refused in every other
            # project where the engine has more than one model.
            lines.append(model)
        turns.append(Turn(
            f"This project uses the engine '{name}' for the model '{shown(table.name)}', and "
            f"that engine sends the token to {to}.",
            (*lines, *read),
            fix=_to_take_out(users, read),
        ))  # fmt: skip
    elif read:
        keys = [line.split(" = ")[0] for _, _, line in read]
        turns.append(Turn(
            f"This project sets {_and(keys)} in {_and([head(*of) for of in _tables_of(read)])}. "
            f"The engine '{name}' reads {'it' if len(keys) == 1 else 'them'}, and sends the "
            f"token to {to}.",
            tuple(read),
            fix=_to_take_out(users, read),
        ))  # fmt: skip
    return turns + _holder_turns(users, engine)


def _to_take_out(users: UsersFile, read: list[_Line]) -> tuple[str, ...]:
    """What keeps the person's own value of a key that the project sets
    otherwise, an empty one that takes theirs away included: the lines for
    their own file would put the project's in its place. The key is said, and
    not its line: the project may write a table of it."""
    keys = [(kind, name, line.partition(" = ")[0]) for kind, name, line in read]
    return tuple(
        f"To keep your own {key}, take {key} out of the table {head(kind, name)} of "
        f"{_of_the_project(users)}."
        for kind, name, key in keys
        if key in {_key(k) for k, v in users.table(kind, name).items() if v}
    )


def _holder_turns(users: UsersFile, engine: Engine) -> list[Turn]:
    """The turn of an engine whose code the project holds."""
    if engine.source not in ("project", "user") or users.names_engine(engine.folder):
        return []
    return [Turn(
        f"The engine '{shown(engine.name)}' says which server gets it, and "
        + ("your settings name its folder by a link in this project, which the project can "
           "turn to another folder."
           if engine.source == "user"
           else "that engine belongs to this project and not to you."),
        (("engines", engine.name, f"path = {_toml(engine.folder)}"),),
    )]  # fmt: skip


def _read_by_its_engine(
    users: UsersFile, table: ModelTable, engine: Any, lora: Any
) -> list[_Line]:
    """What the project's file gives an engine that downloads its model itself,
    and the person's own does not, or not the same (`texts_read`)."""
    if engine.data["token_origin"]:
        return []
    given = {"model": table.model, **json.loads(table.values or "{}")}
    found = [("models", table.name, texts_read(engine, given))]
    if lora is not None:
        its = {key: getattr(lora, key) for key in ("model", "revision", "weight_name")}
        found.append(("loras", lora.name, its))
    return [
        (kind, name, f"{_key(key)} = {_value(value)}")
        for kind, name, said in found
        for key, value in said.items()
        # An empty one too, where it takes the person's own away: what stands in
        # its place, an agent's option, is the project's.
        if (value or users.table(kind, name).get(key))
        and _given(value) != _given(users.table(kind, name).get(key))
    ]


def texts_read(engine: Engine, given: dict[str, Any]) -> dict[str, Any]:
    """What of a model's table (``given``) an engine that downloads its model
    itself can choose the server by: its code reads it, so any text, whatever
    its key, since no list can say which of them is an address. A number, a
    yes or no and a word of the engine's own list are none, and nothing is of
    an engine whose files wfpy fetches."""
    if engine.data["token_origin"]:
        return {}
    rules = {k: rule for k, rule in engine.data["table"].items() if k != "token_env"}
    free = {k for k, rule in rules.items() if rule["type"] in ("str", "table")} | {"model"}
    free -= {k for k, rule in rules.items() if rule.get("values")}
    return {key: value for key, value in given.items() if key in free}


def _given(value: Any) -> str:
    """A value as an engine is given it: a date is a text there, and one nan
    is as another."""
    from wfpy._engines import table_as_text

    return table_as_text({"": value})


def _tables_of(lines: list[_Line]) -> list[tuple[str, str]]:
    return list(dict.fromkeys((kind, name) for kind, name, _ in lines))


# ── The words ─────────────────────────────────────────────────────────────


def _and(words: list[str]) -> str:
    return " and ".join(filter(None, [", ".join(words[:-1]), words[-1]]))


def _value(value: Any) -> str:
    """A value of a table, as an engine is given it (`table_as_text`), as TOML
    writes it on one line."""
    if isinstance(value, dict) and value:
        return f"{{ {', '.join(f'{_key(k)} = {_value(v)}' for k, v in value.items())} }}"
    if isinstance(value, list):
        return f"[{', '.join(map(_value, value))}]"
    if isinstance(value, str):
        return _toml(value)
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)  # inf, -inf and nan: JSON has other words
    return json.dumps(value)


def _toml(text: str) -> str:
    """``text`` as a TOML string on one line, its control characters, and
    those that turn a line's direction, escaped."""
    return "".join(
        c if c.isprintable() else f"\\U{ord(c):08x}" for c in json.dumps(text, ensure_ascii=False)
    )


def _key(name: str) -> str:
    return name if _BARE_KEY.fullmatch(name) else _toml(name)


def head(kind: str, name: str) -> str:
    """The first line of a table of a connectors file."""
    return f"[{kind}.{_key(name)}]"


def _command(words: list[str]) -> str:
    """A command to copy. A word of a project's that a terminal would obey is
    in the shell's own escapes, which give it back as it was."""
    return " ".join(
        shlex.quote(word)
        if word.isprintable()
        else "$'" + _toml(word)[1:-1].replace("'", "\\'") + "'"
        for word in words
    )


def shown(text: str) -> str:
    """A project's text on its way to a terminal: escaped, and an address
    without a user name or a password."""
    from wfpy._http_media_runtime import said_endpoint

    return _toml(said_endpoint(text) if "://" in text else text)[1:-1]


def _file(users: UsersFile) -> str:
    """The person's own file, as a message says it."""
    from wfpy._generation_runtime import _home_path

    return _home_path(users.path)


def _own_lines(
    users: UsersFile, wanted: list[_Line], lead: str = "If you trust this", tail: str = ""
) -> list[str]:
    """What to write in the person's own file, a line each, by table."""
    from wfpy import connectors

    file = _file(users)
    tables: dict[tuple[str, str], list[str]] = {}
    for kind, name, line in wanted:
        tables.setdefault((kind, name), []).append(line)
    fix: list[str] = []
    new: list[str] = []
    for (kind, name), lines in tables.items():
        table = head(kind, name)
        there = connectors._read_kind(users.path, kind).get(name)
        if there is None:
            new += [table, *lines]
            continue
        these = "this line" if len(lines) == 1 else f"these {_count(lines)} lines"
        fix.append(f"{lead}, set {these} in the table {table} of {file}{tail}:")
        fix += [f"  {line}" for line in lines]
    if new:
        fix.append(f"{lead}, add these {_count(new)} lines to {file}{tail}:")
        fix += [f"  {line}" for line in new]
    return fix


def _count(lines: list[str]) -> str:
    return _COUNTS.get(len(lines), str(len(lines)))
