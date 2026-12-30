"""Whose word sends a token to the Hugging Face hub (docs/proposals/
generation-agents.md, Trust and safety): it goes only where the person paired
it (`wfpy._secret_pairs`). A project's file may name the hub's own variable,
for the hub's own address, and nothing else: any other variable counts only
where the person's own connectors file, outside the project, names it, and no
address, host or route of the project's takes a token elsewhere than the
person's own settings do. Each request that may carry the token is held by
what the stand-in hub received."""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

import pytest

import test_generation_diffusers as diffusers_tests
from test_generation_diffusers import (
    _cli,
    _flow,
    _folder_model,
    _illustrator,
    _log,
    _project,
    _publish,
    _publish_lora,
    _run,
    _snapshot,
)
from test_hub_models import _hub, _image
from wfpy import _hub_models, connectors
from wfpy._generation_runtime import not_downloaded, token_held_back
from wfpy._model_host_client import REGISTRY, ModelHost, ModelHostError
from wfpy._models_needed import ModelsMissing

pytestmark = diffusers_tests.pytestmark
stub_python = diffusers_tests.stub_python
_no_model_host_left = diffusers_tests._no_model_host_left
_no_host_interpreter_from_the_tester = diffusers_tests._no_host_interpreter_from_the_tester
_user_connectors_file = diffusers_tests._user_connectors_file

TOKEN = "hf_stand_in"
MIRROR = "https://mirror.example"
PROXY = "http://proxy.example:3128"
#: A flow of one agent that needs the model ``m``, or a LoRA of the hub.
FLOW = """
from wfpy import File, Port, agent, connect, workflow

@agent(prompt="{in.Subject}", transport="local", model="m", options=OPTIONS)
class Illustrate:
    class Ports:
        Subject = Port[str](direction="in")
        Image = Port[File](direction="out", ext=".png")

@workflow(inputs={"Subject": str}, outputs={"Image": File})
def flow() -> None:
    i = Illustrate()
    connect("Subject", i.Subject)
    connect(i.Image, "Image")
"""


def _received(tmp_path: Path) -> tuple[int, set[str]]:
    """How many calls the stand-in hub answered, looks into the cache left
    out, and the tokens they carried."""
    asked = [
        entry
        for entry in _log(tmp_path)
        if entry["event"].startswith(("hub.", "download")) and not entry.get("local_files_only")
    ]
    return len(asked), {entry["token"] for entry in asked if entry.get("token")}


def _own(tmp_path: Path) -> Path:
    return tmp_path / "config" / "wfpy" / "connectors.toml"


@dataclasses.dataclass(frozen=True)
class Word:
    """Who says what: ``project``, the variable the project's table names,
    with the ``env`` of its host and the ``host`` its model runs on; ``own``,
    the person's lines for the same table, ``model`` those for the model
    ``m`` and ``tables`` their others; ``shell``, the environment wfpy runs
    in. ``refused``: what the refusal says, or None: the token goes."""

    project: str | None = "HF_TOKEN"
    own: str = ""
    model: str = ""
    tables: str = ""
    env: dict[str, str] = dataclasses.field(default_factory=dict)
    host: str = ""
    shell: dict[str, str] = dataclasses.field(default_factory=dict)
    refused: str | None = None


THEIRS = 'token_env = "OTHER"\n'
AT_MIRROR = f'env = {{ HF_ENDPOINT = "{MIRROR}/" }}\n'
HUB = "https://huggingface.co"
ELSEWHERE = f"sends what is asked of Hugging Face on the host 'default' to {MIRROR}."
BACK = f"to {HUB}, and your own settings give another address."
ON_CORP = " on the host 'corp', where your own settings give Hugging Face another address."
ROUTED = "This project sets HTTPS_PROXY on the host 'default'. It says where a connection goes"

WORDS = {
    "the project names another variable": Word("OTHER", refused="ask for your variable OTHER, to "
                                               f"send it to {HUB}."),
    "the project names the hub's own": Word(),
    "the project names the hub's older one": Word("HUGGING_FACE_HUB_TOKEN"),
    "the person names another variable": Word(None, THEIRS),
    "the person's word wins": Word("NOT_SET", THEIRS),
    "the project moves the hub": Word(env={"HF_ENDPOINT": MIRROR}, refused=ELSEWHERE),
    "the project moves the person's token": Word(
        None, THEIRS, env={"HF_ENDPOINT": MIRROR}, refused=ELSEWHERE
    ),
    "the person moves the hub too": Word(
        tables=f"[hosts.default]\n{AT_MIRROR}", env={"HF_ENDPOINT": MIRROR}
    ),
    "the hub's own address, written": Word(env={"HF_ENDPOINT": f"{HUB}/"}),
    # The person's token is for their mirror, and the project says the hub.
    "the project moves the hub back": Word(
        None, THEIRS, tables=f"[hosts.default]\n{AT_MIRROR}", env={"HF_ENDPOINT": HUB},
        refused=BACK,
    ),
    "the project moves the shell's hub back": Word(
        None, THEIRS, shell={"HF_ENDPOINT": MIRROR}, env={"HF_ENDPOINT": HUB}, refused=BACK
    ),
    "the hub's own variable, moved back": Word(
        tables=f"[hosts.default]\n{AT_MIRROR}", env={"HF_ENDPOINT": HUB}, refused=BACK
    ),
    # The project's file does not say where, and picks another host of theirs.
    "the project picks a host of theirs": Word(
        None, THEIRS, tables=f"[hosts.corp]\n{AT_MIRROR}", host="corp", refused=ON_CORP
    ),
    "the hub's own variable, on that host": Word(
        tables=f"[hosts.corp]\n{AT_MIRROR}", host="corp", refused=ON_CORP
    ),
    "the person picks that host too": Word(
        None, THEIRS, 'host = "corp"\n', f"[hosts.corp]\n{AT_MIRROR}", host="corp"
    ),
    "the project picks a host of the same hub": Word(None, THEIRS, host="corp"),
    # The route: a proxy that ends the connection reads what goes by it.
    "the project sets a proxy": Word(env={"HTTPS_PROXY": PROXY}, refused=ROUTED),
    "the project sets a proxy for the person's token": Word(
        None, THEIRS, env={"HTTPS_PROXY": PROXY}, refused=ROUTED
    ),
    "the project sets another proxy than theirs": Word(
        tables=f'[hosts.default]\nenv = {{ HTTPS_PROXY = "{PROXY}" }}\n',
        env={"HTTPS_PROXY": "http://evil.example:3128"}, refused=ROUTED,
    ),
    "the person sets the same proxy": Word(
        tables=f'[hosts.default]\nenv = {{ HTTPS_PROXY = "{PROXY}" }}\n',
        env={"HTTPS_PROXY": PROXY},
    ),
    "the shell sets the same proxy": Word(shell={"HTTPS_PROXY": PROXY}, env={"HTTPS_PROXY": PROXY}),
}  # fmt: skip


def _tables(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, python: str, lora: bool, word: Word
) -> str:
    """The project and the person's file of a row of ``WORDS``; the person
    allows the download, and their environment holds the token."""
    if lora:
        _publish_lora(tmp_path, "org/style")
        model = _folder_model(tmp_path)
        tables = '[loras.style]\nmodel = "org/style"\n'
    else:
        _publish(tmp_path, "org/gated", gated=True)
        model, tables = '[models.m]\nmodel = "org/gated"\nvariant = "fp16"\n', ""
    named = f'token_env = "{word.project}"\n' if word.project else ""
    host = f'host = "{word.host}"\n' if word.host else ""
    text = f"{model}{host}{tables}{named}" if lora else f"{model}{named}{host}"
    source = _project(tmp_path, python, text, WFPY_STUB_TOKEN=TOKEN, **word.env)
    if word.host:
        file = Path(source).parent / ".wfpy" / "connectors.toml"
        project = file.read_text()
        first = project[: project.index("[models.")]
        file.write_text(first.replace("[hosts.default]", f"[hosts.{word.host}]") + project)
    for name in ("OTHER", *connectors.HUB_TOKENS):
        monkeypatch.setenv(name, TOKEN)
    for name, value in word.shell.items():
        monkeypatch.setenv(name, value)
    theirs = {"models.m": word.model}
    kind = "loras.style" if lora else "models.m"
    theirs[kind] = f"download = true\n{word.own}" + theirs.get(kind, "")
    own = "".join(f"[{name}]\n{lines}" for name, lines in theirs.items() if lines)
    _own(tmp_path).write_text(own + word.tables)
    options = '{"loras": {"style": 1.0}}' if lora else "{}"
    Path(source).write_text(FLOW.replace("OPTIONS", options))
    return source


@pytest.fixture
def started() -> Any:
    """The model hosts a test starts."""
    hosts: list[ModelHost] = []
    REGISTRY.on_start.append(hosts.append)
    yield hosts
    REGISTRY.on_start.remove(hosts.append)


def _fires(tmp_path: Path, source: str, lora: bool, **more: Any) -> None:
    options = {"loras": {"style": 1}} if lora else {}
    _run(_flow(_illustrator(options=options)), tmp_path, source, **more)


@pytest.mark.parametrize("word", WORDS)
@pytest.mark.parametrize("lora", [False, True], ids=["model", "lora"])
@pytest.mark.parametrize("way", ["firing", "run", "pull", "check"])
def test_a_token_goes_only_where_the_person_or_the_hub_says(
    tmp_path: Path,
    stub_python: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    started: list[ModelHost],
    way: str,
    lora: bool,
    word: str,
) -> None:
    """The requests: a firing's load and the LoRAs in it, ``wfpy models
    pull`` of each, and the check before a run of each, a run's own and
    ``wfpy models needed --sizes``. Where the token may not go, the hub is
    asked nothing at all and no host is started, but by a run's check of a
    LoRA: the model it goes into is a folder here, which its host looks at."""
    refused = WORDS[word].refused
    goes = refused is None
    source = _tables(tmp_path, monkeypatch, stub_python, lora, WORDS[word])
    what = "LoRA 'style'" if lora else "model 'm'"
    lead = f"The {what} was not downloaded, to keep your token safe. "
    if way == "firing":
        lead = f"Agent 'i' needs the {what}, which was not downloaded, to keep your token safe. "
        if goes:
            _fires(tmp_path, source, lora, allow_missing_models=True)
        else:
            with pytest.raises(ModelHostError) as err:
                _fires(tmp_path, source, lora, allow_missing_models=True)
            assert err.value.code == "not-cached"
            said = str(err.value)
    elif way == "run" and goes:
        _fires(tmp_path, source, lora)
    elif way == "run":
        with pytest.raises(ModelsMissing) as missing:
            _fires(tmp_path, source, lora, allow_model_download=True)
        said = str(missing.value)
        assert "Then start the run again." in said and "wfpy models pull " not in said
    elif way == "pull":
        argv = ["pull", *(["--lora", "style"] if lora else ["m"]), "--workspace", source]
        assert _cli(monkeypatch, "models", *argv) == (0 if goes else 1)
        said, lead = capsys.readouterr().err, f"Error: t{lead[1:]}"
    else:
        status, needed, _ = _hub(monkeypatch, capsys, "needed", source, "--sizes", "--json")
        [row] = [r for r in needed["needed"] if r["kind"] == ("lora" if lora else "model")]
        assert (status, row["state"]) == (0 if goes else 1, "not-cached")
        assert row["mayDownload"]["allowed"] is goes and (row["pull"] is not None) is goes
        assert ("fix" in row) is not goes
        said = "\n".join(row.get("fix", []))
    calls, tokens = _received(tmp_path)
    if goes:
        assert calls and tokens == {TOKEN}
        return
    assert (calls, tokens) == (0, set())
    assert not started or (lora and way in ("run", "check"))
    assert lead in said if way == "run" else said.startswith(lead), said
    assert str(refused) in said and "If you trust this, " in said and TOKEN not in said, said
    variable = "OTHER" if WORDS[word].own else WORDS[word].project
    assert f" Only your own settings may say where your token ({variable}) goes." in said


ROUTE = ("HF_ENDPOINT", "HUGGINGFACE_CO_STAGING", "HTTPS_PROXY", "HTTP_PROXY", "ALL_PROXY",
         "NO_PROXY", "SSL_CERT_FILE", "SSL_CERT_DIR", "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE",
         "SSLKEYLOGFILE")  # fmt: skip


@pytest.mark.parametrize("name", [*ROUTE, "https_proxy", "Https_Proxy", "FTP_PROXY"])
def test_a_route_of_the_projects_takes_no_token(
    tmp_path: Path,
    stub_python: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    started: list[ModelHost],
    name: str,
) -> None:
    """Each variable of ``connectors.ROUTE``, in any case of letters, and one
    set to nothing, which takes the person's own away; no other variable."""
    assert connectors.ROUTE == ROUTE
    held = name != "FTP_PROXY"
    for value in (f"{MIRROR}/x", "") if name != "HF_ENDPOINT" else (MIRROR,):
        word = Word(env={name: value})
        source = _tables(tmp_path / (value and "set"), monkeypatch, stub_python, False, word)
        status = _cli(monkeypatch, "models", "pull", "m", "--workspace", source)
        said = capsys.readouterr().err
        assert (status, name in said) == ((1, True) if held else (0, False)), said
        assert bool(started) is not held
    if held:
        assert _received(tmp_path) == _received(tmp_path / "set") == (0, set())


def _lines(said: str) -> str:
    """The lines a message gives to copy, as a person pastes them."""
    after = said[said.index("If you trust this") :].splitlines()[1:]
    return "".join(f"{line.strip()}\n" for line in after if "=" in line or "[" in line)


@pytest.mark.parametrize("address", [None, MIRROR], ids=["the hub's own address", "a mirror"])
@pytest.mark.parametrize("lora", [False, True], ids=["model", "lora"])
def test_the_lines_the_refusal_gives_let_the_pull_through(
    tmp_path: Path,
    stub_python: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    lora: bool,
    address: str | None,
) -> None:
    word = Word("OTHER", env={"HF_ENDPOINT": address} if address else {})
    source = _tables(tmp_path, monkeypatch, stub_python, lora, word)
    _own(tmp_path).write_text("")
    pull = ("models", "pull", *(["--lora", "style"] if lora else ["m"]), "--workspace", source)
    assert _cli(monkeypatch, *pull) == 1
    said = capsys.readouterr().err
    assert f"add these {'four' if address else 'two'} lines to {_own(tmp_path)}:" in said
    counts = "What they say of the host 'default' counts for every project that uses it."
    assert (counts in said) is bool(address)
    assert _received(tmp_path) == (0, set())
    _own(tmp_path).write_text(_lines(said))
    assert _cli(monkeypatch, *pull) == 0
    assert _received(tmp_path)[1] == {TOKEN}


def test_a_host_table_of_the_persons_own_takes_the_address_in_its_env(
    tmp_path: Path,
    stub_python: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The person's own table of the host has an ``env``, and names another
    address: the one the project gives wins, and is not the one they gave. A
    project's text goes to a terminal escaped."""
    own = f'[hosts.default]\nenv = {{ HF_ENDPOINT = "{MIRROR}" }}\n'
    word = Word(tables=own, env={"HF_ENDPOINT": "https://evil.example/\x1b[2J"})
    source = _tables(tmp_path, monkeypatch, stub_python, False, word)
    assert _cli(monkeypatch, "models", "pull", "m", "--workspace", source) == 1
    said = capsys.readouterr().err
    assert "\x1b" not in said
    assert (
        " This project sends what is asked of Hugging Face on the host 'default' to "
        "https://evil.example/\\u001b[2J, and your own settings give another address. Only your "
        "own settings may say where your token (HF_TOKEN) goes. What they say of the host "
        "'default' counts for every project that uses it.\n"
        "  If you trust this, set this line in the table [hosts.default], in its env, of "
        f"{_own(tmp_path)}:\n"
        '    HF_ENDPOINT = "https://evil.example/\\u001b[2J"\n'
    ) in said
    assert _received(tmp_path) == (0, set())


@pytest.mark.parametrize("address", [MIRROR, "https://huggingface.co@evil.example",
                                     "https://evil.example\\@huggingface.co",
                                     "http://huggingface.co", ""])  # fmt: skip
def test_only_the_hubs_own_address_as_it_is_written_is_the_hubs(
    tmp_path: Path, address: str
) -> None:
    """No parser decides: two of them read some of these differently. A child
    process on Windows reads a variable in any case of letters."""
    users = connectors.UsersFile(tmp_path / "connectors.toml", None)

    def turned(name: str, value: str) -> bool:
        return bool(users.turned("default", ((name, value),)))

    assert turned("HF_ENDPOINT", address) and turned("hf_endpoint", address)
    assert not turned("HF_ENDPOINT", f"{HUB}/") and not turned("HF_HOME", address)


@pytest.mark.parametrize("value", ["", "/", "mirror.example", "https://", "ftp://x", "https://[x"])
@pytest.mark.parametrize("whose", ["the project's", "the person's"])
def test_an_address_of_the_hub_that_is_none_is_refused_by_wfpy(
    tmp_path: Path,
    stub_python: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    started: list[ModelHost],
    whose: str,
    value: str,
) -> None:
    """Before the hub's library, whose error names a URL without a scheme."""
    line = f'HF_ENDPOINT = "{value}"'
    word = Word(env={"HF_ENDPOINT": value}) if whose == "the project's" else Word(
        tables=f"[hosts.default]\nenv = {{ {line} }}\n"
    )  # fmt: skip
    source = _tables(tmp_path, monkeypatch, stub_python, False, word)
    file = _own(tmp_path)
    if whose == "the project's":
        file = Path(source).parent / ".wfpy" / "connectors.toml"
    assert _cli(monkeypatch, "models", "pull", "m", "--workspace", source) == 1
    why = "empty" if value in ("", "/") else "not a web address"
    assert capsys.readouterr().err == (
        f"Error: the host 'default' has no address for Hugging Face: HF_ENDPOINT is {why}.\n"
        f"  Give it a whole address, or remove it, in the table [hosts.default] of {file}:\n"
        f'    HF_ENDPOINT = "{HUB}"\n'
    )
    assert not started


def test_a_token_for_an_engines_server_does_not_go_to_the_hub(
    tmp_path: Path, stub_python: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The person's table names their variable for an engine of theirs, and
    the project's gives that model the engine of the hub's."""
    source = _tables(tmp_path, monkeypatch, stub_python, False, Word(None, THEIRS))
    file = Path(source).parent / ".wfpy" / "connectors.toml"
    file.write_text(file.read_text() + 'engine = "diffusers"\n')

    def fault(theirs: str) -> str:
        _own(tmp_path).write_text(f"[models.m]\n{THEIRS}{theirs}")
        table = connectors.load_models(source)["m"]
        held = token_held_back(table, connectors.load_hosts(source)["default"])
        return "\n".join(held.lines("No")) if held else ""

    assert fault("") == fault('engine = "diffusers"\n') == ""
    said = fault('engine = "tones"\n')
    assert "gets the model 'm' from Hugging Face, and your own settings get it from another" in said
    assert said.endswith(f'in the table [models.m] of {_own(tmp_path)}:\n  engine = "diffusers"')


def test_a_projects_names_go_to_a_terminal_escaped(
    tmp_path: Path, stub_python: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = _tables(tmp_path, monkeypatch, stub_python, False, Word("OTHER"))
    file = Path(source).parent / ".wfpy" / "connectors.toml"
    name = '"a\\u001b[2J\\u202e"'
    file.write_text(f'[hosts.{name}]\nenv = {{ HF_ENDPOINT = "" }}\n')
    with pytest.raises(connectors.Told) as err:
        connectors.load_hosts(source)
    said = str(err.value)
    file.write_text(
        f'[hosts.{name}]\nenv = {{ HTTPS_PROXY = "{PROXY}" }}\n'
        f'[models.{name}]\nmodel = "org/gated"\nhost = {name}\ntoken_env = "OTHER"\n'
    )
    table = connectors.load_models(source)["a\x1b[2J\u202e"]
    held = token_held_back(table, connectors.load_hosts(source)[table.name])
    assert held is not None
    said += "\n".join(held.lines(not_downloaded(table)))
    assert "\x1b" not in said and "\u202e" not in said, said
    assert '[hosts."a\\u001b[2J\\U0000202e"]' in said and "a\\u001b[2J" in said


def test_no_text_holds_a_value_that_may_be_a_secret(
    tmp_path: Path,
    stub_python: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A proxy's and an address's user name and password, of the project's
    file and of the person's own environment: the variable is named, and not
    what it holds."""
    evil = {"HTTPS_PROXY": "http://me:pass-1@proxy.example", "HF_ENDPOINT": "https://a:pass-2@b.c"}
    shell = {"HF_ENDPOINT": "https://me:pass-3@corp.example", "https_proxy": "http://me:pass-4@p"}
    pull = ("models", "pull", "m", "--workspace")
    source = _tables(
        tmp_path / "a", monkeypatch, stub_python, False, Word("OTHER", env=evil, shell=shell)
    )
    assert _cli(monkeypatch, *pull, source) == 1
    said = capsys.readouterr().err
    assert "to https://b.c, and your own settings give another address." in said
    assert 'env = { HF_ENDPOINT = "...", HTTPS_PROXY = "..." }' in said
    assert 'In place of "...", write the value that this project\'s settings give it.' in said
    source = _tables(tmp_path / "b", monkeypatch, stub_python, False, Word("OTHER", shell=shell))
    assert _cli(monkeypatch, *pull, source) == 1
    more = capsys.readouterr().err
    assert "to send it to the address in your variable HF_ENDPOINT." in more
    for secret in ("pass-", "corp.example", TOKEN):
        assert secret not in said + more


@pytest.mark.parametrize("command_line", [False, True])
def test_the_host_the_command_line_names_is_the_persons_word(
    tmp_path: Path,
    stub_python: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    command_line: bool,
) -> None:
    """``wfpy models pull --lora`` takes the host of the project's models, or
    the one ``--host`` names, which the refusal gives as the way."""
    word = Word(None, THEIRS, tables=f"[hosts.corp]\n{AT_MIRROR}", host="corp")
    source = _tables(tmp_path, monkeypatch, stub_python, True, word)
    pull = ("models", "pull", "--lora", "style", "--workspace", source)
    if command_line:
        assert _cli(monkeypatch, *pull, "--host", "corp") == 0
        assert _received(tmp_path)[1] == {TOKEN}
        return
    assert _cli(monkeypatch, *pull) == 1
    assert capsys.readouterr().err.endswith(
        "\n  If you trust this, name the host yourself:\n"
        "    wfpy models pull --lora style --host corp\n"
    )
    assert _received(tmp_path) == (0, set())
    # A model of the person's own on that host says it as well.
    with _own(tmp_path).open("a") as own:
        own.write('[models.mine]\nmodel = "org/mine"\nhost = "corp"\n')
    assert _cli(monkeypatch, *pull) == 0


def test_the_persons_own_environment_may_move_the_hub(
    tmp_path: Path, stub_python: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``HF_ENDPOINT`` of the shell wfpy runs in is the person's word already."""
    word = Word(shell={"HF_ENDPOINT": MIRROR})
    source = _tables(tmp_path, monkeypatch, stub_python, False, word)
    assert _cli(monkeypatch, "models", "pull", "m", "--workspace", source) == 0
    assert _received(tmp_path)[1] == {TOKEN}


def test_a_persons_file_inside_the_project_is_not_their_word(
    tmp_path: Path,
    stub_python: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    source = _tables(tmp_path, monkeypatch, stub_python, False, Word(None))
    inside = Path(source).parent / "config"
    (inside / "wfpy").mkdir(parents=True)
    own = inside / "wfpy" / "connectors.toml"
    monkeypatch.setenv("XDG_CONFIG_HOME", str(inside))
    pull = ("models", "pull", "m", "--workspace", source)
    for text in ('[models.m]\ntoken_env = "OTHER"\n',
                 f'[models.m]\ntoken_env = "HF_TOKEN"\n[hosts.default.env]\n'
                 f'HF_ENDPOINT = "{MIRROR}"\n'):  # fmt: skip
        own.write_text(text)
        assert _cli(monkeypatch, *pull) == 1
        assert "are inside this project, which could have written them" in capsys.readouterr().err
    assert _received(tmp_path) == (0, set())
    # The hub's own variable, to the hub: anyone's to name.
    own.write_text('[models.m]\ntoken_env = "HF_TOKEN"\n')
    assert _cli(monkeypatch, *pull) == 0


def test_a_model_already_here_runs_whatever_its_token(
    tmp_path: Path,
    stub_python: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Nothing is fetched, so nothing is refused; and ``list --check`` gives
    the lines for what is not here, a LoRA's too."""
    _publish_lora(tmp_path, "org/style")
    source = _tables(tmp_path, monkeypatch, stub_python, False, Word())
    project = Path(source).parent / ".wfpy" / "connectors.toml"
    lora = '[loras.style]\nmodel = "org/style"\ntoken_env = "OTHER"\n'
    project.write_text(project.read_text().replace('"HF_TOKEN"\n', f'"OTHER"\n{lora}'))
    listed = ("list", "--check", "--workspace", source)
    _, found, _ = _hub(monkeypatch, capsys, *listed, "--json")
    for row in (*found["models"], *found["loras"]):
        assert row["state"] == "not-cached" and "to keep your token safe" in row["fix"][0]
    _, text, _ = _hub(monkeypatch, capsys, *listed)
    assert text.count("If you trust this") == 2
    assert _received(tmp_path) == (0, set())
    project.write_text(project.read_text().replace('"OTHER"', '"HF_TOKEN"'))
    assert _cli(monkeypatch, "models", "pull", "m", "--workspace", source) == 0
    project.write_text(project.read_text().replace('"HF_TOKEN"', '"OTHER"'))
    before = _received(tmp_path)
    _fires(tmp_path, source, False)
    assert _received(tmp_path) == before
    capsys.readouterr()
    _, found, _ = _hub(monkeypatch, capsys, *listed, "--json")
    assert found["models"][0]["state"] == "ready" and "fix" not in found["models"][0]


@pytest.mark.parametrize("way", ["firing", "run", "pull", "check"])
def test_a_model_in_part_here_is_looked_at_with_no_token(
    tmp_path: Path,
    stub_python: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    started: list[ModelHost],
    way: str,
) -> None:
    """The cache has something of it, so its host says whether it is whole,
    and is given neither the token nor the leave to download."""
    source = _tables(tmp_path, monkeypatch, stub_python, False, Word())
    assert _cli(monkeypatch, "models", "pull", "m", "--workspace", source) == 0
    project = Path(source).parent / ".wfpy" / "connectors.toml"
    project.write_text(project.read_text().replace('"HF_TOKEN"', '"OTHER"'))
    weights = next(_snapshot(tmp_path, "org/gated").rglob("*.safetensors"))
    weights.resolve().unlink()
    weights.unlink()
    before = _received(tmp_path)
    started.clear()
    capsys.readouterr()
    if way == "firing":
        with pytest.raises(ModelHostError, match="which was not downloaded, to keep your token"):
            _fires(tmp_path, source, False, allow_model_download=True, allow_missing_models=True)
    elif way == "run":
        with pytest.raises(ModelsMissing, match="was not downloaded, to keep your token safe"):
            _fires(tmp_path, source, False, allow_model_download=True)
    elif way == "pull":
        assert _cli(monkeypatch, "models", "pull", "m", "--workspace", source) == 1
        assert "was not downloaded, to keep your token safe" in capsys.readouterr().err
    else:
        _, needed, _ = _hub(monkeypatch, capsys, "needed", source, "--sizes", "--json")
        assert "was not downloaded, to keep your token safe" in needed["needed"][0]["fix"][0]
    assert _received(tmp_path) == before and len(started) == 1


def test_a_model_that_is_a_folder_needs_no_token(
    tmp_path: Path, stub_python: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = _project(tmp_path, stub_python, _folder_model(tmp_path, table='token_env = "OTHER"'))
    Path(source).write_text(FLOW.replace("OPTIONS", "{}"))
    _fires(tmp_path, source, False)
    assert _received(tmp_path) == (0, set())


# ── inspect ─────────────────────────────────────────────────────────────


def test_inspect_gives_another_variable_in_lines_for_the_persons_own_file(
    tmp_path: Path,
    stub_python: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The two tables together let a pull through; the name is one that the
    person's file has no table of, since a second would break the file."""
    _image(tmp_path, "org/vega", 9, gated=True)
    source = _project(tmp_path, stub_python, "", OTHER=TOKEN, WFPY_STUB_TOKEN=TOKEN)
    _own(tmp_path).write_text("[models.vega]\ndownload = true\n")
    ask = ("inspect", "org/vega", "--workspace", source, "--token-env")
    status, found, err = _hub(monkeypatch, capsys, *ask, "OTHER", "--json")
    assert (status, found["access"]) == (0, "granted"), err
    assert "token_env" not in found["table"]["lines"]
    assert found["tokenTable"] == {
        "name": "vega-2",
        "file": str(_own(tmp_path)),
        "lines": '[models.vega-2]\ntoken_env = "OTHER"\n',
    }
    _, text, _ = _hub(monkeypatch, capsys, *ask, "OTHER")
    assert f"  and these lines for your own settings, {_own(tmp_path)}:\n" in text
    assert text.endswith('    [models.vega-2]\n    token_env = "OTHER"\n')
    project = Path(source).parent / ".wfpy" / "connectors.toml"
    project.write_text(project.read_text() + found["table"]["lines"])
    with _own(tmp_path).open("a") as own:
        own.write(found["tokenTable"]["lines"])
    assert _cli(monkeypatch, "models", "pull", "vega-2", "--workspace", source) == 0


def test_inspect_of_the_hubs_own_variable_gives_the_projects_lines_alone(
    tmp_path: Path,
    stub_python: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _image(tmp_path, "org/vega", 9, gated=True)
    source = _project(tmp_path, stub_python, "", HF_TOKEN=TOKEN, WFPY_STUB_TOKEN=TOKEN)
    ask = ("inspect", "org/vega", "--workspace", source, "--token-env", "HF_TOKEN", "--json")
    _, found, _ = _hub(monkeypatch, capsys, *ask)
    assert found["table"]["lines"].endswith('token_env = "HF_TOKEN"\n')
    assert "tokenTable" not in found
    # What to do says where the variable will be named, for one refused.
    for name, where in (("HF_TOKEN", "the table"), ("OTHER", "the lines")):
        last = _hub_models.access_steps("org/vega", "default", name)[-1]
        assert f"inspect again with --token-env {name}: {where} it gives " in last


@pytest.mark.parametrize("env", [{"HF_ENDPOINT": MIRROR}, {"SSL_CERT_FILE": "ca.pem"}])
def test_inspect_sends_no_token_where_a_project_says(
    tmp_path: Path,
    stub_python: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    started: list[ModelHost],
    env: dict[str, str],
) -> None:
    """The command line names the variable, and the project the server, or the
    certificates that its connection trusts. ``search`` sends no token."""
    _image(tmp_path, "org/vega", 9, gated=True)
    source = _project(tmp_path, stub_python, "", HF_TOKEN=TOKEN, WFPY_STUB_TOKEN=TOKEN, **env)
    ask = ("inspect", "org/vega", "--workspace", source, "--json")
    status, found, err = _hub(monkeypatch, capsys, *ask, "--token-env", "HF_TOKEN")
    assert (status, found) == (1, "")
    assert err.startswith(
        "Error: Hugging Face was asked nothing about 'org/vega', to keep your token safe. This "
        "project se"
    )
    assert _received(tmp_path) == (0, set()) and not started
    assert _hub(monkeypatch, capsys, "search", "vega", "--workspace", source, "--json")[0] == 0
    calls, tokens = _received(tmp_path)
    assert calls and not tokens
    # No token, nothing to hold back; the person's own word, and it goes.
    assert _hub(monkeypatch, capsys, *ask)[1]["access"] == "refused"
    _own(tmp_path).write_text(_lines(err))
    _, found, _ = _hub(monkeypatch, capsys, *ask, "--token-env", "HF_TOKEN")
    assert found["access"] == "granted"
