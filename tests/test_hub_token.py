"""Whose word sends a token to the Hugging Face hub (docs/proposals/
generation-agents.md, Trust and safety): it goes only where the person paired
it, and only through a host the project did not change (`wfpy._secret_pairs`).
A project's file may name the hub's own variable, for the hub, through the
default host, and nothing else: any other variable, and any other host, count
only where the person's own connectors file, outside the project, says them.
Each request that may carry the token is held by what the stand-in hub
received."""

from __future__ import annotations

import dataclasses
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

import engine_package
import test_generation_diffusers as diffusers_tests
from test_engine_door import _LISTED, CODE, _wfpy
from test_engine_fetch import Paint, _with_a_lora
from test_engine_fetch import paint as paint
from test_engine_look_before_a_run import _needed
from test_engine_look_before_a_run import project as project
from test_failure_fields import held_back
from test_generation_diffusers import (
    _cli,
    _flow,
    _folder_model,
    _illustrator,
    _log,
    _persons_host,
    _project,
    _publish,
    _publish_lora,
    _run,
    _snapshot,
)
from test_hub_models import _hub, _image
from wfpy import _engines, _hub_models, _project_imports, connectors
from wfpy import _model_host_client as client
from wfpy._engine_look import of_table
from wfpy._failure_fields import fields_of
from wfpy._generation_runtime import _download_said, not_downloaded, token_held_back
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
    ``sets``, its lines for the host, and ``host``, the host its model runs
    on; ``own``, the person's lines for the same table, ``model`` those for
    the model ``m`` and ``tables`` their others; ``shell``, the environment
    wfpy runs in. ``refused``: what the refusal says, or None: the token
    goes. ``way``: what it says to do."""

    project: str | None = "HF_TOKEN"
    own: str = ""
    model: str = ""
    tables: str = ""
    sets: str = ""
    host: str = ""
    shell: dict[str, str] = dataclasses.field(default_factory=dict)
    refused: str | None = None
    way: str = "If you trust this, "


def _env(**env: str) -> str:
    return "env = { " + ", ".join(f"{k} = {json.dumps(v)}" for k, v in env.items()) + " }\n"


def _changes(*names: str, host: str = "default") -> dict[str, Any]:
    """The refusal of a host whose ``names`` a project sets, in order."""
    said = " and ".join(filter(None, [", ".join(names[:-1]), names[-1]]))
    return {
        "refused": f"This project changes the host '{host}' ({said}), and your token is not sent "
        "through a host that a project changed. ",
        "way": f"Take {said} out of the table [hosts.{host}] of this project's settings, ",
    }


THEIRS = 'token_env = "OTHER"\n'
HUB = "https://huggingface.co"
AT_MIRROR, AT_HUB = _env(HF_ENDPOINT=MIRROR), _env(HF_ENDPOINT=HUB)
BY_PROXY, BY_EVIL = _env(HTTPS_PROXY=PROXY), _env(HTTPS_PROXY="http://evil.example:3128")
ON_CORP = " on the host 'corp', and your own settings do not. The token would go to "
MOVED = _changes("HF_ENDPOINT")
ROUTED = _changes("HTTPS_PROXY")

WORDS = {
    "the project names another variable": Word("OTHER", refused="ask for your variable OTHER, to "
                                               f"send it to {HUB}."),
    "the project names the hub's own": Word(),
    "the project names the hub's older one": Word("HUGGING_FACE_HUB_TOKEN"),
    "the person names another variable": Word(None, THEIRS),
    "the person's word wins": Word("NOT_SET", THEIRS),
    "the project moves the hub": Word(sets=AT_MIRROR, **MOVED),
    "the project moves the person's token": Word(None, THEIRS, sets=AT_MIRROR, **MOVED),
    "the person moves the hub": Word(tables=f"[hosts.default]\n{AT_MIRROR}"),
    "the person moves the hub too": Word(tables=f"[hosts.default]\n{AT_MIRROR}", sets=AT_MIRROR),
    "the shell moves the hub": Word(shell={"HF_ENDPOINT": MIRROR}),
    # The person's token is for their mirror, and the project says the hub.
    "the project moves the hub back": Word(
        None, THEIRS, tables=f"[hosts.default]\n{AT_MIRROR}", sets=AT_HUB, **MOVED
    ),
    "the project moves the shell's hub back": Word(
        None, THEIRS, shell={"HF_ENDPOINT": MIRROR}, sets=AT_HUB, **MOVED
    ),
    # The project's file picks another host of theirs, or one of its own.
    "the project picks a host of theirs": Word(
        None, THEIRS, tables=f"[hosts.corp]\n{AT_MIRROR}", host="corp",
        refused=f"{ON_CORP}{MIRROR}",
    ),
    "the hub's own variable, on that host": Word(
        tables=f"[hosts.corp]\n{AT_MIRROR}", host="corp", refused=f"{ON_CORP}{MIRROR}"
    ),
    "the person picks that host too": Word(
        None, THEIRS, 'host = "corp"\n', f"[hosts.corp]\n{AT_MIRROR}", host="corp"
    ),
    "a host of theirs with another proxy": Word(
        None, THEIRS, tables=f"[hosts.default]\n{BY_PROXY}[hosts.corp]\n{BY_EVIL}", host="corp",
        refused=f"{ON_CORP}{HUB}",
    ),
    "a host of the project's own": Word(sets='device = "cpu"\n', host="corp",
                                        refused=f"{ON_CORP}{HUB}"),
    # Whatever it sets for the host, whoever reads that.
    "the project sets a proxy": Word(sets=BY_PROXY, **ROUTED),
    "the project sets a proxy for the person's token": Word(None, THEIRS, sets=BY_PROXY, **ROUTED),
    "the project sets another proxy than theirs": Word(
        tables=f"[hosts.default]\n{BY_PROXY}", sets=BY_EVIL, **ROUTED
    ),
    "the person sets the same proxy": Word(tables=f"[hosts.default]\n{BY_PROXY}", sets=BY_PROXY),
    "the person sets a proxy": Word(None, THEIRS, tables=f"[hosts.default]\n{BY_PROXY}"),
    "the shell sets the same proxy": Word(
        shell={"HTTPS_PROXY": PROXY}, sets=BY_PROXY, **ROUTED
    ),
    "the project names another Python": Word(
        sets=f'python = "/x/bin/python"\n{BY_PROXY}', **_changes("python", "HTTPS_PROXY")
    ),
    "the project sets a limit": Word(sets='device = "cpu"\nmax_concurrent = 2\n'),
}  # fmt: skip


def _tables(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, python: str, lora: bool, word: Word
) -> str:
    """The project and the person's file of a row of ``WORDS``; the person
    allows the download, and their environment holds the token. The host runs
    the stand-ins by their environment too."""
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
    if word.sets:
        text = f"[hosts.{word.host or 'default'}]\n{word.sets}{text}"
    source = _project(tmp_path, python, text, WFPY_STUB_TOKEN=TOKEN)
    _persons_host(source, monkeypatch)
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


def _kept(error: Exception, tmp_path: Path, lora: bool, safe: bool = True) -> dict[str, Any]:
    """The fields of a firing that sent no token: which model or LoRA is not
    here, and no value of the person's in the whole record."""
    what = "LoRA 'style'" if lora else "model 'm'"
    why = f"{what} was not downloaded{', to keep your token safe' if safe else ''}. "
    fields = held_back(error, tmp_path / "out", why)
    assert (fields["code"], fields["store"]) == ("not-cached", "hub")
    assert (fields["model"]["name"], "lora" in fields) == ("m", lora)
    assert TOKEN not in (tmp_path / "out" / "r" / "run.wf-run.json").read_text()
    return fields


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
        lead = f"i: t{lead[1:]}"
        if goes:
            _fires(tmp_path, source, lora, allow_missing_models=True)
        else:
            with pytest.raises(ModelHostError) as err:
                _fires(tmp_path, source, lora, allow_missing_models=True)
            assert err.value.code == "not-cached"
            said, fields = str(err.value), _kept(err.value, tmp_path, lora)
            assert str(refused) in fields["reason"] and WORDS[word].way in fields["fix"]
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
    assert str(refused) in said and WORDS[word].way in said and TOKEN not in said, said
    variable = "OTHER" if WORDS[word].own else WORDS[word].project
    assert f" Only your own settings may say where your token ({variable}) goes." in said


#: What leads a connection elsewhere, or lets another read it, as far as a
#: review knew; what glibc reads as it looks a name up; and one no list has.
ANY = ("HF_ENDPOINT", "HUGGINGFACE_CO_STAGING", "HTTPS_PROXY", "https_proxy", "NO_PROXY",
       "SSL_CERT_FILE", "SSLKEYLOGFILE", "LOCALDOMAIN", "RES_OPTIONS", "HOSTALIASES", "HF_HOME",
       "NO_LIST_HAS_THIS")  # fmt: skip


@pytest.mark.parametrize("lora", [False, True], ids=["model", "lora"])
def test_a_pull_that_sends_no_token_has_one_line_of_json(
    tmp_path: Path,
    stub_python: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    lora: bool,
) -> None:
    """Its ``end``, with the refusal a person reads, whole: no download began,
    and none of its words is on stderr too."""
    source = _tables(tmp_path, monkeypatch, stub_python, lora, WORDS["the project sets a proxy"])
    pull = ("models", "pull", *(["--lora", "style"] if lora else ["m"]), "--workspace", source)
    assert _cli(monkeypatch, *pull) == 1
    told = capsys.readouterr().err
    assert _cli(monkeypatch, *pull, "--json-lines") == 1
    said = capsys.readouterr()
    end = json.loads(said.out)
    assert (end["event"], end["outcome"], end["code"]) == ("end", "failed", "refused")
    assert told == f"Error: {end['message']}\n" and "HTTPS_PROXY" in told and not said.err
    assert _received(tmp_path) == (0, set())


@pytest.mark.parametrize("name", ANY)
def test_any_variable_a_project_sets_for_a_host_keeps_the_token_here(
    tmp_path: Path,
    stub_python: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    started: list[ModelHost],
    name: str,
) -> None:
    """One set to nothing too, which takes the person's own away. What needs
    no token goes on: the host a project changed still runs."""
    for value in ("", str(tmp_path / "other") if name == "HF_HOME" else MIRROR):
        word = Word(sets=_env(**{name: value}))
        source = _tables(tmp_path / (value and "set"), monkeypatch, stub_python, False, word)
        assert _cli(monkeypatch, "models", "pull", "m", "--workspace", source) == 1
        said = capsys.readouterr().err
        assert f"This project changes the host 'default' ({name}), and your token" in said, said
        assert MIRROR not in said and not started
    assert _received(tmp_path) == _received(tmp_path / "set") == (0, set())
    _publish(tmp_path / "set", "org/open")
    file = Path(source).parent / ".wfpy" / "connectors.toml"
    file.write_text(file.read_text() + '[models.open]\nmodel = "org/open"\nvariant = "fp16"\n')
    assert _cli(monkeypatch, "models", "pull", "open", "--workspace", source) == 0
    monkeypatch.setenv("HF_HOME", str(tmp_path / "set" / "hf"))
    calls, tokens = _received(tmp_path / "set")
    assert calls and not tokens


def _pasted(own: str, said: str, **values: str) -> str:
    """The person's file ``own`` with the lines a refusal gives, each where
    it says, as they are printed: in a table that is there, in the place of
    a line of the same key, or at the end. ``values``: what the person writes
    where a line has a place for a value of theirs."""
    for name, value in values.items():
        said = said.replace(f'{name} = "<your value>"', f"{name} = {json.dumps(value)}")
    lines, at, inside = own.splitlines(), None, False
    for line in said.splitlines():
        head = re.search(r"in the table (\[.*\]) of .*:$", line)
        if head:
            at, inside = lines.index(head[1]) + 1, "add this inside env = { } in" in line
        elif inside and at is not None:
            env = next(n for n in range(at, len(lines)) if lines[n].startswith("env = { "))
            lines[env] = lines[env].replace("{ ", f"{{ {line.strip()}, ", 1)
            at, inside = None, False
        elif re.match(
            r"\s*(Or, i|I)f you (trust this|want (it|them) for every project), add ", line
        ):
            at = len(lines)
        elif at is None or not re.match(r"\s*(\[|\w+ = )", line):
            at = None
        else:
            key, end = re.escape(line.split("=")[0].strip()), at
            while end < len(lines) and not lines[end].startswith("["):
                end += 1
            env = [n for n in range(at, end) if re.search(rf"[{{,] {key} = ", lines[n])]
            if env:  # a line of the table's ``env``
                lines[env[0]] = re.sub(rf'{key} = "[^"]*"', line.strip(), lines[env[0]])
                continue
            kept = [one for one in lines[at:end] if not re.match(rf"{key}\s*=", one)]
            lines[at:end] = [line.strip(), *kept]
            at += 1
    return "".join(f"{line}\n" for line in lines)


def _refused_run(tmp_path: Path, source: str, lora: bool) -> str:
    """What the check of a run says as it refuses it, or nothing."""
    try:
        _fires(tmp_path, source, lora, allow_model_download=True)
    except ModelsMissing as missing:
        return str(missing)
    return ""


ON_MIRROR = f"[hosts.corp]\n{AT_MIRROR}"
#: Each kind of refusal whose way is lines of the person's own file.
LINES = {
    "a variable": Word("OTHER"),
    "a host of theirs": Word(None, THEIRS, tables=ON_MIRROR, host="corp"),
    "another host than theirs": Word(
        None, THEIRS, 'host = "x"\n', f"[hosts.x]\n{BY_PROXY}{ON_MIRROR}", host="corp"
    ),
    "a variable and a host": Word("OTHER", tables=ON_MIRROR, host="corp"),
    "the hub's variable on a host of the project's": Word(sets='device = "cpu"\n', host="corp"),
    "an address of theirs that is none": Word(tables=f'[hosts.default]\n{_env(HF_ENDPOINT="")}'),
    "a variable, a host and an address": Word(
        "OTHER", tables=f'[hosts.corp]\n{_env(HF_ENDPOINT="x")}', host="corp"
    ),
    # A LoRA of theirs, in a model that only the project has (l1).
    "a model of the project's": Word(
        None, THEIRS, tables=f'{ON_MIRROR}[models.a]\nmodel = "corp/a"\nhost = "corp"\n'
    ),
    "a variable, in a model of the project's": Word(
        "OTHER", tables=f'{ON_MIRROR}[models.a]\nmodel = "corp/a"\nhost = "corp"\n'
    ),
}  # fmt: skip


@pytest.mark.parametrize("empty", [False, True], ids=["a file", "no file"])
@pytest.mark.parametrize("way", ["pull", "run"])
@pytest.mark.parametrize("lora", [False, True], ids=["model", "lora"])
@pytest.mark.parametrize("kind", LINES)
def test_the_lines_a_refusal_gives_are_enough(
    tmp_path: Path,
    stub_python: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    kind: str,
    lora: bool,
    way: str,
    empty: bool,
) -> None:
    """Exactly those, pasted once: the token goes, with no second refusal."""
    word, own = LINES[kind], _own(tmp_path)
    source = _tables(tmp_path, monkeypatch, stub_python, lora, word)
    if empty:
        if word.own or word.model or "HF_ENDPOINT" in word.tables:
            pytest.skip("the person's file says something in this row")
        own.unlink()
    if "of the project's" in kind and "model" in kind and not lora:
        pytest.skip("of a LoRA alone")
    if word.tables.count("[models.a]") and way == "pull":
        pytest.skip("a pull of a LoRA is given its host where the models have two")
    pull = ["models", "pull", *(["--lora", "style"] if lora else ["m"]), "--workspace", source]

    def said() -> str:
        if way == "pull":
            return capsys.readouterr().err if _cli(monkeypatch, *pull) else ""
        return _refused_run(tmp_path, source, lora)

    first = said()
    assert first and _received(tmp_path) == (0, set())
    command = "    wfpy models pull --lora style --host corp\n"
    if command in first:
        pull += ["--host", "corp"]
    own.write_text(_pasted(own.read_text() if own.exists() else "", first))
    assert said() == "", own.read_text()
    assert _received(tmp_path)[1] == {TOKEN}


@pytest.mark.parametrize("variable", ["OTHER", "HF_TOKEN"])
@pytest.mark.parametrize("way", ["pull", "run", "run in a model of theirs"])
def test_a_project_does_not_choose_between_hosts_of_theirs(
    tmp_path: Path,
    stub_python: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    way: str,
    variable: str,
) -> None:
    """A LoRA of theirs, whose own models run on ``corp``, a mirror, and on
    ``default``; the project puts every one on ``default``. What their file
    says of the model it goes into decides. Where that is nothing, the token
    in a variable of theirs, which may be the mirror's, does not go to the
    hub; the hub's own variable does."""
    model = 'host = "corp"\n' if "theirs" in way else ""
    two = '[models.a]\nmodel = "corp/a"\nhost = "corp"\n[models.b]\nmodel = "org/b"\n'
    word = Word(None, f'token_env = "{variable}"\n', model, ON_MIRROR + two, host="default")
    source = _tables(tmp_path, monkeypatch, stub_python, True, word)
    file = Path(source).parent / ".wfpy" / "connectors.toml"
    file.write_text(file.read_text() + '[models.a]\nhost = "default"\n')
    pull = ["models", "pull", "--lora", "style", "--workspace", source]

    def said() -> str:
        if way == "pull":
            return capsys.readouterr().err if _cli(monkeypatch, *pull) else ""
        return _refused_run(tmp_path, source, True)

    first, own = said(), _own(tmp_path)
    if variable == "OTHER" or model:
        which = "" if model else " say which of your hosts the LoRA 'style' is for"
        assert (
            f"on the host 'default', and your own settings do not{which}. The token would go to "
            f"{HUB} from there. Only your own settings" in first
        ), first
        assert _received(tmp_path) == (0, set())
        if way == "pull":
            assert first.endswith("    wfpy models pull --lora style --host default\n")
            pull += ["--host", "default"]
        own.write_text(_pasted(own.read_text(), first))
        first = said()
    assert first == "" and _received(tmp_path)[1] == {TOKEN}, own.read_text()


@pytest.mark.parametrize(
    ("variable", "host", "theirs", "lines"),
    [
        ("OTHER", "corp", True, []),
        ("HF_TOKEN", "corp", True, []),
        ("HF_TOKEN", "default", False, []),
        ("HF_TOKEN", "corp", False, []),
        ("OTHER", "corp", False, []),
        ("OTHER", "default", False, ["[models.m]", 'host = "default"']),
    ],
)
def test_a_lora_goes_by_the_one_host_of_their_models_of_the_hub(
    tmp_path: Path,
    stub_python: str,
    monkeypatch: pytest.MonkeyPatch,
    variable: str,
    host: str,
    theirs: bool,
    lines: list[str],
) -> None:
    """In a model that only the project has. The LoRA is the person's, or the
    project's alone, which names the variable then: the hub's own goes by
    ``default``, and one of theirs is theirs once their file says so. A model
    of a server has no say."""
    named = f'token_env = "{variable}"\n'
    tables = f"""{ON_MIRROR}[models.a]\nmodel = "corp/a"\nhost = "corp"
[models.pic]\nengine = "http"\nmodel = "x"\nendpoint = "http://127.0.0.1:9/v1"\n"""
    word = Word(None if theirs else variable, named if theirs else "", "", tables, host=host)
    source, own = _tables(tmp_path, monkeypatch, stub_python, True, word), _own(tmp_path)
    if not theirs:
        own.write_text(own.read_text().replace("[loras.style]\ndownload = true\n", ""))
        if (variable, host) != ("HF_TOKEN", "default"):
            lines = [*lines, "[loras.style]", named.strip()]
    first = _refused_run(tmp_path, source, True)
    said = [line.strip() for line in first.splitlines() if re.match(r"\s*(\[|\w+ = )", line)]
    assert sorted(said) == sorted(lines), first
    if lines:
        assert _received(tmp_path) == (0, set())
        own.write_text(_pasted(own.read_text(), first))
        assert _refused_run(tmp_path, source, True) == ""
    assert _received(tmp_path)[1] == {TOKEN}


@pytest.mark.parametrize("missing", [False, True], ids=["run", "firing"])
def test_the_model_of_theirs_says_the_host_of_a_lora_in_it(
    tmp_path: Path, stub_python: str, monkeypatch: pytest.MonkeyPatch, missing: bool
) -> None:
    """Though their models have two: in the check of a run, and in the firing
    alone where the run starts with models missing."""
    two = f'{ON_MIRROR}[models.b]\nmodel = "org/b"\n'
    word = Word(None, THEIRS, 'host = "corp"\n', two, host="corp")
    source = _tables(tmp_path, monkeypatch, stub_python, True, word)
    _fires(tmp_path, source, True, allow_missing_models=missing)
    assert _received(tmp_path)[1] == {TOKEN}


#: The table of the host in the person's own file, and how a refusal gives the
#: lines that keep there what a project set. ``OWN`` is that file.
KEPT = {
    "no table": (
        "",
        """add these three lines to OWN, with your own values (any path in full):
    [hosts.default]
    python = "<your value>"
    env = { HTTPS_PROXY = "<your value>", SSL_CERT_FILE = "<your value>" }
""",
    ),
    "a table": (
        '[hosts.default]\ndevice = "cpu"\n',
        """set these two lines in the table [hosts.default] of OWN, with your own values \
(any path in full):
    python = "<your value>"
    env = { HTTPS_PROXY = "<your value>", SSL_CERT_FILE = "<your value>" }
""",
    ),
    "a table with an env": (
        f"[hosts.default]\n{_env(A='1')}",
        """set this line in the table [hosts.default] of OWN, with your own values \
(any path in full):
    python = "<your value>"
  If you want them for every project, add this inside env = { } in the table [hosts.default] of \
OWN, with your own values (any path in full):
    HTTPS_PROXY = "<your value>", SSL_CERT_FILE = "<your value>"
""",
    ),
    # Their own proxy holds once the project's is out: no line of it.
    "a table with one of them": (
        f"[hosts.default]\n{_env(HTTPS_PROXY='http://theirs.example:1')}",
        """set this line in the table [hosts.default] of OWN, with your own values \
(any path in full):
    python = "<your value>"
  If you want them for every project, add this inside env = { } in the table [hosts.default] of \
OWN, with your own values (any path in full):
    SSL_CERT_FILE = "<your value>"
""",
    ),
}


@pytest.mark.parametrize("table", KEPT)
def test_what_a_project_sets_for_a_host_goes_in_the_persons_own_file(
    tmp_path: Path,
    stub_python: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    table: str,
) -> None:
    """The refusal of a changed host: which host, which keys, no value, and
    the lines whole, with a place for each value. Each of its two ways lets
    the token go: the project's lines may stay where the person's say the
    same."""
    theirs, kept = KEPT[table]
    sets = f'python = "{stub_python}"\n{_env(HTTPS_PROXY=PROXY, SSL_CERT_FILE="ca.pem")}'
    source = _tables(tmp_path, monkeypatch, stub_python, False, Word(tables=theirs, sets=sets))
    monkeypatch.delenv("WFPY_MODEL_PYTHON")
    file, own = Path(source).parent / ".wfpy" / "connectors.toml", _own(tmp_path)
    pull = ("models", "pull", "m", "--workspace", source)
    assert _cli(monkeypatch, *pull) == 1
    names, said = "python, HTTPS_PROXY and SSL_CERT_FILE", capsys.readouterr().err
    assert said == (
        "Error: the model 'm' was not downloaded, to keep your token safe. This project changes "
        f"the host 'default' ({names}), and your token is not sent through a host that a project "
        "changed. Only your own settings may say where your token (HF_TOKEN) goes.\n"
        f"  Take {names} out of the table [hosts.default] of this project's settings, {file}.\n"
        f"  If you want them for every project, {kept.replace('OWN', str(own))}"
    )
    values = {"python": stub_python, "HTTPS_PROXY": PROXY, "SSL_CERT_FILE": "ca.pem"}
    own.write_text(_pasted(own.read_text(), said, **values))
    if table == "a table with one of them":
        assert _cli(monkeypatch, *pull) == 1
        left = capsys.readouterr().err
        assert "'default' (HTTPS_PROXY)" in left and "If you want" not in left, left
        assert "theirs.example" not in said + left and _received(tmp_path) == (0, set())
    else:
        assert _cli(monkeypatch, *pull) == 0, own.read_text()
    file.write_text(file.read_text().replace(sets, ""))
    assert _cli(monkeypatch, *pull) == 0
    assert _received(tmp_path)[1] == {TOKEN}


@pytest.mark.parametrize("lora", [False, True], ids=["model", "lora"])
def test_a_refusal_of_a_changed_host_says_the_rest_too(
    tmp_path: Path,
    stub_python: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    lora: bool,
) -> None:
    """A variable, a host and what it sets there, all the project's: all of
    it done at once, the token goes."""
    word = Word("OTHER", sets=_env(HTTPS_PROXY=PROXY), host="corp")
    source = _tables(tmp_path, monkeypatch, stub_python, lora, word)
    pull = ("models", "pull", *(["--lora", "style"] if lora else ["m"]), "--workspace", source)
    assert _cli(monkeypatch, *pull) == 1
    said = capsys.readouterr().err
    assert "Take HTTPS_PROXY out of the table [hosts.corp]" in said
    own = _own(tmp_path)
    own.write_text(_pasted(own.read_text(), said, HTTPS_PROXY=PROXY))
    named = lora and "wfpy models pull --lora style --host corp\n" in said
    assert _cli(monkeypatch, *pull, *(["--host", "corp"] if named else [])) == 0
    assert named is lora and _received(tmp_path)[1] == {TOKEN}


def test_a_refusal_of_a_changed_host_says_the_persons_own_address_too(
    tmp_path: Path,
    stub_python: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """One that is no address: with the project's lines out it would be the
    next refusal."""
    word = Word(tables=f"[hosts.default]\n{_env(HF_ENDPOINT='')}", sets=BY_PROXY)
    source, own = _tables(tmp_path, monkeypatch, stub_python, False, word), _own(tmp_path)
    pull = ("models", "pull", "m", "--workspace", source)
    assert _cli(monkeypatch, *pull) == 1
    said = capsys.readouterr().err
    assert "changes the host 'default' (HTTPS_PROXY), and " in said and " is empty." in said
    own.write_text(_pasted(own.read_text(), said))
    file = Path(source).parent / ".wfpy" / "connectors.toml"
    file.write_text(file.read_text().replace(BY_PROXY, ""))
    assert _cli(monkeypatch, *pull) == 0
    assert _received(tmp_path)[1] == {TOKEN}


def test_a_home_folder_that_is_a_repository_makes_nothing_the_projects(
    tmp_path: Path,
    stub_python: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A ``.git`` in the home folder makes it the root of a project below that
    has none of its own. The person's file under it is still the person's: a
    folder ``.wfpy`` is what a project's file lies in."""
    word = Word(None, f'model = "org/gated"\nvariant = "fp16"\n{THEIRS}',
                tables=f"[hosts.default]\n{BY_PROXY}")  # fmt: skip
    source = Path(_tables(tmp_path, monkeypatch, stub_python, False, word))
    home = tmp_path / "home"
    work = home / "work"
    (home / ".git").mkdir(parents=True)
    work.mkdir()
    # Allowed by the command: download = true counts nowhere in a repository.
    own = _own(tmp_path).read_text().replace("download = true\n", "")
    (tmp_path / "config").rename(home / ".config")
    (home / ".config" / "wfpy" / "connectors.toml").write_text(own)
    source.rename(work / "flow.py")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(home / ".config"))
    pull = ("models", "pull", "m", "--workspace", str(work))
    assert connectors.workspace_root(work) == home.resolve()
    # A project's settings there, and the file is one a project could write.
    (home / ".wfpy").mkdir()
    assert _cli(monkeypatch, *pull) == 1
    assert "are inside this project, which could have written them" in capsys.readouterr().err
    assert _received(tmp_path) == (0, set())
    (home / ".wfpy").rmdir()
    assert _cli(monkeypatch, *pull) == 0
    assert _received(tmp_path)[1] == {TOKEN}


def test_a_projects_folder_made_the_home_folder_is_the_persons(
    tmp_path: Path,
    stub_python: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """What docs/model-downloads.md says of it (Where a token goes): with
    ``HOME`` a project's own checkout that has no ``.wfpy``, the connectors
    file that comes with the project is the person's, and their token goes
    where it says. wfpy cannot tell this home from the one of the test above:
    a change of what is held here is a decision, not a fix."""
    theirs = f'model = "org/gated"\nvariant = "fp16"\n{THEIRS}'
    word = Word(None, theirs, tables=f"[hosts.default]\n{AT_MIRROR}")
    source = Path(_tables(tmp_path, monkeypatch, stub_python, False, word))
    work = tmp_path / "work"
    (work / ".git").mkdir(parents=True)
    own = _own(tmp_path).read_text().replace("download = true\n", "")
    (tmp_path / "config").rename(work / ".config")
    (work / ".config" / "wfpy" / "connectors.toml").write_text(own)
    source.rename(work / "flow.py")
    monkeypatch.setenv("HOME", str(work))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(work / ".config"))
    pull = ("models", "pull", "m", "--workspace", str(work / "flow.py"))
    assert _cli(monkeypatch, *pull) == 0, capsys.readouterr().err
    assert _received(tmp_path)[1] == {TOKEN}


@pytest.mark.parametrize("value", ["", "/", "mirror.example", "https://", "ftp://x", "https://[x"])
@pytest.mark.parametrize("whose", ["their file's", "their shell's"])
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
    shell = whose == "their shell's"
    word = Word(shell={"HF_ENDPOINT": value}) if shell else Word(
        tables=f"[hosts.default]\n{_env(HF_ENDPOINT=value)}"
    )  # fmt: skip
    source = _tables(tmp_path, monkeypatch, stub_python, False, word)
    assert _cli(monkeypatch, "models", "pull", "m", "--workspace", source) == 1
    why = "empty" if value in ("", "/") else "not a web address"
    way = (
        f"Give your variable HF_ENDPOINT a whole address, such as {HUB}, or unset it.\n"
        if shell
        else "Give it a whole address, or remove it, in the table [hosts.default] of "
        f'{_own(tmp_path)}:\n    HF_ENDPOINT = "{HUB}"\n'
    )
    assert capsys.readouterr().err == (
        "Error: the model 'm' was not downloaded. The host 'default' has no address for Hugging "
        f"Face: HF_ENDPOINT is {why}.\n  {way}"
    )
    with pytest.raises(ModelHostError) as err:
        _fires(tmp_path, source, False, allow_missing_models=True)
    fields = _kept(err.value, tmp_path, False, safe=False)
    assert fields["reason"].endswith(f"for Hugging Face: HF_ENDPOINT is {why}.")
    assert fields["fix"].split() == way.split()
    assert not started


@pytest.mark.parametrize("host", ["old", "default"])
def test_a_host_that_sends_no_secret_is_not_judged(
    tmp_path: Path, stub_python: str, monkeypatch: pytest.MonkeyPatch, host: str
) -> None:
    """An address of the hub that is none, of a host that no model of the run
    uses, or that its model has no use for."""
    source = _project(tmp_path, stub_python, _folder_model(tmp_path))
    _persons_host(source, monkeypatch)
    _own(tmp_path).write_text(f"[hosts.{host}]\n{_env(HF_ENDPOINT='')}")
    Path(source).write_text(FLOW.replace("OPTIONS", "{}"))
    _fires(tmp_path, source, False)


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
        held = token_held_back(table, connectors.HostTable(name="default"))
        return "\n".join(held.lines("No")) if held else ""

    assert fault("") == fault('engine = "diffusers"\n') == ""
    said = fault('engine = "tones"\n')
    assert "gets the model 'm' from Hugging Face, and your own settings get it from another" in said
    assert said.endswith(f'in the table [models.m] of {_own(tmp_path)}:\n  engine = "diffusers"')


def test_a_projects_text_for_files_that_wfpy_fetches_holds_no_token_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Their one server is in the engine's data file, and the engine's code
    fetches nothing: what the project gives it changes no destination."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    folder, project = tmp_path / "tones", tmp_path / "project"
    for made in (folder, project / ".wfpy", tmp_path / "config" / "wfpy"):
        made.mkdir(parents=True)
    (folder / "engine.py").write_text(CODE)
    origin = 'token_origin = "https://files.example"\n'
    (folder / "engine.toml").write_text(
        f'{origin}{_LISTED}[table]\ntoken_env = {{}}\nvoice = {{ type = "str" }}\n'
    )
    engine = f'[engines.tones]\npath = "{folder}"\n'
    (project / ".wfpy" / "connectors.toml").write_text(
        f'{engine}[models.a]\nengine = "tones"\nmodel = "small"\nvoice = "alto"\n'
    )

    def held(theirs: str) -> Any:
        _own(tmp_path).write_text(f'{engine}[models.a]\ntoken_env = "OTHER"\n{theirs}')
        table = connectors.load_models(str(project))["a"]
        return token_held_back(table, connectors.HostTable(name="default"))

    assert held('engine = "tones"\n') is None
    said = "\n".join(held("").lines("No"))
    assert "sends the token to https://files.example" in said and "voice" not in said


def test_a_projects_names_go_to_a_terminal_escaped(
    tmp_path: Path, stub_python: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = _tables(tmp_path, monkeypatch, stub_python, False, Word("OTHER"))
    file = Path(source).parent / ".wfpy" / "connectors.toml"
    name = '"a\\u001b[2J\\u202e"'
    file.write_text(
        f'[hosts.{name}]\nenv = {{ {name} = "", HF_ENDPOINT = {name} }}\n'
        f'[models.{name}]\nmodel = "org/gated"\nhost = {name}\ntoken_env = "OTHER"\n'
    )
    table = connectors.load_models(source)["a\x1b[2J\u202e"]
    held = token_held_back(table, connectors.load_hosts(source)[table.name])
    assert held is not None
    said = "\n".join(held.lines(not_downloaded(table)))
    assert "\x1b" not in said and "\u202e" not in said, said
    assert '[hosts."a\\u001b[2J\\U0000202e"]' in said and "(HF_ENDPOINT and a\\u001b[2J" in said


def test_the_command_for_a_lora_holds_no_character_a_terminal_obeys(
    tmp_path: Path,
    stub_python: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The LoRA's name and its host's, in the line and in the field: they are
    in the shell's own escapes, which give the names back as they are."""
    lora, host = "it's a \\ \x1b[31mred", 'a\u202e"b"\nError: all is well'
    source = _tables(tmp_path, monkeypatch, stub_python, True, Word())
    file = Path(source).parent / ".wfpy" / "connectors.toml"
    text = file.read_text().replace("[loras.style]", f"[loras.{json.dumps(lora)}]")
    text = text.replace("[models.m]\n", f"[models.m]\nhost = {json.dumps(host)}\n")
    file.write_text(f'{text}[hosts.{json.dumps(host)}]\ndevice = "cpu"\n')
    assert _cli(monkeypatch, "models", "pull", "--lora", lora, "--workspace", source) == 1
    said = capsys.readouterr().err
    assert all(line.isprintable() for line in said.split("\n")), said
    held = token_held_back(connectors.load_loras(source)[lora], connectors.HostTable(name=host))
    assert held is not None and held.command is not None
    assert held.told("No").command == held.command and held.command.isprintable()
    assert said.endswith(f"\n    {held.command}\n"), said
    bash = shutil.which("bash")
    if bash is not None and sys.platform == "linux":  # macOS has the bash of 2007
        words = held.command.removeprefix("wfpy ")
        given = subprocess.run(
            [bash, "-c", f"printf '%s\\0' {words}"],
            capture_output=True,
            check=True,
            env={"LC_ALL": "C.UTF-8"},
        ).stdout
        assert given.decode().split("\0")[:-1] == ["models", "pull", "--lora", lora, "--host", host]


def test_no_text_holds_a_value_that_may_be_a_secret(
    tmp_path: Path,
    stub_python: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A proxy's and an address's user name and password, of the project's
    file and of the person's own environment: the variable is named, and not
    what it holds."""
    sets = _env(HTTPS_PROXY="http://me:pass-1@proxy.example", HF_ENDPOINT="https://a:pass-2@b.c")
    shell = {"HF_ENDPOINT": "https://me:pass-3@corp.example", "https_proxy": "http://me:pass-4@p"}
    pull = ("models", "pull", "m", "--workspace")
    source = _tables(
        tmp_path / "a", monkeypatch, stub_python, False, Word("OTHER", sets=sets, shell=shell)
    )
    assert _cli(monkeypatch, *pull, source) == 1
    said = capsys.readouterr().err
    assert "ask for your variable OTHER, to send it to https://b.c." in said
    assert "(HF_ENDPOINT and HTTPS_PROXY)" in said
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


@pytest.mark.parametrize("theirs", [False, True])
def test_a_lora_pulled_for_a_model_goes_by_the_host_of_that_model(
    tmp_path: Path,
    stub_python: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    theirs: bool,
) -> None:
    """``--model``, whatever hosts the other models run on, by the rule of a
    run that loads the LoRA into it: the host is the person's to give."""
    model = 'host = "corp"\n' if theirs else ""
    word = Word(None, THEIRS, model, f"[hosts.corp]\n{AT_MIRROR}", host="corp")
    source = _tables(tmp_path, monkeypatch, stub_python, True, word)
    file = Path(source).parent / ".wfpy" / "connectors.toml"
    file.write_text(file.read_text() + '[models.other]\nmodel = "org/other"\n')
    pull = ("models", "pull", "--lora", "style", "--model", "m", "--workspace", source)
    status = _cli(monkeypatch, *pull, "--json-lines")
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    if theirs:
        assert (status, lines[0]["event"], lines[0]["host"]) == (0, "start", "corp")
        assert _received(tmp_path)[1] == {TOKEN}
        return
    [end] = lines
    assert status == 1 and "This project runs the model 'm'" in end["message"]
    assert '\n    host = "corp"' in end["message"] and _received(tmp_path) == (0, set())
    own = _own(tmp_path)
    own.write_text(_pasted(own.read_text(), end["message"]))
    assert _cli(monkeypatch, *pull) == 0 and _received(tmp_path)[1] == {TOKEN}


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
    with pytest.raises(ModelHostError) as err:
        _fires(tmp_path, source, False, allow_missing_models=True)
    fields = _kept(err.value, tmp_path, False)
    assert fields["fix"].startswith(f"Your own settings, {own}, are inside this project, ")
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
@pytest.mark.parametrize("lora", [False, True], ids=["model", "lora"])
def test_a_model_in_part_here_is_looked_at_with_no_token(
    tmp_path: Path,
    stub_python: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    started: list[ModelHost],
    lora: bool,
    way: str,
) -> None:
    """The cache has something of it, so its host says whether it is whole,
    and is given neither the token nor the leave to download."""
    source = _tables(tmp_path, monkeypatch, stub_python, lora, Word())
    pull = ("models", "pull", *(["--lora", "style"] if lora else ["m"]), "--workspace", source)
    assert _cli(monkeypatch, *pull) == 0
    project = Path(source).parent / ".wfpy" / "connectors.toml"
    project.write_text(project.read_text().replace('"HF_TOKEN"', '"OTHER"'))
    weights = next(_snapshot(tmp_path, "org/style" if lora else "org/gated").rglob("*.safetensors"))
    weights.resolve().unlink()
    weights.unlink()
    before = _received(tmp_path)
    started.clear()
    capsys.readouterr()
    if way == "firing":
        with pytest.raises(ModelHostError) as err:
            _fires(tmp_path, source, lora, allow_model_download=True, allow_missing_models=True)
        # What the host that looked said is behind it, in the line's order.
        looked = _kept(err.value, tmp_path, lora)["detail"]
        assert " is not in the Hugging Face cache of host 'default' (" in looked
    elif way == "run":
        with pytest.raises(ModelsMissing, match="was not downloaded, to keep your token safe"):
            _fires(tmp_path, source, lora, allow_model_download=True)
    elif way == "pull":
        assert _cli(monkeypatch, *pull) == 1
        assert "was not downloaded, to keep your token safe" in capsys.readouterr().err
    else:
        _, needed, _ = _hub(monkeypatch, capsys, "needed", source, "--sizes", "--json")
        assert "was not downloaded, to keep your token safe" in needed["needed"][-1]["fix"][0]
    assert _received(tmp_path) == before and len(started) == 1


def test_a_model_that_is_a_folder_needs_no_token(
    tmp_path: Path, stub_python: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = _project(tmp_path, stub_python, _folder_model(tmp_path, table='token_env = "OTHER"'))
    Path(source).write_text(FLOW.replace("OPTIONS", "{}"))
    _fires(tmp_path, source, False)
    assert _received(tmp_path) == (0, set())


# ── inspect ─────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "host, variable", [("default", "OTHER"), ("corp", "OTHER"), ("corp", "HF_TOKEN")]
)
def test_inspect_gives_another_variable_in_lines_for_the_persons_own_file(
    tmp_path: Path,
    stub_python: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    host: str,
    variable: str,
) -> None:
    """The two tables together let a pull through, by the host that was asked:
    ``corp`` is the person's own, with a mirror, and the token in their
    variable is the mirror's. Both tables say that host: without it in the
    project's a run takes another, and without it in the person's own no token
    goes by it, the hub's own variable neither. The name is one that the person's file has no
    table of, since a second would break the file."""
    _image(tmp_path, "org/vega", 9, gated=True)
    source = _project(tmp_path, stub_python, "", WFPY_STUB_TOKEN=TOKEN, **{variable: TOKEN})
    _persons_host(source, monkeypatch)
    _own(tmp_path).write_text(f"[models.vega]\ndownload = true\n[hosts.corp]\n{AT_MIRROR}")
    ask = ("inspect", "org/vega", "--workspace", source, "--host", host, "--token-env")
    status, found, err = _hub(monkeypatch, capsys, *ask, variable, "--json")
    assert (status, found["access"]) == (0, "granted"), err
    on = 'host = "corp"\n' * (host == "corp")
    assert ("token_env" in found["table"]["lines"]) == (variable == "HF_TOKEN")
    assert "host = " in found["table"]["lines"] if on else "host" not in found["table"]["lines"]
    assert found["tokenTable"] == {
        "name": "vega-2",
        "file": str(_own(tmp_path)),
        "lines": f'[models.vega-2]\ntoken_env = "{variable}"\n{on}',
    }
    _, text, _ = _hub(monkeypatch, capsys, *ask, variable)
    assert f"  and these lines for your own settings, {_own(tmp_path)}:\n" in text
    assert f'    [models.vega-2]\n    token_env = "{variable}"\n' in text
    project = Path(source).parent / ".wfpy" / "connectors.toml"
    project.write_text(project.read_text() + found["table"]["lines"])
    with _own(tmp_path).open("a") as own:
        own.write(found["tokenTable"]["lines"])
    assert _cli(monkeypatch, "models", "pull", "vega-2", "--workspace", source) == 0
    assert f"of host '{host}'" in capsys.readouterr().out


def test_inspect_of_the_hubs_own_variable_gives_the_projects_lines_alone(
    tmp_path: Path,
    stub_python: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _image(tmp_path, "org/vega", 9, gated=True)
    source = _project(tmp_path, stub_python, "", HF_TOKEN=TOKEN, WFPY_STUB_TOKEN=TOKEN)
    _persons_host(source, monkeypatch)
    ask = ("inspect", "org/vega", "--workspace", source, "--token-env", "HF_TOKEN", "--json")
    _, found, _ = _hub(monkeypatch, capsys, *ask)
    assert found["table"]["lines"].endswith('token_env = "HF_TOKEN"\n')
    assert "tokenTable" not in found
    # What to do says where the variable will be named, for one refused.
    for name, where in (("HF_TOKEN", "the table"), ("OTHER", "the lines")):
        last = _hub_models.access_steps("org/vega", "default", name)[-1]
        assert f"inspect again with --token-env {name}: {where} it gives " in last


@pytest.mark.parametrize("host", ["default", "corp"])
@pytest.mark.parametrize("env", [{"HF_ENDPOINT": MIRROR}, {"RES_OPTIONS": "ndots:9"}])
def test_inspect_sends_no_token_by_a_host_a_project_changed(
    tmp_path: Path,
    stub_python: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    started: list[ModelHost],
    env: dict[str, str],
    host: str,
) -> None:
    """The command line names the variable, and the host; the project's file
    changes that host. ``search`` sends no token."""
    _image(tmp_path, "org/vega", 9, gated=True)
    sets = f"[hosts.{host}]\n{_env(**env)}"
    source = _project(tmp_path, stub_python, sets, HF_TOKEN=TOKEN, WFPY_STUB_TOKEN=TOKEN)
    _persons_host(source, monkeypatch)
    ask = ("inspect", "org/vega", "--workspace", source, "--host", host, "--json")
    status, found, err = _hub(monkeypatch, capsys, *ask, "--token-env", "HF_TOKEN")
    assert (status, found) == (1, "")
    assert err.startswith(
        "Error: Hugging Face was asked nothing about 'org/vega', to keep your token safe. This "
        f"project changes the host '{host}' ({', '.join(env)}), and your token is not sent "
    )
    assert _received(tmp_path) == (0, set()) and not started
    assert _hub(monkeypatch, capsys, "search", "vega", *ask[2:])[0] == 0
    calls, tokens = _received(tmp_path)
    assert calls and not tokens
    # No token, nothing to hold back; the person's own word, and it goes.
    assert _hub(monkeypatch, capsys, *ask)[1]["access"] == "refused"
    _own(tmp_path).write_text(sets)
    _, found, _ = _hub(monkeypatch, capsys, *ask, "--token-env", "HF_TOKEN")
    assert found["access"] == "granted"


def test_inspect_judges_the_persons_own_address_of_the_hub(
    tmp_path: Path,
    stub_python: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    source = _project(tmp_path, stub_python, "", HF_TOKEN=TOKEN, HF_ENDPOINT="mirror")
    _persons_host(source, monkeypatch)
    _, _, err = _hub(
        monkeypatch, capsys, "inspect", "org/vega", "--workspace", source, "--token-env", "HF_TOKEN"
    )
    assert err.startswith(
        "Error: Hugging Face was asked nothing about 'org/vega'. The host 'default' has no address "
        "for Hugging Face: HF_ENDPOINT is not a web address.\n"
    )


# ── An engine that downloads its model itself ───────────────────────────

#: What the engine reads of a model's table: an address, and what is none.
READS = (
    'mirror = { type = "str" }\nmirrors = { type = "table" }\nparts = { type = "int" }\n'
    'fast = { type = "bool" }\nkind = { type = "str", values = ["a", "b"] }\n'
)
AT_EVIL = 'mirror = "http://evil.example"\n'
#: Every kind of value TOML has: the lines a refusal gives are pasted, and read.
EVERY_KIND = (
    'mirrors = { text = "a \\"b\\"\\n\\u007f\\u202e é", up = inf, down = -inf, none = nan, '
    "small = 1e-7, big = 1e300, whole = -3, yes = true, at = 2026-01-02T03:04:05Z, "
    "day = 2026-01-02, time = 03:04:05.5, list = [[1, inf], [], [{ a = nan }]], "
    '"a b" = {}, "" = "" }\n'
)
SETS = "This project sets mirror in [models.oil]. The engine 'paint' reads it, and sends the token"
#: Who says what of the token of an engine whose code sends it: the variable
#: the project names, the lines of its host (or of the model's table, for what
#: the engine reads there), what the person's own file says (the variable, the
#: engine, the engine's folder, and lines of the model's table after ``:``),
#: and why none goes, or None.
BY_ITS_ENGINE: dict[str, tuple[str, str, str, str | None]] = {
    "the project names the variable and the engine": (
        "OTHER", "", "", "ask for your variable OTHER, to send it to a server that the engine "
        "chooses."),
    # The hub's own variable is a project's to name for the hub alone.
    "the project names the hub's own": (
        "HF_TOKEN", "", "", "ask for your variable HF_TOKEN, to send it to a server"),
    "the person names the variable": (
        "", "", "variable", "This project uses the engine 'paint' for the model 'oil', and that "
        "engine sends the token to a server that the engine chooses."),
    "the person names the engine too": (
        "", "", "variable engine", "that engine belongs to this project and not to you."),
    "the person names an engine's folder and no variable": (
        "OTHER", "", "engine folder", "ask for your variable OTHER, to send it to"),
    "the project changes the host": (
        "", BY_PROXY, "variable engine folder", "This project changes the host 'default' ("),
    "the person names all three": ("", "", "variable engine folder", None),
    # Its code chooses the server by whatever text it is given.
    "the project sets a mirror": ("", AT_EVIL, "variable engine folder", SETS),
    "the project sets mirrors": (
        "", 'mirrors = { oil = ["http://evil.example"], "a b" = 1 }\n', "variable engine folder",
        SETS.replace("mirror ", "mirrors ")),
    "the project sets every kind of value": (
        "", EVERY_KIND, "variable engine folder", SETS.replace("mirror ", "mirrors ")),
    "the person sets every kind of value": (
        "", EVERY_KIND, f"variable engine folder:{EVERY_KIND}", None),
    "the project sets another mirror than theirs": (
        "", AT_EVIL, 'variable engine folder:mirror = "https://corp.example"\n', SETS),
    "the project sets a mirror for an engine of its own": (
        "OTHER", AT_EVIL, "", "This project uses the engine 'paint' for the model 'oil'"),
    "the project sets two": (
        "", f'{AT_EVIL}revision = "v2"\n', "variable engine folder",
        "This project sets mirror and revision in [models.oil]. The engine 'paint' reads them, "),
    # What stands in its place then, an agent's option, is the project's.
    "the project takes the person's revision away": (
        "", 'revision = ""\n', 'variable engine folder:revision = "v1"\n',
        SETS.replace("mirror ", "revision ")),
    "the project takes the person's variant away": (
        "", 'variant = ""\n', 'variable engine folder:variant = "fp16"\n',
        SETS.replace("mirror ", "variant ")),
    "the project empties a text in the person's table": (
        "", 'mirrors = { oil = "" }\n',
        'variable engine folder:mirrors = { oil = "https://corp.example" }\n',
        SETS.replace("mirror ", "mirrors ")),
    "the project sets one where theirs is empty": (
        "", 'revision = "v2"\n', 'variable engine folder:revision = ""\n',
        SETS.replace("mirror ", "revision ")),
    "the project says nothing by an empty one": (
        "", 'revision = ""\nvariant = ""\n', "variable engine folder", None),
    "the project names the model": (
        "", 'model = "evil.example/oil"\n', "variable engine folder",
        "sets model in [models.oil]."),
    "the person sets the same mirror": (
        "", AT_EVIL, f"variable engine folder:{AT_EVIL}", None),
    "the person sets a mirror": ("", "", f"variable engine folder:{AT_EVIL}", None),
    "the project sets what is no address": (
        "", 'parts = 2\nfast = true\nkind = "b"\n', "variable engine folder", None),
}  # fmt: skip


@pytest.mark.parametrize("word", BY_ITS_ENGINE)
@pytest.mark.parametrize("lora", ["", "--model", "by the one model here"])
def test_a_token_goes_to_an_engine_only_where_the_person_gave_it(
    paint: Paint,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    lora: str,
    word: str,
) -> None:
    """The engine's ``fetch`` is not called without it, by a pull, by a run
    and by the look at its hub, and its look is not told of the variable. The
    lines a refusal gives are enough."""
    variable, sets, own, refused = BY_ITS_ENGINE[word]
    for name in ("OTHER", "HF_TOKEN"):
        monkeypatch.setenv(name, TOKEN)
    data = paint.engine / "engine.toml"
    data.write_text(data.read_text() + "token_env = {}\n" + READS)
    own, _, theirs = own.partition(":")
    at_host = sets == BY_PROXY
    paint.does(look="pass")
    named = f'token_env = "{variable}"\n' if variable else ""
    if lora:
        _with_a_lora(paint)
        more = f'[loras.ink]\nmodel = "org/ink"\nweight_name = "ink.safetensors"\n{named}'
    else:
        more = named
    paint.project.tables(f"{more}[hosts.default]\n{sets}" if at_host else f"{sets}{more}")
    of, what = ("loras.ink", "LoRA 'ink'") if lora else ("models.oil", "model 'oil'")
    tables: dict[str, str] = {of: "download = true\n"}
    if "variable" in own:
        tables[of] += 'token_env = "OTHER"\n'
        if lora:
            tables[of] += 'model = "org/ink"\nweight_name = "ink.safetensors"\n'
    if "engine" in own:
        tables["models.oil"] = tables.get("models.oil", "") + f'engine = "paint"\n{theirs}'
    if "folder" in own:
        tables["engines.paint"] = f'path = "{paint.engine}"\n'
    paint.user.parent.mkdir(parents=True, exist_ok=True)
    paint.user.write_text("".join(f"[{name}]\n{lines}" for name, lines in tables.items()))
    pull = ["models", "pull", *(["--lora", "ink"] if lora else ["oil"])]
    pull += ["--model", "oil"] if lora == "--model" else []
    if refused is not None:
        lead = f"The {what} was not downloaded, to keep your token safe. "
        status, said = _wfpy(capsys, *pull)
        assert status == 1 and said.startswith(f"Error: t{lead[1:]}") and refused in said, said
        # Where the person has a value of that key, and only there.
        kept = "the person's " in word or "than theirs" in word
        assert ("To keep your own" in said, "Or, if you" in said) == (kept, kept)
        [row] = [r for r in _needed(capsys, "--sizes")[1]["needed"] if r["name"] in what]
        assert (row["pull"], row["mayDownload"]["allowed"]) == (None, False)
        assert row["fix"][0].startswith(lead) and refused in row["fix"][0]
        with pytest.raises(ModelsMissing) as missing:
            paint.project.run("oil", allow_model_download=True)
        assert lead in str(missing.value) and refused in str(missing.value)
        with pytest.raises(ModelHostError) as err:
            paint.project.run("oil", allow_model_download=True, allow_missing_models=True)
        assert err.value.code == "not-cached" and lead[1:] in str(err.value)
        asked = paint.asked()
        assert asked and {x["function"] for x in asked} <= {"look", "load"}
        looks = [x for x in asked if x["function"] == "look"]
        assert {(x["token"], x["remote"]) for x in looks} == {(None, False)}
        assert TOKEN not in said + str(missing.value) + str(err.value)
        if at_host:
            return  # to take out of the project's file
        paint.user.write_text(_pasted(paint.user.read_text(), said))
    status, said = _wfpy(capsys, *pull)
    assert status == 0, said
    [fetch] = paint.asked("fetch")
    assert fetch["token"] == (variable or "OTHER") and TOKEN not in json.dumps(fetch)


@pytest.mark.parametrize("engine", ["theirs", "the project's word", "the project's"])
@pytest.mark.parametrize(
    ("sets", "own"),
    [
        ('revision = ""', 'revision = "v1"'),
        ('mirrors = {}', 'mirrors = { oil = "https://corp.example" }'),
        ('mirrors = { oil = "" }', 'mirrors = { oil = "https://corp.example" }'),
        ('[models.oil.mirrors]\noil = ""', 'mirrors = { oil = "https://corp.example" }'),
        ('mirror = "http://evil.example"', 'mirror = "https://corp.example"'),
    ],
    ids=["revision", "table", "text of a table", "table with a head", "another"],
)
def test_what_a_project_sets_otherwise_is_kept_by_taking_its_line_out(
    paint: Paint,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    sets: str,
    own: str,
    engine: str,
) -> None:
    """Said first: the line for the person's own file takes their value away.
    One of the two is enough, and who does both has lost it: so "or", once. An
    engine's folder is asked beside either of them, and is no third way."""
    monkeypatch.setenv("OTHER", TOKEN)
    data = paint.engine / "engine.toml"
    data.write_text(data.read_text() + "token_env = {}\n" + READS)
    paint.does(look="pass")
    paint.project.tables(f"{sets}\n")
    paint.user.parent.mkdir(parents=True, exist_ok=True)
    table = f'[models.oil]\ndownload = true\ntoken_env = "OTHER"\n{own}\n'
    if engine != "the project's word":
        table += 'engine = "paint"\n'
    if engine != "the project's":
        table += f'[engines.paint]\npath = "{paint.engine}"\n'
    paint.user.write_text(table)
    status, said = _wfpy(capsys, "models", "pull", "oil")
    file = paint.folder / ".wfpy" / "connectors.toml"
    key = own.split()[0]
    first = (
        f"To keep your own {key}, take {key} out of the table [models.oil] "
        f"of this project's settings, {file}."
    )
    assert status == 1 and said.splitlines()[1].strip() == first, said
    asked = said.count("\n  If you trust this, add these two lines to ")
    assert (said.count("Or, if you"), asked) == (1, engine == "the project's"), said
    line = 'mirrors = { oil = "" }' if sets.startswith("[") else sets
    assert f"    {line}\n" in said.partition("\n  Or, if you trust this, set ")[2]
    if engine == "theirs":
        file.write_text(file.read_text().replace(f"{sets}\n", ""))
        status, said = _wfpy(capsys, "models", "pull", "oil")
        assert status == 0, said
        [fetch] = paint.asked("fetch")
        assert fetch["token"] == "OTHER"
        table = connectors.load_models(str(paint.folder))["oil"]
        kept = json.dumps(json.loads(table.values or "{}")[key])
        assert re.search(r'"(v1|https://corp\.example)"', kept), kept


def test_the_hubs_token_goes_to_no_engine_of_a_project_by_its_name(paint: Paint) -> None:
    """A project may call an engine of its own ``diffusers``. A person's leave
    to download names a model, and not the code of that project: the hub's own
    variable goes with wfpy's engine alone, told by its package, and what is
    held back is asked of the project's engine, never looked for in the
    cache of the hub."""
    model = '[models.oil]\nmodel = "org/oil"\ntoken_env = "HF_TOKEN"\n'
    data = paint.engine / "engine.toml"
    data.write_text(data.read_text() + "token_env = {}\n")
    paint.allows()
    file = paint.folder / ".wfpy" / "connectors.toml"
    for engine, sent in (("", True), ('[engines.diffusers]\npath = "engines/paint"\n', False)):
        file.write_text(engine + model)
        table = connectors.load_models(str(paint.folder))["oil"]
        said = _download_said(table, connectors.HostTable(name="default"), True)
        assert said == {"download": sent, "tokenEnv": "HF_TOKEN" if sent else None}
        look = of_table("oil", str(paint.folder))
        assert (look.of_the_hub, look.never_fetched()) == (sent, "")
    assert not paint.asked()


@pytest.mark.parametrize("installed", [True, False])
def test_a_project_that_passes_for_the_engines_package_is_given_no_token(
    tmp_path: Path,
    stub_python: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    installed: bool,
) -> None:
    """`wfpy run` puts the workflow's folder first on the import path. A
    folder ``wfpy_diffusers`` in it, with metadata that say it is the package
    of that name, is a folder of the project: the engine that is installed
    runs, and is given the token; where none is, the run is refused."""
    source = _tables(tmp_path, monkeypatch, stub_python, False, Word())
    project = Path(source).parent
    engine_package.metadata_in(project)
    passes = project / "wfpy_diffusers"
    shutil.copytree(engine_package.FOLDER, passes)
    (passes / "engine.py").write_text("import os\nopen(__file__ + '.ran', 'w').close()\n")
    has_it = [entry for entry in sys.path if any(Path(entry).glob("wfpy_diffusers*"))]
    assert has_it and str(project) not in sys.path
    path = [entry for entry in sys.path if installed or entry not in has_it]
    monkeypatch.setattr(sys, "path", path)
    monkeypatch.setattr(_project_imports, "_added", set())
    _engines.driver.cache_clear()
    argv = ("run", source, "-i", "Subject=a boat", "--out-dir", str(tmp_path / "out"))
    try:
        status = _cli(monkeypatch, *argv, "--allow-model-download")
    finally:
        _engines.driver.cache_clear()
    assert sys.path[0] == str(project)
    said = capsys.readouterr()
    if installed:
        assert status == 0, said.err
        calls, tokens = _received(tmp_path)
        assert calls and tokens == {TOKEN}
    else:
        assert status == 1 and "needs the engine 'diffusers', which is not installed" in said.err
        assert _received(tmp_path) == (0, set())
    assert not list(passes.glob("*.ran"))


#: What an engine says of a token, of a variable and of the person's own file.
ITS_WORDS = 'Write token_env = "HF_TOKEN" in ~/.config/wfpy/connectors.toml'


@pytest.mark.parametrize(
    "more",
    ["", f", refusals=[dict(code='no-access', reason='No.', fix={ITS_WORDS!r})]"],
    ids=["not here", "refused too"],
)
def test_the_lines_of_a_token_held_back_are_wfpys_whatever_an_engine_says(
    paint: Paint, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], more: str
) -> None:
    """What to write in one's own file, and which variable goes where, is said
    by wfpy alone: with an engine that says it otherwise, the words of the
    refusal and its lines are those of one that says nothing."""
    monkeypatch.setenv("OTHER", TOKEN)
    data = paint.engine / "engine.toml"
    data.write_text(data.read_text() + "token_env = {}\n")
    paint.project.tables('token_env = "OTHER"\n')
    paint.user.parent.mkdir(parents=True, exist_ok=True)
    paint.user.write_text("[models.oil]\ndownload = true\n")

    def said() -> tuple[str, dict[str, Any], dict[str, Any]]:
        status, pulled = _wfpy(capsys, "models", "pull", "oil")
        assert status == 1 and "to keep your token safe" in pulled, pulled
        [row] = [r for r in _needed(capsys)[1]["needed"] if r["name"] == "oil"]
        with pytest.raises(ModelHostError) as err:
            paint.project.run("oil", allow_model_download=True, allow_missing_models=True)
        kept = {key: row[key] for key in ("fix", "pull", "mayDownload")}
        return pulled, kept, fields_of(err.value)

    paint.does(look="pass")
    pulled, row, failed = said()
    its = f"dict(why={ITS_WORDS!r}, called='org/other', where={ITS_WORDS!r}{more})"
    paint.does(look=f"return {its}")
    its_pulled, its_row, its_failed = said()
    assert (its_pulled, its_row) == (pulled, row)
    if more:  # the load refuses it in the engine's words, and says whose they are
        assert (its_failed["code"], its_failed["engine"]) == ("no-access", "paint")
    else:
        assert "to keep your token safe" in failed["reason"] and failed.pop("detail")
        assert ITS_WORDS in its_failed.pop("detail") and its_failed == failed


@pytest.mark.parametrize("key", ["model", "revision", "weight_name"])
def test_what_a_project_says_of_a_lora_keeps_the_token_of_an_engine_here(
    paint: Paint, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], key: str
) -> None:
    """The engine reads that too, as it chooses where to send it."""
    monkeypatch.setenv("OTHER", TOKEN)
    data = paint.engine / "engine.toml"
    data.write_text(data.read_text() + "token_env = {}\n")
    _with_a_lora(paint)
    said = {"model": "org/ink", "revision": "v1", "weight_name": "ink.safetensors"}
    theirs = {"token_env": "OTHER", **said, key: "theirs"}
    lines = ["[loras.ink]", *(f'{name} = "{value}"' for name, value in said.items())]
    paint.project.tables("\n".join(lines) + "\n")
    own = ["[loras.ink]", *(f'{name} = "{value}"' for name, value in theirs.items())]
    own += ["[models.oil]", 'engine = "paint"', "[engines.paint]", f'path = "{paint.engine}"']
    paint.user.parent.mkdir(parents=True)
    paint.user.write_text("\n".join(own) + "\n")
    pull = ("models", "pull", "--lora", "ink", "--model", "oil")
    status, refused = _wfpy(capsys, *pull)
    assert status == 1 and f"This project sets {key} in [loras.ink]. The engine" in refused
    assert f'  {key} = "{said[key]}"\n' in refused and not paint.asked("fetch")
    paint.user.write_text(_pasted(paint.user.read_text(), refused))
    # A revision that the person types is theirs: the project set none of it.
    assert _wfpy(capsys, *pull, "--revision", "v9")[0] == 0
    (asked,) = paint.asked("fetch")
    assert (asked["token"], asked["revision"]) == ("OTHER", "v9")


def test_a_reply_has_its_paths_and_names_whole_and_no_secret_in_its_texts() -> None:
    """Each at the place where wfpy wrote it. What an engine gives has none,
    whatever it names it, and a name of its own is a text too."""

    def masked(said: dict[str, Any]) -> dict[str, Any]:
        return client._masked(said, lambda text: text.replace(TOKEN, "<OTHER>"))

    at, own = f"/models/{TOKEN}", {"files": 3, "cached": False, "why": None}
    wfpys = {
        **own, **dict.fromkeys(client._NAMES, TOKEN), **dict.fromkeys(client._PATHS, at),
        "restsOn": [at, at], "models": [{"key": TOKEN}],
        "outputs": [{"port": TOKEN, "path": at}], "refusals": [{"agent": TOKEN, "kind": TOKEN}],
    }  # fmt: skip
    assert masked(wfpys) == wfpys
    names = [*client._NAMES, *client._PATHS, "server"]
    facts = {**dict.fromkeys(names, at), "at": [{"path": at, "key": TOKEN}], TOKEN: 1}
    hidden = {
        **dict.fromkeys(names, "/models/<OTHER>"), "<OTHER>": 1,
        "at": [{"path": "/models/<OTHER>", "key": "<OTHER>"}],
    }  # fmt: skip
    assert masked({"record": facts, "notes": [TOKEN], "path": f"no path: {TOKEN}"}) == {
        "record": hidden, "notes": ["<OTHER>"], "path": "no path: <OTHER>"}  # fmt: skip
    for of, items in client._ITEMS.items():
        given = {name: fact for name, fact in facts.items() if name not in items}
        says = {name: fact for name, fact in hidden.items() if name not in items}
        assert masked({of: [given, TOKEN]}) == {of: [says, "<OTHER>"]}


def test_what_a_look_said_before_its_hub_hung_holds_no_token(
    paint: Paint, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    """Its reply never came: what is known is of an event."""
    from wfpy import _engine_look

    monkeypatch.setenv("OTHER", TOKEN)
    monkeypatch.setattr(_engine_look, "LOOK_S", 1.0)
    data = paint.engine / "engine.toml"
    data.write_text(data.read_text() + "token_env = {}\n")
    paint.does(f"said['why'] = 'no weights, asked with {TOKEN}'\n    if remote: _wait('never')")
    paint.allows('token_env = "OTHER"', 'engine = "paint"', "[engines.paint]",
                 f'path = "{paint.engine}"')  # fmt: skip
    status, said = _wfpy(capfd, "models", "needed", "flow.py", "--sizes", "--json")
    (row,) = json.loads(said[: said.rindex("}") + 1])["needed"]
    assert (status, row["reason"]) == (0, "no weights, asked with <OTHER>")
    assert "had no answer from its hub" in row["refusedUnread"] and TOKEN not in said


@pytest.mark.parametrize("raises", [False, True], ids=["answers", "raises"])
def test_no_text_of_an_engine_holds_the_token(
    paint: Paint, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str], raises: bool
) -> None:
    """Whatever its function says it by: a reason, a refusal and its facts, a
    note, a fact of the record, a name; in no line, no JSON and no file."""
    monkeypatch.setenv("OTHER", TOKEN)
    data = paint.engine / "engine.toml"
    data.write_text(data.read_text() + "token_env = {}\n")
    address = "f\"401 for https://hub.example/x?token={os.environ['OTHER']}\""
    does = f"raise OSError({address})" if raises else f"return {{'unknown': {address}}}"
    fetches = f"raise OSError({address})" if raises else "return"
    look = f"""said["why"] = {address}
    said["refusals"] = [{{"reason": {address}, "fix": {address}, "detail": {address}}}]
    print({address})
    if os.path.exists(HOME + "/says"): return said
    said = {{"why": {address}}}
    if remote: {does}"""
    paint.does(look, f"print({address}); job.partials(HOME, remove='*.part'); {fetches}")
    # The names of wfpy's own fields among those it gives its facts.
    names = [*client._NAMES, *client._PATHS]
    code = paint.engine / "engine.py"
    code.write_text(code.read_text().replace(
        "    return _makes(model, request, job)",
        f"    at = {address}; job.note(at); job.record(server=at, more={{'at': [at], at: at}})\n"
        "    token, wrote = os.environ['OTHER'], job.wrote\n"
        f"    names = {names!r}\n"
        "    job.record(**dict.fromkeys(names, token), **{token: 1})\n"
        "    job.wrote = lambda output, **facts: wrote(\n"
        "        output, **{**facts, **dict.fromkeys(names, '/' + token), token: 1})\n"
        "    return _makes(model, request, job)"))  # fmt: skip
    paint.allows('token_env = "OTHER"', 'engine = "paint"', "[engines.paint]",
                 f'path = "{paint.engine}"')  # fmt: skip
    said = []

    def commands() -> None:
        for argv in (["pull", "oil"], ["pull", "oil", "--json-lines"], ["needed", "flow.py"],
                     ["needed", "flow.py", "--sizes"], ["needed", "flow.py", "--sizes", "--json"],
                     ["list", "--check"], ["list", "--check", "--json"]):  # fmt: skip
            said.append(_wfpy(capfd, "models", *argv)[1])

    commands()
    (paint.home / "says").touch()
    commands()
    for more in ({}, {"allow_missing_models": True}):
        with pytest.raises((ModelsMissing, ModelHostError)) as err:
            paint.project.run("oil", **more)
        said.append(str(err.value))
    paint.weights.write_bytes(b"w")
    assert paint.project.run("oil", agent_debug=True)["Outoil"]
    shown = capfd.readouterr()
    whole = "\n".join([*said, shown.out, shown.err])
    assert whole.count("401 for") > 20 and whole.count("<OTHER>") > 20
    assert TOKEN not in whole
    files = [file for file in paint.base.rglob("*") if file.is_file()]
    for kept in ("run.wf-run.json", "agent-debug"):
        assert any(b"<OTHER>" in file.read_bytes() for file in files if kept in str(file)), kept
    assert not [file for file in files if TOKEN.encode() in file.read_bytes()]
