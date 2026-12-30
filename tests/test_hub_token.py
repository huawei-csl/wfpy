"""Whose word sends a token to the Hugging Face hub (docs/proposals/
generation-agents.md, Trust and safety): a project's file may name the hub's
own variable, for the hub's own address, and nothing else. Any other variable,
and any other address, counts only where the person's own connectors file,
outside the project, names it. Each request that may carry the token is held
by what the stand-in hub received."""

from __future__ import annotations

import json
import re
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
)
from test_hub_models import _hub, _image
from wfpy import _hub_models, connectors
from wfpy._failure_fields import fields_of
from wfpy._model_host_client import ModelHost, ModelHostError
from wfpy._models_needed import ModelsMissing

pytestmark = diffusers_tests.pytestmark
stub_python = diffusers_tests.stub_python
_no_model_host_left = diffusers_tests._no_model_host_left
_no_host_interpreter_from_the_tester = diffusers_tests._no_host_interpreter_from_the_tester
_user_connectors_file = diffusers_tests._user_connectors_file

TOKEN = "hf_stand_in"
MIRROR = "https://mirror.example"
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


#: Who names what: the project's variable, the lines of the person's own file
#: (``{kind}`` and ``{name}``: the model's or the LoRA's table), the address
#: the project gives the hub, and whether the token goes.
WORDS = {
    "the project names another variable": ("OTHER", "", None, False),
    "the project names the hub's own": ("HF_TOKEN", "", None, True),
    "the project names the hub's older one": ("HUGGING_FACE_HUB_TOKEN", "", None, True),
    "the person names another variable": (None, 'token_env = "OTHER"\n', None, True),
    "the person's word wins": ("NOT_SET", 'token_env = "OTHER"\n', None, True),
    "the project moves the hub": ("HF_TOKEN", "", MIRROR, False),
    "the project moves the person's token": (None, 'token_env = "OTHER"\n', MIRROR, False),
    "the person moves the hub too": (
        "HF_TOKEN",
        f'[hosts.default]\nenv = {{ HF_ENDPOINT = "{MIRROR}/" }}\n',
        MIRROR,
        True,
    ),
    "the hub's own address, written": ("HF_TOKEN", "", "https://huggingface.co/", True),
}


def _tables(
    tmp_path: Path, python: str, lora: bool, project: str | None, own: str, address: str | None
) -> str:
    """The project and the person's file of a row of ``WORDS``; the person
    allows the download."""
    kind, name = ("loras", "style") if lora else ("models", "m")
    if lora:
        _publish_lora(tmp_path, "org/style")
        tables = _folder_model(tmp_path) + '[loras.style]\nmodel = "org/style"\n'
    else:
        _publish(tmp_path, "org/gated", gated=True)
        tables = '[models.m]\nmodel = "org/gated"\nvariant = "fp16"\n'
    if project:
        tables += f'token_env = "{project}"\n'
    env = {name: TOKEN for name in ("OTHER", *connectors.HUB_TOKENS)}
    if address:
        env["HF_ENDPOINT"] = address
    source = _project(tmp_path, python, tables, WFPY_STUB_TOKEN=TOKEN, **env)
    _own(tmp_path).write_text(f"[{kind}.{name}]\ndownload = true\n{own}")
    options = '{"loras": {"style": 1.0}}' if lora else "{}"
    Path(source).write_text(FLOW.replace("OPTIONS", options))
    return source


def _fires(tmp_path: Path, source: str, lora: bool, **more: Any) -> None:
    options = {"loras": {"style": 1}} if lora else {}
    _run(_flow(_illustrator(options=options)), tmp_path, source, **more)


def _in_fields(error: Exception, address: str | None) -> None:
    """What the run's record has beside the line: why and what to do, and no
    way that would download, since none does. The line names the variable, and
    no field."""
    fields = fields_of(error)
    assert (fields["code"], fields["store"]) == ("not-cached", "hub")
    assert not {"pull", "command"} & set(fields)
    assert "wfpy sent your token (...) to no one, and downloaded nothing." in fields["reason"]
    first, *lines = fields["fix"].splitlines()
    assert first.startswith("If you trust this, ") and "[" in "".join([first, *lines])
    assert "If you trust this" not in fields["reason"]
    assert ("HF_ENDPOINT = " in fields["fix"]) is bool(address)
    assert ('token_env = "..."' in lines) is not bool(address)
    assert not [name for name in ("OTHER", "NOT_SET", "HF_TOKEN") if name in json.dumps(fields)]
    # The two are one text, but for the name.
    said = " ".join(re.sub(r"\b(OTHER|HF_TOKEN)\b", "...", str(error)).split())
    assert " ".join(f"{fields['reason']} {fields['fix']}".split()) in said


@pytest.mark.parametrize("word", WORDS)
@pytest.mark.parametrize("lora", [False, True], ids=["model", "lora"])
@pytest.mark.parametrize("way", ["firing", "run", "pull", "check"])
def test_a_token_goes_only_where_the_person_or_the_hub_says(
    tmp_path: Path,
    stub_python: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    way: str,
    lora: bool,
    word: str,
) -> None:
    """The six requests: a firing's load and the LoRAs in it, ``wfpy models
    pull`` of each, and the check before a run of each, a run's own and
    ``wfpy models needed --sizes``. Where the token may not go, the hub is
    asked nothing at all, and the host is not told the variable."""
    project, own, address, goes = WORDS[word]
    told: list[Any] = []
    write = ModelHost._write

    def heard(host: ModelHost, data: bytes, *args: Any, **kwargs: Any) -> Any:
        request = json.loads(data)
        told.extend(r["tokenEnv"] for r in (request, *request.get("loras", [])) if "tokenEnv" in r)
        return write(host, data, *args, **kwargs)

    monkeypatch.setattr(ModelHost, "_write", heard)
    source = _tables(tmp_path, stub_python, lora, project, own, address)
    said = ""
    if way == "firing":
        if goes:
            _fires(tmp_path, source, lora, allow_missing_models=True)
        else:
            with pytest.raises(ModelHostError) as err:
                _fires(tmp_path, source, lora, allow_missing_models=True)
            assert err.value.code == "not-cached"
            said = str(err.value)
            _in_fields(err.value, address)
    elif way == "run" and goes:
        _fires(tmp_path, source, lora)
    elif way == "run":
        with pytest.raises(ModelsMissing) as refused:
            _fires(tmp_path, source, lora, allow_model_download=True)
        said = str(refused.value)
        assert "Then start the run again." in said and "wfpy models pull" not in said
    elif way == "pull":
        argv = ["pull", *(["--lora", "style"] if lora else ["m"]), "--workspace", source]
        assert _cli(monkeypatch, "models", *argv) == (0 if goes else 1)
        said = capsys.readouterr().err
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
    assert told and set(told) == {None}
    assert (calls, tokens) == (0, set())
    assert "to no one, and downloaded nothing." in said
    assert "If you trust this" in said and "~" not in said
    assert str(_own(tmp_path)) in said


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
    source = _tables(tmp_path, stub_python, lora, "OTHER", "", address)
    _own(tmp_path).write_text("")
    pull = ("models", "pull", *(["--lora", "style"] if lora else ["m"]), "--workspace", source)
    assert _cli(monkeypatch, *pull) == 1
    said = capsys.readouterr().err
    assert f"add these {'four' if address else 'two'} lines to {_own(tmp_path)}:" in said
    assert ("counts for every project that uses the host 'default'." in said) is bool(address)
    assert (" is not on this machine.\n" if lora else " is not on this machine: the ") in said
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
    source = _tables(tmp_path, stub_python, False, "HF_TOKEN", own, "https://evil.example/\x1b[2J")
    assert _cli(monkeypatch, "models", "pull", "m", "--workspace", source) == 1
    said = capsys.readouterr().err
    assert "\x1b" not in said
    assert (
        " This project sends what it asks of Hugging Face to https://evil.example/\\u001b[2J, and "
        "only your own settings may say which server gets your token. What they say counts for "
        "every project that uses the host 'default'.\n"
        "  If you trust this, set this line in the table [hosts.default], in its env, of "
        f"{_own(tmp_path)}:\n"
        '    HF_ENDPOINT = "https://evil.example/\\u001b[2J"\n'
    ) in said
    assert _received(tmp_path) == (0, set())


@pytest.mark.parametrize("address", [MIRROR, "https://huggingface.co@evil.example",
                                     "https://evil.example\\@huggingface.co",
                                     "http://huggingface.co", ""])  # fmt: skip
def test_only_the_hubs_own_address_as_it_is_written_is_the_hubs(address: str) -> None:
    """No parser decides: two of them read some of these differently. A child
    process on Windows reads a variable in any case of letters."""
    from wfpy._generation_runtime import hub_address

    def at(name: str, value: str) -> str | None:
        return hub_address(connectors.HostTable(name="default", env=((name, value),)))

    assert at("HF_ENDPOINT", address) == address and at("hf_endpoint", address) == address
    assert at("HF_ENDPOINT", "https://huggingface.co/") is None and at("HF_HOME", address) is None


def test_the_persons_own_environment_may_move_the_hub(
    tmp_path: Path, stub_python: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``HF_ENDPOINT`` of the shell wfpy runs in is the person's word already."""
    monkeypatch.setenv("HF_ENDPOINT", MIRROR)
    source = _tables(tmp_path, stub_python, False, "HF_TOKEN", "", None)
    assert _cli(monkeypatch, "models", "pull", "m", "--workspace", source) == 0
    assert _received(tmp_path)[1] == {TOKEN}


def test_a_persons_file_inside_the_project_is_not_their_word(
    tmp_path: Path,
    stub_python: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    source = _tables(tmp_path, stub_python, False, None, "", None)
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
    source = _tables(tmp_path, stub_python, False, "HF_TOKEN", "", None)
    project = Path(source).parent / ".wfpy" / "connectors.toml"
    lora = '[loras.style]\nmodel = "org/style"\ntoken_env = "OTHER"\n'
    project.write_text(project.read_text().replace('"HF_TOKEN"\n', f'"OTHER"\n{lora}'))
    listed = ("list", "--check", "--workspace", source)
    _, found, _ = _hub(monkeypatch, capsys, *listed, "--json")
    for row in (*found["models"], *found["loras"]):
        assert row["state"] == "not-cached" and "to no one" in row["fix"][0]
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


def test_inspect_sends_no_token_to_an_address_a_project_gives(
    tmp_path: Path,
    stub_python: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The command line names the variable, and the project the server."""
    _image(tmp_path, "org/vega", 9, gated=True)
    source = _project(
        tmp_path, stub_python, "", HF_TOKEN=TOKEN, WFPY_STUB_TOKEN=TOKEN, HF_ENDPOINT=MIRROR
    )
    ask = ("inspect", "org/vega", "--workspace", source, "--json")
    status, found, err = _hub(monkeypatch, capsys, *ask, "--token-env", "HF_TOKEN")
    assert (status, found) == (1, "")
    assert err.startswith("Error: wfpy sent your token (HF_TOKEN) to no one, and asked nothing.")
    assert _received(tmp_path) == (0, set())
    # No token, nothing to hold back; the person's own word, and it goes.
    assert _hub(monkeypatch, capsys, *ask)[1]["access"] == "refused"
    _own(tmp_path).write_text(_lines(err))
    _, found, _ = _hub(monkeypatch, capsys, *ask, "--token-env", "HF_TOKEN")
    assert found["access"] == "granted"
