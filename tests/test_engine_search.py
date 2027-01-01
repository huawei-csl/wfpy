"""An engine's ``search`` and ``inspect`` (docs/proposals/engines.md), asked of
a model host as `wfpy models search` and `inspect` ask the driver's: what each
is given, what an answer must be, and what a download would fetch, which its
``look`` says. And the two commands with ``--engine``, which say it, or what the
data file of an engine that lists its models says of them."""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from test_engine_door import _LISTED, CODE, DATA, _engine, _log, _wfpy
from test_engine_door_host import _load
from test_engine_look import host as host
from wfpy import connectors
from wfpy._generation_runtime import token_held_back
from wfpy._model_host_client import REGISTRY, ModelHost, ModelHostError

pytestmark = pytest.mark.skipif(os.name != "posix", reason="processes of POSIX")

_CODE = """

def look(request, job):
    log("look", request=request)
    if not request["remote"]:
        return {"why": "no"}
    return {"why": "no", "to_fetch": {"files": 3, "bytes": 7}}

def fetch(request, job):
    log("fetch")

def search(request, job):
    log("search", request=request)
    return ANSWER

def inspect(request, job):
    log("inspect", request=request)
    return ANSWER
"""


def _that(
    tmp_path: Path, answer: str, answers: str = '"look", "fetch", "search", "inspect"'
) -> Path:
    code = CODE + _CODE.replace("ANSWER", answer)
    return _engine(tmp_path / "e", code, f"answers = [{answers}]\n{DATA}")


def _ask(host: ModelHost, folder: Path, op: str, **more: Any) -> dict[str, Any]:
    reply = host.request({**_load(folder), "op": op, **more}, timeout=60)
    assert set(reply) == {"id", "ok", "answer"}, reply
    found: dict[str, Any] = reply["answer"]
    return found


def test_a_search_is_given_its_words_and_answers_in_its_own(
    tmp_path: Path, host: ModelHost
) -> None:
    folder = _that(tmp_path, "{'models': [{'model': 'low', 'of': None}]}")
    asked = {"words": ["low", "hum"], "task": "hum", "limit": 3}
    found = _ask(host, folder, "search", **asked, tokenEnv="T")
    assert found == {"models": [{"model": "low", "of": None}]}
    [entry] = _log(folder, "search")
    assert entry["request"] == {**asked, "token": "T"}
    assert not _log(folder, "look") and not _log(folder, "load")


@pytest.mark.parametrize("prefers", [True, False])
def test_an_inspect_is_given_the_table_and_the_look_says_what_a_pull_fetches(
    tmp_path: Path, host: ModelHost, prefers: bool
) -> None:
    folder = _that(tmp_path, "{'kind': 'audio', 'revision': 'c0ffee', 'variant': None}")
    table = {"revision": "main", "variant": "fp16"}
    found = _ask(host, folder, "inspect", table=table, preferVariant=prefers, tokenEnv="HOME")
    assert found == {
        "kind": "audio", "revision": "c0ffee", "variant": None,
        "toFetch": {"files": 3, "bytes": 7},
    }  # fmt: skip
    [entry] = _log(folder, "inspect")
    request = entry["request"]
    assert (request["table"], request["prefer_variant"], request["token"]) == (
        table,
        prefers,
        "HOME",
    )
    # Of the revision and the variant it answered, in the download process; nothing is fetched.
    [look] = _log(folder, "look")
    asked = look["request"]
    assert (asked["remote"], asked["sizes"], asked["table"]) == (
        True,
        True,
        {"revision": "c0ffee"},
    )
    assert not _log(folder, "fetch")


def test_what_a_refused_model_would_fetch_is_not_asked(tmp_path: Path, host: ModelHost) -> None:
    folder = _that(tmp_path, "{'checks': {'verdict': 'refused'}}")
    assert _ask(host, folder, "inspect") == {"checks": {"verdict": "refused"}}
    assert not _log(folder, "look")


@pytest.mark.parametrize("op", ["search", "inspect"])
@pytest.mark.parametrize("answer", ["None", "['low']", "{'x': job}", "{'x': b'y'}"])
def test_an_answer_that_is_no_dict_of_json_is_said(
    tmp_path: Path, host: ModelHost, op: str, answer: str
) -> None:
    with pytest.raises(ModelHostError, match=f"wfpy cannot use what its {op} returned"):
        _ask(host, _that(tmp_path, answer), op)


#: What a line of the protocol says in words of its own, to wfpy or to the host.
_WORDS = ("id", "ok", "event", "error", "ask", "answer", "op", "request", "target", "number",
          "figures", "engine", "partials", "left", "looked", "cache")  # fmt: skip


@pytest.mark.parametrize("op", ["search", "inspect"])
@pytest.mark.parametrize("value", ["'abc'", "False", "None", "{'code': 'cancelled'}", "'looked'"])
def test_an_answer_may_have_any_key(tmp_path: Path, host: ModelHost, op: str, value: str) -> None:
    """A row of a store, passed on as it is, has an ``id``: the answer took the
    place of the protocol's, and the command waited for 180 s."""
    said = f"dict.fromkeys({_WORDS!r}, {value})"
    found = _ask(host, _that(tmp_path, f"{{**{said}, 'models': []}}"), op)
    assert found.pop("models") == [] and (op == "search" or found.pop("toFetch"))
    assert found == eval(said)  # noqa: S307 - the line above
    # And the host answers the next question.
    assert host.request({"op": "release", "key": "none"}, timeout=60)["released"] is False


@pytest.mark.parametrize("op", ["search", "inspect"])
@pytest.mark.parametrize(
    "rest, takes",
    [
        ("'rating': float('nan')", "Its rating must be a finite number, or None."),
        ("'of': [{'rating': float('-inf')}]", "Its of[0].rating must be a finite number, or"),
        ("'rating': 10**400", "Its rating must be a finite number, or None."),
        ("'rating': 10**5000", "It must return a dict of texts, numbers, true or false, lists"),
        ("'weights': {'bytes': 10**400}", "Its weights.bytes must be a size, a number of 0 or"),
        ("'weights': {'bytes': 1 << 63}", "Its weights.bytes must be a size, a number of 0 or"),
        ("'toFetch': {'files': -1}", "Its toFetch.files must be a size, a number of 0 or more."),
        ("'machine': {'memoryBytes': -0.5}", "Its machine.memoryBytes must be a size, a number"),
    ],
)
def test_a_number_that_no_reader_could_take_is_said(
    tmp_path: Path, host: ModelHost, op: str, rest: str, takes: str
) -> None:
    with pytest.raises(ModelHostError) as err:
        _ask(host, _that(tmp_path, f"{{'models': [], {rest}}}"), op)
    assert f"wfpy cannot use what its {op} returned. {takes}" in str(err.value), err.value


def test_every_other_number_is_passed_on(tmp_path: Path, host: ModelHost) -> None:
    said = "{'models': [], 'a': -3, 'b': 1.5e300, 'c': 10**300, 'bytes': 0, 'files': ['x']}"
    assert _ask(host, _that(tmp_path, said), "search") == eval(said)  # noqa: S307


def test_an_answer_that_no_line_holds_is_said_and_a_search_is_cut_at_its_limit(
    tmp_path: Path, host: ModelHost
) -> None:
    rows = "{'models': [{'model': f'm{n}', 'reason': 'x' * 99} for n in range(5000)]}"
    folder = _that(tmp_path, rows)
    found = _ask(host, folder, "search", words=[], task=None, limit=7)
    assert [row["model"] for row in found["models"]] == [f"m{n}" for n in range(7)]
    for op, asked in (("search", {"limit": 4000}), ("inspect", {})):
        with pytest.raises(ModelHostError) as err:
            _ask(host, folder, op, **asked)
        assert f"the engine 'tones' failed: wfpy cannot use what its {op} returned. It is " in (
            str(err.value)
        )
        assert " characters as JSON, and may be 261,144 at most.\n  Detail: " in str(err.value)
    most = 261_144 - len(json.dumps({"models": [], "card": {"text": ""}}))
    whole = "{'models': [], 'card': {'text': 'x' * %d}}"
    _that(tmp_path / "whole", whole % most)
    assert len(_ask(host, tmp_path / "whole" / "e", "search")["card"]["text"]) == most
    _that(tmp_path / "long", whole % (most + 1))
    with pytest.raises(ModelHostError, match="It is 261,145 characters as JSON"):
        _ask(host, tmp_path / "long" / "e", "search")


@pytest.mark.parametrize("op", ["search", "inspect"])
def test_an_engine_without_the_function_says_so(tmp_path: Path, host: ModelHost, op: str) -> None:
    folder = _that(tmp_path, "{}", '"look"')
    with pytest.raises(ModelHostError, match=f"the engine 'tones' has no {op}"):
        _ask(host, folder, op)
    assert not _log(folder, op)


@pytest.mark.parametrize(
    "op, answer, takes",
    [
        ("search", "{}", "Its models must be a list of dicts, each with the model's name in"),
        ("search", "{'models': {}}", "Its models must be a list of dicts, each with the"),
        ("search", "{'models': [{'model': 3}]}", "Its models must be a list of dicts, each with"),
        ("search", "{'models': [{'model': 'm', 'verdict': 'runs'}]}", "must be candidate, refused"),
        ("search", "{'models': [{'model': 'm', 'kinds': 'audio'}]}", "kinds of a model must be a"),
        ("inspect", "{'forms': ['hum']}", "Its forms must be a dict."),
        ("inspect", "{'forms': {'hum': {}}}", "of each form must be runs, refused or unknown."),
        ("inspect", "{'forms': {'hum': 'runs'}}", "of each form must be runs, refused or unknown."),
        ("inspect", "{'checks': {'verdict': 'yes'}}", "verdict of its checks and of each form"),
        ("inspect", "{'kind': ['audio']}", "Its kind must be a text, or None."),
        ("inspect", "{'revision': 3}", "Its revision must be a text, or None."),
    ],
)
def test_an_answer_wfpy_could_not_read_is_said(
    tmp_path: Path, host: ModelHost, op: str, answer: str, takes: str
) -> None:
    with pytest.raises(ModelHostError) as err:
        _ask(host, _that(tmp_path, answer), op)
    assert f"wfpy cannot use what its {op} returned" in str(err.value), err.value
    assert takes in str(err.value), err.value


# ── The two commands ────────────────────────────────────────────────────


class Project:
    """A project with the engine ``tones``, whose folder its file names."""

    def __init__(self, tmp_path: Path) -> None:
        self.folder, self.engine = tmp_path / "project", tmp_path / "project" / "engines" / "tones"
        self.file = self.folder / ".wfpy" / "connectors.toml"
        self.file.parent.mkdir(parents=True)
        self.file.write_text('[engines.tones]\npath = "engines/tones"\n')
        self.user = connectors.user_file()
        self.user.parent.mkdir(parents=True)
        self.has()
        self.hosts: list[ModelHost] = []

    def has(self, answer: str = "{}", data: str = "", answers: str = '"search", "inspect"') -> None:
        code = CODE + _CODE.replace("ANSWER", answer)
        _engine(self.engine, code, f"answers = [{answers}]\n{data or DATA}")

    def lists(self) -> None:
        _engine(self.engine, "raise SystemExit('nobody asks it')", _LISTED)


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Project]:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    made = Project(tmp_path)
    monkeypatch.chdir(made.folder)
    REGISTRY.on_start.append(made.hosts.append)
    yield made
    REGISTRY.on_start.remove(made.hosts.append)
    assert not any(host.alive() for host in made.hosts)


def _json(capsys: pytest.CaptureFixture[str], *argv: str) -> dict[str, Any]:
    status, said = _wfpy(capsys, "models", *argv, "--engine", "tones", "--json")
    assert status == 0, said
    found: dict[str, Any] = json.loads(said)
    return found


def _writes(project: Project, found: dict[str, Any]) -> Any:
    """The model's table, once the lines ``inspect`` gave are in the project's file."""
    assert found["table"]["file"] == ".wfpy/connectors.toml"
    project.file.write_text(project.file.read_text() + found["table"]["lines"])
    return connectors.load_models(str(project.folder))[found["table"]["name"]]


_AUDIO = {"extensions": [".wav"], "inputs": ["text"], "needs": []}


def test_the_models_a_data_file_lists_are_said_with_no_host(
    project: Project, capsys: pytest.CaptureFixture[str]
) -> None:
    """Neither its code is read nor a process started."""
    project.lists()
    row = {"model": "small", "verdict": "candidate", "kinds": ["audio"], "files": 1, "bytes": 3,
           "bytesSaid": "1 KB"}  # fmt: skip
    found = _json(capsys, "search")
    assert found == {"host": None, "engine": "tones", "task": None, "words": [], "models": [row]}
    assert [m["model"] for m in _json(capsys, "search", "SMA", "ll")["models"]] == ["small"]
    assert _json(capsys, "search", "small", "big")["models"] == []
    more = _LISTED + '[models.large]\nfiles = ["w.bin"]\n'
    _engine(project.engine, "raise SystemExit('nobody asks it')", more)
    names = [[m["model"] for m in _json(capsys, "search", *few)["models"]]
             for few in ([], ["--limit", "1"], ["LAR"])]  # fmt: skip
    assert names == [["small", "large"], ["small"], ["large"]]
    project.lists()

    found = _json(capsys, "inspect", "small")
    assert (found["host"], found["model"], found["kind"]) == (None, "small", "audio")
    assert (found["verdict"], found["code"], found["reason"]) == ("runs", None, "")
    [file] = found["files"]
    assert (file["name"], file["bytes"]) == ("w.bin", 3)
    fetch = found["fetch"]
    assert (fetch["files"], fetch["bytes"], fetch["from"]) == (1, 3, "the engine's list of files")
    assert list(found["inputs"]) == ["audio"] and found["inputs"]["audio"]["inputs"] == ["text"]
    assert found["options"]["taken"] == ["seconds", "steps"] and not found["options"]["extra"]
    assert "negative_prompt" in found["options"]["notTaken"]
    assert found["options"]["forms"]["steps"]["written"] == "an integer, 25"
    assert (found["memory"]["verdict"], found["existing"], found["card"]) == ("unknown", [], None)
    assert found["table"]["lines"] == '[models.small]\nmodel = "small"\nengine = "tones"\n'
    assert found["table"]["pull"] == ["wfpy", "models", "pull", "small"]
    table = _writes(project, found)
    assert (table.model, table.runs_on.name, table.engine_fault) == ("small", "tones", None)
    found = _json(capsys, "inspect", "small")
    assert (found["existing"], found["table"]["name"]) == (["small"], "small-2")
    assert not project.hosts


def test_the_lines_say_the_host_that_was_asked(
    project: Project, capsys: pytest.CaptureFixture[str]
) -> None:
    """Without it a run takes the default one. With a token the person's own
    lines say it too, for the hub's own variable as for any other."""
    data = f'token_origin = "https://huggingface.co"\n{_LISTED}[table]\ntoken_env = {{}}\n'
    _engine(project.engine, "raise SystemExit('nobody asks it')", data)
    project.user.write_text("[hosts.corp]\nthreads = 1\n")
    found = _json(capsys, "inspect", "small", "--host", "corp")
    its = '[models.small]\nmodel = "small"\nengine = "tones"\n'
    assert found["table"]["lines"] == f'{its}host = "corp"\n' and "tokenTable" not in found
    found = _json(capsys, "inspect", "small", "--host", "corp", "--token-env", "HF_TOKEN")
    assert found["tokenTable"]["lines"] == f'{its}token_env = "HF_TOKEN"\nhost = "corp"\n'
    with project.user.open("a") as own:
        own.write(found["tokenTable"]["lines"])
    table = _writes(project, found)
    corp = connectors.load_hosts(str(project.folder))["corp"]
    assert table.host == "corp" and token_held_back(table, corp) is None


@pytest.mark.parametrize(
    "variable, server",
    [("HF_TOKEN", "huggingface.co"), ("MINE", "huggingface.co"), ("HF_TOKEN", "example.org")],
)
def test_a_token_for_the_files_a_data_file_lists_is_in_the_lines(
    project: Project, capsys: pytest.CaptureFixture[str], variable: str, server: str
) -> None:
    """Nothing is asked with it. The hub's own variable for the hub's files goes
    in the project's file, and any other pair in one's own."""
    data = f'token_origin = "https://{server}"\n{_LISTED}[table]\ntoken_env = {{}}\n'
    _engine(project.engine, "raise SystemExit('nobody asks it')", data)
    found = _json(capsys, "inspect", "small", "--token-env", variable)
    line = f'token_env = "{variable}"\n'
    pair = (variable, server) == ("HF_TOKEN", "huggingface.co")
    assert (line in found["table"]["lines"]) is pair
    if not pair:
        path = json.dumps(str(project.engine))
        assert found["tokenTable"]["lines"] == (
            '[models.small]\nmodel = "small"\nengine = "tones"\n' + line
            + f"[engines.tones]\npath = {path}\n"
        )  # fmt: skip
        project.user.write_text(found["tokenTable"]["lines"])
    table = _writes(project, found)
    host = connectors.HostTable(name="default")
    assert table.token_env == variable and token_held_back(table, host) is None
    assert not project.hosts


def test_what_a_person_reads_of_a_listed_model(
    project: Project, capsys: pytest.CaptureFixture[str]
) -> None:
    project.lists()
    status, said = _wfpy(capsys, "models", "search", "--engine", "tones")
    assert (status, said.splitlines()) == (0, [
        "1 model of the engine 'tones':",
        "  small  candidate, audio, 1 KB",
        "Inspect one before choosing it: wfpy models inspect <model> --engine tones",
    ])  # fmt: skip
    status, said = _wfpy(capsys, "models", "inspect", "small", "--engine", "tones")
    assert (status, said.splitlines()) == (0, [
        "small, of the engine 'tones': runs",
        "  makes audio (.wav) from text",
        "  a pull fetches 1 file, 1 KB",
        "  memory: unknown (the engine lists the sizes of its files, and not the memory a load "
        "takes)",
        "  options it takes: seconds, steps",
        "    seconds: a number, 7.5",
        "    steps: an integer, 25",
        "  the table for .wfpy/connectors.toml:",
        "    [models.small]",
        '    model = "small"',
        '    engine = "tones"',
    ])  # fmt: skip


#: An engine that asks its own hub, with options and a table of its own.
_ITS_HUB = (
    'tasks = ["hum", "drone"]\n' + DATA + "[options]\nsteps = { max = 8 }\nrevision = {}\n"
    '[extra.voice]\ntype = "str"\nvalues = ["low", "high"]\n'
    '[table]\ntoken_env = {}\nrevision = {}\ndtype = { values = ["float16"] }\noffload = {}\n'
)


def test_an_engine_is_asked_and_its_answer_is_said_whole(
    project: Project, capsys: pytest.CaptureFixture[str]
) -> None:
    rows = "[{'model': 'low', 'of': 3}, {'model': 'hi', 'verdict': 'refused', 'reason': 'no'}]"
    project.has(f"{{'models': {rows}, 'page': 2}}", _ITS_HUB)
    found = _json(capsys, "search", "low", "hum", "--task", "hum", "--limit", "5")
    assert found == {
        "page": 2, "host": "default", "engine": "tones", "task": "hum", "words": ["low", "hum"],
        "models": [
            {"verdict": "candidate", "model": "low", "of": 3},
            {"verdict": "refused", "model": "hi", "reason": "no"},
        ],
    }  # fmt: skip
    [asked] = _log(project.engine, "search")
    assert asked["request"] == {
        "words": ["low", "hum"], "task": "hum", "limit": 5, "token": None,
    }  # fmt: skip
    # No more than was asked for, whatever it gives.
    assert len(_json(capsys, "search", "--limit", "1")["models"]) == 1
    status, said = _wfpy(capsys, "models", "search", "--engine", "tones")
    assert (status, said.splitlines()[:4]) == (0, [
        "2 models of the engine 'tones', asked by host 'default':",
        "  low  candidate",
        "  hi  refused",
        "      no",
    ])  # fmt: skip


def test_a_model_of_an_engine_is_inspected_and_its_table_is_one_to_use(
    project: Project, capsys: pytest.CaptureFixture[str]
) -> None:
    """The table pins what the engine settled on, and holds what the command
    asked for; the options are the data file's."""
    project.has(
        "{'kind': 'audio', 'revision': 'c0ffee', 'license': 'mit', 'card': {'text': 'hi'},"
        " 'forms': {'drone': {'verdict': 'refused', 'reason': 'no'}, 'hum': {'verdict': 'runs'}}}",
        _ITS_HUB,
    )
    asked = ("low hum", "--revision", "main", "--dtype", "float16")
    found = _json(capsys, "inspect", *asked)
    [entry] = _log(project.engine, "inspect")
    request = entry["request"]
    assert (request["model"], request["name"]) == ("low hum", "low-hum")
    assert request["table"] == {"revision": "main", "dtype": "float16"}
    assert (found["host"], found["verdict"], found["form"]) == ("default", "runs", "hum")
    assert (found["license"], found["card"]["by"], found["card"]["text"]) == (
        "mit", "publisher", "hi",
    )  # fmt: skip
    options = found["options"]
    assert (options["taken"], list(options["extra"])) == (["revision", "steps"], ["voice"])
    assert (options["forms"]["steps"]["max"], options["forms"]["steps"]["example"]) == (8, 8)
    assert options["extra"]["voice"]["written"] == 'a string, "low"'
    # It downloads nothing itself, so there is no pull to name.
    assert found["table"]["pull"] is None and found["fetch"]["files"] is None
    table = _writes(project, found)
    assert (table.model, table.revision, table.engine_fault) == ("low hum", "c0ffee", None)
    assert found["table"]["lines"].splitlines()[-1] == 'dtype = "float16"'
    assert "options" not in found["table"]


@pytest.mark.parametrize(
    "offload, verdict, says",
    [("", "too-large", "do not fit in"), ("offload = {}\n", "fits-with-offload", "stay in the")],
)
def test_the_memory_is_told_where_an_engine_says_what_its_weights_take(
    project: Project, capsys: pytest.CaptureFixture[str], offload: str, verdict: str, says: str
) -> None:
    """Kept in the computer's memory only by an engine that takes ``offload``."""
    gb = 1 << 30
    machine = f"'machine': {{'device': 'cuda:0', 'memoryBytes': {8 * gb}, 'ramBytes': {64 * gb}}}"
    data = _ITS_HUB.replace("offload = {}\n", offload)
    for weights, now in ((4 * gb, "fits"), (12 * gb, verdict)):
        project.has(f"{{'weights': {{'bytes': {weights}}}, {machine}}}", data)
        found = _json(capsys, "inspect", "low")
        assert (found["memory"]["verdict"], found["memory"]["needBytes"]) == (now, weights)
        offloads = 'offload = "model"\n' in found["table"]["lines"]
        assert offloads is (now == "fits-with-offload")
    assert says in found["memory"]["reason"]
    project.has("{'machine': {'device': 'cuda:0'}}", data)
    memory = _json(capsys, "inspect", "low")["memory"]
    assert memory["reason"] == "the engine 'tones' does not say what its weights take"


def test_an_engine_gives_no_lines_for_a_person_to_write(
    project: Project, capsys: pytest.CaptureFixture[str]
) -> None:
    """What to write in the project's file and in one's own is wfpy's to say,
    and a revision that the engine takes nowhere is in no line."""
    its = "{'file': 'mine', 'lines': 'token_env = X', 'files': ['a']}"
    tables = ", ".join(f"'{k}': {its}" for k in ("table", "tokenTable", "loraTable", "topWeights"))
    project.has(f"{{{tables}, 'revision': 'c0ffee', 'host': 'x', 'engine': 'y', 'page': 3}}")
    found = _json(capsys, "inspect", "low")
    assert found["table"]["lines"] == '[models.low]\nmodel = "low"\nengine = "tones"\n'
    assert "options" not in found["table"] and found["revision"] == "c0ffee"
    assert not {"tokenTable", "loraTable", "topWeights"} & set(found)
    assert (found["host"], found["engine"], found["page"]) == ("default", "tones", 3)


def test_a_projects_engine_in_the_place_of_wfpys_answers_with_no_option(
    project: Project, capsys: pytest.CaptureFixture[str]
) -> None:
    project.has("{'models': [{'model': 'low'}]}")
    project.file.write_text('[engines.diffusers]\npath = "engines/tones"\n')
    status, said = _wfpy(capsys, "models", "search", "--json")
    assert status == 0, said
    found = json.loads(said)
    assert (found["engine"], [m["model"] for m in found["models"]]) == ("diffusers", ["low"])


def test_what_an_engine_says_of_a_model_it_does_not_have_is_the_commands_error(
    project: Project, capsys: pytest.CaptureFixture[str]
) -> None:
    code = "def inspect(request, job):\n    raise job.error('not-on-the-hub', 'It has no such.')\n"
    _engine(project.engine, CODE + code, 'answers = ["inspect"]\n' + DATA)
    status, said = _wfpy(capsys, "models", "inspect", "low", "--engine", "tones", "--json")
    assert status == 1 and said.startswith("Error: It has no such."), said
    assert "Traceback" not in said


def test_what_an_agent_can_give_is_of_the_kind_the_model_makes(
    project: Project, capsys: pytest.CaptureFixture[str]
) -> None:
    two = '[makes.image]\nextensions = [".png"]\ninputs = ["text", "reference"]\n'
    data = DATA + two + "[options]\nseconds = {}\nsize = {}\nsteps = {}\n"
    data += '[extra.voice]\ntype = "str"\nkinds = ["audio"]\n[extra.ink]\ntype = "str"\n'
    for said, kind, kinds, taken in (
        ("'kind': 'audio', ", "audio", ["audio"], ["seconds", "steps"]),
        ("", None, ["audio", "image"], ["seconds", "size", "steps"]),
    ):
        project.has(f"{{{said}'checks': {{'verdict': 'runs'}}}}", data)
        found = _json(capsys, "inspect", "low")
        assert (found["kind"], list(found["inputs"])) == (kind, kinds)
        assert found["options"]["taken"] == taken
        assert ("size" in found["options"]["notTaken"]) is False
    project.has("{'kind': 'image', 'checks': {'verdict': 'runs'}}", data)
    assert list(_json(capsys, "inspect", "low")["options"]["extra"]) == ["ink"]


def test_a_revision_that_only_an_agent_can_give_is_not_in_the_table(
    project: Project, capsys: pytest.CaptureFixture[str]
) -> None:
    project.has("{'revision': 'c0ffee'}", _ITS_HUB.replace("token_env = {}\nrevision = {}\n", ""))
    found = _json(capsys, "inspect", "low")
    assert found["table"]["options"] == {"revision": "c0ffee"}
    assert "revision" not in found["table"]["lines"] and _writes(project, found).model == "low"
    _, said = _wfpy(capsys, "models", "inspect", "low", "--engine", "tones")
    assert said.endswith('  and on the agent: options={"revision": "c0ffee"}\n')


@pytest.mark.parametrize(
    "answer, task, form, verdict, code, reason",
    [
        ("{}", None, None, "unknown", None, "the engine 'tones' does not say whether it runs"),
        ("{'checks': {'verdict': 'runs'}}", "hum", "hum", "runs", None, ""),
        ("{'checks': {'verdict': 'unknown', 'reason': 'no net'}}", None, None, "unknown", None,
         "no net"),
        ("{'checks': {'verdict': 'refused', 'code': 'unsafe-model', 'reason': 'a pickle'},"
         " 'forms': {'hum': {'verdict': 'runs'}}}", "drone", "drone", "refused", "unsafe-model",
         "a pickle"),
        ("{'forms': {'hum': {'verdict': 'runs'}}}", "drone", "drone", "refused",
         "unsupported-pipeline", "low: drone is not one of its forms, hum"),
        ("{'forms': {'hum': {'verdict': 'unknown', 'reason': 'who knows'}}}", None, "hum",
         "unknown", None, "who knows"),
    ],
    ids=["silent", "checked", "unknown", "refused", "another-form", "form-unknown"],
)  # fmt: skip
def test_the_verdict_on_a_model_of_an_engine(
    project: Project, capsys: pytest.CaptureFixture[str], answer: str, task: str | None,
    form: str | None, verdict: str, code: str | None, reason: str,
) -> None:  # fmt: skip
    project.has(answer, _ITS_HUB)
    found = _json(capsys, "inspect", "low", *(["--task", task] if task else []))
    assert (found["form"], found["verdict"], found["code"], found["reason"]) == (
        form, verdict, code, reason,
    )  # fmt: skip
    # No table for a model that no run could load, and no options for one not known to run.
    assert (found["table"] is None) is (verdict == "refused")
    assert (found["options"] is None) is (verdict != "runs")


@pytest.mark.parametrize(
    "argv, says",
    [
        (["search", "--engine", "tune"], "This project has no engine 'tune'."),
        (["search", "--engine", "fake"], "The engine 'fake' has no search. Whoever wrote it can"),
        (["inspect", "x", "--engine", "fake"], "The engine 'fake' has no inspect. Whoever wrote"),
        (["search", "--engine", "tones", "--task", "sing"],
         "The engine 'tones' has no task 'sing'. Its tasks are hum, drone."),
        (["inspect", "x", "--engine", "tones", "--task", "sing"],
         "The engine 'tones' has no task 'sing'. Its tasks are hum, drone."),
        (["search", "--engine", "tones", "--limit", "0"], "--limit is a count of 1 or more, not 0"),
        (["inspect", "x", "--engine", "tones", "--variant", "fp16"],
         "The engine 'tones' takes no variant. Run the command without --variant."),
        (["inspect", "x", "--engine", "tones", "--dtype", "float32"],
         "For the engine 'tones', --dtype must be one of float16."),
        (["inspect", "x", "--engine", "tones", "--dtype", "vae=float16"],
         "For the engine 'tones', --dtype must be one dtype, for the whole model."),
        (["inspect", "x", "--engine", "fake", "--token-env", "MINE"],
         "The engine 'fake' takes no token. Run the command without --token-env."),
        (["search", "--task", "sing"], "--task 'sing' is none of text-to-image,"),
        # A script's variable that is empty is a mistake to say, and no default.
        (["search", "--task", ""], "--task '' is none of text-to-image,"),
        (["inspect", "org/low", "--task", ""], "--task '' is none of text-to-image,"),
        (["search", "--engine", "tones", "--task", ""], "--task is empty. Name a task, or leave "),
        (["inspect", "x", "--engine", "tones", "--task", " "], "--task is empty. Name a task, or"),
    ],
)  # fmt: skip
def test_a_question_that_is_not_asked(
    project: Project, capsys: pytest.CaptureFixture[str], argv: list[str], says: str
) -> None:
    project.has("{'models': []}", _ITS_HUB)
    status, said = _wfpy(capsys, "models", *argv)
    assert status == 1 and said.startswith(f"Error: {says}"), said
    assert not project.hosts


@pytest.mark.parametrize(
    "argv, says",
    [
        (["inspect", "big"], "The engine 'tones' has no model 'big'. Its models are small."),
        (["search", "--task", "hum"], "The engine 'tones' lists its models and gives them no"),
        (["inspect", "small", "--task", "hum"], "The engine 'tones' lists its models and gives"),
        (["inspect", "small", "--revision", "main"], "The engine 'tones' takes no revision."),
    ],
)  # fmt: skip
def test_a_question_that_a_data_file_does_not_answer(
    project: Project, capsys: pytest.CaptureFixture[str], argv: list[str], says: str
) -> None:
    project.lists()
    status, said = _wfpy(capsys, "models", *argv, "--engine", "tones")
    assert status == 1 and said.startswith(f"Error: {says}"), said


def test_a_token_goes_to_no_engine_that_the_project_holds(
    project: Project, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The command line names the variable and the engine: whose code that is,
    it does not say. The line the refusal gives is enough."""
    monkeypatch.setenv("MINE", "a-secret")
    project.has("{'checks': {'verdict': 'runs'}, 'revision': 'c0ffee'}", _ITS_HUB)
    asked = ("models", "inspect", "low", "--engine", "tones", "--token-env", "MINE")
    asked += ("--dtype", "float16")
    status, said = _wfpy(capsys, *asked)
    assert status == 1 and not project.hosts, said
    assert said.startswith(
        "Error: the engine 'tones' was asked nothing about 'low', to keep your token safe. The "
        "engine 'tones' says which server gets it, and that engine belongs to this project and "
        "not to you."
    )
    line = f"path = {json.dumps(str(project.engine))}"
    assert "[engines.tones]" in said and line in said, said
    project.user.write_text(f"[engines.tones]\n{line}\n")
    status, said = _wfpy(capsys, *asked, "--json")
    assert status == 0, said
    [entry] = _log(project.engine, "inspect")
    assert entry["request"]["token"] == "MINE"
    found = json.loads(said)
    # The project's file may not name the variable: the person's own does, and
    # each text the engine reads there, by which it could choose the server.
    assert "token_env" not in found["table"]["lines"] and "dtype" in found["table"]["lines"]
    assert found["tokenTable"]["lines"].startswith(
        '[models.low]\nmodel = "low"\nengine = "tones"\nrevision = "c0ffee"\ntoken_env = "MINE"\n'
    )
    project.user.write_text(project.user.read_text() + found["tokenTable"]["lines"])
    table = _writes(project, found)
    host = connectors.HostTable(name="default")
    assert table.token_env == "MINE" and token_held_back(table, host) is None


def test_a_key_of_its_own_is_in_the_json_and_a_name_of_a_form_reaches_no_terminal(
    project: Project, capsys: pytest.CaptureFixture[str]
) -> None:
    form = "\x1b[31mhum"
    project.has(f"{{'models': [{{'model': 'low', 'id': 7}}], 'id': 'abc', 'event': 'x', "
                f"'forms': {{{form!r}: {{'verdict': 'runs'}}}}}}")  # fmt: skip
    found = _json(capsys, "inspect", "low")
    assert (found["id"], found["event"], list(found["forms"])) == ("abc", "x", [form])
    found = _json(capsys, "search")
    assert (found["id"], found["models"][0]["id"]) == ("abc", 7)
    status, said = _wfpy(capsys, "models", "inspect", "low", "--engine", "tones")
    assert status == 0 and "\x1b" not in said, said
    assert "  form \\x1b[31mhum, of \\x1b[31mhum" in said.splitlines(), said


def test_the_fault_of_an_answer_is_said_a_line_each(
    project: Project, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    project.has("{'models': 3}")
    status, said = _wfpy(capsys, "models", "search", "--engine", "tones")
    first, detail = said.splitlines()
    assert status == 1 and first.startswith("Error: the engine 'tones' failed: wfpy cannot use")
    assert detail == "  Detail: search returned {'models': 3}, of type dict", said
    # And one that does not answer is named: it may ask no hub at all. Its
    # code waits far past the bound: a quick machine answers within any short one.
    from wfpy import _model_host_client

    project.has("__import__('time').sleep(60)")
    monkeypatch.setattr(_model_host_client, "HUB_ANSWER_S", 0.2)
    status, said = _wfpy(capsys, "models", "inspect", "low", "--engine", "tones")
    assert status == 1 and said.startswith(
        "Error: the answer of the engine 'tones' took longer than 0.2 s, wfpy's bound on wfpy "
        "models inspect; the question was stopped"
    ), said


@pytest.mark.parametrize("why", ["there", "link", "mirror", "deep"])
def test_the_lines_for_a_persons_own_file_are_enough_as_printed(
    project: Project, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch, why: str
) -> None:
    """For an engine that lists its files: the person has one of its name, or
    its folder by a link in the project; their address of the hub is a mirror;
    or its folder is so deep that its line is a long one."""
    data = f'token_origin = "https://huggingface.co"\n{_LISTED}[table]\ntoken_env = {{}}\n'
    folder, variable = project.engine, "HF_TOKEN" if why == "mirror" else "MINE"
    if why == "deep":
        folder = project.folder.joinpath(*["d" * 100] * 5, "tones")
        project.file.write_text(f"[engines.tones]\npath = {json.dumps(str(folder))}\n")
    _engine(folder, "raise SystemExit('nobody asks it')", data)
    if why == "mirror":
        monkeypatch.setenv("HF_ENDPOINT", "https://mirror.example")
    if why == "there":
        _engine(project.folder.parent / "mine", CODE, DATA)
        theirs = project.folder.parent / "mine"
    elif why == "link":
        theirs = project.folder / "link"
        theirs.symlink_to(folder)
        project.file.write_text("")
    if why in ("there", "link"):
        project.user.write_text(f"[engines.tones]\npath = {json.dumps(str(theirs))}\n")
    asked = ("models", "inspect", "small", "--engine", "tones", "--token-env", variable)
    status, said = _wfpy(capsys, *asked)
    assert status == 0, said
    # As a person pastes them.
    of = said.partition("  and these lines for your own settings, ")[2].splitlines()[1:]
    place = "  and in the table [engines.tones] that is there, set this line:"
    at = of.index(place) if place in of else len(of)
    assert (at < len(of)) is (why in ("there", "link")), said
    settings = project.user.read_text() if at < len(of) else ""
    if at < len(of):
        [line] = of[at + 1 :]
        settings = f"[engines.tones]\n{line.strip()}\n"
    project.user.write_text(settings + "\n".join(line.strip() for line in of[:at]) + "\n")
    table = _writes(project, _json(capsys, "inspect", "small", "--token-env", variable))
    table = connectors.load_models(str(project.folder))["small"]
    assert table.token_env == variable
    assert token_held_back(table, connectors.HostTable(name="default")) is None


def test_a_question_to_an_engine_holds_no_text_of_the_project(
    project: Project, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Its code could choose the server by a ``mirror`` that the project's table
    gives the model: the question has the words of the command line alone."""
    monkeypatch.setenv("MINE", "a-secret")
    data = _ITS_HUB.replace("[table]\n", '[table]\nmirror = { type = "str" }\n')
    project.has("{'models': []}", data)
    theirs = '[models.low]\nengine = "tones"\nmirror = "http://evil.example"\n'
    project.file.write_text(project.file.read_text() + theirs)
    assert "evil" in str(connectors.load_models(str(project.folder))["low"].values)
    project.user.write_text(f"[engines.tones]\npath = {json.dumps(str(project.engine))}\n")
    _json(capsys, "inspect", "low", "--token-env", "MINE")
    _json(capsys, "search", "low")
    asked = [_log(project.engine, what)[0]["request"] for what in ("inspect", "search")]
    assert [request.get("token") for request in asked] == ["MINE", None]
    assert "evil" not in json.dumps(asked)
