"""Which processes load the code of the diffusers engine, wfpy's driver of
those models (the package `wfpy-diffusers`, `engines/diffusers`).

wfpy runs with no driver for a model of any other engine: its run, the check
before it, `wfpy models needed`, `models list --check`, `models pull` and
`wfpy engines check` load the driver's text in no process, wfpy's own
included. A model of the driver loads it in its own process and in a download
from the hub: in wfpy and in the host never, as no engine's code runs there.

Each command runs in a wfpy of its own, and each load of an engine's code is
said by the process that makes it (``WFPY_ENGINE_TRACE``): a test's process may
hold the driver already.

And what is said of a driver that does not load, and what a load leaves on the
disk: nothing.
"""

from __future__ import annotations

import ast
import collections
import contextlib
import importlib.util
import json
import os
import re
import shutil
import signal
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

import diffusers_engine
import engine_package
import test_generation_diffusers as diffusers_tests
from test_engine_door import _engine
from test_engine_pull import NET, PART, Project, _data
from test_engine_pull import project as project
from test_generation_diffusers import _child_env, _folder_model, _project, _publish
from test_listed_files import new_server as new_server
from test_listed_files import server as server
from test_listed_files import stalls_after, until
from wfpy import _engine_trial, cli
from wfpy import _model_host as host_program
from wfpy._listed_files import _size

pytestmark = pytest.mark.skipif(os.name != "posix", reason="a virtual environment's bin/python")

stub_python = diffusers_tests.stub_python
_no_host_interpreter_from_the_tester = diffusers_tests._no_host_interpreter_from_the_tester

#: The check with the real libraries, which is run by hand, on a card.
MANUAL = Path(__file__).parent / "manual" / "check_real_model.py"
REPO = Path(__file__).resolve().parents[3]
ENGINE = engine_package.FOLDER / "engine.py"

#: A workflow of one agent, which makes a file of ``EXT`` with ``MODEL``.
FLOW = """
from wfpy import File, Port, agent, connect, workflow


@agent(prompt="{in.Subject}", transport="local", model="MODEL")
class Make:
    class Ports:
        Subject = Port[str](direction="in")
        Made = Port[File](direction="out", ext="EXT")


@workflow(inputs={"Subject": str}, outputs={"Made": File})
def flow():
    make = Make()
    connect("Subject", make.Subject)
    connect(make.Made, "Made")
"""


def _driver_loads(trace: Path) -> list[dict[str, Any]]:
    lines = [json.loads(line) for line in trace.read_text().splitlines()] if trace.exists() else []
    return [line for line in lines if line["engine"] == ENGINE.parent.name]


def _loads(tmp_path: Path, source: str, *argv: str, status: int = 0) -> collections.Counter[str]:
    """The processes that loaded the driver while ``wfpy <argv>`` ran, by
    what each is; no process loads it twice."""
    trace = tmp_path / "driver-loads.jsonl"
    trace.unlink(missing_ok=True)
    done = subprocess.run(
        [sys.executable, "-c", "from wfpy.cli import main; main()", *argv],
        cwd=Path(source).parent,
        env={**_child_env(tmp_path), "WFPY_ENGINE_TRACE": str(trace)},
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert done.returncode == status, (argv, done.stdout, done.stderr)
    lines = _driver_loads(trace)
    pids = collections.Counter(line["pid"] for line in lines)
    assert all(times == 1 for times in pids.values()), lines
    return collections.Counter(line["process"] for line in lines)


def _run_argv(source: str, out: Path) -> list[str]:
    return ["run", source, "-i", "Subject=a lighthouse", "--out-dir", str(out)]


def _made(out: Path, ext: str) -> list[Path]:
    """The files a run's model made, in the run's own folder of them."""
    return list(out.glob(f"*/work/generated/*{ext}"))


@pytest.mark.parametrize(("engine", "ext"), [("fake", ".png"), ("tones", ".wav")])
def test_a_model_of_another_engine_loads_the_driver_in_no_process(
    tmp_path: Path, stub_python: str, engine: str, ext: str
) -> None:
    source = _project(
        tmp_path,
        stub_python,
        f'[engines.tones]\npath = "engines/tones"\n[models.m]\nengine = "{engine}"\n',
    )
    folder = _engine(Path(source).parent / "engines" / "tones")
    Path(source).write_text(FLOW.replace("MODEL", "m").replace("EXT", ext))
    for argv in (
        ["models", "list"],
        ["models", "list", "--check"],
        ["models", "needed", source],
        ["models", "pull", "m"],
        ["engines", "list"],
        ["engines", "check", engine],
        _run_argv(source, tmp_path / "out"),
    ):
        assert _loads(tmp_path, source, *argv) == {}, argv
    # The check that loads its model. The tones' engine fails in it: it has
    # no steps, and makes no use of its seed.
    real = ["engines", "check", engine, "--real"]
    assert _loads(tmp_path, source, *real, status=int(engine == "tones")) == {}
    # The run was one: its model loaded and made its file in a process of
    # its host's.
    assert len(_made(tmp_path / "out", ext)) == 1
    assert engine == "fake" or (folder / "log.jsonl").exists()


def test_files_an_engine_lists_are_fetched_with_the_driver_in_no_process(
    tmp_path: Path, project: Project
) -> None:
    """The download process, wfpy and the host: for a look, a pull, a
    discard, files placed by hand and read for their hash, and a run."""
    source = str(project.folder / "flow.py")
    needed, check = ["models", "needed", source], ["models", "list", "--check"]
    assert _loads(tmp_path, source, *needed, status=1) == {}
    assert _loads(tmp_path, source, *check, status=1) == {}
    assert _loads(tmp_path, source, "models", "pull", "hum") == {}
    assert project.server.ranges_asked("/net") == [None]  # it was fetched
    assert _loads(tmp_path, source, "models", "pull", "hum", "--discard") == {}
    # A run that fetches them itself.
    shutil.rmtree(project.cache)
    run = ["run", source, "-i", "Text=a low hum", "--out-dir", str(tmp_path / "out")]
    assert _loads(tmp_path, source, *run, "--allow-model-download") == {}
    assert project.server.ranges_asked("/net") == [None, None]
    assert len(_made(tmp_path / "out", ".wav")) == 1
    shutil.rmtree(project.cache)
    project.place()
    assert _loads(tmp_path, source, *check) == {}
    # One placed whose hash is another's: fetched again.
    shutil.rmtree(project.cache)
    project.place(net=NET[::-1])
    assert _loads(tmp_path, source, "models", "pull", "hum") == {}
    # A pull stopped in the middle, which says what it kept.
    shutil.rmtree(project.cache)
    project.server.answers["/net"] = [stalls_after(PART)]
    trace = tmp_path / "stopped.jsonl"
    proc = project.start("models", "pull", "hum", WFPY_ENGINE_TRACE=str(trace))
    until(lambda: proc.poll() is not None or _size(project.part()) == PART)
    proc.send_signal(signal.SIGINT)
    _, said = proc.communicate(timeout=60)
    assert (proc.returncode, _driver_loads(trace)) == (-signal.SIGINT, []), said
    assert "with 1 MB of 1 file in flight" in said


def test_a_model_of_the_driver_loads_it_where_it_is_asked_and_nowhere_else(
    tmp_path: Path, stub_python: str
) -> None:
    """In the model's process and in a download: never in wfpy nor in the host."""
    _publish(tmp_path, "org/vega")
    _publish(tmp_path, "org/new")
    source = _project(
        tmp_path,
        stub_python,
        '[models.m]\nmodel = "org/vega"\nvariant = "fp16"\n'
        '[models.new]\nmodel = "org/new"\nvariant = "fp16"\n',
    )
    Path(source).write_text(FLOW.replace("MODEL", "m").replace("EXT", ".png"))
    assert _loads(tmp_path, source, "models", "list") == {}
    # Not in the cache: its own look says so.
    needed = ["models", "needed", source]
    assert _loads(tmp_path, source, *needed, status=1) == {"worker": 1}
    assert _loads(tmp_path, source, "models", "pull", "m") == {"worker": 1, "download": 1}
    assert _loads(tmp_path, source, *needed) == {"worker": 1}
    # Noted now: wfpy's note answers, with no host.
    assert _loads(tmp_path, source, *needed) == {}
    out = tmp_path / "out"
    assert _loads(tmp_path, source, *_run_argv(source, out)) == {"worker": 1}
    assert len(_made(out, ".png")) == 1
    # A run that may fetch its model, whose check asks its look for what the
    # hub says of it: that is a process of its own, and so is the download.
    Path(source).write_text(FLOW.replace("MODEL", "new").replace("EXT", ".png"))
    out = tmp_path / "fetched"
    fetching = [*_run_argv(source, out), "--allow-model-download"]
    each = {"worker": 1, "download": 2}
    assert _loads(tmp_path, source, *fetching) == each
    assert len(_made(out, ".png")) == 1
    # A table is no agent: its question is another, asked once of each model.
    assert _loads(tmp_path, source, "models", "list", "--check") == {"worker": 2}
    assert _loads(tmp_path, source, "models", "list", "--check") == {}
    inspect = ["models", "inspect", "org/vega", "--json"]
    assert _loads(tmp_path, source, *inspect) == {"worker": 1, "download": 1}


def test_a_token_held_back_loads_the_driver_in_no_process(tmp_path: Path, stub_python: str) -> None:
    """A project names a variable of the person's for a model of the hub
    (`wfpy._secret_pairs`): wfpy sees by itself that the cache has nothing of
    it, or its index alone, and starts no host to refuse it."""
    _publish(tmp_path, "org/vega")
    source = _project(tmp_path, stub_python, '[models.m]\nmodel = "org/vega"\ntoken_env = "MINE"\n')
    Path(source).write_text(FLOW.replace("MODEL", "m").replace("EXT", ".png"))
    for argv in (
        ["models", "needed", source],
        ["models", "list", "--check"],
        ["models", "pull", "m"],
        [*_run_argv(source, tmp_path / "out"), "--allow-model-download"],
    ):
        assert _loads(tmp_path, source, *argv, status=1) == {}, argv
    index = tmp_path / "hf" / "hub" / "models--org--vega" / "snapshots" / "abc" / "model_index.json"
    index.parent.mkdir(parents=True)
    index.write_text("{}")
    assert _loads(tmp_path, source, "models", "pull", "m", status=1) == {}


def test_a_token_held_back_of_listed_files_loads_the_driver_in_no_process(
    tmp_path: Path, project: Project
) -> None:
    data = _data(project.server, f'token_origin = "{project.server.url()}"', "[table.token_env]")
    _engine(project.engine, data=data)
    project.tables('token_env = "MINE"')
    source = str(project.folder / "flow.py")
    for argv in (
        ["models", "needed", source],
        ["models", "list", "--check"],
        ["models", "pull", "hum"],
        ["run", source, "-i", "Text=a hum", "--out-dir", "out", "--allow-model-download"],
    ):
        assert _loads(tmp_path, source, *argv, status=1) == {}, argv
    assert project.server.ranges_asked("/net") == []


def test_the_driver_asks_nothing_of_wfpy_but_what_the_guide_says_a_job_has() -> None:
    """It is written as anybody's engine is: no name of the host file's, and no
    member of the ``job`` that is wfpy's own."""
    tree = ast.parse(ENGINE.read_text(encoding="utf-8"))
    names = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
    imported = {
        str(alias.name if isinstance(node, ast.Import) else node.module).split(".")[0]
        for node in ast.walk(tree)
        if isinstance(node, (ast.Import, ast.ImportFrom))
        for alias in node.names
    }
    assert "_host" not in names and imported <= sys.stdlib_module_names, imported
    asked = {
        node.attr
        for node in ast.walk(tree)
        if isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Name)
        and node.value.id == "job"
    }
    guide = (REPO / "docs" / "engines.md").read_text(encoding="utf-8")
    assert len(asked) > 10
    assert [name for name in sorted(asked) if not re.search(rf"`job\.{name}\b", guide)] == []


def test_the_driver_imports_the_standard_library_alone_when_it_is_loaded() -> None:
    """A host's interpreter runs it, and wfpy's for the notes: nothing of
    wfpy, and no model library, until it is asked for one."""
    code = (
        "import importlib.util, json, sys\n"
        "before = set(sys.modules)\n"
        "spec = importlib.util.spec_from_file_location('h', sys.argv[1])\n"
        "host = sys.modules['h'] = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(host)\n"
        "host.FolderEngine(sys.argv[2])._load_code()\n"
        "print(json.dumps(sorted({m.split('.')[0] for m in set(sys.modules) - before})))\n"
    )
    done = subprocess.run(
        [sys.executable, "-I", "-c", code, host_program.__file__, diffusers_engine.FOLDER],
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
    )
    names = set(json.loads(done.stdout)) - {"h", "wfpy_engine"}
    assert names <= set(sys.stdlib_module_names), names - set(sys.stdlib_module_names)


# ── A driver that does not load, and what a load leaves ─────────────────


def _copy_of_wfpy(tmp_path: Path) -> Path:
    """wfpy's folder as an installation has it, and the engine's package
    beside it, for a test to change."""
    copy = tmp_path / "site" / "wfpy"
    ignored = shutil.ignore_patterns("__pycache__")
    shutil.copytree(Path(host_program.__file__).parent, copy, ignore=ignored)
    shutil.copytree(engine_package.FOLDER, copy.parent / "wfpy_diffusers", ignore=ignored)
    engine_package.metadata_in(copy.parent)
    return copy


def _shut_in(tmp_path: Path, copy: Path, python: str) -> str:
    """A host's ``python`` that is shown `_model_host.py` of ``copy``, and
    nothing else of wfpy's folder."""
    alone = tmp_path / "alone"
    alone.mkdir()
    shutil.copy(copy / "_model_host.py", alone)
    script = tmp_path / "shut-in"
    script.write_text(
        "#!/bin/sh\nfor one; do\n  shift\n"
        f'  case "$one" in */_model_host.py) one="{alone}/_model_host.py";; esac\n'
        f'  set -- "$@" "$one"\ndone\nexec "{python}" "$@"\n'
    )
    script.chmod(0o755)
    return str(script)


#: One whose file is gone is refused before a host (`_engines.read`).
_FAULTS = ["unreadable", "broken", "shut in"]
#: As of any engine's code.
_MISTAKE = "the engine 'diffusers' has a mistake in its code. Nothing was downloaded or loaded."


def _break(copy: Path, fault: str) -> str:
    """Do ``fault`` to the driver beside ``copy``: what is said of its file,
    ``FILE``."""
    file = copy.parent / "wfpy_diffusers" / "engine.py"
    if fault == "unreadable":
        if os.geteuid() == 0:
            pytest.skip("root reads every file")
        file.chmod(0)
        return "the file FILE of the engine 'diffusers' cannot be read: Permission denied."
    if fault == "broken":
        lines = file.read_text(encoding="utf-8").split("\n")
        at = lines.index("import math")
        lines[at] = "import math math"
        file.write_text("\n".join(lines), encoding="utf-8")
        return _MISTAKE
    if fault == "absent":
        file.unlink()
    return "the file FILE of the engine 'diffusers' is not there."


@pytest.mark.parametrize("fault", _FAULTS)
def test_a_driver_that_does_not_load_is_said_with_its_reason(
    tmp_path: Path, stub_python: str, fault: str
) -> None:
    """The reason first, then what to do, in each command; never only how a
    process of the host's ended."""
    _publish(tmp_path, "org/vega")
    copy = _copy_of_wfpy(tmp_path)
    python = _shut_in(tmp_path, copy, stub_python) if fault == "shut in" else stub_python
    # Beside the wfpy that the host is shown.
    seen = (tmp_path if fault == "shut in" else copy.parent) / "wfpy_diffusers"
    why = _break(copy, fault).replace("FILE", str(seen / "engine.py"))
    fix = (
        "If this model host is shut in (a container, bwrap), let it see the engine's "
        f"folder, {seen}. Otherwise, install the engine 'diffusers' again."
    )
    if fault == "broken":
        lines = (copy.parent / "wfpy_diffusers" / "engine.py").read_text().split("\n")
        at = lines.index("import math math") + 1
        fix = f"{seen / 'engine.py'}, line {at}: invalid syntax"
    table = '[models.m]\nmodel = "org/vega"\nvariant = "fp16"\n'
    source = _project(tmp_path, python, table)
    Path(source).write_text(FLOW.replace("MODEL", "m").replace("EXT", ".png"))

    def told(*argv: str, status: int = 1) -> str:
        done = subprocess.run(
            [sys.executable, "-c", "from wfpy.cli import main; main()", *argv],
            cwd=Path(source).parent,
            env={**_child_env(tmp_path), "PYTHONPATH": str(copy.parent)},
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        assert done.returncode == status, (argv, done.stdout, done.stderr)
        assert "Traceback" not in done.stdout + done.stderr, done.stderr
        return done.stdout + done.stderr

    assert f"Error: {why}\n  {fix}\n" in told("models", "pull", "m")
    assert f"Error: {why}\n  {fix}\n" in told("models", "inspect", "org/vega")
    unchecked = "not checked: its engine cannot be used: "
    assert f"{unchecked}{why}\n{'':<48}  {fix}\n" in told("models", "list", "--check")
    # As of any engine that a host cannot use: said, and no refusal of a run.
    assert f"{unchecked}{why}\n  {fix}\n" in told("models", "needed", source, status=0)
    out = tmp_path / "out"
    which = "This was the engine 'diffusers' with the model 'm', on the host 'default'."
    assert f"Error: make: {why}\n  {fix}\n  {which}\n" in told(*_run_argv(source, out))
    # The same in fields, for an editor.
    [record] = out.glob("*/run.wf-run.json")
    error = json.loads(record.read_text())["error"]
    assert f"{why}\n  {fix}" in error["message"]
    broken = fault == "broken"
    case, told_in = ("engine-code", "detail") if broken else ("wfpy-file", "fix")
    assert (error["code"], error["case"]) == ("engine-missing", case)
    assert (error["reason"], error[told_in]) == (why, fix)
    assert (error["engine"], error["host"]) == ("diffusers", "default")
    assert "packages" not in error and "command" not in error


def _answer(copy: Path, entry: str, request: dict[str, object], *more: str) -> dict[str, Any]:
    """What a process of a host's (``entry``) answers to one request."""
    argv = [str(copy / "_model_host.py"), entry, *more, str(os.getpid())]
    done = subprocess.run(
        [sys.executable, "-I", *argv],
        input=json.dumps(request) + "\n",
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    answer: dict[str, Any] = json.loads(done.stdout)
    return answer


@pytest.mark.parametrize("fault", ["absent", "broken"])
@pytest.mark.parametrize("process", ["model", "download"])
def test_each_process_of_a_host_answers_why_and_where(
    tmp_path: Path, process: str, fault: str
) -> None:
    """A status alone says no reason. The line is for whoever changed it."""
    copy = _copy_of_wfpy(tmp_path)
    folder = str(copy.parent / "wfpy_diffusers")
    why = _break(copy, fault).replace("FILE", f"{folder}/engine.py") + "\n"
    if process == "model":
        setup = {"id": 1, "op": "setup", "host": "default", "about": {"name": "diffusers"}}
        error = _answer(copy, host_program.WORKER_ARG, setup, folder)["error"]
    else:
        # As wfpy says an engine that is installed beside it.
        request = {
            "fetch": {"what": "model"}, "host": {"host": "default"},
            "engine": {"name": "diffusers", "folder": "wfpy_diffusers"},
        }  # fmt: skip
        error = _answer(copy, host_program.DOWNLOAD_ARG, request)
        assert error["ok"] is False
    assert error["code"] == "engine-missing" and error["message"].startswith(why)
    if fault == "broken":
        assert error["where"]["file"] == "engine.py" and error["where"]["line"]
    else:
        assert "where" not in error


def test_a_download_of_listed_files_answers_why_too(tmp_path: Path) -> None:
    copy = _copy_of_wfpy(tmp_path)
    (copy / "_listed_files.py").unlink()
    request = {"model": "small", "files": {"w": {}}, "cache": str(tmp_path), "partials": "*.part"}
    answer = _answer(copy, host_program.DOWNLOAD_ARG, request)
    assert (answer["ok"], answer["code"]) == (False, "engine-missing")
    assert answer["message"].startswith(f"wfpy's file {copy / '_listed_files.py'} is not there.\n")


def test_a_store_that_does_not_load_stops_only_the_models_that_need_it(
    tmp_path: Path, project: Project, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A host and each process of its models load the store of listed files as
    they start, before a second thread: a model whose engine lists no file
    runs where it does not load, and the others are told why."""
    python = _shut_in(tmp_path, Path(host_program.__file__).parent, sys.executable)
    _engine(project.folder / "engines" / "plain")
    project.tables("", "[engines.plain]", 'path = "engines/plain"', "[models.m]",
                   'engine = "plain"', "[hosts.default]", f'python = "{python}"')  # fmt: skip
    project.place()
    flow = project.folder / "plain.py"
    flow.write_text(FLOW.replace("MODEL", "m").replace("EXT", ".wav"))

    def told(*argv: str) -> tuple[int, str]:
        proc = project.start(*argv)
        out, err = proc.communicate(timeout=120)
        return proc.returncode, out + err

    assert told(*_run_argv(str(flow), tmp_path / "plain"))[0] == 0
    assert len(_made(tmp_path / "plain", ".wav")) == 1
    alone = tmp_path / "alone"
    why = f"wfpy's file {alone / '_listed_files.py'} is not there."
    fix = "If this model host is shut in (a container, bwrap), let it see wfpy's whole folder, "
    fix += f"{alone}, not _model_host.py alone. Otherwise, install wfpy again."
    status, said = told("models", "pull", "hum")
    assert status == 1 and f"Error: {why}\n  {fix}\n" in said
    out = tmp_path / "out"
    status, said = told("run", "flow.py", "-i", "Text=a low hum", "--out-dir", str(out))
    assert status == 1 and f"Error: hum: {why}\n  {fix}\n" in said
    [record] = out.glob("*/run.wf-run.json")
    error = json.loads(record.read_text())["error"]
    assert (error["code"], error["case"]) == ("engine-missing", "wfpy-file")
    assert (error["reason"], error["fix"]) == (why, fix)
    # Said anew to each that asks: one error of many threads would keep what
    # each of them held.
    monkeypatch.setattr(host_program, "LISTED_FILES", str(alone / "_listed_files.py"))
    ours, seen = host_program._ListedFiles(), []
    for asks in (lambda: ours.store, ours.partials, lambda: ours.of("tones", "small", {})):
        with pytest.raises(host_program.HostError, match="is not there") as refused:
            asks()
        seen.append(refused.value)
    assert len({id(each) for each in seen}) == 3 and ours.said() == {}


def test_a_host_writes_no_file_into_wfpys_folder(tmp_path: Path, stub_python: str) -> None:
    """Its Python can be another than wfpy's, whose files no uninstall of wfpy
    removes; and ``-I`` has it read no ``PYTHONDONTWRITEBYTECODE``."""
    _publish(tmp_path, "org/vega")
    copy = _copy_of_wfpy(tmp_path)
    before = sorted(copy.parent.rglob("*"))
    source = _project(tmp_path, stub_python, '[models.m]\nmodel = "org/vega"\nvariant = "fp16"\n')
    Path(source).write_text(FLOW.replace("MODEL", "m").replace("EXT", ".png"))
    environ = {
        **_child_env(tmp_path),
        "PYTHONPATH": str(copy.parent),
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    check = ["models", "list", "--check"]
    for argv in (["models", "pull", "m"], check, _run_argv(source, tmp_path / "out")):
        subprocess.run(
            [sys.executable, "-c", "from wfpy.cli import main; main()", *argv],
            cwd=Path(source).parent,
            env=environ,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=120,
            check=True,
        )
    assert len(_made(tmp_path / "out", ".png")) == 1
    assert sorted(copy.parent.rglob("*")) == before


@pytest.mark.parametrize(
    ("file", "loads"),
    [
        (
            "wfpy_diffusers/engine.py",
            "FolderEngine(_folder_said({'folder': 'wfpy_diffusers'}))._load_code()",
        ),
        ("wfpy/_listed_files.py", "_ListedFiles().store"),
    ],
)
def test_the_code_that_runs_is_the_files(tmp_path: Path, file: str, loads: str) -> None:
    """An edit of the same size, within the same second as the last load: the
    time and the size by which Python knows old bytecode say nothing of it."""
    copy = _copy_of_wfpy(tmp_path)
    site = copy.parent
    before = sorted(site.rglob("*"))
    code = (
        "import importlib.util, sys\n"
        "spec = importlib.util.spec_from_file_location('h', sys.argv[1])\n"
        "host = sys.modules['h'] = importlib.util.module_from_spec(spec)\n"
        "exec(compile(open(sys.argv[1]).read(), sys.argv[1], 'exec'), vars(host))\n"
        "print(eval(sys.argv[2], vars(host)).__doc__[:3])\n"
    )

    def loaded() -> str:
        return subprocess.run(
            [sys.executable, "-I", "-c", code, str(copy / "_model_host.py"), loads],
            capture_output=True,
            text=True,
            timeout=60,
            check=True,
        ).stdout.strip()

    text = (site / file).read_text(encoding="utf-8")
    at = (site / file).stat().st_mtime_ns
    assert loaded() == text[3:6]
    (site / file).write_text(text[:3] + "NEW" + text[6:], encoding="utf-8")
    os.utime(site / file, ns=(at, at))
    assert loaded() == "NEW"
    assert sorted(site.rglob("*")) == before


def test_the_check_with_the_real_libraries_asks_for_names_the_driver_has() -> None:
    """`engines/diffusers/tests/manual/check_real_model.py` is run by hand, so nothing else says
    that a change of the driver took a name away from it."""
    asked = {
        node.attr
        for node in ast.walk(ast.parse(MANUAL.read_text(encoding="utf-8")))
        if isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Name)
        and node.value.id == "driver"
    }
    assert len(asked) > 20
    driver = diffusers_engine.code
    assert [name for name in sorted(asked) if not hasattr(driver, name)] == []


def test_the_check_with_the_real_libraries_asks_a_host_as_a_run_does(
    tmp_path: Path, stub_python: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Its cases on one host send their requests themselves: one of an older
    form fails on the card alone, which nobody runs often."""
    from wfpy import _model_host_client as client

    spec = importlib.util.spec_from_file_location("by_hand", MANUAL)
    assert spec is not None and spec.loader is not None
    by_hand = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "by_hand", by_hand)
    spec.loader.exec_module(by_hand)

    sent: list[tuple[dict[str, Any], dict[str, Any]]] = []
    real = client.generate

    def generate(host: Any, load: Any, request: Any, **kwargs: Any) -> Any:
        sent.append((load, request))
        return real(host, load, request, **kwargs)

    monkeypatch.setattr(client, "generate", generate)
    source = _project(tmp_path, stub_python, diffusers_tests._folder_model(tmp_path))
    diffusers_tests._run(diffusers_tests._flow(diffusers_tests._illustrator()), tmp_path, source)
    [(load, request)] = sent
    path = tmp_path / "by-hand"
    for kind, loads, asks in (
        ("image", by_hand._load_request("k"), by_hand._generate_request("k", path, None, 4)),
        ("video", by_hand._video_load("k"), by_hand._video_request(path, 4, frames=9)),
    ):
        assert set(loads) == set(load) and set(asks) == set(request)
        assert loads["kind"] == asks["kind"] == kind and loads["model"] == asks["model"]


def test_the_driver_is_held_to_what_the_check_holds_every_engine_to(
    tmp_path: Path, stub_python: str, monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:  # fmt: skip
    """``wfpy engines check diffusers --real``, a model of pictures loaded and
    used: nothing it asks of an engine fails."""
    source = _project(tmp_path, stub_python, _folder_model(tmp_path))
    monkeypatch.chdir(Path(source).parent)
    monkeypatch.setattr(_engine_trial, "on_the_card", lambda pid: None)
    argv = ["wfpy", "engines", "check", "diffusers", "--real", "--model", "m", "--json"]
    monkeypatch.setattr(sys, "argv", argv)
    capsys.readouterr()
    with contextlib.suppress(SystemExit):
        cli.main()
    checks = json.JSONDecoder().raw_decode(capsys.readouterr().out)[0]["checks"]
    said = {outcome: [one["said"] for one in checks if one["outcome"] == outcome]
            for outcome in ("passed", "failed", "not checked")}  # fmt: skip
    assert not said["failed"], said["failed"]
    assert any(line.startswith("It makes a .png file") for line in said["passed"])
    assert [kind for kind in ("video", "sound")
            if any(line.startswith(f"This model makes no {kind}") for line in said["not checked"])
            ] == ["video", "sound"]  # fmt: skip
