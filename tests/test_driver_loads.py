"""Which processes load the driver of diffusers (`engines/diffusers/driver.py`).

wfpy runs with no driver for a model of any other engine: its run, the check
before it, `wfpy models needed`, `models list --check`, `models pull` and
`wfpy engines check` load the driver's text in no process, wfpy's own
included. A model of the driver loads it in its own process, in a download
from the hub, in wfpy for the notes of its cache, and in the host for a check
that those notes answer.

Each command runs in a wfpy of its own, and the driver's loader says each load
itself (``WFPY_DRIVER_TRACE``): a test's process may hold the driver already.
"""

from __future__ import annotations

import collections
import json
import os
import shutil
import signal
import subprocess
import sys
from pathlib import Path

import pytest

import test_generation_diffusers as diffusers_tests
from test_engine_door import _engine
from test_engine_pull import NET, PART, Project
from test_engine_pull import project as project
from test_generation_diffusers import _child_env, _project, _publish
from test_listed_files import new_server as new_server
from test_listed_files import server as server
from test_listed_files import stalls_after, until
from wfpy import _model_host as host_program
from wfpy._listed_files import _size

pytestmark = pytest.mark.skipif(os.name != "posix", reason="a virtual environment's bin/python")

stub_python = diffusers_tests.stub_python
_no_host_interpreter_from_the_tester = diffusers_tests._no_host_interpreter_from_the_tester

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


def _loads(tmp_path: Path, source: str, *argv: str, status: int = 0) -> collections.Counter[str]:
    """The processes that loaded the driver while ``wfpy <argv>`` ran, by
    what each is; no process loads it twice."""
    trace = tmp_path / "driver-loads.jsonl"
    trace.unlink(missing_ok=True)
    done = subprocess.run(
        [sys.executable, "-c", "from wfpy.cli import main; main()", *argv],
        cwd=Path(source).parent,
        env={**_child_env(tmp_path), "WFPY_DRIVER_TRACE": str(trace)},
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert done.returncode == status, (argv, done.stdout, done.stderr)
    lines = [json.loads(line) for line in trace.read_text().splitlines()] if trace.exists() else []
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
    proc = project.start("models", "pull", "hum", WFPY_DRIVER_TRACE=str(trace))
    until(lambda: proc.poll() is not None or _size(project.part()) == PART)
    proc.send_signal(signal.SIGINT)
    _, said = proc.communicate(timeout=60)
    assert (proc.returncode, trace.exists()) == (-signal.SIGINT, False), said
    assert "with 1 MB of 1 file in flight" in said


def test_a_model_of_the_driver_loads_it_where_it_is_asked_and_nowhere_else(
    tmp_path: Path, stub_python: str
) -> None:
    """The host loads it for a check of the cache's notes alone: never for a
    load, a generation, a pull or a question to the hub."""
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
    # Not in the cache: wfpy's look at the notes, then the host's.
    needed = ["models", "needed", source]
    assert _loads(tmp_path, source, *needed, status=1) == {"wfpy": 1, "host": 1}
    assert _loads(tmp_path, source, "models", "pull", "m") == {"worker": 1, "download": 1}
    # Noted now: wfpy's own look answers, with no host.
    assert _loads(tmp_path, source, *needed) == {"wfpy": 1}
    out = tmp_path / "out"
    assert _loads(tmp_path, source, *_run_argv(source, out)) == {"wfpy": 1, "worker": 1}
    assert len(_made(out, ".png")) == 1
    # A run that may fetch its model, whose check asks the host for what the
    # hub says of it: the download is a process of its own.
    Path(source).write_text(FLOW.replace("MODEL", "new").replace("EXT", ".png"))
    out = tmp_path / "fetched"
    fetching = [*_run_argv(source, out), "--allow-model-download"]
    each = {"wfpy": 1, "host": 1, "worker": 1, "download": 1}
    assert _loads(tmp_path, source, *fetching) == each
    assert len(_made(out, ".png")) == 1
    # A host asked of a model that is noted answers with no process of the
    # model's: two models, a host each.
    assert _loads(tmp_path, source, "models", "list", "--check") == {"host": 2}
    inspect = ["models", "inspect", "org/vega", "--json"]
    assert _loads(tmp_path, source, *inspect) == {"worker": 1, "download": 1}


def test_the_drivers_names_of_the_host_are_the_hosts_own() -> None:
    """One copy of each error class and helper, whichever file is asked."""
    driver = host_program._driver()
    assert driver is host_program._driver()
    assert driver is not host_program
    shared = [
        name
        for name, value in vars(driver).items()
        if not name.startswith("__")
        and name in vars(host_program)
        and getattr(value, "__module__", None) == host_program.__name__
    ]
    assert {"HostError", "Cancelled", "Engine", "PartialFiles"} <= set(shared)
    assert all(vars(driver)[name] is vars(host_program)[name] for name in shared)
    # Nor is another name in both files with two things behind it.
    both = {name for name in vars(driver) if name in vars(host_program) and name[:2] != "__"}
    assert [n for n in both if vars(driver)[n] is not vars(host_program)[n]] == []


def test_the_driver_imports_the_standard_library_alone_when_it_is_loaded() -> None:
    """A host's interpreter runs it, and wfpy's for the notes: nothing of
    wfpy, and no model library, until it is asked for one."""
    code = (
        "import importlib.util, json, sys\n"
        "before = set(sys.modules)\n"
        "spec = importlib.util.spec_from_file_location('h', sys.argv[1])\n"
        "host = sys.modules['h'] = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(host)\n"
        "host._driver()\n"
        "print(json.dumps(sorted({m.split('.')[0] for m in set(sys.modules) - before})))\n"
    )
    done = subprocess.run(
        [sys.executable, "-I", "-c", code, host_program.__file__],
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
    )
    names = set(json.loads(done.stdout)) - {"h"}
    assert names <= set(sys.stdlib_module_names), names - set(sys.stdlib_module_names)
