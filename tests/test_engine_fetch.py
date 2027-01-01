"""An engine that downloads its models itself (`fetch`, `discard`): by ``wfpy
models pull`` and by a run that may, in the host's download process, with what
it says of its unfinished files and of how far it is (`job.partials`,
`job.progress`) and the folder it works in (`job.scratch`); and its `look`
that may ask its hub.

The engine is a copy of wfpy's fake one that "downloads" by writing a file. It
stops where a test holds it, at a file the test makes: never for a time."""

from __future__ import annotations

import contextlib
import io
import itertools
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Iterable, Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import test_engine_pull
from test_engine_door import _wfpy
from test_engine_look_before_a_run import Project, _checked, _needed
from test_engine_look_before_a_run import project as project
from test_engine_look_before_a_run import started as started
from test_engine_pull import _alive, _processes, _timeless
from test_engine_pull import _no_process_left as _no_process_left
from test_engine_tools import GIVEN, _table
from test_listed_files import until
from wfpy import _generation_runtime as gen
from wfpy import _model_host as host_program
from wfpy import _model_host_client as client
from wfpy import connectors
from wfpy._engines import EngineRefused, read
from wfpy._failure_fields import fields_of
from wfpy._model_host_client import ModelHost, ModelHostDied, ModelHostError, ModelHostTimeout
from wfpy._models_needed import ModelsMissing, pull_argv
from wfpy._stdio_runtime import LineWriter

pytestmark = pytest.mark.skipif(os.name != "posix", reason="processes and signals of POSIX")
_LINUX = pytest.mark.skipif(not Path("/proc/self/task").exists(), reason="reads /proc")
SIZE = 70_000

#: The engine's functions, after wfpy's fake ones. Each notes what it was
#: asked. ``%s``: what the look says of what is not here, the lines of
#: ``fetch`` and those of ``discard``.
_ENGINE = """

import json, os, sys, time
HOME = os.environ["PAINT_HOME"]

def _note(function, asked, **more):
    said = {**asked, **more, "function": function, "pid": os.getpid(), "argv": sys.argv}
    with open(os.environ["LOOKS"], "a") as fp:
        fp.write(json.dumps(said, default=str) + "\\n")

def _file(asked):
    return os.path.join(HOME, "weights" if asked["what"] == "model" else asked["name"])

def _wait(name):
    while not os.path.exists(os.path.join(HOME, name)):
        time.sleep(0.01)

def look(request, job):
    _note("look", request)
    file, remote = _file(request), request["remote"]
    if os.path.exists(file):
        found = {"folder": HOME} if request["what"] == "model" else {"file": file}
        return {**found, "files": [file]}
    said = {"why": f"no {os.path.basename(file)} in {HOME}"}
    %s
    return said

def fetch(request, job):
    file = _file(request)
    scratch = job.scratch()
    _note("fetch", request, scratch=scratch, mode=os.stat(scratch).st_mode & 0o777,
          same=job.scratch() == scratch, held=[job.partials is not None])
    %s
    with open(os.path.join(scratch, "made"), "wb") as fp:
        fp.write(b"w" * 70_000)
    os.replace(fp.name, file)

def discard(request, job):
    _note("discard", request)
    %s

_loads, _makes = load, generate

def load(request, job):
    _note("load", {}, loras=request["loras"], folder=request["folder"])
    return _loads(request, job)

def generate(model, request, job):
    _note("generate", {}, loras=request["loras"])
    return _makes(model, request, job)
"""
_PARTIALS = "said['partials'] = {'folder': HOME, 'remove': '*.part', 'keep': '*.half'}"
#: What the request of a look has, and that of a fetch has not.
ASKED_OF_A_LOOK = ("remote", "loading")
#: A download that is held, with an unfinished file of each kind open.
_HELD = """part, half = open(HOME + "/a.part", "wb"), open(HOME + "/a.half", "wb")
    half.write(b"h" * 4096); half.flush(); part.write(b"p" * 100); part.flush()
    open(HOME + "/holding", "w").close()
    _wait("go")
    part.close(); os.unlink(part.name); half.close(); os.unlink(half.name)"""


class Paint:
    """The project of the look's tests, with an engine that downloads."""

    def __init__(self, project: Project) -> None:
        self.project, self.home, self.base = project, project.home, project.base
        self.folder, self.engine, self.user = project.folder, project.engine, connectors.user_file()
        self.weights = self.home / "weights"
        self.weights.unlink()
        self.temp = project.base / "temp"
        self.temp.mkdir()
        self.code = project.code
        self.answers('["look", "fetch", "discard"]')
        self.does()

    def answers(self, functions: str) -> None:
        file = self.engine / "engine.toml"
        file.write_text(re.sub(r"answers = .*", f"answers = {functions}", file.read_text()))

    def does(self, look: str = _PARTIALS, fetch: str = "pass", discard: str = "pass") -> None:
        (self.engine / "engine.py").write_text(self.code + _ENGINE % (look, fetch, discard))

    def allows(self, *more: str) -> None:
        self.user.parent.mkdir(parents=True, exist_ok=True)
        self.user.write_text("".join(f"{x}\n" for x in ("[models.oil]", "download = true", *more)))

    def asked(self, *functions: str) -> list[dict[str, Any]]:
        """What the functions named were asked since the last time this was
        read, or every one."""
        return [x for x in self.project.looks() if x["function"] in functions or not functions]

    def scratch(self) -> list[str]:
        return [name for name in os.listdir(self.temp) if name.startswith("wfpy-scratch-")]

    start = test_engine_pull.Project.start


@pytest.fixture
def paint(project: Project, monkeypatch: pytest.MonkeyPatch) -> Iterator[Paint]:
    made = Paint(project)
    monkeypatch.setenv("TMPDIR", str(made.temp))
    yield made
    # No test leaves a folder of ``job.scratch``, however its processes end.
    until(lambda: not made.scratch())


def _lines(said: str) -> list[dict[str, Any]]:
    return [json.loads(line) for line in said.splitlines() if line.startswith("{")]


# ── A pull ──────────────────────────────────────────────────────────────


def test_a_pull_has_the_engine_download_and_a_second_one_does_not(
    paint: Paint, capsys: pytest.CaptureFixture[str]
) -> None:
    status, said = _wfpy(capsys, "models", "pull", "oil")
    assert (status, _timeless(said)) == (0, [
        f"downloading oil into {paint.home}",
        "  done in N s",
        f"oil: downloaded, in {paint.home}",
    ])  # fmt: skip
    assert paint.weights.stat().st_size == SIZE
    look, fetch, again = paint.asked()
    assert [x["function"] for x in (look, fetch, again)] == ["look", "fetch", "look"]
    # In the download process, which is neither the model's nor the host's,
    # and it is given what the look was.
    assert host_program.DOWNLOAD_ARG in fetch["argv"] and fetch["pid"] != look["pid"]
    assert look["pid"] == again["pid"] and host_program.WORKER_ARG in look["argv"]
    of_a_look = ("function", "pid", "argv", *ASKED_OF_A_LOOK)
    given = {key: value for key, value in look.items() if key not in of_a_look}
    assert {key: fetch[key] for key in given} == given and given["what"] == "model"
    assert set(given) == {*_table(GIVEN), "what"} and not {*ASKED_OF_A_LOOK} & set(fetch)
    # Its folder to work in: its own, one a call, gone by now.
    assert fetch["mode"] == 0o700 and fetch["same"] and not os.path.exists(fetch["scratch"])
    assert Path(fetch["scratch"]).parent.parent.parent == paint.temp
    status, said = _wfpy(capsys, "models", "pull", "oil")
    assert (status, said) == (0, f"oil: on this machine already, in {paint.home}\n")
    assert [x["function"] for x in paint.asked()] == ["look"]


@pytest.mark.parametrize("granted", [False, True])
@pytest.mark.parametrize(
    ("look", "offered"),
    [
        ("raise RuntimeError('it needs the package hummer')", False),
        ("return {'here': 1}", False),
        ("raise job.error('engine-missing', 'it needs the package hummer')", False),
        ("return {'unknown': 'its hub is away'}", True),
        (_PARTIALS, True),
    ],
)
def test_a_download_is_offered_only_where_the_look_answers(
    paint: Paint, capsys: pytest.CaptureFixture[str], look: str, offered: bool, granted: bool
) -> None:
    """A pull asks the look first, and so does a run that may download: where
    the look failed they fail with its words, so neither is said to help."""
    paint.does(look)
    if granted:
        paint.allows()
    status, said = _wfpy(capsys, "models", "needed", "flow.py", "--json")
    [row] = json.loads(said)["needed"]
    assert (row["pull"] is not None, row["mayDownload"]["allowed"]) == (
        offered,
        offered and granted,
    ), row
    said = _wfpy(capsys, "models", "needed", "flow.py")[1]
    assert ("    fetch it: wfpy models pull oil" in said) is (offered and not granted), said
    assert ("    a run may download it (grant: " in said) is (offered and granted), said
    if not offered:
        assert "hummer" in row["reason"] or "'here'" in row["reason"], row
        status, said = _wfpy(capsys, "models", "pull", "oil")
        assert status == 1 and ("hummer" in said or "'here'" in said), said


def test_a_pull_says_what_the_engine_says_of_how_far_it_is(
    paint: Paint, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The figures of the contract's events, from what the engine gives: what
    was here before it began is not what it fetched."""
    paint.does(
        fetch="""job.progress(files=3, files_here=1, bytes_total=4 << 20, bytes_here=1 << 20)
    for done in range(1 << 20, 4 << 20, 100_000):
        job.progress(bytes_done=done)
    job.progress(files_done=3, bytes_done=4 << 20)"""
    )
    status, said = _wfpy(capsys, "models", "pull", "oil", "--json-lines")
    lines = _lines(said)
    assert status == 0 and [lines[0]["event"], lines[-1]["event"]] == ["start", "end"]
    assert lines[-1]["outcome"] == "done", lines[-1]
    assert lines[-1]["bytes"] == 3 << 20 and {line["engine"] for line in lines} == {"paint"}
    last = [line for line in lines if line["event"] == "progress"][-1]
    figures = {key: last[key] for key in ("filesTotal", "filesDone", "bytesTotal", "bytesDone")}
    assert figures == {
        "filesTotal": 3, "filesDone": 3, "bytesTotal": 4 << 20, "bytesDone": 4 << 20,
    }  # fmt: skip
    assert (last["filesCached"], last["bytesCached"]) == (1, 1 << 20)
    paint.weights.unlink()
    status, said = _wfpy(capsys, "models", "pull", "oil")
    assert _timeless(said) == [
        f"downloading oil into {paint.home}",
        "  3 files, 4 MB; 1 MB here already",
        "  3 MB in N s",
        f"oil: downloaded, in {paint.home}",
    ]


def test_a_figure_is_held_back_no_longer_than_the_period() -> None:
    """The one before a long silence too: it is progress, and a download that
    says none is stopped. What will be fetched waits for nothing."""
    said: list[dict[str, Any]] = []
    fetching = host_program._Fetching(lambda line: said.append(line["progress"]), io.BytesIO(), [])
    fetching.progress({"bytes_done": 1})
    fetching.progress({"bytes_done": 2, "bytes_total": 9})
    assert [(state["written"], state["bytesTotal"]) for state in said] == [(1, 0), (2, 9)]
    fetching.progress({"bytes_done": 3})
    for done in (4, 5):
        fetching.progress({"bytes_done": done})
        until(lambda done=done: said[-1]["written"] == done)
    fetching.last()
    assert [state["written"] for state in said] == [1, 2, 4, 5]


def test_what_a_fetch_fetched_is_counted_from_what_it_says(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """What was here, and what the last download kept, was not fetched. With
    every file there none is left, whichever was the largest."""
    monkeypatch.setattr(host_program, "FETCH_SAMPLE_S", 0.0)
    said: list[dict[str, Any]] = []
    fetching = host_program._Fetching(lambda line: said.append(line["progress"]), io.BytesIO(), [])
    fetching.progress({"files": 2, "bytes_here": 1, "bytes_kept": 2, "bytes_done": 3})
    fetching.progress({"bytes_done": 8, "files_done": 1}, largest_left=("b", 5))
    assert [(state["written"], state["bytesKept"]) for state in said] == [(0, 2), (5, 2)]
    assert said[-1]["largestLeft"] == {"name": "b", "bytes": 5}
    fetching.progress({"files_done": 2})
    assert said[-1]["largestLeft"] is None


def test_what_a_hubs_download_will_fetch_is_said_as_soon_as_the_hub_has_said_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A figure that comes before the plan does not take its place: the plan
    waits for no period."""
    process = tmp_path / "process.py"
    process.write_text(
        "import json, os, sys, time\n"
        "def say(**line): print(json.dumps(line), flush=True)\n"
        "say(progress={'written': 5, 'filesTotal': None})\n"
        f"while not os.path.exists({str(tmp_path / 'go')!r}): time.sleep(0.01)\n"
        "say(progress={'written': 5, 'filesTotal': 2, 'filesDone': 0, 'bytesTotal': 9})\n"
        f"while not os.path.exists({str(tmp_path / 'end')!r}): time.sleep(0.01)\n"
        "say(ok=True)\n"
    )
    monkeypatch.setattr(host_program, "__file__", str(process))
    monkeypatch.setattr(host_program, "DOWNLOAD_REPORT_S", 3600.0)
    events: list[dict[str, Any]] = []
    job: Any = SimpleNamespace(
        host=SimpleNamespace(name="default", worker_settings=dict),
        cancel=SimpleNamespace(cancelled=threading.Event()),
        send=lambda event, **fields: events.append({"event": event, **fields}),
    )
    seen: list[Any] = []

    class Said(host_program._DownloadSaid):
        """It notes each figure the host looks at."""

        last: Any = None

        @property
        def state(self) -> Any:  # type: ignore[override]
            seen.extend([self.last] if self.last else [])
            return self.last

        @state.setter
        def state(self, said: Any) -> None:
            self.last = said

    monkeypatch.setattr(host_program, "_DownloadSaid", Said)
    request = {"model": "org/m", "hub": True, "engine": {"name": "e"}, "fetch": {"what": "model"}}
    partials = host_program.PartialFiles("", "")
    running = threading.Thread(target=host_program._run_download, args=(request, job, partials))
    running.start()
    try:
        until(lambda: len(seen) >= 3)
        assert [event["event"] for event in events] == ["downloading"]
        (tmp_path / "go").touch()
        until(lambda: len(events) == 2)
        assert (events[1]["filesTotal"], events[1]["bytesTotal"]) == (2, 9)
    finally:
        (tmp_path / "go").touch()
        (tmp_path / "end").touch()
        running.join(30)
    assert events[-1]["event"] == "downloaded"


@pytest.mark.parametrize(
    "gives, plan, line, event",
    [
        ("", None, "and the engine has not said how far it is", {}),
        # Its first figure may be of a file that it has fetched by then.
        ("bytes_done=3 << 20", "the engine does not say how much", "3 MB",
         {"filesTotal": None, "filesDone": None, "percent": None, "bytesDone": 3 << 20,
          "bytesCached": 0}),
        ("bytes_done=3 << 20, bytes_here=2 << 20",
         "the engine does not say how much; 2 MB here already", "3 MB", {"bytesCached": 2 << 20}),
        ("bytes_total=4 << 20, bytes_done=0", "4 MB", "0 MB of 4 MB (0.0%)",
         {"filesTotal": None, "percent": 0.0, "bytesTotal": 4 << 20}),
        ("files=3, files_done=1", "3 files", "1 of 3 files",
         {"filesTotal": 3, "filesCached": 0, "filesDone": 1, "percent": None}),
        ("files_done=2", "the engine does not say how much", "2 files",
         {"filesTotal": None, "filesDone": 2}),
        ("files_done=1", "the engine does not say how much", "1 file",
         {"filesTotal": None, "filesDone": 1}),
        ("files=1, files_done=0", "1 file", "0 of 1 file", {"filesTotal": 1, "filesDone": 0}),
        # What a download says that goes on from what it kept.
        ("files=2, files_done=0, bytes_total=4 << 20, bytes_done=3 << 20, bytes_kept=2 << 20, "
         "files_kept=1", "2 files, 4 MB; 2 MB of 1 file in flight kept from the last download",
         "3 MB of 4 MB (75.0%), 0 of 2 files",
         {"bytesKept": 2 << 20, "partialsKept": 1, "bytesDone": 3 << 20, "percent": 75.0}),
        ("bytes_total=4 << 20, bytes_done=3 << 20, bytes_received=5 << 20, "
         "bytes_in_flight=1 << 20, largest_left=('a.bin', 7)", "4 MB", "3 MB of 4 MB (75.0%)",
         {"bytesReceived": 5 << 20, "bytesInFlight": 1 << 20,
          "largestLeft": {"name": "a.bin", "bytes": 7}}),
        ("files=2, bytes_done=3 << 20, sizes_unknown=1, largest_left=('a.bin', None)",
         "2 files", "3 MB, 0 of 2 files", {"sizesUnknown": 1, "percent": None,
         "largestLeft": {"name": "a.bin", "bytes": None}}),
        ("files=1, files_done=1, bytes_total=1, bytes_done=1, largest_left=('a.bin', 1)",
         "1 file, 1 KB", "1 KB of 1 KB (100.0%), 1 of 1 file",
         {"largestLeft": None, "percent": 100.0}),
        ("bytes_total=4 << 20, checking=('a.bin', 4 << 20, 1 << 20)", "4 MB",
         "; checking a.bin against its hash: 1 MB of 4 MB",
         {"checking": {"name": "a.bin", "bytes": 4 << 20, "bytesChecked": 1 << 20},
          "bytesChecked": 1 << 20, "secondsLeft": None}),
    ],
    ids=["nothing", "bytes", "here", "of-bytes", "files", "files-done", "one-done", "one-file",
         "kept", "received", "sizes-unknown", "nothing-left", "checking"],
)  # fmt: skip
def test_an_engine_leaves_out_what_it_does_not_know(
    paint: Paint, monkeypatch: pytest.MonkeyPatch, gives: str, plan: str, line: str, event: Any
) -> None:
    """The words and the fields of what it did say, and no figure it did not."""
    monkeypatch.setattr(gen, "PROGRESS_LINE_S", 0.0)
    paint.does(fetch=f"job.progress({gives})\n    open(HOME + '/holding', 'w'); _wait('go')")
    events: list[dict[str, Any]] = []
    held: list[dict[str, Any]] = []
    lines: list[str] = []
    says = re.compile(rf"{re.escape(line)}(,|$)")
    table = connectors.load_models(str(paint.folder))["oil"]
    said = gen._DownloadLines("", table, "default", say_line=lines.append, in_place=False)

    def progress(one: dict[str, Any]) -> None:
        events.append(one)
        said.event(one)
        # An event a second: until they say it, or ten since the engine did.
        if one["event"] == "downloading" and (paint.home / "holding").exists():
            held.append(one)
            its = {key: one.get(key) for key in event} == event
            if (its and says.search(lines[-1])) or len(held) == 10:
                (paint.home / "go").touch()

    gen.pull_model("oil", workspace=str(paint.folder), progress=progress)
    last = [one for one in events if one["event"] == "downloading"][-1]
    assert last["engine"] == "paint" and {key: last.get(key) for key in event} == event
    # Said until its first figure, which a slow machine gives after a second.
    begun = [one for one in lines[1:-1] if not one.endswith("has not said how far it is")]
    assert begun[:1] == ([f"  {plan}"] if plan else []) and says.search(lines[-2]), lines
    # What the hub's downloader does with a file is no news of this one.
    assert gen.ON_DISK_NOTE not in "".join(lines)


def test_a_slow_reader_gets_one_line_however_often_an_engine_names_its_files(
    paint: Paint, monkeypatch: pytest.MonkeyPatch
) -> None:
    """How far a download is waits for its reader as one line, the newest: an
    engine that names an unfinished file before each figure (`job.partials`)
    keeps no two of them apart."""
    monkeypatch.setattr(gen, "PROGRESS_LINE_S", 0.0)
    paint.does(
        fetch="""for n in range(1, 5):
        job.partials(HOME, remove=f"*.part{n}")
        while not os.path.exists(f"{HOME}/go{n}"):
            job.progress(bytes_total=8 << 20, bytes_done=(n - 1) << 20)
            time.sleep(0.01)"""
    )
    lines: list[str] = []
    reads, named = threading.Event(), []

    def reader(line: str) -> None:
        """It takes what the download will fetch, and then nothing more until
        the download has ended."""
        lines.append(line)
        if line == "  8 MB":
            assert reads.wait(60)

    def watch(event: dict[str, Any]) -> None:
        if event["event"] == "partials":
            named.append(event["partials"])
        elif event["event"] == "downloaded":
            reads.set()
        elif event.get("bytesTotal") and event["bytesDone"] == (len(named) - 1) << 20:
            (paint.home / f"go{len(named)}").touch()

    writer = LineWriter()
    try:
        gen.pull_model("oil", workspace=str(paint.folder), say=reader, watch=watch, writer=writer)
        writer.make(lambda: None)
    finally:
        reads.set()
        writer.close()
    assert named == ["*.part1", "*.part2", "*.part3", "*.part4"]
    # Its speed and the time left, which follow the figures, are the clock's.
    assert [line.split(", ")[0] for line in _timeless("\n".join(lines))] == [
        f"downloading oil into {paint.home}",
        "  8 MB",
        "  3 MB of 8 MB (37.5%)",
        "  3 MB in N s",
    ]


@pytest.mark.parametrize(
    "gives, takes",
    [
        ("bytes_done=-1", "bytes_done = -1"),
        ("files='three'", "files = 'three'"),
        ("bytes_total=float('nan')", "bytes_total = nan"),
        ("files_done=[1]", "files_done = [1]"),
        ("bytes_kept=-1", "bytes_kept = -1"),
        ("checking=('a', 9, 'x')", "checking = 'x'"),
    ],
)
def test_a_figure_that_is_none_is_said_with_its_line(paint: Paint, gives: str, takes: str) -> None:
    paint.does(fetch=f"job.progress({gives})")
    with pytest.raises(ModelHostError) as err:
        gen.pull_model("oil", workspace=str(paint.folder), progress=lambda event: None)
    said = f"job.progress was given {takes}, and it takes a number, 0 or more"
    assert said in str(err.value) and not paint.weights.exists()
    code = (paint.engine / "engine.py").read_text().splitlines()
    line = 1 + next(n for n, text in enumerate(code) if "job.progress(" in text)
    assert err.value.where == {"file": "engine.py", "line": line, "function": "fetch"}


@pytest.mark.parametrize(
    "gives, takes",
    [
        ("checking=('a', 9)", "checking = ('a', 9), and it takes a file's name, its bytes, and "
         "those that were read"),
        ("restarted='a.bin'", "restarted = 'a.bin', and it takes a file's name, and why"),
        ("largest_left=9", "largest_left = 9, and it takes a file's name, and its bytes"),
    ],
)  # fmt: skip
def test_a_file_that_is_said_otherwise_is_a_fault(paint: Paint, gives: str, takes: str) -> None:
    paint.does(fetch=f"job.progress({gives})")
    with pytest.raises(ModelHostError) as err:
        gen.pull_model("oil", workspace=str(paint.folder), progress=lambda event: None)
    assert f"job.progress was given {takes}" in str(err.value), str(err.value)


@pytest.mark.parametrize(
    ("read", "checked"),
    [
        ("('a', 9), ('b', 4), ('b', 9), ('b', 9)", 18),
        # Two at once, as the hub's own download reads them.
        ("('a', 4), ('b', 4), ('a', 8), ('b', 8), ('a', 9), ('b', 9)", 18),
        # The same file, once more from its start.
        ("('a', 9), ('a', 2), ('a', 9)", 18),
    ],
)
def test_what_is_read_for_a_hash_is_counted_file_by_file(
    paint: Paint, read: str, checked: int
) -> None:
    paint.does(
        fetch="job.progress(bytes_total=9)\n"
        f"    for name, read in ({read}):\n        job.progress(checking=(name, 9, read))"
    )
    events: list[dict[str, Any]] = []
    gen.pull_model("oil", workspace=str(paint.folder), progress=events.append)
    last = [one for one in events if "bytesChecked" in one][-1]
    assert (last["bytesChecked"], last.get("checking")) == (checked, None)


def test_of_two_files_read_at_once_the_one_that_goes_on_is_said(paint: Paint) -> None:
    """The end of one is no end of the checks."""
    paint.does(
        fetch="job.progress(bytes_total=9)\n"
        "    for name, read in (('a', 4), ('b', 4), ('b', 9)):\n"
        "        job.progress(checking=(name, 9, read))"
    )
    events: list[dict[str, Any]] = []
    gen.pull_model("oil", workspace=str(paint.folder), progress=events.append)
    last = [one for one in events if "bytesChecked" in one][-1]
    assert last["checking"] == {"name": "a", "bytes": 9, "bytesChecked": 4}
    assert last["bytesChecked"] == 13


@pytest.mark.parametrize("done, still", [(2, None), (1, 4)], ids=["all-here", "one-to-come"])
def test_a_hash_that_ended_short_is_not_said_once_every_file_is_here(
    paint: Paint, done: int, still: int | None
) -> None:
    """An engine that stops reading a file before its size says no end of it:
    the download was said to check that file to its end, with no time left."""
    paint.does(
        fetch="job.progress(files=2, bytes_total=9)\n"
        "    job.progress(checking=('a', 9, 4))\n"
        f"    job.progress(files_done={done}, bytes_done=9)"
    )
    events: list[dict[str, Any]] = []
    gen.pull_model("oil", workspace=str(paint.folder), progress=events.append)
    last = [one for one in events if "bytesChecked" in one][-1]
    assert (last["bytesChecked"], (last.get("checking") or {}).get("bytesChecked")) == (4, still)


def test_a_download_has_no_room_to_ask_for(
    paint: Paint, capsys: pytest.CaptureFixture[str]
) -> None:
    """`job.room` is for what has the model's device. In a `fetch` it said the
    name of a class of wfpy's."""
    paint.does(fetch="job.room(100, 'a file')")
    status, said = _wfpy(capsys, "models", "pull", "oil")
    assert status == 1 and "_EnginesHost" not in said
    assert "job.room is for a function that has the model's device, and a download has none" in said


def test_a_file_that_is_fetched_again_is_held_to_its_hash_no_more(paint: Paint) -> None:
    """What was read of it was read. Its next check is counted beside it."""
    fetch = (
        "job.progress(bytes_total=9)\n    job.progress(checking=('a', 9, 4))\n"
        "    job.progress(restarted=('a', 'its part was not the file'))"
    )
    for more, last_said in (
        ("", (4, None)),
        ("\n    job.progress(checking=('a', 9, 2))", (6, 2)),
    ):
        paint.does(fetch=fetch + more)
        events: list[dict[str, Any]] = []
        gen.pull_model("oil", workspace=str(paint.folder), progress=events.append)
        last = [one for one in events if "bytesChecked" in one][-1]
        checking = (last.get("checking") or {}).get("bytesChecked")
        assert (last["bytesChecked"], checking) == last_said
        paint.weights.unlink()


def test_a_file_fetched_again_and_again_is_one_entry_with_its_last_reason(
    paint: Paint, monkeypatch: pytest.MonkeyPatch
) -> None:
    """However often an engine says it, an event stays one that is sent, and
    the download is not taken for one that stopped."""
    paint.does(
        fetch="job.progress(bytes_total=9000)\n"
        "    for n in range(9000):\n"
        "        job.progress(bytes_done=n + 1, restarted=('a.bin', f'the reason {n} ' * 9))\n"
        "    job.progress(restarted=('b.bin', 'the same'))"
    )
    events: list[dict[str, Any]] = []
    gen.pull_model("oil", workspace=str(paint.folder), progress=events.append)
    last = [one for one in events if "restarted" in one][-1]
    assert last["restarted"] == [
        {"name": "a.bin", "why": ("the reason 8999 " * 9).strip()},
        {"name": "b.bin", "why": "the same"},
    ]



def test_a_file_fetched_again_is_said_once_with_its_reason(
    paint: Paint, capsys: pytest.CaptureFixture[str]
) -> None:
    """Also one of a download that is over at once, with no figure after it."""
    paint.does(
        fetch="job.progress(bytes_total=1 << 20)\n"
        "    job.progress(restarted=('a.bin', 'its part \x1b was not the file\\'s'))\n"
        "    job.progress(bytes_done=1 << 20, restarted=('b.bin', 'the same'))"
    )
    status, said = _wfpy(capsys, "models", "pull", "oil")
    assert status == 0
    for line in ("  a.bin: its part \\x1b was not the file's", "  b.bin: the same"):
        assert said.splitlines().count(line) == 1, said
    paint.weights.unlink()
    status, said = _wfpy(capsys, "models", "pull", "oil", "--json-lines")
    assert [one["name"] for one in _lines(said)[-1]["restarted"]] == ["a.bin", "b.bin"]


@pytest.mark.parametrize(
    "fetch, code, says",
    [
        ("raise job.error('no-access', 'Its page asks you to accept its terms.')", "no-access",
         "Its page asks you to accept its terms."),
        # A load says that code of what nothing lets it download: this may.
        ("raise job.error('not-cached', 'Its page is empty.')", "download-failed",
         "Its page is empty."),
        ("raise OSError('no route')", "failed", "OSError: no route"),
        ("sys.exit(3)", "failed", "3"),
        ("os._exit(3)", "download-failed", "the engine 'paint' ended in the middle of its "
         "download (status 3), and gave no reason"),
        ("os.kill(os.getpid(), 9)", "download-failed", "of its download (signal 9), and gave"),
        ("return", "download-failed", "the model 'oil' is not here after its download: no "
         "weights in"),
    ],
    ids=["refused", "not-cached", "raised", "sys-exit", "died", "killed", "nothing"],
)  # fmt: skip
def test_a_download_that_fails_says_why(
    paint: Paint, capsys: pytest.CaptureFixture[str], fetch: str, code: str, says: str
) -> None:
    paint.does(fetch=fetch)
    status, said = _wfpy(capsys, "models", "pull", "oil", "--json-lines")
    end = _lines(said)[-1]
    assert (status, end["outcome"], end["code"]) == (1, "failed", code), end
    assert says in end["message"], end
    # Whose word it is, as a run says it: an engine's own may read as wfpy's.
    assert end["message"].count("'paint'") == 1, end
    assert end["message"].startswith(("oil: ", "the model 'oil' ")), end
    status, said = _wfpy(capsys, "models", "pull", "oil")
    assert status == 1 and says in said and "Traceback" not in said
    with pytest.raises(ModelHostError) as err:
        paint.project.run("oil", allow_model_download=True)
    assert says in str(err.value) and "allow-model-download" not in str(err.value)


def test_an_engine_that_cannot_tell_is_asked_to_download_and_says_so_after(
    paint: Paint, capsys: pytest.CaptureFixture[str]
) -> None:
    paint.does(look="said = {'unknown': 'its hub keeps the list'}", fetch="return")
    status, said = _wfpy(capsys, "models", "pull", "oil")
    assert status == 1 and [x["function"] for x in paint.asked()] == ["look", "fetch", "look"]
    assert "its engine cannot tell whether the model 'oil' is here: its hub keeps the list" in said


@pytest.mark.parametrize("key", ["revision", "variant"])
def test_a_pull_of_a_revision_or_a_variant_is_for_an_engine_that_takes_one(
    paint: Paint, capsys: pytest.CaptureFixture[str], key: str
) -> None:
    paint.project.tables(f'{key} = "v1"\n')
    assert _wfpy(capsys, "models", "pull", "oil", f"--{key}", "v2")[0] == 0
    assert {x["table"][key] for x in paint.asked("look", "fetch")} == {"v2"}
    _wfpy(capsys, "models", "pull", "oil", "--discard", f"--{key}", "v2")
    assert {x["table"][key] for x in paint.asked("discard")} == {"v2"}
    paint.project.tables()
    file = paint.engine / "engine.toml"
    file.write_text(file.read_text().replace(f"{key} = {{}}\n", ""))
    status, said = _wfpy(capsys, "models", "pull", "oil", f"--{key}", "v2")
    assert status == 1 and f"the engine 'paint' takes no {key}" in said
    assert not paint.asked()


@pytest.mark.parametrize("by", ["needed", "run", "firing"])
@pytest.mark.parametrize("option", ["revision", "variant"])
def test_the_pull_that_is_printed_fetches_what_the_agent_asks(
    paint: Paint, capsys: pytest.CaptureFixture[str], option: str, by: str
) -> None:
    """An agent's own revision or variant, which the table does not say, makes
    another model: the command without it fetched the table's, and the run was
    refused again with the same command, for ever."""
    code = paint.engine / "engine.py"
    one = code.read_text()
    its_file = f'"weights" + str(asked["table"].get("{option}") or "")'
    assert one.count('"weights" if') == 1
    code.write_text(one.replace('"weights" if', f"{its_file} if"))
    paint.project.agents(oil={option: "v2"})
    if by == "needed":
        [row] = _needed(capsys)[1]["needed"]
        pull = row["pull"]
    elif by == "run":
        with pytest.raises(ModelsMissing) as refused:
            paint.project.run("oil")
        line = re.search(r"wfpy models pull .*", str(refused.value))
        assert line is not None
        pull = shlex.split(line[0])
    else:
        with pytest.raises(ModelHostError) as err:
            paint.project.run("oil", allow_missing_models=True)
        pull = fields_of(err.value)["pull"]
        assert f"wfpy models pull oil --{option} v2\n" in str(err.value)
    assert pull[3:6] == ["oil", f"--{option}", "v2"]
    status, said = _wfpy(capsys, *pull[1:])
    assert status == 0, said
    assert _needed(capsys)[1]["needed"][0]["state"] == "ready"
    paint.project.run("oil")
    # A table that says it has no need of it in the command.
    (paint.home / "weightsv2").unlink()
    paint.project.tables(f'{option} = "v2"\n')
    assert f"--{option}" not in _needed(capsys)[1]["needed"][0]["pull"]


@pytest.mark.parametrize("by", ["pull", "run"])
def test_a_downloads_line_names_the_revision_that_is_fetched(
    paint: Paint, capsys: pytest.CaptureFixture[str], by: str
) -> None:
    """The one of the command line or of the agent, and not the table's."""
    if by == "pull":
        paint.project.tables('revision = "v1"\n')
        status, said = _wfpy(capsys, "models", "pull", "oil", "--revision", "v2")
        assert status == 0, said
    else:
        paint.project.agents(oil={"revision": "v2"})
        paint.project.run("oil", allow_model_download=True)
        said = capsys.readouterr().out
    assert [line[line.index("downloading ") :] for line in said.splitlines()
            if "downloading " in line] == [
        f"downloading {'model ' if by == 'run' else ''}oil (oil@v2) into {paint.home}"
    ]  # fmt: skip


def test_an_engine_that_downloads_nothing_says_how_to_get_its_files(
    paint: Paint, capsys: pytest.CaptureFixture[str]
) -> None:
    paint.answers('["look"]')
    status, said = _wfpy(capsys, "models", "pull", "oil")
    assert (
        status == 1
        and f"the model 'oil' is not on this machine: no weights in {paint.home}" in said
    )
    assert "wfpy cannot download it: the engine 'paint' keeps its own files." in said
    assert [x["function"] for x in paint.asked()] == ["look"]
    paint.weights.write_bytes(b"w")
    assert _wfpy(capsys, "models", "pull", "oil")[0] == 0


# ── Its unfinished files, however a download ends ───────────────────────


@contextlib.contextmanager
def _holding(paint: Paint, *argv: str) -> Iterator[tuple[subprocess.Popen[str], int, int]]:
    """A command whose download is held with its two unfinished files open,
    beside one of the same pattern that no download has open: the process,
    its host's pid and the download's."""
    (paint.home / "another.part").write_bytes(b"x")
    proc = paint.start(*argv)
    pids = [proc.pid]
    try:
        until(lambda: proc.poll() is not None or (paint.home / "holding").exists())
        assert proc.poll() is None, proc.communicate()
        host = _processes(proc.pid)[""]
        download = _processes(host)[host_program.DOWNLOAD_ARG]
        pids += [host, *_processes(host).values()]
        yield proc, host, download
        until(lambda: not any(_alive(pid) for pid in pids[1:]))
    finally:
        for pid in pids:
            with contextlib.suppress(OSError):
                os.kill(pid, signal.SIGKILL)
        proc.wait(60)
        for stream in (proc.stdout, proc.stderr):
            assert stream is not None
            stream.close()


@contextlib.contextmanager
def _kept_hosts() -> Iterator[None]:
    """The hosts of the runs in it, and their models, stay to its end."""
    client.REGISTRY.run_started()
    try:
        yield
    finally:
        client.REGISTRY.run_finished()


def _left(paint: Paint) -> list[str]:
    return sorted(p.name for p in paint.home.iterdir() if p.suffix in (".part", ".half"))


#: Who says where the unfinished files are: the look, or the fetch itself.
_BY_FETCH = "job.partials(HOME, remove='*.part', keep='*.half')\n    " + _HELD
_SAID_BY = pytest.mark.parametrize(
    "said_by", [(_PARTIALS, _HELD), ("pass", _BY_FETCH)], ids=["by-the-look", "by-the-fetch"]
)


@_LINUX
@_SAID_BY
def test_a_ctrl_c_of_a_pull_removes_and_keeps_what_the_engine_says(
    paint: Paint, capsys: pytest.CaptureFixture[str], said_by: tuple[str, str]
) -> None:
    paint.does(*said_by)
    with _holding(paint, "models", "pull", "oil") as (proc, _, _):
        assert len(paint.scratch()) == 1
        proc.send_signal(signal.SIGINT)
        _, err = proc.communicate(timeout=60)
        assert proc.returncode == -signal.SIGINT
    said = "4 KB of 1 file is kept, and a later pull goes on from it"
    assert err == f"interrupted: the download was stopped. {said}\n"
    assert _left(paint) == ["a.half", "another.part"]


@_LINUX
@_SAID_BY
@pytest.mark.parametrize("killed", ["wfpy", "host", "wfpy-and-host"])
def test_a_download_whose_processes_are_killed_leaves_what_the_engine_keeps(
    paint: Paint, said_by: tuple[str, str], killed: str
) -> None:
    """The host of a wfpy that is gone ends its download, a download whose
    host is gone too ends by its own watch, and wfpy ends the group of a host
    that died. None leaves a folder of ``job.scratch``."""
    paint.does(*said_by)
    with _holding(paint, "models", "pull", "oil") as (proc, host, _):
        if killed == "wfpy-and-host":
            os.kill(host, signal.SIGSTOP)  # so that it cannot end the download itself
        if killed.startswith("wfpy"):
            proc.kill()
            proc.wait(60)
        if killed.endswith("host"):
            os.kill(host, signal.SIGKILL)
        if killed == "host":
            _, said = proc.communicate(timeout=60)
            assert proc.returncode == 1 and said.startswith("Error: model host 'default'"), said
    assert _left(paint) == ["a.half", "another.part"]


#: Four threads that write unfinished files of two places, and close each: in
#: all, their names are longer than what a pipe holds. And one in each that a
#: library in C has open, which no audit of Python's sees.
_MANY = """import ctypes, itertools, threading
    more = HOME + "/more"; os.mkdir(more)
    job.partials(HOME, remove="*.part", keep="*.half"); job.partials(more, remove="*.tmp")
    for name in (HOME + "/held.part", more + "/held.tmp"):
        assert ctypes.CDLL(None).open(os.fsencode(name), os.O_CREAT | os.O_WRONLY, 0o600) > 0
    def writes(k):
        for n in itertools.count():
            one = f"{k}-{n % 100}-{'long' * 50}"
            for name in (f"{HOME}/{one}.part", f"{more}/{one}.tmp"):
                with open(name, "wb") as part:
                    part.write(b"x")
    for k in range(4):
        threading.Thread(target=writes, args=(k,), daemon=True).start()
    """


@_LINUX
@pytest.mark.parametrize("killed", ["wfpy", "wfpy-and-host", "nothing"])
def test_what_a_download_had_closed_goes_whoever_ends_it(paint: Paint, killed: str) -> None:
    """The host, or the process a download whose host is gone starts to end it,
    which hears of each file as the host did: of those that its threads open
    until it is stopped too. The folder it worked in goes after it."""
    paint.does("pass", _MANY + _HELD)
    with _holding(paint, "models", "pull", "oil") as (proc, host, _):
        until(lambda: len(os.listdir(paint.home / "more")) == 401)
        if killed == "nothing":
            proc.send_signal(signal.SIGINT)
        else:
            if killed == "wfpy-and-host":
                os.kill(host, signal.SIGSTOP)
            proc.kill()
        proc.wait(60)
        if killed == "wfpy-and-host":
            os.kill(host, signal.SIGKILL)
    # What ends it from outside is no process of the host's list, and removes
    # them once the download is gone.
    until(lambda: _left(paint) == ["a.half", "another.part"])
    until(lambda: os.listdir(paint.home / "more") == [])


@_LINUX
@_SAID_BY
def test_the_end_of_a_hosts_group_by_wfpy_removes_what_the_engine_says(
    paint: Paint, started: list[Any], said_by: tuple[str, str]
) -> None:
    """A host that does not end in time: wfpy stops its group, reads what the
    download holds open, kills it, and removes the folder it worked in."""
    paint.does(*said_by)
    ended: list[BaseException] = []

    def pull() -> None:
        try:
            gen.pull_model("oil", workspace=str(paint.folder), progress=lambda event: None)
        except Exception as exc:  # noqa: BLE001 - what the test looks at
            ended.append(exc)

    thread = threading.Thread(target=pull)
    thread.start()
    until(lambda: ended or (paint.home / "holding").exists())
    (paint.home / "another.part").write_bytes(b"x")
    (host,) = started
    assert host._download_caches == {(str(paint.home), "*.part")}
    host.kill()
    thread.join(60)
    assert isinstance(ended[0], ModelHostDied)
    assert _left(paint) == ["a.half", "another.part"]


#: How a download of an engine's fails, by itself.
_FAILS = {
    "raised": "raise OSError('no route')",
    "refused": "raise job.error('download-failed', 'no route')",
    "sys-exit": "sys.exit(3)",
    "exit": "os._exit(3)",
    "crash": "os.kill(os.getpid(), signal.SIGSEGV)",
}
#: Its unfinished files, by the four ways that Python opens one to write it, and
#: another's, which it reads.
_OPENS = """import signal, tempfile
    from pathlib import Path
    [other.read_bytes() for other in Path(HOME).glob("another.*")]
    half = open(HOME + "/a.half", "wb"); half.write(b"h" * 4096); half.flush()
    with open(HOME + "/a.part", "wb") as part:
        part.write(b"p" * 100)
    os.close(os.open(HOME + "/b.part", os.O_CREAT | os.O_RDWR))
    os.close(tempfile.mkstemp(suffix=".part", dir=HOME)[0])
    os.makedirs(HOME + "/sub", exist_ok=True)
    Path(HOME, "sub", "c.part").write_bytes(b"c"); still = open(HOME + "/d.part", "ab")
    """


@_LINUX
@pytest.mark.parametrize("fails", _FAILS)
@pytest.mark.parametrize("by_fetch", [False, True], ids=["by-the-look", "by-the-fetch"])
@pytest.mark.parametrize("by", ["pull", "run"])
def test_a_download_that_fails_leaves_what_the_engine_keeps_alone(
    paint: Paint, capsys: pytest.CaptureFixture[str], fails: str, by_fetch: bool, by: str
) -> None:
    """Whether it had closed them or not, and whatever is left of its process.
    What it did not write is not its to remove, whatever its name."""
    (paint.home / "another.part").write_bytes(b"x")
    says = "job.partials(HOME, remove='*.part', keep='*.half')\n    " if by_fetch else ""
    paint.does("pass" if by_fetch else _PARTIALS, says + _OPENS + _FAILS[fails])
    for _ in range(2):
        if by == "pull":
            status, said = _wfpy(capsys, "models", "pull", "oil")
            assert status == 1
        else:
            with pytest.raises(ModelHostError) as err:
                paint.project.run("oil", allow_model_download=True)
            said = str(err.value)
        assert _left(paint) == ["a.half", "another.part"] and not any(paint.home.glob("sub/*"))
        assert "unfinished file" not in said, said


@_LINUX
def test_an_unfinished_file_that_another_download_has_open_stays(
    paint: Paint, capsys: pytest.CaptureFixture[str]
) -> None:
    """Two downloads of one model write a file of one name: the one that fails
    leaves it to the one that goes on."""
    paint.does(fetch=_OPENS + _FAILS["raised"])
    with open(paint.home / "a.part", "wb"):
        status, said = _wfpy(capsys, "models", "pull", "oil")
        assert status == 1 and _left(paint) == ["a.half", "a.part"]
    assert "unfinished file" not in said


@_LINUX
@pytest.mark.parametrize("by", ["pull", "run"])
def test_an_unfinished_file_that_wfpy_cannot_remove_is_said_once(
    paint: Paint, capsys: pytest.CaptureFixture[str], by: str
) -> None:
    """One in a folder that takes no change, and one that a program wrote."""
    locked = paint.home / "locked"
    fetch = f"""import subprocess
    os.mkdir({str(locked)!r}); open({str(locked / "a.part")!r}, "w").close()
    os.chmod({str(locked)!r}, 0o500)
    subprocess.run(["sh", "-c", "echo x > b.part"], cwd=HOME)
    raise job.error("download-failed", "The server went away.")"""
    paint.does(fetch=fetch)
    (paint.home / "another.part").write_bytes(b"x")
    until(lambda: time.time() - (paint.home / "another.part").stat().st_ctime > 0.05)
    left = f"{paint.home / 'b.part'}, {locked / 'a.part'}"
    line = f"The download left unfinished files that wfpy did not remove: {left}"
    try:
        if by == "pull":
            status, said = _wfpy(capsys, "models", "pull", "oil")
            assert status == 1
        else:
            with pytest.raises(ModelHostError) as err:
                paint.project.run("oil", allow_model_download=True)
            fields = fields_of(err.value)
            assert (fields["reason"], fields["detail"]) == ("The server went away.", line)
            said = str(err.value)
        assert said.count(line) == said.count("b.part") == 1, said
    finally:
        locked.chmod(0o700)


@_LINUX
def test_a_secret_in_the_name_of_the_temporary_folder_leaves_nothing_there(
    paint: Paint, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A host killed outright removes nothing. wfpy does, by the folder the
    host said it works in, which is a path and no text."""
    monkeypatch.setenv("SESSION_KEY", paint.base.name)
    paint.does(fetch=_HELD)
    with _holding(paint, "models", "pull", "oil") as (proc, host, _):
        assert len(paint.scratch()) == 1
        os.kill(host, signal.SIGKILL)
        _, err = proc.communicate(timeout=60)
        assert proc.returncode == 1 and err.startswith("Error: model host 'default'"), err
    assert not paint.scratch()


#: Two files that a library in C writes, which no audit of Python's sees, one
#: with a line break in its name: closed, or open until its process ends.
_IN_C = r"""import ctypes
    libc = ctypes.CDLL(None); libc.fopen.restype = ctypes.c_void_p
    for name in (b"/c.part", b"/d\n.part"):
        opened = libc.fopen(os.fsencode(HOME) + name, b"w")
        libc.fputs(b"x", ctypes.c_void_p(opened)); libc.fflush(ctypes.c_void_p(opened))
        if %r: libc.fclose(ctypes.c_void_p(opened))
    """


def _left_line(paint: Paint) -> str:
    names = f"{paint.home}/c.part, {paint.home}/d\\n.part"
    return f"The download left unfinished files that wfpy did not remove: {names}"


@_LINUX
@pytest.mark.parametrize("by", ["pull", "json", "run"])
def test_a_download_that_a_ctrl_c_stops_says_what_it_left(paint: Paint, by: str) -> None:
    """On stderr, before the command's own last line: nobody waits for the end
    of a download that was interrupted, and it is said all the same, once."""
    paint.does(fetch=_IN_C % True + _HELD)
    argv = ["models", "pull", "oil", *["--json-lines"] * (by == "json")]
    if by == "run":
        argv = ["run", "flow.py", "-i", "Inoil=a red kite", "--allow-model-download"]
    with _holding(paint, *argv) as (proc, _, _):
        proc.send_signal(signal.SIGINT)
        out, err = proc.communicate(timeout=60)
        assert proc.returncode == -signal.SIGINT, out + err
    lines = err.splitlines()
    assert lines.count(f"wfpy: {_left_line(paint)}") == (out + err).count("c.part") == 1, out + err
    if by == "pull":
        assert lines[-1].startswith("interrupted: the download was stopped."), err
    if by == "json":
        assert _lines(out)[-1]["outcome"] == "stopped"


@_LINUX
@pytest.mark.parametrize(
    "raised_in", ["another thread", "the thread that waits", "that thread, of no run"]
)
def test_what_a_stopped_download_left_is_said_before_its_request_is_dropped(
    paint: Paint,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    raised_in: str,
) -> None:
    """It may be heard while the request that was interrupted is still there:
    here always, since the request is dropped once it has been heard."""
    drop, waited, pull = client._drop, client._loaded_or_past, client.pull
    raises = raised_in != "another thread"

    def dropped(host: ModelHost, rid: int, generations: Any) -> None:
        assert not (paint.home / "holding").exists() or host.wait_for_event("left")
        drop(host, rid, generations)

    def interrupted(host: ModelHost, rid: int, *args: Any, **kwargs: Any) -> Any:
        if raises:
            until((paint.home / "holding").exists)
            raise KeyboardInterrupt
        return waited(host, rid, *args, **kwargs)

    def from_outside() -> None:
        until((paint.home / "holding").exists)
        [host] = client.REGISTRY.hosts()
        for rid in list(host._pending):
            host.interrupt(rid)

    def of_no_run(*args: Any, generations: Any, **kwargs: Any) -> Any:
        return pull(*args, **kwargs)

    if raised_in.endswith("of no run"):
        monkeypatch.setattr(client, "pull", of_no_run)
    monkeypatch.setattr(client, "_drop", dropped)
    monkeypatch.setattr(client, "_loaded_or_past", interrupted)
    paint.does(fetch=_IN_C % True + _HELD)
    thread = threading.Thread(target=from_outside)
    if not raises:
        thread.start()
    try:
        with pytest.raises(BaseException) as err:
            gen.pull_model("oil", workspace=str(paint.folder))
    finally:
        if not raises:
            thread.join(60)
    assert isinstance(err.value, KeyboardInterrupt if raises else client.ModelHostInterrupted)
    said = capsys.readouterr()
    assert said.err.splitlines().count(f"wfpy: {_left_line(paint)}") == 1, said


@pytest.mark.parametrize("last", ["its own", "its cache", "what it keeps"])
def test_a_file_beside_a_downloads_own_folder_is_not_what_it_left(
    tmp_path: Path, last: str
) -> None:
    """A look says the whole cache of a hub, where every program of the person
    writes, and the fetch the model's own folder in it, and a file to keep."""
    ours, theirs = tmp_path / "ours" / "blobs" / "a.part", tmp_path / "theirs" / "b.part"
    for file in (ours, theirs):
        file.parent.mkdir(parents=True)
        file.touch()
    at = {
        "its cache": host_program.PartialFiles(str(tmp_path), "*.part"),
        "its own": host_program.PartialFiles(str(tmp_path / "ours"), "*.part"),
        "what it keeps": host_program.PartialFiles(str(ours.parent), ""),
    }
    places = [place for name, place in at.items() if name != last] + [at[last]]
    said = {"left": [str(ours)], "leftCount": 1}
    assert host_program._left_by_a_download(places, 0.0) == said
    # One place, said twice, or two beside each other: each file there.
    both = {"left": [str(ours), str(theirs)], "leftCount": 2}
    assert host_program._left_by_a_download([at["its cache"]] * 2, 0.0) == both
    beside = [at["its own"], host_program.PartialFiles(str(theirs.parent), "*.part")]
    assert host_program._left_by_a_download(beside, 0.0) == both


@_LINUX
@pytest.mark.parametrize("by", ["pull", "run"])
def test_a_download_that_is_stopped_for_its_silence_says_what_it_left(
    paint: Paint, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch, by: str
) -> None:
    """In the message of its failure, as one that failed by itself does."""
    monkeypatch.setattr(connectors, "DOWNLOAD_STALL_MIN_S", 0.1)
    paint.does(fetch=_IN_C % True + _HELD)
    paint.allows("[hosts.default]", "download_stall_s = 2", "cancel_grace_s = 10")
    if by == "pull":
        status, said = _wfpy(capsys, "models", "pull", "oil")
        assert status == 1 and said.rstrip().endswith(f"\n  {_left_line(paint)}"), said
    else:
        with pytest.raises(ModelHostTimeout) as err:
            paint.project.run("oil", allow_model_download=True)
        assert f"\n  {_left_line(paint)}\n" in str(err.value)
        fields = fields_of(err.value)
        assert fields["detail"] == _left_line(paint) and "c.part" not in fields["reason"]
        said = str(err.value) + capsys.readouterr().err
    assert said.count("c.part") == 1, said


@_LINUX
@pytest.mark.parametrize("closed", [True, False], ids=["closed", "open"])
@pytest.mark.parametrize("by", ["pull", "json", "run"])
def test_a_download_that_ends_well_says_what_it_left(
    paint: Paint, capsys: pytest.CaptureFixture[str], by: str, closed: bool
) -> None:
    paint.does(fetch=_IN_C % closed)
    if by == "run":
        paint.project.run("oil", allow_model_download=True)
        said = capsys.readouterr().out
        assert re.search(rf"\n\[wfpy\]\[agent\] \w+: {re.escape(_left_line(paint))}\n", said), said
    else:
        status, said = _wfpy(capsys, "models", "pull", "oil", *["--json-lines"] * (by == "json"))
        assert status == 0, said
    if by == "json":
        end = _lines(said)[-1]
        assert end["outcome"] == "done" and end["leftCount"] == 2
        assert _left_line(paint).endswith(f": {', '.join(end['left'])}")
    elif by == "pull":
        assert f"\n  {_left_line(paint)}\noil: downloaded" in said, said
    assert by == "json" or said.count("c.part") == 1, said
    # The next one has nothing to say of them: they are not its own.
    paint.weights.unlink()
    until(lambda: time.time() - (paint.home / "c.part").stat().st_ctime > 0.05)
    paint.does()
    status, said = _wfpy(capsys, "models", "pull", "oil")
    assert status == 0 and "c.part" not in said, said


@pytest.mark.parametrize("many", ["folders", "files", "others", "past the end's deadline"])
def test_a_folder_of_many_files_does_not_hold_the_end_of_a_download(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, many: str
) -> None:
    """What it left is looked for within a bound: the folder is the engine's
    word, and may hold everything the person has."""
    (tmp_path / "a.part").touch()
    # Each look at the clock is a millisecond of it, whatever the machine does.
    clock = itertools.count(0.0, 0.001)
    monkeypatch.setattr(host_program, "time", SimpleNamespace(monotonic=lambda: next(clock)))

    def on(name: str) -> Iterator[str]:
        yield from itertools.repeat(name, 100_000)
        raise AssertionError("it read on")

    def endless(folder: str) -> Iterator[tuple[str, list[str], Iterable[str]]]:
        yield folder, [], on("a.part") if many == "files" else ["a.part"]
        if many != "files":
            for name in on("b.txt" if many == "others" else "a.part"):
                yield folder, [], [name]

    monkeypatch.setattr(host_program.os, "walk", endless)
    late = many.startswith("past")
    monkeypatch.setattr(host_program, "LEFT_LOOK_S", 600.0 if late else 0.1)
    places = [host_program.PartialFiles(str(tmp_path), "*.part")]
    by = [0.1] if late else []
    left = host_program._left_by_a_download(places, 0.0, *by)
    assert left == {"left": [str(tmp_path / "a.part")], "leftCount": 1}


def test_an_unfinished_file_that_is_gone_since_was_not_left(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A program that goes on may have made another of it in between."""
    gone, stays = tmp_path / "a.part", tmp_path / "b.part"
    gone.touch()
    stays.touch()

    def read(files: Any) -> set[Any]:
        gone.unlink()
        return set()

    monkeypatch.setattr(host_program, "_held_open", read)
    places = [host_program.PartialFiles(str(tmp_path), "*.part")]
    left = host_program._left_by_a_download(places, 0.0)
    assert left == {"left": [str(stays)], "leftCount": 1}


@_LINUX
@pytest.mark.parametrize("by", ["pull", "run"])
def test_a_download_whose_model_died_says_what_it_left(
    paint: Paint, capsys: pytest.CaptureFixture[str], by: str
) -> None:
    """The process of the model that asked for it ends: the host stops the
    download, and the failure says it as every other does."""
    paint.does(fetch=_IN_C % True + _HELD)

    def killed() -> None:
        until((paint.home / "holding").exists)
        [host] = client.REGISTRY.hosts()
        os.kill(_processes(host.pid)[host_program.WORKER_ARG], signal.SIGKILL)

    thread = threading.Thread(target=killed)
    thread.start()
    try:
        if by == "pull":
            status, said = _wfpy(capsys, "models", "pull", "oil")
            assert status == 1
        else:
            with pytest.raises(ModelHostError) as err:
                paint.project.run("oil", allow_model_download=True)
            said = str(err.value)
    finally:
        thread.join(60)
    assert said.count(f"\n  {_left_line(paint)}") == said.count("c.part") == 1, said


#: It always holds one unfinished file, and it is soon another.
_PROGRAM = """import subprocess, sys
    program = subprocess.Popen([sys.executable, "-c", '''if True:
        import itertools, os, time
        last = open("p.part", "wb")
        for number in itertools.count():
            held = open(str(number) + ".part", "wb")
            os.unlink(last.name); last.close(); last = held
            time.sleep(0.001)
    '''], cwd=HOME, start_new_session=%s)
    with open(HOME + "/program", "w") as fp: fp.write(str(program.pid))
    """


@_LINUX
@pytest.mark.parametrize("session", [False, True], ids=["in-the-group", "in-its-own"])
@pytest.mark.parametrize("killed", ["wfpy", "wfpy-held", "wfpy-and-host", "stopped"])
def test_a_program_that_a_fetch_started_ends_with_the_host(
    paint: Paint, killed: str, session: bool
) -> None:
    """With the unfinished files that it holds, whoever is there to end the
    download, and in a group of its own too. A host whose stdin a fork of wfpy
    still holds ends by its watch of wfpy."""
    paint.does(fetch=_PROGRAM % session + _HELD)
    program = 0
    try:
        with _holding(paint, "models", "pull", "oil") as (proc, host, _):
            program = int((paint.home / "program").read_text())
            assert _alive(program)
            stdin = f"/proc/{host}/fd/0" if killed == "wfpy-held" else os.devnull
            if killed == "wfpy-and-host":
                os.kill(host, signal.SIGSTOP)
            with open(stdin, "wb"):
                if killed == "stopped":
                    proc.send_signal(signal.SIGINT)
                else:
                    proc.kill()
                proc.wait(60)
                if killed == "wfpy-held":
                    until(lambda: not _alive(program))
            if killed == "wfpy-and-host":
                os.kill(host, signal.SIGKILL)
            until(lambda: not _alive(program))
        assert _left(paint) == ["a.half", "another.part"]
    finally:
        if program and _alive(program):
            os.kill(program, signal.SIGKILL)


#: It starts its program again each time that it ends, as one does for a server
#: that went. Each holds an unfinished file open.
_AGAIN = """import subprocess, threading
    def again():
        while True:
            argv = ["sh", "-c", "exec 3> $$.part; sleep 600"]
            subprocess.run(argv, cwd=HOME, start_new_session=%s)
    threading.Thread(target=again, daemon=True).start()
    while not [n for n in os.listdir(HOME) if n[0].isdigit()]: time.sleep(0.01)
    """


@_LINUX
@pytest.mark.parametrize("session", [False, True], ids=["in-the-group", "in-its-own"])
@pytest.mark.parametrize("killed", ["wfpy", "wfpy-and-host", "stopped"])
def test_a_program_that_a_fetch_starts_again_ends_with_the_download(
    paint: Paint, killed: str, session: bool
) -> None:
    """It is looked for once the download is stopped, and can start no more."""
    paint.does(fetch=_AGAIN % session + _HELD)

    def programs() -> list[int]:
        found = []
        for pid in filter(str.isdigit, os.listdir("/proc")):
            with contextlib.suppress(OSError):
                if os.readlink(f"/proc/{pid}/cwd") == str(paint.home) and _alive(int(pid)):
                    found.append(int(pid))
        return found

    try:
        with _holding(paint, "models", "pull", "oil") as (proc, host, _):
            assert len(programs()) == 2  # the shell and what it started
            if killed == "wfpy-and-host":
                os.kill(host, signal.SIGSTOP)
            proc.send_signal(signal.SIGINT if killed == "stopped" else signal.SIGKILL)
            proc.wait(60)
            if killed == "wfpy-and-host":
                os.kill(host, signal.SIGKILL)
        until(lambda: not programs())
        until(lambda: _left(paint) == ["a.half", "another.part"])
    finally:
        for pid in programs():
            os.kill(pid, signal.SIGKILL)


@_LINUX
def test_a_program_that_another_started_before_its_stop_ends_too() -> None:
    """They are looked for again once each that was found is stopped."""
    both = [subprocess.Popen(["sleep", "600"]) for _ in range(2)]
    pids = [proc.pid for proc in both]
    looks = iter([pids[:1]])
    try:
        host_program._end_programs(lambda: next(looks, pids), [], time.monotonic() + 30)
        assert [proc.wait(30) for proc in both] == [-signal.SIGKILL] * 2
    finally:
        for proc in both:
            proc.kill()
            proc.wait()


@_LINUX
@pytest.mark.parametrize("killed", ["wfpy", "wfpy-held"])
def test_a_program_that_outlived_its_fetch_ends_with_the_host(paint: Paint, killed: str) -> None:
    """No download is left to end it by, so it goes with what is left of the
    host's group: by the end of the host's stdin, and by its watch of wfpy."""
    holds = "open(HOME + '/holding', 'w').close(); _wait('go')"
    look = f"{_PARTIALS}\n    if os.path.exists(HOME + '/program'): {holds}"
    paint.does(look, _PROGRAM % False + "return")
    proc, program = paint.start("models", "pull", "oil"), 0
    try:
        until(lambda: proc.poll() is not None or (paint.home / "holding").exists())
        host, program = _processes(proc.pid)[""], int((paint.home / "program").read_text())
        assert _alive(program)
        with open(f"/proc/{host}/fd/0" if killed == "wfpy-held" else os.devnull, "wb"):
            proc.kill()
            proc.communicate(timeout=60)
            until(lambda: not _alive(program) and not _alive(host))
        assert _left(paint) == []
    finally:
        proc.kill()
        proc.communicate(timeout=60)
        if program and _alive(program):
            os.kill(program, signal.SIGKILL)


#: A host that has a line for a wfpy that is gone, as it ends, and a program of
#: an engine's in its group.
_LAST_WORD = """
import importlib.util, subprocess, sys
spec = importlib.util.spec_from_file_location("host", sys.argv[1])
host = sys.modules["host"] = importlib.util.module_from_spec(spec)
spec.loader.exec_module(host)
print(subprocess.Popen(["sleep", "600"], stderr=subprocess.DEVNULL).pid, file=sys.stderr)
host.Host.release_all = lambda self: self.send({"event": "released"})
del sys.argv[1:]
host.main()
"""


@_LINUX
def test_a_program_ends_though_the_host_had_a_word_for_a_wfpy_that_is_gone() -> None:
    """The line stays in the host's stdout, whose flush then fails."""
    reader, writer = os.pipe()
    os.close(reader)
    try:
        done = subprocess.run(
            [sys.executable, "-I", "-c", _LAST_WORD, str(host_program.__file__)],
            stdin=subprocess.DEVNULL, stdout=writer, stderr=subprocess.PIPE, text=True,
            start_new_session=True, timeout=60,
        )  # fmt: skip
    finally:
        os.close(writer)
    program = int(done.stderr.splitlines()[0])
    try:
        assert (done.returncode, done.stderr) == (0, f"{program}\n")
        until(lambda: not _alive(program))
    finally:
        if _alive(program):
            os.kill(program, signal.SIGKILL)


def test_a_fetch_that_says_a_place_waits_for_the_host() -> None:
    """It may open such a file once the host knows, and not before; with the
    host gone it goes no further."""
    said: list[dict[str, Any]] = []
    read_fd, write_fd = os.pipe()
    returned = threading.Event()
    with os.fdopen(read_fd, "rb") as asked, os.fdopen(write_fd, "wb") as host:
        fetching = host_program._Fetching(said.append, asked, [])

        def says() -> None:
            fetching.partials({"folder": "/f", "remove": "*.part"})
            returned.set()

        thread = threading.Thread(target=says, daemon=True)
        thread.start()
        until(lambda: said)
        assert said == [{"partials": {"folder": "/f", "remove": "*.part"}}]
        assert not returned.wait(0.2)
        host.write(b"{}\n")
        host.flush()
        assert returned.wait(60)
        thread.join(60)
        host.close()
        with pytest.raises(host_program.HostError, match="the model host ended"):
            fetching.partials({"folder": "/g", "remove": "*.part"})


@_LINUX
def test_what_an_engine_only_keeps_is_not_removed(paint: Paint) -> None:
    """No pattern to remove by removes nothing, whatever the download holds."""
    paint.does(look="said['partials'] = {'folder': HOME, 'keep': '*.half'}", fetch=_HELD)
    with _holding(paint, "models", "pull", "oil") as (proc, _, _):
        proc.send_signal(signal.SIGINT)
        assert "4 KB of 1 file is kept" in proc.communicate(timeout=60)[1]
    assert _left(paint) == ["a.half", "a.part", "another.part"]


@_LINUX
def test_a_file_kept_by_its_name_is_counted_alone(paint: Paint) -> None:
    """Others of that ending are of another download into the folder."""
    (paint.home / "another.half").write_bytes(b"x" * 9_000)
    named = "job.partials(HOME, remove='*.part'); job.partials(HOME, keep='a.half')\n    "
    paint.does("pass", named + _HELD)
    with _holding(paint, "models", "pull", "oil") as (proc, _, _):
        proc.send_signal(signal.SIGINT)
        assert "4 KB of 1 file is kept" in proc.communicate(timeout=60)[1]
    assert _left(paint) == ["a.half", "another.half", "another.part"]


@pytest.mark.parametrize(
    "where, says",
    [
        ("'folder': 'paint', 'remove': '*.part'", "partials must be a whole path"),
        ("'folder': HOME", "Its partials must say which files to remove, to keep, or both."),
        ("'folder': HOME, 'remove': 'a*.part'", "The remove of its partials is 'a*.part'"),
        ("'folder': HOME, 'remove': '*'", "The remove of its partials is '*'"),
        ("'folder': HOME, 'remove': '*.safetensors'", "an ending that no model file has"),
        ("'folder': HOME, 'keep': 7", "The keep of its partials is 7"),
        ("'folder': HOME, 'keep': 'x/a.part'", "'*.part', or the name of one such file."),
        ("'folder': HOME, 'keep': 'oil.safetensors'", "The keep of its partials is 'oil.safete"),
        ("'folder': HOME, 'keep': 'oil'", "The keep of its partials is 'oil'"),
        ("'folder': HOME, 'remove': 'a.part'", "The remove of its partials is 'a.part'"),
        ("'folder': HOME, 'keep': '*.a', 'remove': '*.a'", "must be two endings"),
    ],
)  # fmt: skip
@pytest.mark.parametrize("by", ["look", "fetch"])
def test_a_place_that_could_take_another_file_is_refused(
    paint: Paint, capsys: pytest.CaptureFixture[str], where: str, says: str, by: str
) -> None:
    """Neither the host nor wfpy removes by it, and nothing is fetched."""
    if by == "look":
        paint.does(look=f"said['partials'] = {{{where}}}")
    else:
        given = re.sub(r"'(\w+)': ", r"\1=", where)
        paint.does(look="pass", fetch=f"job.partials({given})")
    status, said = _wfpy(capsys, "models", "pull", "oil")
    assert status == 1 and says in said and not paint.weights.exists(), said


# ── What a stopped download left ────────────────────────────────────────

_DISCARD = """gone = [n for n in os.listdir(HOME) if n.endswith(".half")]
    size = sum(os.path.getsize(os.path.join(HOME, n)) for n in gone)
    for n in gone: os.unlink(os.path.join(HOME, n))
    return {"files": len(gone), "bytes": size}"""


def test_a_discard_is_the_engines(paint: Paint, capsys: pytest.CaptureFixture[str]) -> None:
    paint.does(discard=_DISCARD)
    for name in ("a.half", "b.half"):
        (paint.home / name).write_bytes(b"h" * (500 << 10))
    status, said = _wfpy(capsys, "models", "pull", "oil", "--discard", "--json-lines")
    end = _lines(said)[-1]
    assert (status, end["outcome"], end["partialsKept"], end["bytesKept"]) == (
        0, "discarded", 2, 1000 << 10,
    )  # fmt: skip
    assert end["engine"] == "paint"
    (asked,) = paint.asked()
    assert (asked["function"], asked["what"], asked["name"]) == ("discard", "model", "oil")
    (paint.home / "a.half").write_bytes(b"h" * (500 << 10))
    status, said = _wfpy(capsys, "models", "pull", "oil", "--discard")
    assert (status, said) == (0, "oil: removed what a stopped download left: 500 KB in 1 file\n")
    status, said = _wfpy(capsys, "models", "pull", "oil", "--discard")
    assert (status, said) == (0, "oil: no stopped download left anything: nothing to remove\n")


@pytest.mark.parametrize("answer", ["None", "{'files': 1}", "{'files': 1, 'bytes': -1}", "3"])
def test_a_discard_that_answers_otherwise_is_said(
    paint: Paint, capsys: pytest.CaptureFixture[str], answer: str
) -> None:
    paint.does(discard=f"return {answer}")
    status, said = _wfpy(capsys, "models", "pull", "oil", "--discard")
    assert status == 1 and "It must return a dict with files and bytes, two whole numbers" in said


def test_an_engine_without_a_discard_says_so(
    paint: Paint, capsys: pytest.CaptureFixture[str], started: list[Any]
) -> None:
    paint.answers('["look", "fetch"]')
    status, said = _wfpy(capsys, "models", "pull", "oil", "--discard")
    says = "the engine 'paint' cannot remove what a stopped download left."
    assert status == 1 and says in said and not started


def test_a_discard_has_a_limit(
    paint: Paint, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    from wfpy import _engine_look

    paint.does(discard="_wait('never')")
    monkeypatch.setattr(_engine_look, "DISCARD_S", 0.5)
    status, said = _wfpy(capsys, "models", "pull", "oil", "--discard")
    assert status == 1 and "the engine 'paint' took longer than 180 s to remove what" in said


def test_a_discard_that_ends_its_process_is_said_as_one(
    paint: Paint, capsys: pytest.CaptureFixture[str]
) -> None:
    paint.does(discard="os._exit(3)")
    status, said = _wfpy(capsys, "models", "pull", "oil", "--discard")
    assert status == 1 and "discard" in said and "look" not in said, said


@pytest.mark.parametrize("when", ["before", "after"])
@pytest.mark.parametrize("lora", [False, True], ids=["model", "lora"])
def test_a_look_of_a_pull_has_the_limit_of_a_look(
    paint: Paint,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    when: str,
    lora: bool,
) -> None:
    """Named as one, before the download and after it, and not as a load."""
    from wfpy import _engine_look

    if lora:
        _with_a_lora(paint)
    hangs = "" if when == "before" else "if os.path.exists(HOME + '/fetched'): "
    paint.does(f"{hangs}_wait('never')", "open(HOME + '/fetched', 'w').close(); return")
    # The one after the download: the one before it answers within the same
    # bound, the start of its process counted.
    most = 1 if when == "before" else 5
    monkeypatch.setattr(_engine_look, "LOOK_S", float(most))
    pull = ("--lora", "ink", "--model", "oil") if lora else ("oil",)
    status, said = _wfpy(capsys, "models", "pull", *pull)
    what = "LoRA 'ink'" if lora else "model 'oil'"
    says = f"the engine 'paint' did not say whether the {what} is here, and wfpy stopped it after"
    assert status == 1 and f"{says} {most} s" in said and "load_timeout_s" not in said, said
    assert (paint.home / "fetched").exists() == (when == "after")


@_LINUX
def test_a_ctrl_c_in_the_look_after_a_download_says_that_it_had_ended(paint: Paint) -> None:
    hangs = "if os.path.exists(HOME + '/holding'): open(HOME + '/looks', 'w').close(); "
    paint.does(f"{hangs}_wait('never')", "open(HOME + '/holding', 'w').close(); return")
    proc = paint.start("models", "pull", "oil")
    try:
        until(lambda: proc.poll() is not None or (paint.home / "looks").exists())
        proc.send_signal(signal.SIGINT)
        _, err = proc.communicate(timeout=60)
    finally:
        proc.kill()
        proc.wait(60)
    assert proc.returncode == -signal.SIGINT
    assert err == (
        "interrupted: the check after the download was stopped. The download itself had ended, "
        "and a later pull checks it again\n"
    )


# ── What the job gives, and to whom ─────────────────────────────────────


def test_the_calls_of_a_download_are_for_a_download(
    paint: Paint, capsys: pytest.CaptureFixture[str]
) -> None:
    for call in ("job.partials(HOME, remove='*.part')", "job.progress(bytes_done=1)"):
        paint.does(look=call)
        status, said = _wfpy(capsys, "models", "pull", "oil")
        name = call.partition("(")[0]
        assert status == 1 and f"{name} is for fetch, and this is another function" in said


def test_every_function_has_a_folder_to_work_in_that_is_gone_after_it(
    paint: Paint, capsys: pytest.CaptureFixture[str]
) -> None:
    """One folder a call, whatever process the function runs in."""
    code = (paint.engine / "engine.py").read_text()
    for function in ("load", "generate"):
        code = code.replace(
            f'    _note("{function}", {{}},',
            f'    open(job.scratch() + "/x", "w").close()\n'
            f"    beside = os.listdir(os.path.dirname(job.scratch()))\n"
            f'    _note("{function}", {{}}, scratch=job.scratch(), beside=len(beside),',
        )
    (paint.engine / "engine.py").write_text(code)
    paint.project.run("oil", allow_model_download=True)
    calls = paint.asked("fetch", "load", "generate")
    # A call's is gone as the call ends, not with its process.
    assert [x["beside"] for x in calls if "beside" in x] == [1, 1]
    asked = {x["function"]: x["scratch"] for x in calls}
    assert len(set(asked.values())) == 3 and not any(map(os.path.exists, asked.values()))
    # A process has its own place: the model's two calls share it, the
    # download's is another.
    places = {name: os.path.dirname(folder) for name, folder in asked.items()}
    assert places["load"] == places["generate"] != places["fetch"]


def test_a_computer_with_no_temporary_folder_runs_all_the_same(
    paint: Paint, capsys: pytest.CaptureFixture[str]
) -> None:
    assert host_program._scratch_of_the_host()
    with pytest.MonkeyPatch.context() as patched:
        import tempfile

        def none() -> str:
            raise FileNotFoundError("no usable temporary directory")

        patched.setattr(tempfile, "gettempdir", none)
        assert host_program._scratch_of_the_host() == ""


def test_only_a_folder_a_host_made_is_removed(tmp_path: Path) -> None:
    """wfpy removes a killed host's by the name the host gave: no other."""
    mine = tmp_path / "work"
    (mine / "1").mkdir(parents=True)
    link = tmp_path / "wfpy-scratch-0123456789abcdef"
    link.symlink_to(mine)
    for folder in (str(mine), str(link), "", "wfpy-scratch-0"):
        client._remove_scratch(folder)
    assert (mine / "1").is_dir() and link.is_symlink()
    host_program._remove_scratch(str(mine / "1"))
    assert mine.is_dir() and not (mine / "1").exists()  # only a host's own goes with it


# ── A run ───────────────────────────────────────────────────────────────


@pytest.mark.parametrize("granted", ["by-the-users-file", "by-the-run"])
def test_a_run_that_may_download_has_the_engine_do_it_before_the_load(
    paint: Paint, capfd: pytest.CaptureFixture[str], granted: str
) -> None:
    by_run = granted == "by-the-run"
    if not by_run:
        paint.allows()
        status, needed = _needed(capfd)
        (row,) = needed["needed"]
        assert (status, needed["startsRun"], needed["missing"]) == (0, True, [])
        assert row["mayDownload"] == {"allowed": True, "by": "grant", "file": str(paint.user)}
        paint.asked()
    assert paint.project.run("oil", allow_model_download=by_run)["Outoil"]
    said = capfd.readouterr()
    lines = [re.sub(r"^\[wfpy\]\[agent\] ", "", x) for x in _timeless(said.out + said.err)]
    assert f"oil: downloading model oil into {paint.home}" in lines, lines
    asked = paint.asked()
    at = [x["function"] for x in asked].index("fetch")
    assert [x["function"] for x in asked[at:]] == ["fetch", "look", "load", "generate"]
    assert asked[at + 2]["folder"] == str(paint.home)
    paint.asked()
    assert paint.project.run("oil")["Outoil"]
    assert "fetch" not in [x["function"] for x in paint.asked()]


@pytest.mark.parametrize("fetches", ["its model", "its LoRA"])
def test_a_load_does_not_count_the_download_of_another_agents(
    paint: Paint, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], fetches: str
) -> None:
    """Two agents of one model: the second waits for the first's load. Its
    ``load_timeout_s`` counted the first's download, so with wfpy's own 900 s it
    failed beside any download of more than a quarter of an hour."""
    if fetches == "its LoRA":
        _with_a_lora(paint)
    of_oil = {"loras": {"ink": 0.5}} if fetches == "its LoRA" else {}
    lora = '[loras.ink]\nmodel = "org/ink"\n' if of_oil else ""
    paint.project.tables(f'host = "easel"\n{lora}[hosts.easel]\nload_timeout_s = 2\n')
    paint.project.agents(oil=[of_oil, {}])
    paint.does(
        fetch="""open(HOME + "/holding", "w").close()
    for done in range(1, 31):
        job.progress(bytes_total=30, bytes_done=done)
        time.sleep(0.15)"""
    )
    real = client.generate

    def second(host: Any, load: Any, request: dict[str, Any], **more: Any) -> Any:
        if request["label"] == "oil2":
            until((paint.home / "holding").exists)
        return real(host, load, request, **more)

    monkeypatch.setattr(client, "generate", second)
    made = paint.project.run("oil", "oil2", allow_model_download=True)
    assert made["Outoil"] and made["Outoil2"]
    said = capsys.readouterr().out
    assert said.count(": downloading ") == said.count("oil: downloading ") > 0


def test_a_wait_for_room_after_another_agents_download_is_no_load(
    paint: Paint, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The first agent's load waits for room as soon as its download has ended.
    The second, which waits for that load, was told of the room and then of the
    end of the download: its wait counted as its load, and it failed."""
    room = "load_timeout_s = 3\nmemory_mb = 100\n"
    tar = '[models.tar]\nengine = "fake"\nhost = "easel"\nweights_mb = 80\nstep_ms = 400\n'
    paint.project.tables(f'host = "easel"\nweights_mb = 80\n{tar}[hosts.easel]\n{room}')
    paint.project.agents(tar={"steps": 20}, oil=[{}, {}])
    paint.does(
        fetch="""open(HOME + "/holding", "w").close()
    for done in range(1, 11):
        job.progress(bytes_total=10, bytes_done=done)
        time.sleep(0.15)"""
    )
    real = client.generate

    def second(host: Any, load: Any, request: dict[str, Any], **more: Any) -> Any:
        if request["label"] == "oil2":
            until((paint.home / "holding").exists)
        return real(host, load, request, **more)

    monkeypatch.setattr(client, "generate", second)
    made = paint.project.run("tar", "oil", "oil2", allow_model_download=True)
    assert made["Outoil"] and made["Outoil2"]


def test_a_run_that_may_not_download_says_the_command(
    paint: Paint, capsys: pytest.CaptureFixture[str]
) -> None:
    status, needed = _needed(capsys)
    (row,) = needed["needed"]
    pull = ["wfpy", "models", "pull", "oil", "--workspace", str(paint.folder)]
    assert (status, needed["missing"], row["pull"]) == (1, ["oil"], pull)
    assert "fix" not in row and row["state"] == "not-cached"
    with pytest.raises(ModelsMissing) as refused:
        paint.project.run("oil")
    said = str(refused.value)
    assert "wfpy models pull oil" in said and "--allow-model-download" in said
    with pytest.raises(ModelHostError) as err:
        paint.project.run("oil", allow_missing_models=True)
    fields = fields_of(err.value)
    assert (fields["code"], fields["store"], fields["pull"]) == ("not-cached", "engine", pull)
    assert "fetch" not in [x["function"] for x in paint.asked()]
    assert _wfpy(capsys, *pull[1:])[0] == 0
    assert _needed(capsys)[0] == 0


def test_a_download_that_says_nothing_is_stopped(
    paint: Paint, monkeypatch: pytest.MonkeyPatch, started: list[Any]
) -> None:
    """``download_stall_s`` counts from the last progress the engine said."""
    monkeypatch.setattr(connectors, "DOWNLOAD_STALL_MIN_S", 0.1)
    paint.does(fetch=_HELD)
    paint.allows("[hosts.default]", "download_stall_s = 2", "cancel_grace_s = 10")
    with _kept_hosts():
        with pytest.raises(ModelHostTimeout) as err:
            gen.pull_model("oil", workspace=str(paint.folder), progress=lambda event: None)
        # The host goes on, as in a run: the folder of `job.scratch` is gone.
        assert started[0].alive() and not paint.scratch()
    said = str(err.value)
    assert "the engine 'paint' reported no progress of its download for " in said
    assert "download_stall_s = 2" in said and "Hugging Face" not in said
    assert _left(paint) == ["a.half"]


# ── What a download would fetch, asked of the engine's hub ──────────────

_REMOTE = _PARTIALS + "\n    if remote: said['to_fetch'] = {'files': 2, 'bytes': 5 << 20}"


def test_the_size_of_a_download_is_asked_of_the_engine(
    paint: Paint, capsys: pytest.CaptureFixture[str]
) -> None:
    paint.does(look=_REMOTE)
    row = _needed(capsys)[1]["needed"][0]
    assert (row["filesTotal"], row["bytesTotal"]) == (None, None)
    assert [x["remote"] for x in paint.asked()] == [False]
    row = _needed(capsys, "--sizes")[1]["needed"][0]
    assert (row["filesTotal"], row["bytesTotal"], row["state"]) == (2, 5 << 20, "not-cached")
    here, remote = paint.asked()
    assert (here["remote"], remote["remote"], remote["sizes"]) == (False, True, True)
    assert "sizes" not in here
    # That look may take long, and end the process it is in: not the model's.
    assert host_program.DOWNLOAD_ARG in remote["argv"] and here["pid"] != remote["pid"]
    status, said = _wfpy(capsys, "models", "needed", "flow.py", "--sizes")
    assert "    the whole: 2 files, 5 MB" in said.splitlines(), said
    paint.does(look=_REMOTE.replace("'files': 2", "'files': 1"))
    said = _wfpy(capsys, "models", "needed", "flow.py", "--sizes")[1]
    assert "    the whole: 1 file, 5 MB" in said.splitlines(), said


def test_what_a_load_would_refuse_is_known_before_a_run_downloads(
    paint: Paint, capsys: pytest.CaptureFixture[str]
) -> None:
    refuses = "said['refusals'] = [{'reason': 'It draws no kite.', 'fix': 'Ask for a boat.'}]"
    paint.does(look=f"{_PARTIALS}\n    if remote: {refuses}")
    with pytest.raises(Exception, match="It draws no kite") as err:
        paint.project.run("oil", allow_model_download=True)
    assert "Ask for a boat." in str(err.value)
    asked = paint.asked()
    assert [(x["function"], x.get("sizes")) for x in asked] == [("look", None), ("look", False)]
    assert not paint.weights.exists()


@pytest.mark.parametrize(
    "remote", ["raise job.error('download-failed', 'no answer')", "return {'unknown': 'no answer'}"]
)
def test_a_hub_that_does_not_answer_refuses_no_run(
    paint: Paint, capsys: pytest.CaptureFixture[str], remote: str
) -> None:
    """The look is asked before the run, which downloads all the same. What
    is known is said, that it is not here, and what is not beside it."""
    paint.does(look=f"{_PARTIALS}\n    if remote: {remote}")
    (row,) = _needed(capsys, "--sizes")[1]["needed"]
    assert row["state"] == "not-cached" and row["refusedUnread"].endswith("no answer")
    paint.asked()
    assert paint.project.run("oil", allow_model_download=True)["Outoil"]
    assert [x["remote"] for x in paint.asked("look")][:2] == [False, True]


def test_a_hub_that_hangs_leaves_what_is_known(
    paint: Paint, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The model is not here, by the look on this machine: a run is refused as
    it is with no question to the hub, and that question had no answer."""
    from wfpy import _engine_look

    paint.does(look=f"{_PARTIALS}\n    if remote: _wait('never')")
    # The look on this machine answers within it, the start of both processes counted.
    monkeypatch.setattr(_engine_look, "LOOK_S", 5.0)
    status, needed = _needed(capsys, "--sizes")
    (row,) = needed["needed"]
    assert (status, row["state"], needed["missing"]) == (1, "not-cached", ["oil"])
    assert row["reason"] == f"no weights in {paint.home}"
    assert row["refusedUnread"] == (
        "the engine 'paint' had no answer from its hub about the model 'oil', and wfpy stopped "
        "it after 5 s"
    )
    assert [x["remote"] for x in paint.asked()] == [False, True]


def test_a_remote_look_that_says_here_does_not_make_it_so(
    paint: Paint, capsys: pytest.CaptureFixture[str]
) -> None:
    """The look on this machine found nothing: that is the answer."""
    paint.does(look=f"{_PARTIALS}\n    if remote: return {{'folder': HOME}}")
    status, needed = _needed(capsys, "--sizes")
    (row,) = needed["needed"]
    assert (status, row["state"]) == (1, "not-cached") and "no weights in" in row["reason"]


def test_what_a_pull_found_is_noted(paint: Paint, capsys: pytest.CaptureFixture[str]) -> None:
    """``models list --check`` after a pull is given the folder, and asks only
    what a load refuses, which no pull asks; after that it asks nobody."""
    assert _wfpy(capsys, "models", "pull", "oil")[0] == 0
    assert [x["folder"] for x in paint.asked("look")] == [None, None]
    assert _checked(capsys)[1]["oil"]["state"] == "ready"
    assert [(x["function"], x["folder"]) for x in paint.asked()] == [("look", str(paint.home))]
    assert _checked(capsys)[1]["oil"]["state"] == "ready" and not paint.asked()


@pytest.mark.parametrize("by", ["run", "pull"])
@pytest.mark.parametrize("fetch", ["raise job.error('download-failed', 'no answer')", "return"])
def test_a_download_that_leaves_nothing_ends_the_note(
    paint: Paint, capsys: pytest.CaptureFixture[str], fetch: str, by: str
) -> None:
    """A file is gone that the look reads and did not name: the note holds,
    and what the look then says is what a check says next."""
    paint.does(fetch=fetch)
    engine = paint.engine / "engine.py"
    here = "if os.path.exists(file)"
    engine.write_text(
        engine.read_text().replace(f"{here}:", f"{here} and not os.path.exists(HOME + '/gone'):")
    )
    paint.weights.write_bytes(b"w")
    paint.allows()
    assert _needed(capsys)[0] == 0 and len(paint.project.notes()) == 1
    (paint.home / "gone").touch()
    assert _needed(capsys)[1]["needed"][0]["state"] == "ready"  # by the note
    if by == "run":
        with pytest.raises(ModelHostError) as err:
            paint.project.run("oil")
        assert fields_of(err.value)["code"] == "download-failed"
    else:
        assert _wfpy(capsys, "models", "pull", "oil")[0] == 1
    assert _needed(capsys)[1]["needed"][0]["state"] == "not-cached"


def test_a_folder_that_lacks_a_file_is_no_download(paint: Paint) -> None:
    """The engine downloads models, and this one is the person's folder."""
    folder = paint.folder / "mine"
    folder.mkdir()
    paint.project.tables(f'model = "{folder}"\n')
    with pytest.raises(ModelHostError) as err:
        paint.project.run("oil", allow_missing_models=True, allow_model_download=True)
    said = str(err.value)
    fix = "  Put what is missing in mine, or give [models.oil] another folder."
    assert said.splitlines()[1] == fix, said
    assert "models pull" not in said and "fetch" not in [x["function"] for x in paint.asked()]


# ── Its LoRAs ───────────────────────────────────────────────────────────


def _with_a_lora(paint: Paint) -> None:
    paint.weights.write_bytes(b"w")
    paint.project.tables('[loras.ink]\nmodel = "org/ink"\nweight_name = "ink.safetensors"\n')
    paint.project.agents(oil={"loras": {"ink": 0.5}})


def test_a_run_has_the_engine_download_a_lora_too(
    paint: Paint, capsys: pytest.CaptureFixture[str]
) -> None:
    """Its file is given to the load and to each generation, with its weight."""
    _with_a_lora(paint)
    status, needed = _needed(capsys)
    rows = {row["name"]: row for row in needed["needed"]}
    argv = ["wfpy", "models", "pull", "--lora", "ink", "--model", "oil"]
    argv += ["--workspace", str(paint.folder)]
    assert (status, needed["missing"], rows["ink"]["pull"]) == (1, ["ink"], argv)
    paint.asked()
    assert paint.project.run("oil", allow_model_download=True)["Outoil"]
    asked = paint.asked()
    (fetch,) = [x for x in asked if x["function"] == "fetch"]
    assert (fetch["what"], fetch["name"], fetch["model"]) == ("lora", "ink", "org/ink")
    assert fetch["weight_name"] == "ink.safetensors"
    file = str(paint.home / "ink")
    (load,) = [x for x in asked if x["function"] == "load"]
    (make,) = [x for x in asked if x["function"] == "generate"]
    assert [x["file"] for x in load["loras"]] == [file]
    assert [(x["file"], x["weight"]) for x in make["loras"]] == [(file, 0.5)]
    order = [x["function"] for x in asked]
    assert order.index("fetch") < order.index("load")


@pytest.mark.parametrize("named", [("--model", "oil"), ()], ids=["named", "the-only-one"])
def test_a_lora_is_pulled_by_the_engine_of_the_model_it_is_for(
    paint: Paint, capsys: pytest.CaptureFixture[str], named: tuple[str, ...]
) -> None:
    """The one that the command names, or the one of the project that takes
    LoRAs: it was the hub's, and its pull asked the hub for a name of another
    place's."""
    _with_a_lora(paint)
    pull = ("models", "pull", "--lora", "ink", *named)
    (row,) = _listed(capsys)[1]
    assert (row["engine"], row["forModel"], row["state"]) == ("paint", "oil", "not-cached")
    status, said = _wfpy(capsys, *pull)
    assert (status, _timeless(said)) == (0, [
        f"downloading LoRA ink (org/ink) into {paint.home}",
        "  done in N s",
        f"ink: downloaded, in {paint.home / 'ink'}",
    ])  # fmt: skip
    assert _wfpy(capsys, *pull)[1] == f"ink: on this machine already, in {paint.home / 'ink'}\n"
    assert _needed(capsys)[0] == 0
    assert _listed(capsys)[1][0]["state"] == "ready"
    paint.does(discard=_DISCARD)
    assert _wfpy(capsys, *pull, "--discard")[0] == 0
    assert paint.asked("discard")[-1]["what"] == "lora"
    status, said = _wfpy(capsys, "models", "pull", "oil", "--model", "oil")
    assert status == 2 and "--model goes with a LoRA" in said
    status, said = _wfpy(capsys, *pull, "--variant", "fp16")
    assert status == 2 and "--variant goes with a model" in said


def test_a_lora_that_may_be_for_several_models_asks_which(
    paint: Paint, capsys: pytest.CaptureFixture[str]
) -> None:
    """A LoRA's table names no model, and two engines look in two places."""
    _with_a_lora(paint)
    more = '[loras.ink]\nmodel = "org/ink"\n[models.{0}]\nmodel = "org/{0}"\n{1}'
    paint.project.tables(more.format("vega", ""))
    asks = (
        "name the model that the LoRA 'ink' is for, with --model oil or --model vega: the engine "
        "of a model is what finds its LoRAs"
    )
    for how in ((), ("--discard",)):
        status, said = _wfpy(capsys, "models", "pull", "--lora", "ink", *how)
        assert (status, said) == (1, f"Error: {asks}\n")
    (row,) = _listed(capsys)[1]
    assert (row["engine"], row["forModel"]) == (None, None)
    assert (row["state"], row["reason"]) == ("unchecked", asks)
    # Two of one engine: its name is known, and not which of them.
    paint.project.tables(more.format("water", 'engine = "paint"\n'))
    (row,) = _listed(capsys)[1]
    assert (row["engine"], row["forModel"], row["state"]) == ("paint", None, "unchecked")
    # A host is enough where one of them alone runs on it.
    paint.project.tables(more.format("vega", 'host = "a"\n[hosts.a]\n'))
    status, said = _wfpy(capsys, "models", "pull", "--lora", "ink", "--host", "default")
    assert status == 0 and f"ink: downloaded, in {paint.home / 'ink'}" in said, said


def test_the_pull_of_a_lora_of_the_hubs_names_its_model_beside_another_engine(
    paint: Paint,
) -> None:
    """Without it the command that a run prints would be refused, or go by the
    engine of another model."""
    _with_a_lora(paint)
    paint.project.tables('[loras.ink]\nmodel = "org/ink"\n[models.vega]\nmodel = "org/vega"\n')
    vega = connectors.load_models(str(paint.folder))["vega"]
    assert vega.of_the_hub
    pull = pull_argv(str(paint.folder), lora="ink", model=vega)
    assert pull[:7] == ["wfpy", "models", "pull", "--lora", "ink", "--model", "vega"]
    # Where every model is the hub's, the hub is where it goes by itself.
    (paint.folder / ".wfpy" / "connectors.toml").write_text('[models.vega]\nmodel = "org/vega"\n')
    assert "--model" not in pull_argv(str(paint.folder), lora="ink", model=vega)


def test_a_lora_of_an_engine_that_downloads_none_is_looked_for(
    paint: Paint, capsys: pytest.CaptureFixture[str]
) -> None:
    """Its row says whether it is here, as its engine does, and how to get it."""
    _with_a_lora(paint)
    paint.answers('["look"]')
    said, (row,) = _listed(capsys)
    assert (row["engine"], row["state"]) == ("paint", "not-cached")
    assert row["fix"][0].startswith("wfpy cannot download it: the engine 'paint' keeps its own")
    status, said = _wfpy(capsys, "models", "pull", "--lora", "ink")
    assert (status, said) == (1, "Error: the engine 'paint' of 'oil' downloads no LoRA\n")
    (paint.home / "ink").write_bytes(b"i")
    assert _listed(capsys)[1][0]["state"] == "ready"
    # A mistake in the engine is said, and the hub is not asked in its place.
    paint.answers('["look", "nosuch"]')
    (row,) = _listed(capsys)[1]
    assert (row["engine"], row["forModel"], row["state"]) == ("paint", "oil", "no-engine")
    assert "nosuch" in row["reason"]
    status, said = _wfpy(capsys, "models", "pull", "--lora", "ink")
    assert status == 1 and "nosuch" in said, said


def _listed(capsys: pytest.CaptureFixture[str]) -> tuple[str, list[dict[str, Any]]]:
    """``wfpy models list --check``: as a person reads it, and the LoRAs' rows."""
    said = _wfpy(capsys, "models", "list", "--check")[1]
    rows = json.loads(_wfpy(capsys, "models", "list", "--check", "--json")[1])["loras"]
    (named,) = {row["forModel"] for row in rows}
    assert ("for the model " in said) == (named is not None), said
    return said, rows


@pytest.mark.parametrize("more", [(), ("--json-lines",), ("--discard",)], ids=str)
def test_the_pull_that_is_printed_for_a_lora_runs_as_printed(
    paint: Paint, capsys: pytest.CaptureFixture[str], more: tuple[str, ...]
) -> None:
    """Whatever hosts the project's other models run on."""
    _with_a_lora(paint)
    paint.does(discard=_DISCARD)
    paint.project.tables(
        'host = "easel"\n[loras.ink]\nmodel = "org/ink"\n[hosts.easel]\nthreads = 1\n'
        '[models.vega]\nmodel = "org/vega"\nhost = "a"\n'
        '[models.wan]\nmodel = "org/wan"\nhost = "b"\n[hosts.a]\n[hosts.b]\n'
    )
    (row,) = [row for row in _needed(capsys)[1]["needed"] if row["name"] == "ink"]
    status, said = _wfpy(capsys, *row["pull"][1:], *more)
    assert status == 0, said
    if more == ("--json-lines",):
        lines = _lines(said)
        assert [line["event"] for line in lines][:1] == ["start"]
        assert (lines[0]["host"], lines[-1]["outcome"]) == ("easel", "done")
    status, said = _wfpy(capsys, "models", "pull", "--lora", "ink", "--model", "oil", "--host", "a")
    assert status == 1 and "the model 'oil' runs on the host 'easel'" in said


def test_a_pull_of_a_lora_that_leaves_nothing_ends_its_note(
    paint: Paint, capsys: pytest.CaptureFixture[str]
) -> None:
    """Its own alone: the model's is of another question."""
    _with_a_lora(paint)
    code = paint.engine / "engine.py"
    gone = "if os.path.exists(file) and not os.path.exists(HOME + '/gone'):"
    code.write_text(code.read_text().replace("if os.path.exists(file):", gone))
    (paint.home / "ink").write_bytes(b"i")
    assert _needed(capsys)[0] == 0 and len(paint.project.notes()) == 2
    (paint.home / "gone").touch()
    assert _wfpy(capsys, "models", "pull", "--lora", "ink", "--model", "oil")[0] == 1
    assert len(paint.project.notes()) == 1


def test_a_lora_that_is_not_here_refuses_the_load_that_may_not_fetch_it(
    paint: Paint, capsys: pytest.CaptureFixture[str]
) -> None:
    _with_a_lora(paint)
    with pytest.raises(ModelHostError) as err:
        paint.project.run("oil", allow_missing_models=True)
    fields = fields_of(err.value)
    assert (fields["code"], fields["store"], fields["pull"][3:7]) == (
        "not-cached", "engine", ["--lora", "ink", "--model", "oil"],
    )  # fmt: skip
    assert "load" not in [x["function"] for x in paint.asked()]


def test_a_lora_of_a_loaded_model_is_looked_for_as_it_is_first_asked(
    paint: Paint, capsys: pytest.CaptureFixture[str]
) -> None:
    """Agents of one model, the first with no LoRA, the next with one, the
    third with that one and another: each is looked for, and fetched, once,
    before the first generation that names it. The last one's is here."""
    _with_a_lora(paint)
    file = paint.folder / ".wfpy" / "connectors.toml"
    tables = '[loras.pen]\nmodel = "org/pen"\n[loras.nib]\nmodel = "org/nib"\n'
    file.write_text(file.read_text() + tables)
    (paint.home / "nib").write_bytes(b"n")
    ink, pen = {"loras": {"ink": 0.5}}, {"loras": {"ink": 0.5, "pen": 0.5}}
    paint.project.agents(oil=[{}, ink, pen, {"loras": {"nib": 0.5}}])
    fetched = []
    agents = {"oil": [], "oil2": ["ink"], "oil3": ["ink", "pen"], "oil4": ["nib"]}
    with _kept_hosts():
        for agent, loras in agents.items():
            assert paint.project.run(agent, allow_missing_models=True, allow_model_download=True)
            asked = paint.asked()
            assert ("load" in [x["function"] for x in asked]) == (agent == "oil")
            (make,) = [x for x in asked if x["function"] == "generate"]
            assert [x["file"] for x in make["loras"]] == [str(paint.home / x) for x in loras]
            fetched.append([x["name"] for x in asked if x["function"] == "fetch"])
            if agent == "oil3":  # the first is known by its file, and no one asks again
                assert {x["name"] for x in asked if x["function"] == "look"} == {"pen"}
            if agent == "oil4":
                assert [x["name"] for x in asked if x["function"] == "look"] == ["nib"]
    assert fetched == [[], ["ink"], ["pen"], []]


@pytest.mark.parametrize("beside", [False, True], ids=["alone", "beside-a-generation"])
def test_a_process_whose_look_for_a_lora_raised_is_not_used_again(
    paint: Paint, beside: bool
) -> None:
    """As after a load that raised: it is ended. A generation of another agent
    that runs in it ends first, and well."""
    _with_a_lora(paint)
    paint.does(look="if request['what'] == 'lora': raise OSError('the disk is gone')")
    paint.project.agents(oil=[{}, {"loras": {"ink": 0.5}}])
    code = paint.engine / "engine.py"
    code.write_text(
        code.read_text().replace(
            "    return _makes(model, request, job)",
            '    open(HOME + "/makes", "w").close()\n    _wait("failed")\n'
            "    return _makes(model, request, job)",
        )
    )
    more: dict[str, Any] = {"allow_missing_models": True}
    if not beside:
        (paint.home / "failed").touch()
    made: list[Any] = []
    other = threading.Thread(target=lambda: made.append(paint.project.run("oil", **more)))
    with _kept_hosts():
        other.start()
        until(lambda: made or (beside and (paint.home / "makes").exists()))
        try:
            with pytest.raises(ModelHostError, match="the disk is gone"):
                paint.project.run("oil2", **more)
        finally:
            (paint.home / "failed").touch()
            other.join(60)
        assert made[0]["Outoil"]
        # Its memory is given back then, and not once somebody asks for it.
        asked = paint.asked("load", "generate")
        until(lambda: not _alive(asked[0]["pid"]))
        assert paint.project.run("oil", **more)["Outoil"]
    asked += paint.asked("load", "generate")
    assert [x["function"] for x in asked] == ["load", "generate"] * 2
    first, second = asked[0]["pid"], asked[2]["pid"]
    assert first != second and [x["pid"] for x in asked] == [first, first, second, second]


def test_a_look_for_a_lora_that_hangs_fails_its_own_agent_alone(paint: Paint) -> None:
    """A disk that does not answer, for as long as the test runs: the agent
    that asked fails at the bound of the look, not at that of a load, and the
    generation another agent has in the same model ends whole."""
    _with_a_lora(paint)
    file = paint.folder / ".wfpy" / "connectors.toml"
    file.write_text(file.read_text() + "[hosts.default]\nload_timeout_s = 20\n")
    paint.does(look="if request['what'] == 'lora': _wait('disk')")
    paint.project.agents(oil=[{}, {"loras": {"ink": 0.5}}])
    code, last = paint.engine / "engine.py", "    return _makes(model, request, job)"
    gated = '    open(HOME + "/makes", "w").close()\n    _wait("failed")\n' + last
    code.write_text(code.read_text().replace(last, gated))
    more: dict[str, Any] = {"allow_missing_models": True}
    made: list[Any] = []
    other = threading.Thread(target=lambda: made.append(paint.project.run("oil", **more)))
    bound = f"did not answer its look at its LoRAs within {host_program.WORKER_LOOK_S:g} s"
    with _kept_hosts():
        other.start()
        until((paint.home / "makes").exists)
        try:
            with pytest.raises(ModelHostError, match=bound):
                paint.project.run("oil2", **more)
            assert not made and other.is_alive()
            (paint.home / "failed").touch()
            other.join(60)
        finally:
            (paint.home / "failed").touch()
            (paint.home / "disk").touch()
        assert made and made[0]["Outoil"]
    asked = paint.asked()
    assert [x["what"] for x in asked if x["function"] == "look"].count("lora") == 1
    assert len({x["pid"] for x in asked}) == 1


# ── The data file ───────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "answers, says",
    [
        ('["fetch"]', "answers has 'fetch' and no 'look'"),
        ('["look", "discard"]', "answers has 'discard' and no 'fetch'"),
    ],
)
def test_the_functions_of_a_download_go_together(paint: Paint, answers: str, says: str) -> None:
    paint.answers(answers)
    with pytest.raises(EngineRefused, match=re.escape(says)):
        read("paint", paint.engine)


def test_an_editor_is_told_which_engine_downloads(
    paint: Paint, capsys: pytest.CaptureFixture[str]
) -> None:
    line = "  wfpy can download its models: wfpy models pull NAME."
    for functions, downloads in (('["look", "fetch"]', True), ('["look"]', False)):
        paint.answers(functions)
        listed = json.loads(_wfpy(capsys, "engines", "list", "--json")[1])["engines"]
        said = {name: engine["downloads"] for name, engine in listed.items()}
        assert said == {"diffusers": True, "fake": False, "paint": downloads}
        lines = _wfpy(capsys, "engines", "list")[1].splitlines()
        assert lines.count(line) == 1 + downloads, lines


def test_a_listed_model_of_the_check_says_the_command(
    paint: Paint, capsys: pytest.CaptureFixture[str]
) -> None:
    status, rows = _checked(capsys)
    assert status == 1 and rows["oil"]["state"] == "not-cached" and "fix" not in rows["oil"]
    assert _wfpy(capsys, "models", "pull", "oil")[0] == 0
    assert _checked(capsys)[0] == 0
