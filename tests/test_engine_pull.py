"""``wfpy models pull``, a run and the checks of a model whose files its engine
lists (``[models.<id>]`` and ``[files.<name>]`` of ``engine.toml``): fetched by
wfpy's own store in the host's download process, from a server this file starts
on 127.0.0.1, with the events, the lines and the ends of a hub's download.

The store itself is tested in ``test_listed_files.py``. A server that stops in
the middle of a file waits for the test, never for a time.
"""

from __future__ import annotations

import contextlib
import dataclasses
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import types
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

import wfpy
from test_agent_firing_events import events as events
from test_engine_door import _FLOW, CODE, DATA, _engine, _log, _run, _wfpy
from test_engine_door import _no_connectors_of_this_machine as _no_connectors_of_this_machine
from test_failure_fields import held_back, held_to_its_line
from test_generation_progress import _of, _on_a_screen, _stages
from test_listed_files import (
    HTML,
    PAGE,
    SECRET,
    Server,
    _plain_environment,
    at_home,
    not_root,
    note_of,
    redirect,
    says,
    sha,
    shut,
    stalls_after,
    until,
)
from test_listed_files import new_server as new_server
from test_listed_files import server as server
from test_listed_files import status as answers
from wfpy import _engine_samples, _engines, _stdio_runtime, connectors
from wfpy import _generation_runtime as gen
from wfpy import _listed_files as lf
from wfpy import _model_host as host_program
from wfpy import _model_host_client as client
from wfpy._failure_fields import fields_of
from wfpy._model_host_client import (
    REGISTRY,
    ModelHost,
    ModelHostDied,
    ModelHostError,
    ModelHostTimeout,
)
from wfpy._models_needed import ModelsMissing

_plain_environment = _plain_environment

pytestmark = pytest.mark.skipif(os.name != "posix", reason="processes and signals of POSIX")
_LINUX = pytest.mark.skipif(not Path("/proc/self/task").exists(), reason="reads /proc")

NET = bytes(range(256)) * 12_000  # 3,072,000 bytes
VOICE = b"voice" * 40_000  # 200,000 bytes
TOTAL = len(NET) + len(VOICE)
#: How much of NET a server sends before it waits.
PART = 1_500_000
#: Seconds, far past what each wait takes.
LONG = 60.0

ENVIRON = """
def load(request, job):
    log("load", request=request, offline=os.environ.get("HF_HUB_OFFLINE"))
    return {}
"""


@pytest.fixture(scope="module", autouse=True)
def _no_process_left() -> Iterator[None]:
    started: list[ModelHost] = []
    REGISTRY.on_start.append(started.append)
    try:
        yield
    finally:
        REGISTRY.on_start.remove(started.append)
    assert not [host.pid for host in started if host.running()]


@dataclasses.dataclass
class Project:
    """A project whose engine lists two files that ``server`` has."""

    folder: Path
    cache: Path
    server: Server
    user: Path

    @property
    def engine(self) -> Path:
        return self.folder / "engines" / "tones"

    def tables(self, *more: str, file: Path | None = None) -> None:
        """More lines at the end of the project's connectors file, or of
        ``file``."""
        file = file or self.folder / ".wfpy" / "connectors.toml"
        file.parent.mkdir(parents=True, exist_ok=True)
        with open(file, "a") as fp:
            fp.write("".join(f"{line}\n" for line in more))

    def part(self) -> Path:
        return self.cache / "files" / f"{sha(NET)}.wfpy-partial"

    def ranges(self) -> list[str | None]:
        return self.server.ranges_asked("/net")

    def in_files(self) -> list[str]:
        """But the locks, and the notes of what each whole file was found."""
        files = self.cache / "files"
        return sorted(n for n in os.listdir(files) if not n.endswith((".lock", ".checked")))

    def place(self, net: bytes = NET, voice: bytes = VOICE) -> None:
        """Both files put there by hand, or others in their place."""
        files = self.cache / "files"
        files.mkdir(parents=True, exist_ok=True)
        (files / sha(NET)).write_bytes(net)
        (files / sha(VOICE)).write_bytes(voice)

    def start(
        self, *argv: str, stderr: int = subprocess.PIPE, **env: str
    ) -> subprocess.Popen[str]:
        """``wfpy <argv>`` in a process of its own, as a terminal starts it."""
        code = (
            "import signal; signal.signal(signal.SIGINT, signal.default_int_handler)\n"
            "from wfpy.cli import main; main()"
        )
        src = str(Path(wfpy.__file__).resolve().parent.parent)
        return subprocess.Popen(
            [sys.executable, "-c", code, *argv],
            stdout=subprocess.PIPE,
            stderr=stderr,
            text=True,
            cwd=self.folder,
            env={**os.environ, "PYTHONPATH": src, "PYTHONUNBUFFERED": "1", **env},
            start_new_session=True,
        )


def _data(server: Server, *more: str) -> str:
    files = {"net.bin": server.put("/net", NET), "voice/v.bin": server.put("/voice", VOICE)}
    listed = "".join(
        f'[files."{name}"]\nurl = "{file["url"]}"\nbytes = {file["bytes"]}\n'
        f'sha256 = "{file["sha256"]}"\n'
        for name, file in files.items()
    )
    names = ", ".join(f'"{name}"' for name in files)
    top = "".join(f"{line}\n" for line in more if not line.startswith("["))
    tables = "".join(f"{line}\n" for line in more if line.startswith("["))
    options = (
        f"[options]\nsteps = {{}}\nseconds = {{}}\n{tables}[models.small]\nfiles = [{names}]\n"
    )
    return top + DATA + options + listed


@pytest.fixture
def project(tmp_path: Path, server: Server, monkeypatch: pytest.MonkeyPatch) -> Project:
    folder = tmp_path / "project"
    made = Project(folder, tmp_path / "cache", server, connectors.user_file())
    _engine(made.engine, CODE + ENVIRON, _data(server))
    (folder / "pyproject.toml").write_text("")
    made.tables("[engines.tones]", 'path = "engines/tones"', "", "[models.hum]", 'engine = "tones"')
    (folder / "flow.py").write_text(_FLOW)
    monkeypatch.setenv(lf.CACHE_ENV, str(made.cache))
    monkeypatch.setattr(REGISTRY, "unwritten", {})
    monkeypatch.chdir(folder)
    return made


@pytest.fixture
def hosts() -> Iterator[list[ModelHost]]:
    """The hosts started since the test began."""
    started: list[ModelHost] = []
    REGISTRY.on_start.append(started.append)
    yield started
    REGISTRY.on_start.remove(started.append)


def _timeless(said: str) -> list[str]:
    """The lines with no time and no speed in them."""
    said = re.sub(r" in \d+ s(, [\d.,]+ [KM]B/s on average)?", " in N s", said)
    return said.splitlines()


def _processes(parent: int) -> dict[str, int]:
    """The model host's processes among the children of ``parent``, by what
    their command line says they are: ``--download``, ``--worker``, or ""
    for a host."""
    found: dict[str, int] = {}
    for entry in Path("/proc").iterdir():
        with contextlib.suppress(OSError, IndexError, ValueError):
            if int((entry / "stat").read_text().rsplit(")", 1)[1].split()[1]) == parent:
                argv = (entry / "cmdline").read_bytes().decode().split("\0")
                if any(arg.endswith("_model_host.py") for arg in argv):
                    found[next((arg for arg in argv if arg.startswith("--")), "")] = int(entry.name)
    return found


def _alive(pid: int) -> bool:
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] not in "ZX"
    except OSError:
        return False


# ── A pull ──────────────────────────────────────────────────────────────


def test_a_pull_fetches_the_files_and_a_second_one_asks_for_nothing(
    project: Project, capsys: pytest.CaptureFixture[str], hosts: list[ModelHost]
) -> None:
    status, said = _wfpy(capsys, "models", "pull", "hum")
    folder = Path(gen.pull_model("hum", workspace=str(project.folder))["path"])
    assert (status, _timeless(said)) == (
        0,
        [
            f"downloading hum (small) into {project.cache}",
            "  2 files, 3 MB; 3 MB to fetch",
            "  3 MB in N s",
            f"hum: pulled: 2 files, 3 MB, in {folder}",
        ],
    )
    assert (folder / "net.bin").read_bytes() == NET
    assert (folder / "voice" / "v.bin").read_bytes() == VOICE
    assert project.in_files() == sorted([sha(NET), sha(VOICE)])
    asked = len(project.server.asked)
    assert (asked, len(hosts)) == (2, 1)
    # Here already: said from the disk, with no host and no request.
    status, said = _wfpy(capsys, "models", "pull", "hum")
    assert (status, said) == (0, f"hum: in the cache already: 2 files, 3 MB, in {folder}\n")
    assert (len(project.server.asked), len(hosts)) == (asked, 1)
    assert not _log(project.engine), "a pull ran the engine's code"


def test_an_engine_that_cannot_be_used_stops_no_other_models_files(
    project: Project, capsys: pytest.CaptureFixture[str], hosts: list[ModelHost]
) -> None:
    """A mistake is its engine's alone: its own model's pull says it, with
    no host, and the files of another engine's model are fetched, checked and
    said as if it were not there."""
    _engine(project.folder / "engines" / "horn", CODE, DATA + "[options.stpes]\n")
    project.tables("[engines.horn]", 'path = "engines/horn"', "[models.toot]", 'engine = "horn"')
    fault = "the engine 'horn' has a mistake in its engine.toml."
    status, said = _wfpy(capsys, "models", "pull", "toot")
    assert status == 1 and said.startswith("Error: ") and fault in said, said
    assert "wfpy has no option of that name." in said and "Traceback" not in said
    assert not hosts
    project.place()
    status, said = _wfpy(capsys, "models", "list", "--check")
    assert status == 1 and said.count(fault) == 1, said
    assert "checking 3 MB of files placed by hand" in said and "hum" in said
    (project.cache / "files" / sha(VOICE)).unlink()
    status, said = _wfpy(capsys, "models", "pull", "hum")
    assert status == 0 and "hum: pulled: 2 files, 3 MB, in " in said, said
    assert len(project.server.asked) == 1
    status, said = _wfpy(capsys, "models", "needed", "flow.py")
    assert status == 0 and "for hum: in the cache" in said and "horn" not in said, said


def test_a_pull_says_the_fields_of_the_contract(project: Project) -> None:
    """Every line of ``--json-lines`` is one of the three the document has,
    with its fields, those of a hub's download among them. The server sends
    the rest of the file once a line has said how far it is."""
    contract = Path(__file__).parents[1].joinpath("docs", "model-downloads.md").read_text()
    contract = contract[: contract.index("### The files an engine lists")]
    table = set(re.findall(r"^\| `(\w+)` \|", contract, re.M))
    table -= {"dryRun", "checkOnly", "notesIn", "notKept"}
    project.server.answers["/net"] = [stalls_after(PART)]
    proc = project.start("models", "pull", "hum", "--json-lines")
    lines = []
    assert proc.stdout is not None
    for text in proc.stdout:
        lines.append(json.loads(text))
        if lines[-1].get("bytesDone") == PART:
            project.server.release.set()
    assert proc.wait(LONG) == 0
    proc.stdout.close()
    assert [line["event"] for line in lines][:: len(lines) - 1] == ["start", "end"]
    assert all(line["v"] == 1 for line in lines)
    common = {"v", "event", "name", "kind"}
    assert lines[0] == {
        "v": 1, "event": "start", "name": "hum", "kind": "model", "host": "default",
        "cache": str(project.cache), "model": "small", "revision": None,
    }  # fmt: skip
    progress = lines[1:-1]
    for line in progress:
        assert line["event"] == "progress"
        assert set(line) - common == table | {"bytes", "seconds"}
    first, held = progress[0], next(line for line in progress if line["bytesDone"] == PART)
    assert (first["filesTotal"], first["filesCached"], first["bytesTotal"]) == (2, 0, TOTAL)
    assert first["largestLeft"] == {"name": "net.bin", "bytes": len(NET)}
    assert (held["bytes"], held["bytesReceived"], held["bytesInFlight"]) == (PART, PART, PART)
    assert (held["percent"], held["filesDone"], held["saving"]) == (45.8, 0, None)
    end = lines[-1]
    assert (end["outcome"], end["downloaded"], end["restarted"]) == ("done", True, [])
    assert (end["files"], end["bytes"]) == (2, TOTAL)


def test_no_figure_is_said_before_the_store_has_looked(
    project: Project, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The download's process starts, and the host has nothing to say yet:
    each event after the first has every figure."""

    class Late(host_program._DownloadSaid):
        """One that has said nothing at the first two looks at it. The server
        sends the rest of the file once it has said something."""

        looks, last = 0, None

        @property
        def state(self) -> Any:  # type: ignore[override]
            self.looks += 1
            if self.looks <= 2 or self.last is None:
                return None
            project.server.release.set()
            return self.last

        @state.setter
        def state(self, said: Any) -> None:
            self.last = said

    monkeypatch.setattr(host_program, "_DownloadSaid", Late)
    monkeypatch.setattr(host_program, "DOWNLOAD_REPORT_S", 0.0)
    project.server.answers["/net"] = [stalls_after(PART)]
    events: list[tuple[str, dict[str, Any]]] = []
    ours = host_program._ListedFiles()
    job: Any = types.SimpleNamespace(
        host=types.SimpleNamespace(name="default", listed_files=ours),
        cancel=types.SimpleNamespace(cancelled=threading.Event()),
        send=lambda event, **fields: events.append((event, fields)),
    )
    table = connectors.load_models(project.folder)["hum"]
    asked = {"name": "hum", "model": "small", "engine": "tones", "files": gen.listed_files(table)}
    host_program._run_download(asked, job, ours.partials())
    assert [event for event, _ in events][:: len(events) - 1] == ["downloading", "downloaded"]
    assert len(events) > 2 and all("filesTotal" in fields for _, fields in events[1:])


@pytest.mark.parametrize("placed", [True, False], ids=["a-check", "a-fetch"])
def test_the_last_figures_are_said_of_a_download_that_ends_between_two_looks(
    project: Project, monkeypatch: pytest.MonkeyPatch, placed: bool
) -> None:
    """An editor's bar is drawn from them: it would stay at the first look's."""

    class Looked(host_program._DownloadSaid):
        """One whose first figures are all that is seen of it while it runs."""

        first, last, ended = None, None, False

        @property
        def state(self) -> Any:  # type: ignore[override]
            return self.last if self.ended else self.first

        @state.setter
        def state(self, said: Any) -> None:
            self.first, self.last = self.first or said, said

        def join(self, timeout: float) -> None:
            super().join(timeout)
            self.ended = True

    monkeypatch.setattr(host_program, "_DownloadSaid", Looked)
    events: list[tuple[str, dict[str, Any]]] = []
    ours = host_program._ListedFiles()
    job: Any = types.SimpleNamespace(
        host=types.SimpleNamespace(name="default", listed_files=ours),
        cancel=types.SimpleNamespace(cancelled=threading.Event()),
        send=lambda event, **fields: events.append((event, fields)),
    )
    table = connectors.load_models(project.folder)["hum"]
    asked = {"name": "hum", "model": "small", "engine": "tones", "files": gen.listed_files(table)}
    if placed:
        project.place()
        asked["check"] = TOTAL
    host_program._run_download(asked, job, ours.partials())
    (event, last), (end, _) = events[-2:]
    assert (event, end) == ("downloading", "downloaded")
    assert (last["bytesDone"], last["filesDone"], last["percent"]) == (TOTAL, 2, 100.0)


def test_a_part_that_does_not_match_is_said_and_fetched_again(
    project: Project, capsys: pytest.CaptureFixture[str]
) -> None:
    """What a pull says of a file that could not go on: in its lines, its
    events and its end."""
    project.part().parent.mkdir(parents=True)
    project.part().write_bytes(b"?" * PART)
    status, said = _wfpy(capsys, "models", "pull", "hum", "--json-lines")
    end = json.loads(said.splitlines()[-1])
    ((name, why),) = [(one["name"], one["why"]) for one in end["restarted"]]
    assert (status, end["outcome"], name) == (0, "done", "net.bin")
    assert why.endswith(": fetched from its start")
    assert project.ranges() == [f"bytes={PART}-", None]
    assert (project.cache / "files" / sha(NET)).read_bytes() == NET


# ── The ends of a download ──────────────────────────────────────────────


@contextlib.contextmanager
def _in_a_pull(
    project: Project, *more: str, kept: int = 0
) -> Iterator[tuple[subprocess.Popen[str], int, int]]:
    """``wfpy models pull hum`` once ``PART`` bytes of its first file are on
    the disk, ``kept`` of them from before, and the server sends no more: the
    process, its host's pid and the download's."""

    def parts() -> list[str]:
        """The part, or on a disk without locks this download's own."""
        files = (project.cache / "files").glob(f"{sha(NET)}*")
        return [str(f) for f in files if f.suffix in (".wfpy-partial", ".incomplete")]

    rest = project.server.answers["/net"][0]
    project.server.answers["/net"] = [stalls_after(PART - kept), rest]
    proc = project.start("models", "pull", "hum", *more)
    pids: list[int] = [proc.pid]
    try:
        until(lambda: proc.poll() is not None or [lf._size(f) for f in parts()] == [PART])
        assert proc.poll() is None, proc.communicate()
        host = _processes(proc.pid)[""]
        pids.append(host)
        # The file is written by the download's process, and the pull starts
        # no other: not one of its bytes goes through wfpy, the host or a
        # model's process.
        ((role, download),) = _processes(host).items()
        pids.append(download)
        assert role == host_program.DOWNLOAD_ARG
        assert parts()[0] in _open_files(download)
        yield proc, host, download
        until(lambda: not any(_alive(pid) for pid in pids[1:]))
    finally:
        for pid in pids:
            with contextlib.suppress(OSError):
                os.kill(pid, signal.SIGKILL)
        proc.wait(LONG)
        for stream in (proc.stdout, proc.stderr):
            assert stream is not None
            stream.close()


def _open_files(pid: int) -> list[str]:
    found = []
    for fd in Path(f"/proc/{pid}/fd").iterdir():
        with contextlib.suppress(OSError):
            found.append(os.readlink(fd))
    return found


def _goes_on(project: Project, capsys: pytest.CaptureFixture[str]) -> None:
    """The part is kept as it arrived, and the next pull asks for the rest."""
    assert project.part().read_bytes() == NET[:PART]
    status, said = _wfpy(capsys, "models", "pull", "hum")
    assert status == 0
    kept = "  2 files, 3 MB; 1 MB of 1 file in flight kept from the last download; 2 MB to fetch"
    assert said.splitlines()[1] == kept
    # What this pull fetched, without what the first one had kept.
    assert _timeless(said)[-2].startswith("  2 MB in N s")
    assert project.ranges() == [None, f"bytes={PART}-"]
    assert (project.cache / "files" / sha(NET)).read_bytes() == NET
    assert not project.part().exists()


@_LINUX
def test_a_ctrl_c_of_a_pull_keeps_what_arrived(
    project: Project, capsys: pytest.CaptureFixture[str]
) -> None:
    with _in_a_pull(project) as (proc, _, _):
        proc.send_signal(signal.SIGINT)
        _, said = proc.communicate(timeout=LONG)
        assert proc.returncode == -signal.SIGINT
    assert said.splitlines() == [
        "interrupted: the download was stopped. The files it completed stay in the cache, with "
        "1 MB of 1 file in flight, and a later pull goes on from them"
    ]
    # What the checks say of it, with no host.
    status, said = _wfpy(capsys, "models", "needed", "flow.py", "--json")
    (row,) = json.loads(said)["needed"]
    assert (status, row["state"]) == (1, "not-cached")
    assert row["unfinished"] == {
        "filesTotal": 2, "filesHave": 0, "bytesTotal": TOTAL, "bytesHave": 0,
        "sizesUnknown": 0, "partialsKept": 1, "bytesKept": PART,
    }  # fmt: skip
    for argv in (("needed", "flow.py"), ("list", "--check")):
        said = _wfpy(capsys, "models", *argv)[1]
        assert (
            "the download did not finish: 0 of 2 files, 0 MB of 3 MB, and 1 MB of 1 file in "
            "flight, kept to go on from; `wfpy models pull hum` fetches the rest, and `wfpy "
            "models pull hum --discard` removes what was kept"
        ) in said
    _goes_on(project, capsys)


@_LINUX
def test_a_stopped_pulls_last_line_says_what_the_disk_keeps(
    project: Project, capsys: pytest.CaptureFixture[str]
) -> None:
    """Of a pull that went on from a part, too: all of it, not what this one
    wrote. ``--discard`` then removes it, with no host."""
    project.part().parent.mkdir(parents=True)
    project.part().write_bytes(NET[:1000])
    with _in_a_pull(project, "--json-lines", kept=1000) as (proc, _, _):
        assert proc.stdout is not None
        # Its figures are those it has said: the disk can be ahead of them.
        assert any(json.loads(line)["event"] == "progress" for line in proc.stdout)
        proc.send_signal(signal.SIGINT)
        said = proc.stdout.read()
    end = json.loads(said.splitlines()[-1])
    assert (end["event"], end["outcome"], end["bytesKept"]) == ("end", "stopped", PART)
    assert (end["filesTotal"], end["bytesTotal"]) == (2, TOTAL)
    (project.cache / "files" / sha(VOICE)).write_bytes(VOICE)  # a whole file is not touched
    status, said = _wfpy(capsys, "models", "pull", "hum", "--discard", "--json-lines")
    assert (status, json.loads(said)) == (
        0,
        {"v": 1, "event": "end", "name": "hum", "kind": "model", "outcome": "discarded",
         "partialsKept": 1, "bytesKept": PART},
    )  # fmt: skip
    assert project.in_files() == [sha(VOICE)]
    said = _wfpy(capsys, "models", "pull", "hum", "--discard")[1]
    nothing = "hum: no download of wfpy's that did not finish: nothing to remove\n"
    assert said == nothing
    project.part().write_bytes(NET[:PART])
    said = _wfpy(capsys, "models", "pull", "hum", "--discard")[1]
    removed = (
        "hum: removed what the download that did not finish had kept: 1 MB of 1 file in flight"
    )
    assert said == f"{removed}\n"


@_LINUX
def test_a_discard_beside_a_pull_removes_nothing(
    project: Project, capsys: pytest.CaptureFixture[str]
) -> None:
    with _in_a_pull(project) as (proc, _, _):
        status, said = _wfpy(capsys, "models", "pull", "hum", "--discard", "--json-lines")
        end = json.loads(said)
        assert (status, end["outcome"], end["code"]) == (1, "failed", "in-flight")
        assert "Another wfpy is fetching 'net.bin' now, so nothing was removed." in end["message"]
        project.server.release.set()
        assert proc.wait(LONG) == 0
    assert (project.cache / "files" / sha(NET)).read_bytes() == NET


@_LINUX
@pytest.mark.parametrize("killed", ["wfpy", "host", "wfpy-and-host", "group"])
def test_a_download_whose_processes_are_killed_keeps_what_arrived(
    project: Project, capsys: pytest.CaptureFixture[str], killed: str
) -> None:
    """The host of a wfpy that is gone ends its download, a download whose
    host is gone too ends by its own watch, and wfpy ends the group of a host
    that died. None of them removes a part, nor a file of the hub's pattern
    that the download does not hold."""
    hubs = project.cache / "files" / "another.incomplete"
    hubs.parent.mkdir(parents=True)
    hubs.write_bytes(b"x")
    with _in_a_pull(project) as (proc, host, _):
        if killed == "wfpy-and-host":
            os.kill(host, signal.SIGSTOP)  # so that it cannot end the download itself
        if killed.startswith("wfpy"):
            proc.kill()
            proc.wait(LONG)
        if killed.endswith("host"):
            os.kill(host, signal.SIGKILL)
        if killed == "group":
            os.killpg(host, signal.SIGKILL)
        if not killed.startswith("wfpy"):
            _, said = proc.communicate(timeout=LONG)
            assert proc.returncode == 1 and said.startswith("Error: model host 'default'"), said
    assert hubs.exists()
    _goes_on(project, capsys)


def _pulling(project: Project, events: list[dict[str, Any]]) -> tuple[threading.Thread, list[Any]]:
    """`gen.pull_model` on a thread of its own, and how it ended."""
    ended: list[Any] = []

    def go() -> None:
        try:
            ended.append(
                gen.pull_model("hum", workspace=str(project.folder), progress=events.append)
            )
        except Exception as exc:  # noqa: BLE001 - what the test looks at
            ended.append(exc)

    thread = threading.Thread(target=go)
    thread.start()
    return thread, ended


@_LINUX
def test_the_end_of_a_hosts_group_by_wfpy_keeps_what_arrived(
    project: Project, capsys: pytest.CaptureFixture[str], hosts: list[ModelHost]
) -> None:
    """What wfpy does to a host that does not end in time (``_end_group``):
    it stops the group, reads the files the download holds open and kills it.
    wfpy's own part is held open there, and stays."""
    project.server.answers["/net"] = [stalls_after(PART), project.server.answers["/net"][0]]
    thread, ended = _pulling(project, [])
    until(lambda: ended or lf._size(str(project.part())) == PART)
    (host,) = hosts
    assert host.pid is not None
    # The only files its end removes: the store's own that no fetch goes on from.
    assert host._download_caches == {(str(project.cache), "*" + lf.OWN_SUFFIX)}
    (download,) = _processes(host.pid).values()
    host.kill()
    assert not _alive(download) and not _alive(host.pid)
    thread.join(LONG)
    assert isinstance(ended[0], ModelHostDied)
    _goes_on(project, capsys)


# ── What a disk may do ──────────────────────────────────────────────────

#: Read by the Python of a host at its start (a ``.pth`` file): a disk that
#: does not finish a write while a file named in the environment is there,
#: one that takes no note of a file, and one that has no locks.
_DISK = """
import builtins, errno, fcntl, os, time

if held_read := os.environ.get("WFPY_TEST_HELD_READ"):
    real_open = builtins.open
    def opened(path, mode="r", *args, **kwargs):
        fp = real_open(path, mode, *args, **kwargs)
        if mode == "rb" and str(path).endswith(os.environ["WFPY_TEST_HELD_FILE"]):
            return Held(fp)
        return fp
    class Held:
        "Gives a part of the file, then nothing while the held file is there."
        def __init__(self, fp):
            self.fp, self.given = fp, False
            with real_open(held_read + ".reads", "a") as log:
                log.write("x")
        def __enter__(self): return self
        def __exit__(self, *_): self.fp.close()
        def read(self, count):
            while self.given and os.path.exists(held_read):
                time.sleep(0.02)
            self.given = True
            return self.fp.read(100_000)
    builtins.open = opened
if held := os.environ.get("WFPY_TEST_HELD_DISK"):
    real = os.fsync
    def fsync(fd):
        while os.path.exists(held):
            time.sleep(0.02)
        real(fd)
    os.fsync = fsync
if os.environ.get("WFPY_TEST_STORE_ON_ITS_FIRST_THREAD"):
    import importlib.util, threading
    real_module = importlib.util.module_from_spec
    def module_from_spec(spec):
        if spec.name == "wfpy_listed_files":
            assert threading.current_thread() is threading.main_thread(), "loaded by a request"
        return real_module(spec)
    importlib.util.module_from_spec = module_from_spec
if lost := os.environ.get("WFPY_TEST_LOST_ANSWER"):
    import json
    real_dumps = json.dumps
    def dumps(said, *args, **kwargs):
        if isinstance(said, dict) and said.get("ok") and "unwritten" in said:
            try:
                os.unlink(lost)  # the first process to say it, once
                said = {key: said[key] for key in said if key != "unwritten"}
            except OSError:
                pass
        return real_dumps(said, *args, **kwargs)
    json.dumps = dumps
if no_notes := os.environ.get("WFPY_TEST_NO_NOTES"):
    real_replace = os.replace
    def replace(old, new):
        if str(new).startswith(no_notes) and str(new).endswith(".checked"):
            raise OSError(errno.ENOSPC, "No space left on device")
        real_replace(old, new)
    os.replace = replace
if os.environ.get("WFPY_TEST_NO_LOCKS"):
    def flock(fd, how):
        raise OSError(errno.ENOTSUP, "no locks")
    fcntl.flock = flock
"""


@pytest.fixture(scope="module")
def python(tmp_path_factory: pytest.TempPathFactory) -> str:
    folder = tmp_path_factory.mktemp("python") / "venv"
    argv = [sys.executable, "-m", "venv", "--without-pip", str(folder)]
    subprocess.run(argv, check=True, capture_output=True, timeout=120)
    (site,) = folder.glob("lib/python*/site-packages")
    (site / "wfpy_test_disk.py").write_text(_DISK)
    (site / "wfpy_test_disk.pth").write_text("import wfpy_test_disk\n")
    return str(folder / "bin" / "python")


#: A bound no test waits for: it is passed by `Clock`.
STALL = "download_stall_s = 600"


class Clock:
    """wfpy's clock of a download that stands still, which passes the bound
    when an event has said what the test waits for: how long the download's
    process takes to start on a busy machine is no part of it."""

    def __init__(self) -> None:
        self.passed = 0.0

    def __getattr__(self, name: str) -> Any:
        return getattr(time, name)

    def monotonic(self) -> float:
        return time.monotonic() + self.passed

    def passes_at(self, said: Callable[[dict[str, Any]], Any]) -> Callable[[Any], None]:
        """A listener of events: past the bound at each that ``said`` takes."""

        def on_event(event: dict[str, Any]) -> None:
            if said(event):
                self.passed += 601

        return on_event


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> Clock:
    made = Clock()
    monkeypatch.setattr(client, "time", made)
    return made


def test_a_disk_that_does_not_finish_is_named(
    project: Project, python: str, tmp_path: Path, clock: Clock
) -> None:
    """No figure moves while the disk writes: the download says ``saving``,
    and one that waits past ``download_stall_s`` is stopped in words that name
    the disk. All that arrived is there, so the next pull asks for nothing of
    that file and only reads it for its hash."""
    held = tmp_path / "held"
    held.touch()
    project.tables(
        "[hosts.default]", f'python = "{python}"', STALL,
        f'env = {{ WFPY_TEST_HELD_DISK = "{held}" }}',
    )  # fmt: skip
    events: list[dict[str, Any]] = []
    past = clock.passes_at(lambda event: events.append(event) or event.get("saving"))
    with pytest.raises(ModelHostTimeout) as err:
        gen.pull_model("hum", workspace=str(project.folder), progress=past)
    said = str(err.value)
    assert said.startswith(f"the disk did not finish writing 'net.bin' within {STALL} s of host")
    assert "; the download was stopped. The files it completed stay in the cache" in said
    saving = [event for event in events if event.get("saving")]
    assert saving and all(event["bytesDone"] == len(NET) for event in saving)
    assert gen.download_progress_said(saving[-1]).endswith("; the disk is writing net.bin")
    assert project.part().read_bytes() == NET
    held.unlink()
    assert gen.pull_model("hum", workspace=str(project.folder), progress=events.append)["cached"]
    assert project.ranges() == [None]
    assert (project.cache / "files" / sha(NET)).read_bytes() == NET


def test_a_slow_disk_ends_no_download(project: Project, python: str, tmp_path: Path) -> None:
    """One that finishes within the bound."""
    held = tmp_path / "held"
    held.touch()
    project.tables(
        "[hosts.default]", f'python = "{python}"', "download_stall_s = 30",
        f'env = {{ WFPY_TEST_HELD_DISK = "{held}" }}',
    )  # fmt: skip

    def on_event(event: dict[str, Any]) -> None:
        if event.get("saving"):
            held.unlink(missing_ok=True)

    reply = gen.pull_model("hum", workspace=str(project.folder), progress=on_event)
    assert reply["downloaded"] and not held.exists()


@_LINUX
@pytest.mark.parametrize("ended_by", ["wfpy", "its-own-watch"])
def test_on_a_disk_without_locks_a_killed_downloads_part_is_removed(
    project: Project, python: str, hosts: list[ModelHost], ended_by: str
) -> None:
    """Such a part is this download's alone, and no other goes on from it: a
    file of the hub's pattern, held open, and removed with the group as the
    hub's are, or by the download itself where its host and wfpy are gone."""
    project.tables("[hosts.default]", f'python = "{python}"', 'env = { WFPY_TEST_NO_LOCKS = "1" }')
    if ended_by == "its-own-watch":
        with _in_a_pull(project) as (proc, host, _):
            os.kill(host, signal.SIGSTOP)
            proc.kill()
            proc.wait(LONG)
            os.kill(host, signal.SIGKILL)
        assert project.in_files() == []
        return
    project.server.answers["/net"] = [stalls_after(PART), project.server.answers["/net"][0]]
    thread, ended = _pulling(project, [])
    files = project.cache / "files"
    until(lambda: ended or [f for f in files.glob("*.incomplete") if lf._size(str(f)) == PART])
    hosts[0].kill()
    thread.join(LONG)
    assert isinstance(ended[0], ModelHostDied)
    assert project.in_files() == []


@pytest.mark.parametrize("found", ["nothing", "placed", "kept part"])
def test_a_pull_beside_another_waits_for_it_and_says_so(
    project: Project, clock: Clock, found: str
) -> None:
    """The file is fetched, or read for its hash, once. What the other one
    does is progress for this one, and a wait in which it does nothing is
    ended by ``download_stall_s``, in words that say what it waited for."""
    project.tables("[hosts.default]", STALL)
    files = project.cache / "files"
    files.mkdir(parents=True)
    if found == "placed":
        project.place()
    elif found == "kept part":
        project.part().write_bytes(NET)
    lock = lf._Lock(str(files / f"{sha(NET)}.lock"))
    assert lock.take()
    checks, figure = found != "nothing", "bytesChecked" if found != "nothing" else "bytesDone"
    events: list[dict[str, Any]] = []
    steps = [PART // 3, PART // 2]

    def the_other_goes_to(count: int) -> None:
        if checks:
            lock._beat = 0.0  # it says it once a second
            lock.beat(count)
        else:
            project.part().write_bytes(NET[:count])

    def on_event(event: dict[str, Any]) -> None:
        events.append(event)
        if not event.get("waiting"):
            return
        if event.get(figure) == PART:
            clock.passed += 601
        elif steps and event.get(figure) == steps[0]:
            clock.passed += 400  # two of these are past the bound, had nothing moved
            steps.pop(0)
            the_other_goes_to(steps[0] if steps else PART)

    the_other_goes_to(steps[0])
    with pytest.raises(ModelHostTimeout) as err:
        gen.pull_model("hum", workspace=str(project.folder), progress=on_event)
    lock.release()
    waiting = next(event for event in events if event.get(figure) == PART)
    lines: list[str] = []
    of = gen._DownloadLines("", connectors.load_models(project.folder)["hum"], "default",
                            say_line=lines.append, in_place=False)  # fmt: skip
    of.planned, of.last = "hum", -1000.0
    of.event(waiting)
    does = "fetching" if not checks else "checking"
    says = {
        "nothing": "; another wfpy is downloading net.bin, and this one waits for it",
        "placed": "  1 MB of 3 MB checked (45.8%); another wfpy is checking net.bin, and this one "
        "waits for it",
        "kept part": "; another wfpy is checking net.bin (1 MB of 3 MB), and this one waits for it",
    }
    assert lines[-1].endswith(says[found]), lines
    why = "nothing of it arrived for" if not checks else "read no more of it for"
    after = "the check was stopped. " if found == "placed" else "the download was stopped. "
    assert str(err.value).startswith(f"another wfpy is {does} 'net.bin', and {why} {STALL} s of")
    assert after in str(err.value)
    assert not project.server.asked


# ── Files placed by hand ────────────────────────────────────────────────


def _placed_said(project: Project, lead: str, *, indented: bool = False) -> list[str]:
    files = project.cache / "files"
    end = "  checked 3 MB in N s" if indented else f"{lead}: checked 3 MB in N s"
    return [
        f"{lead}: checking 3 MB of files placed by hand, in {files}. wfpy does this once",
        end,
    ]


def test_a_pull_checks_the_files_placed_by_hand_and_asks_for_nothing(
    project: Project, capsys: pytest.CaptureFixture[str], hosts: list[ModelHost]
) -> None:
    project.place()
    status, said = _wfpy(capsys, "models", "pull", "hum")
    here = "hum: in the cache already: 2 files, 3 MB, in "
    lines = _timeless(said)
    assert (status, lines[:-1]) == (0, _placed_said(project, "hum", indented=True))
    assert lines[-1].startswith(here) and Path(lines[-1][len(here) :], "net.bin").is_file()
    assert len(hosts) == 1 and not project.server.asked
    # Once: the next one is said from the disk.
    status, said = _wfpy(capsys, "models", "pull", "hum")
    assert (status, _timeless(said)) == (0, lines[-1:]) and len(hosts) == 1


def test_a_placed_file_that_is_another_is_said_and_never_used(
    project: Project, tmp_path: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    """As many bytes, other content: a file saved under a wrong name. Said by
    each command and by the refusal of a run, and the file is left alone until
    a pull puts the right one in its place."""
    project.place(net=NET[::-1])
    path = project.cache / "files" / sha(NET)
    note = note_of(path)
    why = (
        f"1 of its 2 files is not the right one (net.bin), 3 MB. The file {path} is not net.bin: "
        "the engine lists other content for it. If you have put the right file there since, remove "
        f"{note} and wfpy checks the file again"
    )
    status, said = _wfpy(capfd, "models", "needed", "flow.py", "--json")
    found, end = json.JSONDecoder().raw_decode(said)
    (row,), beside = found["needed"], _timeless(said[end:].strip())
    assert (status, row["state"], row["reason"]) == (1, "not-cached", why)
    another = "net.bin: the file placed by hand is not the one the engine lists"
    assert beside[1] == f"hum: {another}"
    assert "placed" not in row
    with pytest.raises(ModelsMissing) as refused:
        _run(project.folder, tmp_path / "runs")
    assert f"    Detail: {why}." in str(refused.value).splitlines()
    for more in ({}, {"--json": True}):
        said = _wfpy(capfd, "models", "list", "--check", *more)[1]
        assert why in said and "checking" not in said  # read once
    assert path.read_bytes() == NET[::-1] and not project.server.asked

    status, said = _wfpy(capfd, "models", "pull", "hum")
    assert status == 0 and said.splitlines()[-1].startswith("hum: pulled: 2 files, 3 MB, in ")
    assert path.read_bytes() == NET
    assert [at for at, _ in project.server.asked] == ["/net"]


def test_a_pull_says_a_wrong_file_before_it_fetches_the_right_one(
    project: Project, capsys: pytest.CaptureFixture[str]
) -> None:
    project.place(voice=VOICE[::-1])
    said = _timeless(_wfpy(capsys, "models", "pull", "hum")[1])
    start, end = _placed_said(project, "hum", indented=True)
    assert said[:-1] == [
        start,
        "  voice/v.bin: the file placed by hand is not the one the engine lists",
        end,
        f"downloading hum (small) into {project.cache}",
        "  2 files, 3 MB; 1 of them, 3 MB, in the cache already; 195 KB to fetch",
        "  195 KB in N s; 3 MB in the cache in all",
    ]
    project.place(voice=VOICE[::-1])
    text = _wfpy(capsys, "models", "pull", "hum", "--json-lines")[1]
    lines = [json.loads(line) for line in text.splitlines()]
    assert [line["event"] for line in lines].count("start") == 1
    first, *checks = [line for line in lines if line.get("checkOnly")]
    # An editor's own first words: it is no download yet.
    assert (first["event"], first["bytesToCheck"]) == ("start", TOTAL)
    assert {line["bytesToCheck"] for line in checks} == {TOTAL}
    # What an editor's bar is drawn from: it grows by what was read and right.
    # The host looks at its own times, so the last line may be from before the
    # right file was read: `test_listed_files` holds the store's last state.
    for line in checks:
        assert (line["bytesDone"], line["filesDone"]) in ((0, 0), (len(NET), 1))
        assert line["percent"] == pytest.approx(100 * line["bytesDone"] / TOTAL, abs=0.1)
        assert line["bytes"] == 0
    last = lines[-1]
    assert (last["outcome"], last["downloaded"]) == ("done", True)
    why = "the file placed by hand is not the one the engine lists"
    assert last["restarted"] == [{"name": "voice/v.bin", "why": why}]


@pytest.mark.parametrize("by", ["the-check-before-a-run", "the-load"])
def test_a_run_checks_placed_files_once_and_says_so(
    project: Project,
    tmp_path: Path,
    capfd: pytest.CaptureFixture[str],
    hosts: list[ModelHost],
    by: str,
) -> None:
    """Before it starts, or by its load where it was told to go on without the
    check: no permission to download is needed. The next run reads nothing."""
    project.place()
    before = by == "the-check-before-a-run"
    assert _run(project.folder, tmp_path / "runs", allow_missing_models=not before)["Sound"]
    said = _timeless(capfd.readouterr().out)
    lines = _placed_said(project, "[wfpy] hum" if before else "[wfpy][agent] hum")
    assert [line for line in said if "check" in line] == lines
    started = next(n for n, line in enumerate(said) if "[wfpy][agent] hum (Hum) start" in line)
    assert (said.index(lines[0]) < started) == before
    # The host that checked is the one that loads.
    assert len(hosts) == 1 and not project.server.asked
    assert _run(project.folder, tmp_path / "runs")["Sound"]
    assert "check" not in capfd.readouterr().out


def test_no_download_is_offered_where_the_host_that_reads_placed_files_cannot_start(
    project: Project, tmp_path: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    """The host reads them for a pull too, which would fail as the check did."""
    project.place()
    project.tables("[hosts.default]", f'python = "{tmp_path / "no-such-python"}"')
    status, said = _wfpy(capfd, "models", "needed", "flow.py", "--json")
    (row,) = json.JSONDecoder().raw_decode(said)[0]["needed"]
    assert (row["state"], row["pull"]) == ("no-host", None), row
    assert "fetch it" not in _wfpy(capfd, "models", "needed", "flow.py")[1]
    assert _wfpy(capfd, "models", "pull", "hum")[0] == 1


def test_the_checks_say_how_far_they_are_beside_their_answer(
    project: Project, capfd: pytest.CaptureFixture[str]
) -> None:
    """``models needed`` and ``list --check`` read the files too, since they
    say whether a run starts: on stderr, stdout being the answer."""
    from wfpy import cli

    for argv in (["needed", "flow.py", "--json"], ["list", "--check", "--json"]):
        project.place()
        for note in (project.cache / "files").glob("*.checked"):
            note.unlink()
        with pytest.MonkeyPatch.context() as patched:
            patched.setattr(sys, "argv", ["wfpy", "models", *argv])
            with contextlib.suppress(SystemExit):
                cli.main()
        said = capfd.readouterr()
        json.loads(said.out)
        assert _timeless(said.err) == _placed_said(project, "hum")
        assert '"ready": true' in said.out


@_LINUX
@pytest.mark.parametrize(
    "argv",
    [
        ("models", "needed", "flow.py"),
        ("models", "list", "--check"),
        ("engines", "check", "tones", "--real"),
    ],
    ids=["needed", "list", "engines"],
)
def test_a_check_that_nobody_reads_goes_on_and_a_ctrl_c_ends_it(
    project: Project, argv: tuple[str, ...]
) -> None:
    """How far it is waits for a reader of stderr on a thread of its own, not
    on the one that reads the host: the host's answer is heard, and the host
    is closed, whatever the reader does."""
    project.place()
    end, full = os.pipe()
    os.set_blocking(full, False)
    with contextlib.suppress(BlockingIOError):
        while True:
            os.write(full, b"." * 4096)
    os.set_blocking(full, True)
    proc = project.start(*argv, "--json", stderr=full)
    os.close(full)
    try:
        notes = [note_of(project.cache / "files" / sha(data)) for data in (NET, VOICE)]
        until(
            lambda: proc.poll() is not None
            or (all(note.exists() for note in notes) and not _processes(proc.pid))
        )
        assert proc.poll() is None  # its lines are not read yet
        proc.send_signal(signal.SIGINT)
        proc.wait(LONG)
    finally:
        proc.kill()
        proc.wait(LONG)
        os.close(end)
    assert proc.returncode == -signal.SIGINT


@_LINUX
@pytest.mark.parametrize("lines", ["for-a-person", "json"])
def test_a_ctrl_c_of_a_check_ends_it_and_keeps_what_was_read(
    project: Project, python: str, tmp_path: Path, capsys: pytest.CaptureFixture[str], lines: str
) -> None:
    """The read is in the download's process, which the stop ends."""
    held = tmp_path / "held"
    held.touch()
    project.tables(
        "[hosts.default]", f'python = "{python}"',
        f'env = {{ WFPY_TEST_HELD_READ = "{held}", WFPY_TEST_HELD_FILE = "{sha(VOICE)}" }}',
    )  # fmt: skip
    project.place()
    more = ("--json-lines",) if lines == "json" else ()
    proc = project.start("models", "pull", "hum", *more)
    try:
        note = note_of(project.cache / "files" / sha(NET))
        until(lambda: proc.poll() is not None or note.exists())
        assert proc.stdout is not None
        if lines == "json":
            # Until it has said so too: its last line is what it said last.
            assert any(json.loads(line).get("filesDone") == 1 for line in proc.stdout)
        ((_, host),) = _processes(proc.pid).items()
        ((role, download),) = _processes(host).items()
        assert role == host_program.DOWNLOAD_ARG
        proc.send_signal(signal.SIGINT)
        out, err = proc.communicate(timeout=LONG)
    finally:
        proc.kill()
        proc.wait(LONG)
    assert proc.returncode == -signal.SIGINT, out + err
    until(lambda: not _alive(download) and not _alive(host))
    if lines == "json":
        end = json.loads(out.splitlines()[-1])
        assert (end["outcome"], end["filesDone"], end["bytesKept"]) == ("stopped", 1, 0)
    else:
        assert err == (
            "interrupted: the check was stopped. A file it read to its end is not read again\n"
        )
    held.unlink()
    said = _timeless(_wfpy(capsys, "models", "pull", "hum")[1])
    assert said[0].startswith("hum: checking 195 KB of files placed by hand")
    assert not project.server.asked


def test_a_disk_that_gives_nothing_ends_a_check_and_is_named(
    project: Project, python: str, tmp_path: Path, clock: Clock
) -> None:
    held = tmp_path / "held"
    held.touch()
    project.tables(
        "[hosts.default]", f'python = "{python}"', STALL,
        f'env = {{ WFPY_TEST_HELD_READ = "{held}", WFPY_TEST_HELD_FILE = "{sha(VOICE)}" }}',
    )  # fmt: skip
    project.place()
    with pytest.raises(ModelHostTimeout) as err:
        past = clock.passes_at(lambda e: (e.get("checking") or {}).get("name") == "voice/v.bin")
        gen.pull_model("hum", workspace=str(project.folder), progress=past)
    where = project.folder / ".wfpy" / "connectors.toml"
    limit = f"{STALL} s of host 'default', set in {where}"
    assert str(err.value) == (
        f"the disk gave no more of 'voice/v.bin', which wfpy was checking, for {limit}; the check "
        "was stopped. A file it read to its end is not read again: look at that disk, then run "
        "the same command again"
    )


# ── A cache that cannot be written ──────────────────────────────────────


def _checked(project: Project, lead: str, *, size: str = "3 MB", again: bool = False) -> list[str]:
    """The lines of a check there, whose notes go to the person's own folder,
    or nowhere (``again``)."""
    files = project.cache / "files"
    if again:
        said = "can write neither in that folder nor in your own cache folder, so every run checks "
        said += "them again"
    else:
        said = f"cannot write in that folder, so it keeps its notes in {_own(project) / 'files'}"
    return [
        f"{lead}: checking {size} of files placed by hand, in {files}. wfpy {said}",
        f"{lead}: checked {size} in N s",
    ]


def _of_checks(said: str) -> list[str]:
    """The lines of ``said`` that are of such a check, the same on a slow
    machine: without how far it is, and each apart where two threads wrote
    theirs at once."""
    apart = re.sub(r"(?<=[^\n])(?=\[wfpy\])", "\n", said)
    return [line for line in _timeless(apart) if "check" in line and "%" not in line]


def _own(project: Project) -> Path:
    (own,) = at_home(project.folder.parent / "home")
    return own


@pytest.fixture
def no_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """A person whose own cache folder cannot be written."""
    (tmp_path / "theirs").mkdir()
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "theirs"))
    with shut(tmp_path / "theirs"):
        yield


@not_root
@pytest.mark.parametrize("by", ["the-check-before-a-run", "the-load"])
@pytest.mark.parametrize("filled", ["by-hand", "by-a-pull-and-copied"])
def test_a_run_uses_a_cache_that_cannot_be_written(
    project: Project,
    tmp_path: Path,
    capfd: pytest.CaptureFixture[str],
    hosts: list[ModelHost],
    by: str,
    filled: str,
) -> None:
    """A team's models on a disk mounted read-only: read for their hash by the
    first run, which says where it keeps what it finds, and loaded. The next
    run says and reads nothing. Nothing there changes."""
    before = by == "the-check-before-a-run"
    if filled == "by-hand":
        project.place()
    else:
        assert _wfpy(capfd, "models", "pull", "hum")[0] == 0
        for name in (sha(NET), sha(VOICE)):  # a copy is another file than its note says
            os.utime(project.cache / "files" / name)
    asked, hosts[:] = len(project.server.asked), []
    with shut(project.cache):
        for run in (1, 2):
            capfd.readouterr()
            assert _run(project.folder, tmp_path / "runs", allow_missing_models=not before)["Sound"]
            said = _of_checks(capfd.readouterr().out)
            lines = _checked(project, "[wfpy] hum" if before else "[wfpy][agent] hum")
            assert said == (lines if run == 1 else [])
            assert len(hosts) == run
            assert not REGISTRY.unwritten
    assert len(project.server.asked) == asked
    for load in _log(project.engine, "load"):
        given = Path(load["request"]["folder"])
        assert (given / "net.bin").read_bytes() == NET
        assert given.is_relative_to(_own(project) if filled == "by-hand" else project.cache)


@not_root
@pytest.mark.parametrize("by", ["the-check-before-a-run", "the-load"])
def test_a_cache_is_checked_every_run_where_no_folder_takes_a_note(
    project: Project, tmp_path: Path, capfd: pytest.CaptureFixture[str], by: str, no_home: None
) -> None:
    """And no run fails for it. (A pull of its owner made the folder of links,
    which a load needs somewhere.)"""
    before = by == "the-check-before-a-run"
    assert _wfpy(capfd, "models", "pull", "hum")[0] == 0
    for name in (sha(NET), sha(VOICE)):
        os.utime(project.cache / "files" / name)
    with shut(project.cache):
        for _ in range(2):
            REGISTRY.unwritten.clear()  # another process
            capfd.readouterr()
            assert _run(project.folder, tmp_path / "runs", allow_missing_models=not before)["Sound"]
            said = _of_checks(capfd.readouterr().out)
            lead = "[wfpy] hum" if before else "[wfpy][agent] hum"
            assert said == _checked(project, lead, again=True)


@pytest.fixture
def temporary(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The folder for temporary ones of a host."""
    (tmp_path / "temporary").mkdir()
    monkeypatch.setenv("TMPDIR", str(tmp_path / "temporary"))
    return tmp_path / "temporary"


def _links(temporary: Path) -> list[Path]:
    return sorted(temporary.glob("wfpy-links-*"))


TWO_MODELS = _FLOW.replace(
    """

@workflow(""",
    """

@agent(transport="local", model="zoom", options={"seconds": 1})
class Zoom(Hum):
    pass


@workflow(""",
).replace(
    """    connect(hum.Sound, "Sound")
""",
    """    connect(hum.Sound, "Sound")
    zoom = Zoom()
    connect("Text", zoom.Text)
""",
)


@not_root
@pytest.mark.parametrize("by", ["the-check-before-a-run", "the-load"])
def test_a_run_has_its_links_in_a_temporary_folder_where_no_other_takes_them(
    project: Project, no_home: None, temporary: Path, by: str
) -> None:
    """A container with a read-only root: neither the cache nor the home can be
    written. The run says once where its links are, though two models of it are
    loaded there, and leaves nothing."""
    assert "class Zoom" in TWO_MODELS and "zoom.Text" in TWO_MODELS
    (project.folder / "flow.py").write_text(TWO_MODELS)
    project.tables('model = "small"', "[models.zoom]", 'engine = "tones"', 'model = "tall"')
    data = _data(project.server) + '[models.tall]\nfiles = ["net.bin"]\n'
    _engine(project.engine, CODE + ENVIRON, data)
    project.place()
    argv = ["run", "flow.py", "-i", "Text=x", "--out-dir", str(project.folder / "out")]
    with shut(project.cache):
        needed = project.start("models", "needed", "flow.py")
        out, err = needed.communicate(timeout=LONG)
        assert (needed.returncode, "a run starts" in out) == (0, True), out + err
        assert not _links(temporary)
        if by == "the-load":
            argv.append("--allow-missing-models")
        proc = project.start(*argv)
        out, err = proc.communicate(timeout=LONG)
    assert proc.returncode == 0, out + err
    loads = _log(project.engine, "load")
    folders = {Path(load["request"]["folder"]) for load in loads}
    (links,) = {folder.parents[1] for folder in folders}
    assert len(loads) == 2 and links.parent == temporary
    said = (
        f": the links to the model's files are in {links} for this run, because wfpy can make them "
        "neither beside the files nor in your own cache folder. It removes them when it ends"
    )
    # Two loads say their lines at once: another's can follow it on its line.
    assert out.count(said) == out.count(str(links)) == 1, out
    assert not list(temporary.iterdir()) and not list((project.cache / "files").glob("*.checked"))


@not_root
@pytest.mark.parametrize("by", ["the-check-before-a-run", "the-load"])
def test_a_note_that_is_lost_has_the_file_read_again(
    project: Project, python: str, no_home: None, temporary: Path, tmp_path: Path, by: str
) -> None:
    """What the check found reaches no one: the files are to be read, neither
    missing nor changed, and the run goes on."""
    lost = tmp_path / "lost"
    lost.touch()
    env = f'env = {{ WFPY_TEST_LOST_ANSWER = "{lost}" }}'
    project.tables("[hosts.default]", f'python = "{python}"', env)
    project.place()
    argv = ["run", "flow.py", "-i", "Text=x", "--out-dir", str(project.folder / "out")]
    with shut(project.cache):
        proc = project.start(*argv, *(["--allow-missing-models"] if by == "the-load" else []))
        out, err = proc.communicate(timeout=LONG)
    assert proc.returncode == 0, out + err
    assert not lost.exists() and out.count(": checked 3 MB in ") == 2, out
    assert len(_log(project.engine, "load")) == 1


def test_no_request_of_a_host_loads_the_store(
    project: Project, python: str, tmp_path: Path
) -> None:
    """Two at once loaded one each, and the notes in one of them were lost: each
    process of a host has it before a second thread can ask for it."""
    env = 'env = { WFPY_TEST_STORE_ON_ITS_FIRST_THREAD = "1" }'
    project.tables("[hosts.default]", f'python = "{python}"', env)
    project.place()
    assert _run(project.folder, tmp_path / "runs", allow_missing_models=True)["Sound"]


@not_root
def test_a_file_whose_notes_are_all_lost_is_not_said_to_be_missing(
    project: Project, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Nor changed: nobody knows that. It is read so many times and no more."""
    project.place()
    table = connectors.load_models(project.folder)["hum"]
    ours = host_program._ListedFiles()
    asked: list[dict[str, Any]] = []
    with pytest.raises(host_program.HostError) as refused:
        ours.folder("tones", "small", gen.listed_files(table), lambda: False, False, asked.append)
    assert len(asked) == host_program.CHECKS_AT_MOST and {a["check"] for a in asked} == {TOTAL}
    assert (refused.value.code, refused.value.message) == (
        "failed",
        "wfpy could not confirm 2 of its 2 files (net.bin, voice/v.bin). It checked them 3 times, "
        "and each time the result was lost, or the file was touched after. Try again when no other "
        f"program is working in {project.cache}",
    )
    # A firing's record has the two apart (`fields_of`), as the reply has them.
    parts = refused.value.in_reply()["parts"]
    assert parts["fix"] == f"Try again when no other program is working in {project.cache}"
    assert f"{parts['reason']} {parts['fix']}" == refused.value.message

    # Told in the end, it is as if it had been told at once.
    def tells(more: dict[str, Any]) -> None:
        asked.append(more)
        if len(asked) == 2:
            for name, file in gen.listed_files(table).items():
                ours.of("tones", name, {name: file}).check()

    asked.clear()
    made = ours.folder("tones", "small", gen.listed_files(table), lambda: False, False, tells)
    assert len(asked) == 2 and (Path(made) / "net.bin").read_bytes() == NET


@_LINUX
@not_root
@pytest.mark.parametrize(
    "killed", ["the-host-by-a-second-ctrl-c", "the-host-by-another", "wfpy-by-another"]
)
def test_a_killed_host_leaves_no_links(
    project: Project, no_home: None, temporary: Path, killed: str
) -> None:
    """One that wfpy kills, or that something else does, is cleaned up by
    wfpy; one whose wfpy is gone sees that and removes them itself."""
    asleep = 'def generate(model, request, job):\n    log("generate")\n    time.sleep(600)\n'
    _engine(project.engine, CODE + ENVIRON + "import time\n" + asleep, _data(project.server))
    project.place()
    with shut(project.cache):
        proc = project.start(
            "run", "flow.py", "-i", "Text=x", "--out-dir", str(project.folder / "out")
        )
        try:
            until(lambda: proc.poll() is not None or _log(project.engine, "generate"))
            assert proc.poll() is None
            (links,) = _links(temporary)
            assert [path.name for path in links.rglob("net.bin")] == ["net.bin"]
            host = _processes(proc.pid)[""]
            worker = _processes(host)[host_program.WORKER_ARG]
            if killed == "the-host-by-a-second-ctrl-c":
                proc.send_signal(signal.SIGINT)
                assert proc.stderr is not None
                for line in proc.stderr:
                    if "stopping" in line:
                        break
                proc.send_signal(signal.SIGINT)
            else:
                os.kill(host if killed == "the-host-by-another" else proc.pid, signal.SIGKILL)
            proc.communicate(timeout=LONG)
        finally:
            proc.kill()
            proc.wait(LONG)
        until(lambda: not _alive(worker) and not _alive(host))
        until(lambda: not _links(temporary))
    assert (project.cache / "files" / sha(NET)).read_bytes() == NET


@not_root
def test_a_model_whose_links_have_no_place_starts_no_run(
    project: Project,
    tmp_path: Path,
    capfd: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    hosts: list[ModelHost],
    no_home: None,
    temporary: Path,
) -> None:
    """Said by every command, and by a run before it starts, before the files
    are read for their hash: that would change nothing of it."""
    monkeypatch.setattr(lf, "temporary_folders", lambda _, name: [str(temporary / name)])
    project.place()
    reason = (
        "wfpy loads a model from a folder of links to its files, and it has no place to make that "
        "folder."
    )
    fix = "Set TMPDIR to a folder you can write in, then try again."
    with shut(project.cache), shut(temporary):
        status, said = _wfpy(capfd, "models", "needed", "flow.py", "--json")
        found = json.loads(said)
        (row,) = found["needed"]
        assert (status, found["startsRun"], found["refused"]) == (1, False, ["hum"])
        assert (row["state"], row["ready"], row["cached"]) == ("refused", False, True)
        (no,) = row["refusals"]
        assert (no["kind"], no["reason"], no["fix"]) == (
            "links", f"Agent 'hum' cannot use the model 'hum'. {reason}", fix
        )  # fmt: skip
        detail = no["detail"]
        assert detail.startswith(f"{project.cache}{os.sep}") and detail.count("; ") == 2
        assert detail.endswith(f"; {temporary}: Permission denied")
        status, said = _wfpy(capfd, "models", "needed", "flow.py")
        assert status == 1 and "a run starts" not in said
        assert said.splitlines()[0].endswith("for hum: in the cache, and refused")
        status, said = _wfpy(capfd, "models", "list", "--check")
        assert status == 1 and f"The model 'hum' cannot load. {reason}" in said and fix in said
        status, said = _wfpy(capfd, "models", "pull", "hum")
        assert (status, said) == (
            1, "Error: the model 'hum' is in the cache, but no run can load it. "
            f"{reason} {fix}\n  Detail: {detail}\n"
        )  # fmt: skip
        with pytest.raises(ModelsMissing) as refused:
            _run(project.folder, tmp_path / "runs")
        assert str(refused.value).splitlines() == [
            "this run cannot start. Nothing was downloaded or loaded.",
            f"  Agent 'hum' cannot use the model 'hum'. {reason}",
            f"    {fix}",
            f"    Detail: {detail}",
        ]
        assert not hosts and not (tmp_path / "runs").exists()
        # A run told to go on without the check fails in the same words.
        with pytest.raises(Exception, match=re.escape(f"{reason} {fix} Detail: ")):
            _run(project.folder, tmp_path / "runs", allow_missing_models=True)


@_LINUX
@not_root
def test_of_two_runs_at_once_one_reads_the_files_of_a_cache_that_cannot_be_written(
    project: Project, python: str, tmp_path: Path
) -> None:
    held = tmp_path / "held"
    held.touch()
    project.tables(
        "[hosts.default]", f'python = "{python}"',
        f'env = {{ WFPY_TEST_HELD_READ = "{held}", WFPY_TEST_HELD_FILE = "{sha(VOICE)}" }}',
    )  # fmt: skip
    project.place()
    procs: list[subprocess.Popen[str]] = []
    with shut(project.cache):
        try:
            procs.append(project.start("models", "pull", "hum", "--json-lines"))
            until(lambda: Path(f"{held}.reads").exists() or procs[0].poll() is not None)
            procs.append(project.start("models", "pull", "hum", "--json-lines"))
            assert procs[1].stdout is not None
            lines = map(json.loads, procs[1].stdout)
            assert any(line.get("waiting") == "voice/v.bin" for line in lines)
            held.unlink()
            for proc in procs:
                out, err = proc.communicate(timeout=LONG)
                assert proc.returncode == 0, out + err
        finally:
            for proc in procs:
                proc.kill()
                proc.wait(LONG)
    assert Path(f"{held}.reads").read_text() == "x"
    (own,) = at_home(tmp_path / "home")
    assert sorted(path.suffix for path in (own / "files").iterdir()) == [".checked", ".checked"]


@not_root
@pytest.mark.parametrize("why", ["not-there", "a-link-to-nothing", "closed", "a-part-is-kept"])
def test_no_command_that_would_fail_is_suggested(
    project: Project, tmp_path: Path, capfd: pytest.CaptureFixture[str], why: str
) -> None:
    """Of a cache that is not there, whose name is a link to a disk that is not
    connected, that the person may not enter, or that keeps a part of a
    download and cannot be written: the reason first, then who can help."""
    disk = tmp_path / "disk"
    disk.mkdir()
    project.tables("[hosts.default]", f'env = {{ {lf.CACHE_ENV} = "{disk / "models"}" }}')
    files = disk / "models" / "files"
    if why == "a-link-to-nothing":
        (disk / "models").symlink_to(tmp_path / "unplugged")
    elif why != "not-there":
        files.mkdir(parents=True)
        (files / sha(VOICE)).write_bytes(VOICE)
    if why == "a-part-is-kept":
        (files / f"{sha(NET)}.wfpy-partial").write_bytes(NET[:PART])
        assert "models pull hum --discard" in _wfpy(capfd, "models", "needed", "flow.py")[1]
    around = contextlib.nullcontext()
    if why == "closed":
        (disk / "models").chmod(0)
    elif why != "a-link-to-nothing":
        around = shut(disk)
    try:
        with around:
            status, said = _wfpy(capfd, "models", "needed", "flow.py")
            listed = _wfpy(capfd, "models", "list", "--check")[1]
    finally:
        (disk / "models").exists() and (disk / "models").chmod(0o755)
    both = "2 of its 2 files are missing (net.bin, voice/v.bin), 3 MB"
    reason, fix = {
        "not-there": (
            f"the folder {disk / 'models'} is not there: {both}",
            f"The folder {disk / 'models'} is not there and wfpy cannot make it, so it cannot "
            "download the files. If the folder is on another disk, connect that disk. Or set "
            "WFPY_MODEL_CACHE to a folder you can write in.",
        ),
        "a-link-to-nothing": (
            f"the folder {disk / 'models'} (a link to {tmp_path / 'unplugged'}) is not there: "
            f"{both}",
            f"The folder {disk / 'models'} (a link to {tmp_path / 'unplugged'}) is not there and "
            "wfpy cannot make it, so it cannot download the files. If the folder is on another "
            "disk, connect that disk. Or set WFPY_MODEL_CACHE to a folder you can write in.",
        ),
        "closed": (
            f"you may not open the folder {disk / 'models'}, so wfpy cannot see the model's files",
            f"You may not open {disk / 'models'}, so wfpy cannot download the files there. Ask "
            "whoever owns it to let you read it, or set WFPY_MODEL_CACHE to another folder.",
        ),
        "a-part-is-kept": (
            "1 of its 2 files is missing (net.bin), 3 MB, and 195 KB of files placed by hand are "
            "not checked yet",
            f"wfpy cannot write in {files}, where it keeps such files, so it cannot download "
            "them. Ask whoever owns that folder to put the files there, or set WFPY_MODEL_CACHE "
            "to another folder.",
        ),
    }[why]
    lines = said.splitlines()
    assert status == 1 and f"for hum: not in the cache: {reason}" in lines[0], said
    assert lines[-1] == "a run is refused before it starts: see above"
    assert f"not in the cache: {reason}" in listed
    # Why, and what to do, a line each.
    assert all(fix in " ".join(text.split()) for text in (said, listed)), said + listed
    assert "models pull" not in said + listed and "--discard" not in said + listed
    assert ("the download did not finish" in said) == (why == "a-part-is-kept")


@not_root
def test_a_wrong_file_is_known_to_wfpy_where_no_folder_takes_a_note(
    project: Project, capfd: pytest.CaptureFixture[str], no_home: None
) -> None:
    """By the answer of the check: the model is said to miss it, and not to be
    still unchecked."""
    project.place(voice=VOICE[::-1])
    with shut(project.cache):
        status, said = _wfpy(capfd, "models", "needed", "flow.py", "--json")
    (row,) = json.JSONDecoder().raw_decode(said)[0]["needed"]
    assert (status, row["state"]) == (1, "not-cached") and "voice/v.bin" in row["reason"]


def test_a_check_reads_what_was_placed_though_another_file_is_missing(project: Project) -> None:
    """A `pull` that may not download reads each file there is: one removed
    since wfpy looked keeps none of the others from its check."""
    project.place()
    (project.cache / "files" / sha(NET)).unlink()
    settings = {"source_path": str(project.folder / "flow.py")}
    resolved = gen.resolve(types.SimpleNamespace(model="hum"), settings)
    REGISTRY.run_started()
    try:
        reply = gen.check_placed(resolved.model, resolved.host, None, prefix="hum")
    finally:
        REGISTRY.run_finished()
    assert (reply["cached"], reply["reason"]) == (
        False, "1 of its 2 files is missing (net.bin), 3 MB"
    )  # fmt: skip
    assert note_of(project.cache / "files" / sha(VOICE)).exists() and not project.server.asked


@not_root
def test_wfpy_looks_for_the_notes_where_the_models_host_keeps_them(
    project: Project, tmp_path: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    """The environment of the host's table names the person's cache folder: a
    look that starts no host reads it there."""
    project.tables("[hosts.default]", f'env = {{ XDG_CACHE_HOME = "{tmp_path / "other"}" }}')
    project.place()
    with shut(project.cache):
        assert "keeps its notes in" in _wfpy(capfd, "models", "list", "--check")[1]
        said = _wfpy(capfd, "models", "list", "--check")[1]
        assert "checking" not in said and "not checked" not in said
    (own,) = (tmp_path / "other" / "wfpy" / "stores").iterdir()
    assert len(list((own / "files").iterdir())) == 2 and not at_home(tmp_path / "home")


@not_root
@pytest.mark.parametrize("left", ["missing", "another"])
def test_nothing_is_downloaded_into_a_cache_that_cannot_be_written(
    project: Project, tmp_path: Path, capfd: pytest.CaptureFixture[str], left: str
) -> None:
    """Said alike by every command, and by a run before it starts, whatever
    lets it download. A file that is not the right one is read once for all."""
    project.place(voice=VOICE[::-1])
    if left == "missing":
        (project.cache / "files" / sha(VOICE)).unlink()
    project.tables("[models.hum]", "download = true", file=project.user)
    files = project.cache / "files"
    fix = [
        f"wfpy cannot write in {files}, where it keeps such files, so it cannot download them.",
        "Ask whoever owns that folder to put the files there, or set WFPY_MODEL_CACHE to another "
        "folder.",
    ]
    with shut(project.cache):
        status, said = _wfpy(capfd, "models", "needed", "flow.py", "--json")
        found, end = json.JSONDecoder().raw_decode(said)
        (row,) = found["needed"]
        assert (status, row["state"], row["fix"], row["pull"]) == (1, "not-cached", fix, None)
        assert not row["mayDownload"]["allowed"] and not found["startsRun"]
        checked = said[end:].count(f"keeps its notes in {tmp_path / 'home'}")
        assert checked == (1 if left == "another" else 0)
        said = _wfpy(capfd, "models", "list", "--check", "--json")[1]
        (listed,) = json.loads(said)["models"]
        assert (listed["reason"], listed["fix"]) == (row["reason"], fix)
        for granted in (False, True):
            with pytest.raises(ModelsMissing) as refused:
                _run(project.folder, tmp_path / "runs", allow_model_download=granted)
            lines = str(refused.value).splitlines()
            assert lines[2:] == [
                f"    Detail: {row['reason']}.",
                *(f"    {line}" for line in fix),
                "  Then start the run again.",
            ]
        status, said = _wfpy(capfd, "models", "pull", "hum")
        assert (status, said) == (
            1, f"Error: the model 'hum' is not on this machine: {row['reason']}\n"
            f"  {fix[0]}\n  {fix[1]}\n",
        )  # fmt: skip
        if left == "another":
            # The pull is the first to read it: no second look before it stops.
            for note in (_own(project) / "files").iterdir():
                note.unlink()
            status, said = _wfpy(capfd, "models", "pull", "hum", "--json-lines")
            lines = [json.loads(line) for line in said.splitlines()]
            read = [line["bytesChecked"] for line in lines if line["event"] == "progress"]
            assert max(read) == TOTAL and all(line["checkOnly"] for line in lines[1:-1])
            assert (status, lines[-1]["code"]) == (1, "download-failed")
            assert lines[-1]["message"] == f"hum: {fix[0]} {fix[1]} Detail: Permission denied."
    assert not project.server.asked and not (tmp_path / "runs").exists()


@not_root
@pytest.mark.parametrize("home", ["takes-it", "takes-none"])
def test_a_check_not_kept_beside_the_files_says_so_to_an_editor(
    project: Project, capsys: pytest.CaptureFixture[str], request: pytest.FixtureRequest, home: str
) -> None:
    if home == "takes-none":
        request.getfixturevalue("no_home")
    project.place()
    with shut(project.cache):
        status, said = _wfpy(capsys, "models", "pull", "hum", "--json-lines")
        assert "checking" not in _wfpy(capsys, "models", "pull", "hum")[1]  # one process
    lines = [json.loads(line) for line in said.splitlines()]
    kept = [{key: line[key] for key in ("notesIn", "notKept") if key in line} for line in lines]
    of_all = (
        {"notKept": True} if home == "takes-none" else {"notesIn": str(_own(project) / "files")}
    )
    assert status == 0 and len(kept) > 2 and kept == [{}, *[of_all] * (len(kept) - 2), {}]
    assert (lines[-1]["outcome"], lines[-1]["path"]) == ("done", str(project.cache / "files"))
    # One that is kept beside them says nothing of it.
    REGISTRY.unwritten.clear()
    for body in (NET, VOICE):
        os.utime(project.cache / "files" / sha(body))
    said = _wfpy(capsys, "models", "pull", "hum", "--json-lines")[1]
    lines = [json.loads(line) for line in said.splitlines()]
    assert [line["event"] for line in lines[:2]] == ["start", "progress"]
    assert not [line for line in lines if "notKept" in line or "notesIn" in line]


@pytest.mark.parametrize("home", ["takes-it", "takes-none"])
def test_a_pull_whose_notes_cannot_be_written_is_whole_all_the_same(
    project: Project,
    python: str,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    home: str,
) -> None:
    """The disk takes the files, and not what was found of them."""
    project.tables(
        "[hosts.default]", f'python = "{python}"',
        f'env = {{ WFPY_TEST_NO_NOTES = "{project.cache / "files"}" }}',
    )  # fmt: skip
    if home == "takes-none":
        monkeypatch.setenv("XDG_CACHE_HOME", str(project.folder / "flow.py"))  # no folder
    status, said = _wfpy(capsys, "models", "pull", "hum")
    assert status == 0 and "hum: pulled: 2 files, 3 MB, in " in said, said
    assert len(project.server.asked) == 2
    assert len(REGISTRY.unwritten) == (2 if home == "takes-none" else 0)


@not_root
@pytest.mark.parametrize("home", ["takes-it", "takes-none"])
def test_a_file_of_two_models_is_read_once_in_a_cache_that_cannot_be_written(
    project: Project,
    server: Server,
    capfd: pytest.CaptureFixture[str],
    request: pytest.FixtureRequest,
    home: str,
) -> None:
    """Each model of ``list --check`` has a host of its own, which finds what
    the one before it found, or is told."""
    other = b"other" * 60_000
    entry = server.put("/other", other)
    data = _data(server) + (
        f'[files."other.bin"]\nurl = "{entry["url"]}"\nbytes = {entry["bytes"]}\n'
        f'sha256 = "{entry["sha256"]}"\n[models.tall]\nfiles = ["net.bin", "other.bin"]\n'
    )
    _engine(project.engine, CODE + ENVIRON, data)
    project.tables('model = "small"', "[models.zoom]", 'engine = "tones"', 'model = "tall"')
    project.place()
    (project.cache / "files" / sha(other)).write_bytes(other)
    again = home == "takes-none"
    if again:
        request.getfixturevalue("no_home")
    with shut(project.cache):
        status, said = _wfpy(capfd, "models", "list", "--check")
    lines = _of_checks(said)
    assert status == 0, said
    assert lines == [
        *_checked(project, "hum", again=again),
        *_checked(project, "zoom", size="293 KB", again=again),
    ]


# ── A run ───────────────────────────────────────────────────────────────


def test_a_run_that_may_not_download_is_refused_and_says_the_command(
    project: Project, tmp_path: Path, capsys: pytest.CaptureFixture[str], hosts: list[ModelHost]
) -> None:
    missing = (
        f"the folder {project.cache} is not there: "
        "2 of its 2 files are missing (net.bin, voice/v.bin), 3 MB"
    )
    with pytest.raises(ModelsMissing) as refused:
        _run(project.folder, tmp_path / "runs")
    assert str(refused.value).splitlines() == [
        "this run cannot start. Nothing was downloaded or loaded.",
        "  The model 'hum' (small) is not on this machine. Agent 'hum' needs it.",
        f"    Detail: {missing}.",
        "  This run may not download models. Do one of these:",
        "    Download it now:           wfpy models pull hum",
        "    Let this run download it:  wfpy run flow.py --allow-model-download",
        "    Allow it on this machine:  set download = true in [models.hum] of "
        f"{gen._home_path(project.user)}",
    ]
    assert not (tmp_path / "runs").exists()
    status, said = _wfpy(capsys, "models", "needed", "flow.py", "--json")
    found = json.loads(said)
    (row,) = found["needed"]
    assert (status, found["missing"], row["reason"]) == (1, ["hum"], missing)
    pull = ["wfpy", "models", "pull", "hum", "--workspace", str(project.folder)]
    assert (row["pull"], row["filesTotal"], row["bytesTotal"]) == (pull, 2, TOTAL)
    assert row["mayDownload"] == {"allowed": False, "by": None, "file": None}
    assert "fix" not in row and "unfinished" not in row
    status, said = _wfpy(capsys, "models", "needed", "flow.py")
    assert said.splitlines()[1:3] == [
        "    the whole: 2 files, 3 MB",
        f"    fetch it: {' '.join(pull)}",
    ]
    assert not hosts and not project.server.asked
    # The command it gave, run from another folder.
    os.chdir(tmp_path)
    assert _wfpy(capsys, *pull[1:])[0] == 0
    os.chdir(project.folder)
    assert _wfpy(capsys, "models", "needed", "flow.py")[0] == 0


@pytest.mark.parametrize("granted", ["by-the-users-file", "by-the-run"])
def test_a_run_that_may_download_fetches_before_it_loads(
    project: Project,
    tmp_path: Path,
    capfd: pytest.CaptureFixture[str],
    granted: str,
) -> None:
    by_run = granted == "by-the-run"
    if not by_run:
        project.tables("[models.hum]", "download = true", file=project.user)
        found = json.loads(_wfpy(capfd, "models", "needed", "flow.py", "--json")[1])
        (row,) = found["needed"]
        assert (found["startsRun"], found["missing"], row["state"]) == (True, [], "not-cached")
        assert row["mayDownload"] == {"allowed": True, "by": "grant", "file": str(project.user)}
    assert _run(project.folder, tmp_path / "runs", allow_model_download=by_run)["Sound"]
    said = capfd.readouterr()
    lines = [re.sub(r"^\[wfpy\]\[agent\] ", "", x) for x in _timeless(said.out + said.err)]
    # Said where it takes a second or more, as on a busy machine.
    lines = [line for line in lines if "started the process of" not in line]
    at = lines.index(f"hum: downloading model hum (small) into {project.cache}")
    assert lines[at + 1 : at + 3] == [
        "hum: downloading hum: 2 files, 3 MB; 3 MB to fetch",
        "hum: downloaded hum: 3 MB in N s",
    ]
    assert lines[at + 3].startswith("hum: loaded hum in ")
    (load,) = _log(project.engine, "load")
    given = Path(load["request"]["folder"])
    assert given.parent == project.cache / "tones" and (given / "voice" / "v.bin").is_file()
    # The second run asks for nothing and needs no permission.
    asked = len(project.server.asked)
    if not by_run:
        project.user.unlink()
    assert _run(project.folder, tmp_path / "runs")["Sound"]
    assert len(project.server.asked) == asked == 2
    assert "downloading" not in capfd.readouterr().out


@pytest.mark.parametrize("does", ["fetches", "checks"])
def test_a_run_says_where_its_listed_files_are_as_it_says_a_hubs(
    project: Project,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    events: list[dict[str, Any]],
    does: str,
) -> None:
    """The stages an editor reads and the line of a terminal
    (docs/generation-progress.md), while the server sends no more or another
    wfpy reads the same file. The line goes with its download, and no time of
    it is the load's."""
    (project.engine / "engine.py").write_text(CODE + "\ndef start(job):\n    pass\n" + ENVIRON)
    of: dict[str, Any] = {"allow_model_download": True}
    if does == "fetches":
        rest = project.server.answers["/net"][0]
        project.server.answers["/net"] = [stalls_after(PART), rest]
        let_go, line = project.server.release.set, "downloading hum: 1 MB of 3 MB (45.8%), "
    else:
        project.place()
        lock = lf._Lock(str(project.cache / "files" / f"{sha(NET)}.lock"))
        assert lock.take()
        lock.beat(PART)
        let_go, line = lock.release, "1 MB of 3 MB checked (45.8%); another wfpy is checking"
        of = {"allow_missing_models": True}
    screen = _on_a_screen(monkeypatch)
    ended: list[Any] = []
    going = threading.Thread(
        target=lambda: ended.append(_run(project.folder, tmp_path / "runs", **of)), daemon=True
    )
    going.start()
    try:
        until(lambda: ended or screen.line().startswith(f"[wfpy][agent] hum: {line}"))
        assert not ended, screen.getvalue()
        assert _stages(events, "hum")[-1] == "downloading"
        said = _of(events, "downloading")[-1]
        assert (said["percent"], said.get("checkOnly")) == (45.8, does == "checks" or None)
        time.sleep(1.2)
    finally:
        let_go()
        going.join(LONG)
    assert ended and ended[0]["Sound"]
    stages = [s for n, s in enumerate(_stages(events, "hum")) if s != "downloading" or not n]
    assert stages[:6] == ["start", "starting", "starting", "downloaded", "loading", "loaded"]
    assert _of(events, "loading")[-1]["seconds"] < 1.0
    assert not [shown for shown in screen.lines() if "1 MB of" in shown], screen.lines()
    end = "hum: downloaded hum: 3 MB in" if does == "fetches" else "hum: checked 3 MB in"
    assert "1 MB of" not in screen.getvalue().partition(end)[2]
    assert not _stdio_runtime._saying


def test_a_check_of_placed_files_takes_the_line_of_what_a_run_looks_for(
    project: Project, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Before a run starts: one line, which says how far it has read."""
    from wfpy import _generation_progress

    monkeypatch.setattr(_generation_progress, "SAID_AFTER_S", 0.0)
    project.place()
    lock = lf._Lock(str(project.cache / "files" / f"{sha(NET)}.lock"))
    assert lock.take()
    lock.beat(PART)
    screen = _on_a_screen(monkeypatch)
    going = threading.Thread(target=_run, args=(project.folder, tmp_path / "runs"), daemon=True)
    going.start()
    try:
        until(lambda: not going.is_alive() or "[wfpy] hum: 1 MB of 3 MB checked" in screen.line())
        before = len(screen.getvalue())
        # Longer than a turn of another that has something to say.
        time.sleep(_stdio_runtime.TURN_S + 1.0)
        lock._beat = 0.0  # it says it once a second
        lock.beat(2 * PART)
        until(lambda: " checked (91.6%)" in screen.line())
        assert "looking for" not in screen.getvalue()[before:]
    finally:
        lock.release()
        going.join(LONG)
    assert not going.is_alive() and not _stdio_runtime._saying


@_LINUX
def test_a_ctrl_c_of_a_run_that_downloads_ends_it_and_keeps_what_arrived(
    project: Project, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The first one, as for a hub's download: nothing is loaded, and the
    line that goes on with the run lets it download again."""
    rest = project.server.answers["/net"][0]
    project.server.answers["/net"] = [stalls_after(PART), rest]
    runs = tmp_path / "runs"
    proc = project.start(
        "run", "flow.py", "-i", "Text=x", "--out-dir", str(runs), "--allow-model-download"
    )
    try:
        until(lambda: proc.poll() is not None or lf._size(str(project.part())) == PART)
        proc.send_signal(signal.SIGINT)
        out, err = proc.communicate(timeout=LONG)
    finally:
        proc.kill()
        proc.wait(LONG)
    assert proc.returncode == -signal.SIGINT, out + err
    assert "interrupted while the model was downloading; the download was cancelled" in out + err
    assert "--allow-model-download --resume-from=" in err
    assert not _log(project.engine, "load")
    _goes_on(project, capsys)


def test_a_project_cannot_let_itself_download(project: Project, tmp_path: Path) -> None:
    """The grant is the user's alone, as for every model."""
    file = project.folder / ".wfpy" / "connectors.toml"
    file.write_text(file.read_text() + "download = true\n")
    with pytest.raises(connectors.SettingRefused, match="download"):
        _run(project.folder, tmp_path / "runs")
    assert not project.server.asked


def test_who_says_no_network_has_no_download_and_the_files_that_are_here(
    project: Project, tmp_path: Path, capsys: pytest.CaptureFixture[str], hosts: list[ModelHost]
) -> None:
    """``HF_HUB_OFFLINE`` of the host's environment: said in one line by each
    command and before a run, whatever lets it download."""
    project.tables("[hosts.default]", 'env = { HF_HUB_OFFLINE = "1" }')
    project.tables("[models.hum]", "download = true", file=project.user)
    line = (
        "wfpy downloaded nothing: HF_HUB_OFFLINE=1 says to use no network. To download it, remove "
        "that variable."
    )
    for argv in (("pull", "hum"), ("needed", "flow.py"), ("list", "--check")):
        status, said = _wfpy(capsys, "models", *argv)
        assert status == 1 and [text.strip() for text in said.splitlines()].count(line) == 1, said
    row = json.loads(_wfpy(capsys, "models", "needed", "flow.py", "--json")[1])["needed"][0]
    assert (row["pull"], row["mayDownload"]["allowed"], row["fix"]) == (None, False, [line])
    with pytest.raises(ModelsMissing, match="says to use no network"):
        _run(project.folder, tmp_path / "runs", allow_model_download=True)
    assert not hosts
    more = {"allow_model_download": True, "allow_missing_models": True}
    with pytest.raises(ModelHostError) as err:
        _run(project.folder, tmp_path / "runs", **more)
    assert f"hum: {line}" in str(err.value) and not project.server.asked
    project.place()
    assert _run(project.folder, tmp_path / "runs")["Sound"]
    assert not project.server.asked


def test_a_load_that_may_not_download_reads_no_file_where_others_are_missing(
    project: Project, tmp_path: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    """The long read would be for nothing: the load is refused first, and
    each command says of the placed one that it is not checked yet."""
    project.place()
    files = project.cache / "files"
    (files / sha(VOICE)).unlink()
    why = (
        "1 of its 2 files is missing (voice/v.bin), 195 KB, and 3 MB of files placed by hand are "
        "not checked yet"
    )
    with pytest.raises(ModelHostError) as err:
        _run(project.folder, tmp_path / "runs", allow_missing_models=True)
    assert str(err.value).endswith(f"  Detail: {why}.")
    said = capfd.readouterr()
    assert "checking" not in said.out + said.err
    assert _wfpy(capfd, "models", "list", "--check")[1].count(why) == 1
    row = json.loads(_wfpy(capfd, "models", "needed", "flow.py", "--json")[1])["needed"][0]
    assert (row["state"], row["reason"]) == ("not-cached", why)
    assert os.listdir(files) == [sha(NET)] and not project.server.asked


def test_a_firing_that_may_not_download_says_the_ways(project: Project, tmp_path: Path) -> None:
    """A run told to go on without the check: its firing says the same."""
    with pytest.raises(ModelHostError) as err:
        _run(project.folder, tmp_path / "runs", allow_missing_models=True)
    assert err.value.code == "not-cached"
    assert str(err.value).splitlines() == [
        "hum: model 'hum' (small) is not on this machine, and this run may not download it.",
        "  Fetch it first:                wfpy models pull hum",
        "  Or let this run download it:   wfpy run flow.py --allow-model-download",
        "  Or allow it on this machine:   download = true in [models.hum] of "
        f"{gen._home_path(project.user)}",
        f"  Detail: the folder {project.cache} is not there: "
        "2 of its 2 files are missing (net.bin, voice/v.bin), 3 MB.",
    ]
    fields = fields_of(err.value)
    pull = ["wfpy", "models", "pull", "hum", "--workspace", str(project.folder)]
    assert (fields["store"], fields["pull"]) == ("listed-files", pull)
    assert fields["detail"] == (
        f"the folder {project.cache} is not there: "
        "2 of its 2 files are missing (net.bin, voice/v.bin), 3 MB"
    )
    assert not project.server.asked


@not_root
@pytest.mark.parametrize("why", ["not-there", "not-there-to-download-into", "no-place"])
def test_a_firing_a_store_stops_says_why_and_what_to_do_in_fields(
    project: Project,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    no_home: None,
    temporary: Path,
    why: str,
) -> None:
    """In the run's record as in its line, each part apart; and no command that
    would fail is in either."""
    disk = tmp_path / "disk"
    disk.mkdir()
    if why == "no-place":
        monkeypatch.setattr(lf, "temporary_folders", lambda _, name: [str(temporary / name)])
        project.place()
        project.cache.rename(disk / "models")
    monkeypatch.setenv(lf.CACHE_ENV, str(disk / "models"))
    may = why == "not-there-to-download-into"
    with shut(disk), shut(temporary), pytest.raises(ModelHostError) as err:
        _run(project.folder, tmp_path / "runs", allow_missing_models=True, allow_model_download=may)
    fields, line = fields_of(err.value), str(err.value)
    absent = f"The folder {disk / 'models'} is not there and wfpy cannot make it, so it cannot "
    absent += "download the files."
    mend = "If the folder is on another disk, connect that disk. Or set WFPY_MODEL_CACHE to a "
    mend += "folder you can write in."
    missing = "2 of its 2 files are missing (net.bin, voice/v.bin), 3 MB"
    code, reason, fix, detail = {
        "not-there": (
            "not-cached",
            "the model 'hum' is not on this machine: the folder "
            f"{disk / 'models'} is not there: {missing}\n{absent}",
            mend,
            None,
        ),
        "not-there-to-download-into": ("download-failed", absent, mend, "Permission denied"),
        "no-place": (
            "failed",
            lf.NO_PLACE,
            "Set TMPDIR to a folder you can write in, then try again.",
            fields.get("detail"),
        ),
    }[why]
    assert (fields["code"], fields["reason"], fields["fix"], fields.get("detail")) == (
        code, reason, fix, detail
    )  # fmt: skip
    assert why != "no-place" or str(detail).endswith(f"; {temporary}: Permission denied")
    assert (fields["engine"], fields["host"], fields["model"]["name"]) == (
        "tones",
        "default",
        "hum",
    )
    assert "pull" not in fields and "models pull" not in line and not project.server.asked
    held_to_its_line(fields, line)
    (record,) = (tmp_path / "runs").rglob("run.wf-run.json")
    error = json.loads(record.read_text(encoding="utf-8"))["error"]
    (firing,) = error["firingsFailedOrStopped"]
    assert (error["message"], firing["error"]) == (line, line.splitlines()[0])
    for said in (error, firing):
        assert {name: said.get(name) for name in fields} == fields


@pytest.mark.parametrize("answer", ["a-page", "refused"])
def test_a_file_a_server_keeps_back_is_named_with_its_address(
    project: Project, tmp_path: Path, answer: str, capsys: pytest.CaptureFixture[str]
) -> None:
    """A login page in the file's place, or a refusal: the address to open is
    a field of the run's failure, as the download's process gave it, and of
    the end of a pull."""
    page = says(200, PAGE, Content_Type=HTML, Content_Length=len(PAGE))
    project.server.answers["/net"] = [page if answer == "a-page" else answers(403)] * 2
    with pytest.raises(ModelHostError) as err:
        _run(project.folder, tmp_path / "runs", allow_model_download=True)
    fields = fields_of(err.value)
    code = "download-failed" if answer == "a-page" else "no-access"
    assert (fields["code"], fields["file"]) == (code, "net.bin")
    assert fields["address"] == project.server.url("/net")
    assert fields["reason"] in str(err.value)
    assert (fields["address"] in str(err.value)) is (answer == "a-page")
    status, said = _wfpy(capsys, "models", "pull", "hum", "--json-lines")
    end = json.loads(said.splitlines()[-1])
    assert (status, end["outcome"], end["code"]) == (1, "failed", code)
    assert (end["address"], end["file"]) == (fields["address"], "net.bin")
    assert "page" not in end


def test_a_download_that_fails_says_why_and_loads_nothing(
    project: Project, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    project.server.answers["/net"] = [answers(404)]
    said = "hum: 127.0.0.1 has no 'net.bin' at the address the engine lists (status 404)."
    status, text = _wfpy(capsys, "models", "pull", "hum")
    assert status == 1 and f"Error: {said}" in text
    with pytest.raises(ModelHostError) as err:
        _run(project.folder, tmp_path / "runs", allow_model_download=True)
    assert (err.value.code, said in str(err.value)) == ("download-failed", True)
    assert not _log(project.engine, "load")


@pytest.mark.parametrize("theirs", [None, "0"])
def test_a_models_process_with_listed_files_asks_no_hub(
    project: Project, tmp_path: Path, theirs: str | None
) -> None:
    """``HF_HUB_OFFLINE=1`` in it, unless the person set it."""
    if theirs is not None:
        project.tables("[hosts.default]", f'env = {{ HF_HUB_OFFLINE = "{theirs}" }}')
    _run(project.folder, tmp_path / "runs", allow_model_download=True)
    assert [entry["offline"] for entry in _log(project.engine, "load")] == [theirs or "1"]


# ── The token ───────────────────────────────────────────────────────────

VARIABLE = "TONES_TOKEN"


@pytest.fixture
def gated(project: Project, monkeypatch: pytest.MonkeyPatch) -> Project:
    """The project, its engine's files for a person's token, of one server."""
    data = _data(project.server, f'token_origin = "{project.server.url()}"', "[table.token_env]")
    _engine(project.engine, CODE + ENVIRON, data)
    monkeypatch.setenv(VARIABLE, SECRET)
    return project


def _names_the_token(project: Project, by: str) -> None:
    """``token_env`` in the project's own file, or in the user's, for the
    engine the project's model runs on."""
    if by == "user":
        lines = (f'token_env = "{VARIABLE}"', 'engine = "tones"')
        project.tables("[models.hum]", *lines, file=project.user)
    else:
        project.tables(f'token_env = "{VARIABLE}"')


def _trusts_the_engine(project: Project) -> None:
    """The engine's folder, in the user's file."""
    project.tables("[engines.tones]", f'path = "{project.engine}"', file=project.user)


def _the_fault(project: Project, *reasons: str, add: list[str]) -> list[str]:
    said = "The model 'hum' was not downloaded, to keep your token safe."
    count = {2: "two", 6: "six"}[len(add)]
    file = gen._home_path(project.user)
    last = f"Only your own settings may say where your token ({VARIABLE}) goes."
    return [
        " ".join([said, *reasons, last]),
        f"If you trust this, add these {count} lines to {file}:",
        *(f"  {line}" for line in add),
    ]


@pytest.mark.parametrize("by", ["user", "project"])
def test_no_token_goes_where_a_projects_engine_says(
    gated: Project,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    hosts: list[ModelHost],
    by: str,
) -> None:
    """Whichever file names the variable: a project's can name any of the
    person's. Said by every command and refused before a run, with nothing
    asked of anyone, whatever may download; the lines it gives make it work."""
    _names_the_token(gated, by)
    reasons, add, origin = [], [], gated.server.url()
    if by == "project":
        reasons = [
            f"This project's settings ({gated.folder}/.wfpy/connectors.toml) ask for your "
            f"variable {VARIABLE}, to send it to {origin}.",
            "This project uses the engine 'tones' for the model 'hum', and that engine sends the "
            f"token to {origin}.",
        ]
        add = ["[models.hum]", f'token_env = "{VARIABLE}"', 'engine = "tones"', 'model = "small"']
    else:
        gated.tables("download = true", file=gated.user)
    reasons.append(
        "The engine 'tones' says which server gets it, and that engine belongs to this project "
        "and not to you."
    )
    add += ["[engines.tones]", f'path = "{gated.engine}"']
    fault = _the_fault(gated, *reasons, add=add)
    for argv in (("pull", "hum"), ("needed", "flow.py", "--sizes"), ("list", "--check")):
        status, said = _wfpy(capsys, "models", *argv)
        assert status == 1 and all(line[1:] in said for line in fault), said
        assert "Traceback" not in said
    row = json.loads(_wfpy(capsys, "models", "needed", "flow.py", "--json")[1])["needed"][0]
    assert (row["pull"], row["mayDownload"]["allowed"], row["fix"]) == (None, False, fault)
    with pytest.raises(ModelsMissing) as refused:
        _run(gated.folder, tmp_path / "runs", allow_model_download=True)
    assert "\n".join(f"    {line}" for line in fault) in str(refused.value)
    assert str(refused.value).endswith("\n  Then start the run again.")
    assert not hosts
    more = {"allow_model_download": True, "allow_missing_models": True}
    with pytest.raises(ModelHostError) as err:
        _run(gated.folder, tmp_path / "runs", **more)
    said, (why, *ways) = str(err.value), fault
    assert said.startswith(f"hum: t{why[1:]}") and all(f"\n  {line}" in said for line in ways)
    fields = held_back(err.value, tmp_path / "runs", "model 'hum' was not downloaded, to keep ")
    assert (fields["code"], fields["store"]) == ("not-cached", "listed-files")
    assert fields["reason"] == f"t{why[1:]}"
    assert fields["fix"].splitlines() == [line.strip() for line in ways]
    assert not gated.server.asked and not hosts

    gated.tables(*(line.strip() for line in fault[2:]), file=gated.user)
    assert _run(gated.folder, tmp_path / "runs", allow_model_download=True)["Sound"]
    assert gated.server.tokens() == [f"Bearer {SECRET}"] * 2


def test_a_folder_that_is_not_there_is_not_refused_for_its_token(
    gated: Project, tmp_path: Path
) -> None:
    """A model given as a folder is loaded where it is, and no token would
    bring it: what is wrong with it is its engine's to say, which here says
    nothing, and is given no token."""
    data = f"{DATA}[options]\nsteps = {{}}\nseconds = {{}}\n[table.token_env]\n"
    _engine(gated.engine, CODE, data)
    missing = tmp_path / "not-there"
    gated.tables(f"token_env = {json.dumps(VARIABLE)}", f"model = {json.dumps(str(missing))}")
    assert _run(gated.folder, tmp_path / "runs", allow_missing_models=True)["Sound"]
    (load,) = [entry["request"] for entry in _log(gated.engine) if entry["what"] == "load"]
    assert (load["model"], load["token"]) == (str(missing), None)
    assert SECRET not in json.dumps(load)


def test_a_lora_an_engine_finds_itself_is_not_refused_for_its_token(
    gated: Project, tmp_path: Path
) -> None:
    """wfpy fetches a LoRA for its own engine alone. Another is given the
    LoRA's name, and no token."""
    picture = tmp_path / "a.png"
    _engine_samples.write_picture(str(picture), "reference")
    code = CODE.replace(
        "job.write_sound(output, [0.5, -0.5] * 4000, 8000)",
        f"open(output['path'], 'wb').write(open({str(picture)!r}, 'rb').read())",
    )
    data = DATA.replace("audio", "image").replace(".wav", ".png") + "[options]\nloras = {}\n"
    _engine(gated.engine, code, data)
    gated.tables("[loras.ink]", 'model = "org/ink"', f"token_env = {json.dumps(VARIABLE)}")

    @wfpy.agent(transport="local", model="hum", options={"loras": {"ink": 1.0}})
    class Draw:
        class Ports:
            Text = wfpy.Port[str](direction="in")
            Image = wfpy.Port[wfpy.File](direction="out", ext=".png")

    @wfpy.workflow(inputs={"Text": str}, outputs={"Image": wfpy.File})
    def flow() -> None:
        draw = Draw()
        wfpy.connect("Text", draw.Text)
        wfpy.connect(draw.Image, "Image")

    source = str(gated.folder / "flow.py")
    more = {"source_path": source, "allow_missing_models": True}
    assert wfpy.run(flow, {"Text": ["a fox"]}, out_dir=str(tmp_path / "runs"), **more)["Image"]
    load, asked = [entry["request"] for entry in _log(gated.engine) if "request" in entry]
    assert asked["loras"][0]["name"] == "ink" and SECRET not in json.dumps([load, asked])


@pytest.fixture
def installed(gated: Project, monkeypatch: pytest.MonkeyPatch) -> Project:
    """The engine an installed package's, and not the project's."""
    ours = _engines._Shipped("tones-pkg", "1", str(gated.engine))
    whole = {**_engines._shipped(), "tones": [ours]}
    monkeypatch.setattr(_engines, "_shipped", lambda: whole)
    file = gated.folder / ".wfpy" / "connectors.toml"
    file.write_text('[models.hum]\nengine = "tones"\n')
    return gated


def test_a_projects_file_does_not_choose_which_variable_is_sent(
    installed: Project, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Of an installed engine too, whose server the person trusts with one
    token and not with every variable they have. The user's own file wins
    over the project's, and is refused a name that is none."""
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "aws-secret")
    installed.tables('token_env = "AWS_SECRET_ACCESS_KEY"')
    lines = ("[models.hum]", "download = true", 'engine = "tones"')
    installed.tables(*lines, file=installed.user)
    status, said = _wfpy(capsys, "models", "pull", "hum")
    file = gen._home_path(installed.user)
    assert status == 1 and said.endswith(
        "the model 'hum' was not downloaded, to keep your token safe. This project's settings "
        f"({installed.folder}/.wfpy/connectors.toml) ask for your variable AWS_SECRET_ACCESS_KEY, "
        f"to send it to {installed.server.url()}. Only your own settings may say where your token "
        "(AWS_SECRET_ACCESS_KEY) goes.\n"
        f"  If you trust this, set this line in the table [models.hum] of {file}:\n"
        '    token_env = "AWS_SECRET_ACCESS_KEY"\n'
    ), said
    assert not installed.server.asked
    installed.tables("token_env = 7", file=installed.user)
    status, said = _wfpy(capsys, "models", "pull", "hum")
    assert status == 1 and "connectors.toml: [models.hum]: token_env" in said, said
    # Their variable, and no word of theirs on the engine that gets it.
    installed.user.write_text(f'[models.hum]\ntoken_env = "{VARIABLE}"\n')
    status, said = _wfpy(capsys, "models", "pull", "hum")
    assert status == 1 and "This project uses the engine 'tones' for the model 'hum', and" in said
    lines = f'[models.hum] of {file}:\n    engine = "tones"\n    model = "small"\n'
    assert said.endswith(lines), said
    assert not installed.server.asked
    installed.tables('engine = "tones"', file=installed.user)
    assert gen.pull_model("hum", workspace=str(installed.folder), say=str)["downloaded"]
    assert installed.server.tokens() == [f"Bearer {SECRET}"] * 2


def test_a_users_file_inside_the_project_gives_no_token(
    gated: Project, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The project could have written it: as for ``download = true``."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(gated.folder / "conf"))
    inside = connectors.user_file()
    assert inside.is_relative_to(gated.folder)
    gated.user = inside
    _names_the_token(gated, "user")
    _trusts_the_engine(gated)
    status, said = _wfpy(capsys, "models", "pull", "hum")
    assert status == 1 and said.endswith(
        f" Only your own settings may say where your token ({VARIABLE}) goes.\n"
        f"  Your own settings, {inside}, are inside this project, which could have written them, "
        "so they do not count. Keep them outside every project: the variable XDG_CONFIG_HOME "
        "names the folder that holds wfpy/connectors.toml.\n"
    ), said
    assert not gated.server.asked


def test_a_folder_named_by_a_link_is_what_the_link_points_at(
    gated: Project, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A link of the person's own is followed. One that is in the project
    names nothing: the project could turn it to an engine of its own."""
    _names_the_token(gated, "user")
    theirs, turned = tmp_path / "theirs", gated.folder / "engines" / "link"
    shutil.copytree(gated.engine, tmp_path / "good")
    turned.symlink_to(tmp_path / "good")
    text = gated.user.read_text()
    theirs.symlink_to(turned)
    gated.tables("[engines.any]", f'path = "{turned}"', file=gated.user)
    gated.tables("[engines.other]", f'path = "{theirs}"', file=gated.user)
    for _ in range(2):
        status, said = _wfpy(capsys, "models", "pull", "hum")
        assert status == 1 and "belongs to this project and not to you" in said, said
        turned.unlink()
        turned.symlink_to(gated.engine)
    # The engine itself named by such a link.
    gated.user.write_text(text)
    file = gated.folder / ".wfpy" / "connectors.toml"
    file.write_text('[models.hum]\nengine = "tones"\n')
    gated.tables("[engines.tones]", f'path = "{turned}"', file=gated.user)
    status, said = _wfpy(capsys, "models", "pull", "hum")
    assert status == 1 and "by a link in this project, which the project can turn to" in said, said
    assert f'in the table [engines.tones] of {gen._home_path(gated.user)}:\n    path = "' in said
    assert not gated.server.asked
    theirs.unlink()
    theirs.symlink_to(gated.engine)
    gated.user.write_text(text)
    gated.tables("[engines.tones]", f'path = "{theirs}"', file=gated.user)
    assert gen.pull_model("hum", workspace=str(gated.folder), say=str)["downloaded"]


def test_a_link_in_a_home_that_is_a_repository_is_the_persons(tmp_path: Path) -> None:
    """With no ``.wfpy`` in the repository, no project's file could turn it."""
    folder, link = tmp_path / "engine", tmp_path / "home" / "link"
    folder.mkdir()
    link.parent.mkdir()
    link.symlink_to(folder)
    own = tmp_path / "config" / "connectors.toml"
    own.parent.mkdir()
    own.write_text(f'[engines.tones]\npath = "{link}"\n')
    users = connectors.UsersFile(own, link.parent)
    assert users.names_engine(str(folder))
    (link.parent / ".wfpy").mkdir()
    assert not users.names_engine(str(folder))


def test_a_token_goes_to_its_own_server_alone(
    gated: Project, new_server: Callable[[], Server]
) -> None:
    other = new_server()
    entry = other.put("/voice", VOICE)
    toml = gated.engine / "engine.toml"
    toml.write_text(toml.read_text().replace(gated.server.url("/voice"), entry["url"]))
    _names_the_token(gated, "user")
    _trusts_the_engine(gated)
    assert gen.pull_model("hum", workspace=str(gated.folder), say=str)["downloaded"]
    assert (gated.server.tokens(), other.tokens()) == ([f"Bearer {SECRET}"], [None])


@not_root
@pytest.mark.parametrize("left", ["missing", "another"])
def test_a_token_held_back_is_said_before_a_cache_that_cannot_be_written(
    gated: Project, tmp_path: Path, capfd: pytest.CaptureFixture[str], left: str
) -> None:
    """Both stand in the way of one model. The token comes first and alone in
    what to do, with the cache in the detail, so that it is no surprise once
    the token may go. Then the cache is said as for every model, and neither
    has the server asked anything."""
    gated.place(voice=VOICE[::-1])
    if left == "missing":
        (gated.cache / "files" / sha(VOICE)).unlink()
    _names_the_token(gated, "user")
    gated.tables("download = true", file=gated.user)
    why = f"wfpy cannot write in {gated.cache / 'files'}, where it keeps such files, so it cannot "
    why += "download them."
    mend, safe = "Ask whoever owns that folder", "model 'hum' was not downloaded, to keep "
    more = {"allow_model_download": True, "allow_missing_models": True}

    def commands() -> Iterator[str]:
        for argv in (("pull", "hum"), ("needed", "flow.py", "--sizes"), ("list", "--check")):
            status, said = _wfpy(capfd, "models", *argv)
            assert status == 1 and why in said and SECRET not in said, said
            yield said
        with pytest.raises(ModelsMissing) as refused:
            _run(gated.folder, tmp_path / "runs", allow_model_download=True)
        yield str(refused.value)

    with shut(gated.cache):
        for said in commands():
            assert safe in said and mend not in said, said
            path = f'path = "{gated.engine}"\n'
            assert said.index(safe) < said.index(path) < said.index(f"Detail: {why}\n"), said
        with pytest.raises(ModelHostError) as err:
            _run(gated.folder, tmp_path / "held", **more)
        fields = held_back(err.value, tmp_path / "held", safe)
        assert fields["detail"].endswith(why) and mend not in str(err.value)
        _trusts_the_engine(gated)
        for said in commands():
            assert "your token" not in said and mend in said, said
        with pytest.raises(ModelHostError) as err:
            _run(gated.folder, tmp_path / "shut", **more)
        fields = fields_of(err.value)
        assert fields["fix"].startswith(mend) and "your token" not in str(err.value)
        assert not gated.server.asked
    assert _wfpy(capfd, "models", "pull", "hum")[0] == 0
    assert set(gated.server.tokens()) == {f"Bearer {SECRET}"}


@pytest.mark.parametrize("name", ["HTTPS_PROXY", "HOSTALIASES", "NO_LIST_HAS_THIS"])
def test_no_token_of_listed_files_goes_by_a_host_a_project_changed(
    gated: Project,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    hosts: list[ModelHost],
    name: str,
) -> None:
    """The person named the variable, the engine and its folder, and the
    project sets something for the host: the download would obey it. The
    proxy here would be the server itself, which is asked nothing; the
    person's own line for the same host lets it go."""
    _names_the_token(gated, "user")
    _trusts_the_engine(gated)
    line = f'env = {{ {name} = "{gated.server.url()}" }}'
    gated.tables("[hosts.default]", line)
    for argv in (("pull", "hum"), ("needed", "flow.py", "--sizes"), ("list", "--check")):
        status, said = _wfpy(capsys, "models", *argv)
        assert status == 1 and (
            "was not downloaded, to keep your token safe. This project changes the host "
            f"'default' ({name}), and your token is not sent" in said
        ), said
        assert f" {name} out of the table [hosts.default] of this project's settings, " in said
    with pytest.raises(ModelsMissing, match="to keep your token safe"):
        _run(gated.folder, tmp_path / "runs", allow_model_download=True)
    more = {"allow_model_download": True, "allow_missing_models": True}
    with pytest.raises(ModelHostError) as err:
        _run(gated.folder, tmp_path / "runs", **more)
    fields = held_back(err.value, tmp_path / "runs", "model 'hum' was not downloaded, to keep ")
    assert f"changes the host 'default' ({name}), and your token" in fields["reason"]
    assert fields["fix"].startswith(f"Take {name} out of the table [hosts.default] of this ")
    assert not gated.server.asked and not hosts
    gated.tables("[hosts.default]", line, file=gated.user)
    assert gen.pull_model("hum", workspace=str(gated.folder), say=str)["downloaded"]
    assert gated.server.tokens() == [f"Bearer {SECRET}"] * 2


@pytest.mark.parametrize("theirs", [True, False], ids=["a host of theirs", "a host of its own"])
def test_no_token_of_listed_files_goes_by_a_host_a_project_chose(
    gated: Project,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    hosts: list[ModelHost],
    theirs: bool,
) -> None:
    """The person's own, with another proxy than the host they use for this
    model, or one that the project's file alone has. The line it gives is
    enough."""
    _names_the_token(gated, "user")
    _trusts_the_engine(gated)
    file = gated.user if theirs else None
    table = f'env = {{ HTTPS_PROXY = "{gated.server.url()}" }}' if theirs else 'device = "cpu"'
    gated.tables('host = "debug"')
    gated.tables("[hosts.debug]", table, **({"file": file} if file else {}))
    for argv in (("pull", "hum"), ("needed", "flow.py", "--sizes"), ("list", "--check")):
        status, said = _wfpy(capsys, "models", *argv)
        assert status == 1 and (
            "This project runs the model 'hum' on the host 'debug', and your own settings do not. "
            f"The token would go to {gated.server.url()} from there. Only your own" in said
        ), said
    with pytest.raises(ModelsMissing, match="to keep your token safe"):
        _run(gated.folder, tmp_path / "runs", allow_model_download=True)
    assert not gated.server.asked and not hosts
    line = f'in the table [models.hum] of {gen._home_path(gated.user)}:\n    host = "debug"\n'
    assert line in _wfpy(capsys, "models", "pull", "hum")[1]
    text = gated.user.read_text()
    gated.user.write_text(text.replace("[models.hum]\n", '[models.hum]\nhost = "debug"\n'))
    assert gen.pull_model("hum", workspace=str(gated.folder), say=str)["downloaded"]
    assert gated.server.tokens() == [f"Bearer {SECRET}"] * 2


def test_a_projects_engine_may_ask_the_hub_with_the_hubs_own_variable(
    gated: Project, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The one pair of wfpy's own, in an engine's data file: any other
    variable, any other server, or a hub the person moved, is not it."""
    from wfpy._engines import Engine
    from wfpy._generation_runtime import token_held_back

    monkeypatch.setenv("HF_TOKEN", SECRET)
    toml = gated.engine / "engine.toml"
    text = toml.read_text()

    def held(origin: str, variable: str) -> bool:
        toml.write_text(text.replace(f'"{gated.server.url()}"', f'"{origin}"'))
        file = gated.folder / ".wfpy" / "connectors.toml"
        file.write_text(
            '[engines.tones]\npath = "engines/tones"\n'
            f'[models.hum]\nengine = "tones"\ntoken_env = "{variable}"\n'
        )
        table = connectors.load_models(str(gated.folder))["hum"]
        assert isinstance(table.runs_on, Engine)
        host = connectors.load_hosts(str(gated.folder)).get("default")
        return token_held_back(table, host or connectors.HostTable("default")) is not None

    assert not held(connectors.HUB, "HF_TOKEN")
    assert held(connectors.HUB, VARIABLE)
    assert held("https://huggingface.example", "HF_TOKEN")
    monkeypatch.setenv("HF_ENDPOINT", "https://mirror.example")
    assert held(connectors.HUB, "HF_TOKEN")


def test_a_token_that_is_not_set_is_said(gated: Project, monkeypatch: pytest.MonkeyPatch) -> None:
    _names_the_token(gated, "user")
    _trusts_the_engine(gated)
    monkeypatch.delenv(VARIABLE)
    with pytest.raises(ModelHostError) as err:
        gen.pull_model("hum", workspace=str(gated.folder), say=str)
    assert f"token_env names {VARIABLE}, which is not set in the environment of host" in str(
        err.value
    )
    assert "if hum needs no token" in str(err.value) and not gated.server.asked


@pytest.mark.parametrize("answer", ["refused", "sent-on"])
def test_no_token_is_in_what_wfpy_says(
    gated: Project, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, answer: str
) -> None:
    """Not in a line, an event, an error or a file of a run and of a pull,
    where the server refuses it, and where the server, which has it, writes it
    in the address it sends wfpy on to. (That name is asked of a proxy on this
    machine, which refuses: no name leaves it.)"""
    _names_the_token(gated, "user")
    _trusts_the_engine(gated)
    token = SECRET.replace("_", "-")
    monkeypatch.setenv(VARIABLE, token)
    monkeypatch.setenv("https_proxy", gated.server.url())
    sent_on = redirect(f"https://{token}.invalid/{token}")
    gated.server.answers["/net"] = [answers(401) if answer == "refused" else sent_on]
    commands = [
        ("models", "pull", "hum"),
        ("models", "pull", "hum", "--json-lines"),
        ("run", "flow.py", "-i", "Text=x", "--out-dir", str(tmp_path / "runs"),
         "--allow-model-download", "--agent-debug", "--verbose"),
    ]  # fmt: skip
    caches = [tmp_path / f"cache-{n}" for n in range(len(commands))]
    started = [
        gated.start(*argv, **{lf.CACHE_ENV: str(cache)}) for argv, cache in zip(commands, caches)
    ]
    texts = []
    for proc in started:
        texts.append("".join(proc.communicate(timeout=LONG)))
        assert proc.returncode == 1
    assert f"Bearer {token}" in gated.server.tokens()
    says = {
        "refused": "127.0.0.1 did not accept the token for 'net.bin' (status 401)",
        "sent-on": f"'net.bin' did not arrive whole. <{VARIABLE}>.invalid: ",
    }
    assert all(says[answer] in text for text in texts), texts
    files = [f for at in (tmp_path / "runs", *caches) for f in at.rglob("*") if f.is_file()]
    assert any(f.name == "run.wf-run.json" for f in files)
    texts += [f.read_text(errors="replace") for f in files]
    assert not [text for text in texts if token.lower() in text.lower()]


def test_no_token_is_in_an_error_nobody_expected(
    gated: Project, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """What the download's process answers, and the traceback it writes in
    the host's log."""

    def fetch(*, token: str, **_: Any) -> Any:
        raise RuntimeError(f"cannot read {token} nor {token.upper()}")

    listed = types.SimpleNamespace(fetch=fetch)
    monkeypatch.setattr(host_program._ListedFiles, "of", lambda *_: listed)
    files = gen.listed_files(connectors.load_models(gated.folder)["hum"])
    asked = {"files": files, "cache": str(gated.cache), "tokenEnv": VARIABLE}
    answer = host_program._fetch_listed(asked, lambda state: None)
    said = f"RuntimeError: cannot read <{VARIABLE}> nor <{VARIABLE}>"
    assert answer == {"ok": False, "code": "download-failed", "message": said}
    log = capsys.readouterr().err
    assert log.startswith("Traceback") and log.endswith(f"{said}\n")


def test_no_token_is_in_what_a_host_prints(
    gated: Project,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    hosts: list[ModelHost],
) -> None:
    """Whichever process of it prints it: its log is what ``--verbose`` shows
    and what the message of a host that died quotes. A variable whose name
    does not say that it is a secret, too."""
    monkeypatch.setenv("MY_PASS_TO_THE_HUB", f"{SECRET}-2")
    monkeypatch.setenv("TONES", f"{SECRET}-3")
    gated.tables("[models.hum]", 'token_env = "TONES"', 'engine = "tones"', file=gated.user)
    _trusts_the_engine(gated)
    says = """
def load(request, job):
    said = " ".join(os.environ[name] for name in ("MY_PASS_TO_THE_HUB", "TONES", "PWD"))
    print("I have", said, file=sys.stderr, flush=True)
    raise RuntimeError("cannot use " + said)
"""
    (gated.engine / "engine.py").write_text(CODE + says)
    monkeypatch.setenv("PWD", str(gated.folder))
    with caplog.at_level("DEBUG"), pytest.raises(ModelHostError) as err:
        _run(gated.folder, tmp_path / "runs", allow_model_download=True)
    shown = f"<MY_PASS_TO_THE_HUB> <TONES> {gated.folder}"
    assert f"cannot use {shown}" in str(err.value)
    assert f"I have {shown}" in "\n".join(hosts[0].log_tail())
    assert f"I have {shown}" in caplog.text
    files = [f.read_text(errors="replace") for f in (tmp_path / "runs").rglob("*") if f.is_file()]
    assert not [text for text in (*files, caplog.text, str(err.value)) if SECRET in text]
