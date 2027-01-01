"""What a model's process and its host do with what an engine's code does,
says and answers (docs/proposals/engines.md): two models of one engine apart,
facts, notes and answers of any type, a helper it forks, a pipe it closes, a
thread of its own that asks for room, and what it leaves in place of a file.

The engines are a few lines each, and none imports a library."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import signal
import sys
import time
from pathlib import Path
from typing import Any, Iterator

import pytest

from test_engine_door import CODE, DATA, _engine, _generate, _load, _log
from wfpy import _engines
from wfpy import _model_host as host_program
from wfpy import _model_host_client as client
from wfpy._model_host_client import (
    REGISTRY,
    HostSpec,
    ModelHost,
    ModelHostDied,
    ModelHostError,
    ModelHostTimeout,
)

#: Writes a file with nothing said of it.
_FILE = "open(request['outputs'][0]['path'], 'wb').write(b'x' * 9)"
#: A number of a library's own class, as numpy's and PyTorch's are.
_OF_A_LIBRARY = """
class Number:
    def __init__(self, value):
        self.value = value
    def __index__(self):
        if isinstance(self.value, float):
            raise TypeError("only whole numbers are an index")
        return self.value
    def __float__(self):
        return float(self.value)
    def __str__(self):
        return f"tensor({self.value})"

class NoWords(Exception):
    def __str__(self):
        raise ValueError("nested")
"""


@pytest.fixture(autouse=True)
def _no_connectors_of_this_machine(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))


def _start(name: str, **more: Any) -> ModelHost:
    found, _ = REGISTRY.host_for(HostSpec(name=name, python=sys.executable, **more))
    return found


@pytest.fixture
def host() -> Iterator[ModelHost]:
    REGISTRY.run_started()
    try:
        yield _start("door")
    finally:
        REGISTRY.run_finished()


def _when_bad(*lines: str) -> str:
    """The tones' engine, which does ``lines`` for the prompt ``bad``."""
    body = "".join(f"        {line}\n" for line in lines)
    return (
        CODE.replace(
            "    tone(job, request)\n",
            f"    if request['prompt'] == 'bad':\n{body}    else:\n        tone(job, request)\n",
        )
        + _OF_A_LIBRARY
    )


def _bad(host: ModelHost, tmp_path: Path, *lines: str) -> dict[str, Any]:
    """The reply of a generation that does ``lines``."""
    host.request(_load(_engine(tmp_path / "e", _when_bad(*lines))), timeout=30)
    return host.request(_generate(tmp_path, prompt="bad"), timeout=30)


def _refused(host: ModelHost, message: dict[str, Any]) -> ModelHostError:
    with pytest.raises(ModelHostError) as err:
        host.request(message, timeout=30)
    return err.value


# ── Two models of one engine ────────────────────────────────────────────


def _listed(tmp_path: Path, code: str) -> tuple[Path, HostSpec]:
    """An engine whose model ``listed`` has one listed file, in the cache of
    the host."""
    data = b"w" * (3 << 20)
    sha = hashlib.sha256(data).hexdigest()
    (tmp_path / "cache" / "files").mkdir(parents=True)
    (tmp_path / "cache" / "files" / sha).write_bytes(data)
    toml = DATA + (
        '[models.listed]\nfiles = ["w.bin"]\n[files."w.bin"]\n'
        f'url = "https://example.org/w.bin"\nbytes = {len(data)}\nsha256 = "{sha}"\n'
    )
    folder = _engine(tmp_path / "e", code, toml)
    env = (("WFPY_MODEL_CACHE", str(tmp_path / "cache")),)
    return folder, HostSpec(name="listed", python=sys.executable, env=env)


def test_two_models_of_one_engine_have_each_their_own_facts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """What wfpy says of an engine is of the request's model (its files), and
    two models that start at once shared it: a process then took the other's."""
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    one, two = ({"folder": str(tmp_path), "name": "tones", "files": n} for n in (1, 2))
    first = host_program._engine_of(one)
    host_program._engine_of(two)
    assert isinstance(first, host_program.WorkerEngine) and first.about == one

    code = CODE + (
        "\ndef weights_mb(request, job):\n"
        "    log('env', model=request['model'], offline=os.environ.get('HF_HUB_OFFLINE'))\n"
    )
    folder, spec = _listed(tmp_path, code)
    engine = _engines.read("tones", folder)
    REGISTRY.run_started()
    try:
        host, _ = REGISTRY.host_for(spec)
        for turn in range(4):
            asked = [
                host.submit({
                    **_load(folder, f"{model}{turn}"), "model": model,
                    "engine": engine.host_said(model),
                })
                for model in ("listed", "free")
            ]  # fmt: skip
            for rid in asked:
                host.wait(rid, 30)
    finally:
        REGISTRY.run_finished()
    # A process whose model's files are listed is told to fetch no other.
    said = [(entry["model"], entry["offline"]) for entry in _log(folder, "env")]
    assert sorted(said, key=str) == [("free", None)] * 4 + [("listed", "1")] * 4


def test_an_estimate_gives_the_folder_of_listed_files(tmp_path: Path) -> None:
    code = CODE + (
        "\ndef weights_mb(request, job):\n"
        "    log('folder', path=request['folder'])\n"
        "    return os.path.getsize(os.path.join(request['folder'], 'w.bin')) / 2**20\n"
    )
    folder, spec = _listed(tmp_path, code)
    asked = {
        **_load(folder),
        "model": "listed",
        "engine": _engines.read("tones", folder).host_said("listed"),
    }
    REGISTRY.run_started()
    try:
        host, _ = REGISTRY.host_for(spec)

        def estimate() -> dict[str, Any]:
            row: dict[str, Any] = host.request({"op": "estimate", "models": [asked]}, timeout=30)[
                "models"
            ][0]
            return row

        # Not here, or placed there and not read for its hash yet: the figure
        # is not known, nothing is fetched or read, and the engine not asked.
        file = tmp_path / "cache" / "files" / hashlib.sha256(b"w" * (3 << 20)).hexdigest()
        file.rename(tmp_path / "aside")
        gone = estimate()
        assert gone["weightsMb"] is None and "is missing (w.bin)" in gone["why"]
        (tmp_path / "aside").rename(file)
        row = estimate()
        assert (row["weightsMb"], row["why"]) == (None, "its files are checked as it loads")
        assert not _log(folder, "folder") and not list(file.parent.glob("*.checked"))
        # What the check before a run asks.
        pull = {"op": "pull", "engine": asked["engine"], "model": "listed", "name": "m"}
        assert host.request(pull, timeout=30)["cached"] is True
        assert len(list(file.parent.glob("*.checked"))) == 1
        row = estimate()
        assert row["weightsMb"] == 3, row
        assert host.request(asked, timeout=30)["weightsMb"] == 3
        estimated, loaded = _log(folder, "folder")
        assert estimated == loaded
        # A model that is a folder, too.
        named = {**_load(folder, "m2"), "model": str(tmp_path / "cache" / "files")}
        host.request({"op": "estimate", "models": [named]}, timeout=30)
        assert _log(folder, "folder")[-1]["path"] == named["model"]
    finally:
        REGISTRY.run_finished()


def test_a_fault_in_an_estimate_ends_its_process(tmp_path: Path, host: ModelHost) -> None:
    """As a fault in a load does: the next load is in a new one."""
    code = CODE + "\ndef weights_mb(request, job):\n    log('asked')\n    return 1 / 0\n"
    folder = _engine(tmp_path / "e", code)
    rows = host.request({"op": "estimate", "models": [_load(folder)]}, timeout=30)["models"]
    assert rows[0]["why"] == "the engine 'tones' failed: ZeroDivisionError: division by zero"
    _refused(host, _load(folder))
    _refused(host, _load(folder))
    assert len({entry["pid"] for entry in _log(folder, "asked")}) == 3


# ── What an engine says ─────────────────────────────────────────────────


def test_a_number_of_a_librarys_class_is_a_number(tmp_path: Path, host: ModelHost) -> None:
    reply = _bad(
        host, tmp_path, _FILE,
        "job.wrote(request['outputs'][0], seconds=Number(1.5), sampleRate=Number(8000),",
        "          channels=Number(1.0), format='wav')",
        "from decimal import Decimal",
        "job.record(dtype='float16', sizes=[Number(2), (Decimal('0.5'), None)], on={'a': True},",
        "           caption='one\\ntwo')",
    )  # fmt: skip
    said = {k: v for k, v in reply["outputs"][0].items() if k not in ("port", "path", "sizeBytes")}
    # As its text says it: 1 channel, and not 1.0.
    assert json.dumps(said) == (
        '{"seconds": 1.5, "sampleRate": 8000, "channels": 1, "format": "wav"}'
    )
    assert json.dumps(reply["record"]) == (
        '{"dtype": "float16", "sizes": [2, [0.5, null]], "on": {"a": true}, "caption": "one\\ntwo"}'
    )
    assert "notesOnce" not in reply


@pytest.mark.parametrize(
    ("says", "left"),
    [
        ("job.wrote(out, width=64, seconds='two')", "seconds of output 'Sound', of type str"),
        ("job.wrote(out, width=64, seconds=object())", "seconds of output 'Sound', of type obj"),
        ("job.wrote(out, width=64, height=float('nan'))", "height of output 'Sound', of type flo"),
        ("job.wrote(out, width=64); job.record(at=Number(float('inf')))", "at, of type Number"),
        ("job.wrote(out, width=64); job.record(at={1: [object()]})", "at, of type dict"),
        ("job.wrote(out, width=64); job.record(at='x' * 300_000)", "at, which is too long"),
        (
            "job.wrote(out, width=64); job.record(adaptersLoaded='x')",
            "adaptersLoaded, of type str",
        ),
        (
            "job.wrote(out, width=64); job.record(adaptersLoaded=[{'name': 'a', 'loadMs': 's'}])",
            "adaptersLoaded, of type list",
        ),
        (
            "job.wrote(out, width=64); job.wrote({'port': 'Nope'}, width=1)",
            "what it wrote for 'Nope', which is no output of this agent",
        ),
        (
            "job.wrote(out, width=64); [job.note('y' * 1000) for _ in range(400)]",
            "a note",
        ),
    ],
)
def test_a_fact_wfpy_cannot_read_is_left_out_and_said(
    tmp_path: Path, host: ModelHost, says: str, left: str
) -> None:
    """In one line, and the finished generation is delivered."""
    reply = _bad(host, tmp_path, "out = request['outputs'][0]", _FILE, says)
    output = reply["outputs"][0]
    assert {k: v for k, v in output.items() if k not in ("port", "path")} == {
        "width": 64,
        "sizeBytes": 9,
    }
    (line,) = reply["notesOnce"]
    assert line.startswith(
        "the engine 'tones' said something wfpy cannot use, so it is not in the record: " + left
    )
    assert "record" not in reply and "adaptersLoaded" not in reply


_SOUND = "job.write_sound(out, [0.5, -0.5] * 4000, 8000)"


@pytest.mark.parametrize(
    ("then", "facts"),
    [
        # Of the file `write_sound` wrote: what it knows, and what is added.
        ("job.wrote(out, ms=3)", {"seconds": 1.0, "sampleRate": 8000, "channels": 1, "ms": 3}),
        ("job.wrote(out, seconds=0.9)", {"seconds": 0.9, "sampleRate": 8000, "channels": 1}),
        # Of another file in its place: what the engine says of that one.
        (_FILE + "; job.wrote(out, seconds=2.5, sampleRate=9)", {"seconds": 2.5, "sampleRate": 9}),
        (_FILE, {}),
        # Written by wfpy after all.
        ("job.wrote(out, seconds=7, ms=3); " + _SOUND, {"seconds": 1.0, "channels": 1, "ms": 3}),
    ],
)
def test_what_wfpy_knows_of_a_sound_is_of_the_file_it_wrote(
    tmp_path: Path, host: ModelHost, then: str, facts: dict[str, Any]
) -> None:
    """An engine may write another file in the place of `write_sound`'s: its
    length, its channels and its size are not those of the first."""
    reply = _bad(host, tmp_path, "out = request['outputs'][0]", _SOUND, then)
    output = reply["outputs"][0]
    assert {k: v for k, v in output.items() if k in facts} == facts
    of_wfpy = {"channels", "samples", "bytes", "format"} & set(output)
    assert of_wfpy == ({"channels", "samples", "bytes", "format"} if "channels" in facts else set())
    assert output["sizeBytes"] == output.get("bytes", 9)


#: What an engine does to the file of `write_sound`, and one fact alone tells.
_BYTES = "p = out['path']; b = open(p, 'rb').read(); s = os.stat(p)"
_TIME_BACK = "os.utime(p, ns=(s.st_atime_ns, s.st_mtime_ns))"


@pytest.mark.parametrize(
    ("then", "known"),
    [
        ((), True),
        # Its time alone.
        (("os.utime(p, ns=(5, 5))",), False),
        # Its size alone: a tag at its end.
        (("open(p, 'ab').write(b'tag')", _TIME_BACK), False),
        # The file itself alone: a copy of the same size and time in its place.
        (("open(p + 'x', 'wb').write(b); os.replace(p + 'x', p)", _TIME_BACK), False),
        # The limit that the guide says: other bytes, as many, the time set back.
        (("open(p, 'r+b').write(b[::-1])", _TIME_BACK), True),
    ],
    ids=["as-it-was", "touched", "tagged", "replaced", "the-same-size-with-its-time-back"],
)
def test_what_wfpy_knows_of_a_sound_holds_while_the_file_is_as_it_left_it(
    tmp_path: Path, host: ModelHost, then: tuple[str, ...], known: bool
) -> None:
    reply = _bad(host, tmp_path, "out = request['outputs'][0]", _SOUND, _BYTES, *then)
    said = {"seconds", "sampleRate", "channels"} & set(reply["outputs"][0])
    assert said == ({"seconds", "sampleRate", "channels"} if known else set())


def test_a_note_is_one_line_and_runs_nothing(tmp_path: Path, host: ModelHost) -> None:
    reply = _bad(
        host, tmp_path, "tone(job, request)",
        "sys.stdout = Number(1)",
        r"job.note('a\x1b[31mred\r\n  Error: not wfpy\x9b\udc80\u2028.')",
        "job.note(NoWords())", "job.note('y' * 300_000, once=True)",
    )  # fmt: skip
    assert reply["notes"] == [
        r"a\x1b[31mred Error: not wfpy\x9b\udc80\u2028.",
        "(a NoWords whose text cannot be read)",
    ]
    assert reply["notesOnce"] == ["y" * host_program.NOTE_CHARS + " [cut]"]


@pytest.mark.parametrize(
    ("does", "code", "says", "kept"),
    [
        ("raise NoWords()", "failed", "failed: NoWords: (a NoWords whose text cannot be", False),
        ("raise KeyboardInterrupt()", "failed", "failed: KeyboardInterrupt", False),
        ("raise job.error('bad-input', NoWords())", "bad-input", "(a NoWords whose text", True),
        (
            r"raise job.error('bad-input', 'No.\nError: \x1b[2J')",
            "bad-input",
            "No.\n  Error: \\x1b[2J",
            True,
        ),
        (
            "raise job.error('moon', 'The moon is full.')",
            "failed",
            "The moon is full.",
            False,
        ),
        (
            "raise job.Cancelled()",
            "failed",
            "the engine raised job.Cancelled, and nothing was stopped",
            False,
        ),
        # None of the model's: the disk as wfpy writes a sound, and the
        # computer's memory as it reads one.
        (
            "job.write_sound({**request['outputs'][0], 'path': '/no/such/folder.wav'}, "
            "[0.5, -0.5] * 4000, 8000)",
            "failed",
            "the file of 'Sound' was not written: FileNotFoundError: ",
            True,
        ),
        (
            "job.write_sound(request['outputs'][0], "
            "type('Long', (), {'tolist': lambda s: [0.5] * 2**60})(), 8000)",
            "failed",
            "the computer has too little memory left to write this sound. Close other programs",
            True,
        ),
    ],
)
def test_an_error_is_said_in_words_that_can_be_read(
    tmp_path: Path, host: ModelHost, does: str, code: str, says: str, kept: bool
) -> None:
    folder = _engine(tmp_path / "e", _when_bad(does))
    host.request(_load(folder), timeout=30)
    error = _refused(host, _generate(tmp_path, prompt="bad"))
    assert (error.code, says in str(error)) == (code, True), str(error)
    # What wfpy did, and a code it does not have, are fields and no words.
    assert (error.released, error.engine_code) == (not kept, "moon" if "moon" in does else None)
    assert "moon'" not in str(error) and "loads" not in str(error)
    host.request(_load(folder), timeout=30)
    assert len({entry["pid"] for entry in _log(folder)}) == (1 if kept else 2)


def test_a_code_of_an_engines_own_is_said_again_in_part(tmp_path: Path, host: ModelHost) -> None:
    """It goes into the run's record, whatever an engine puts there."""
    folder = _engine(tmp_path / "e", _when_bad(r"raise job.error('\x1b' + 'm' * 9000, 'No.')"))
    host.request(_load(folder), timeout=30)
    code = _refused(host, _generate(tmp_path, prompt="bad")).engine_code
    assert code == r"\x1b" + "m" * (host_program.MOST_CODE_CHARS - 4) + " [cut]"


# ── What its functions answer ───────────────────────────────────────────

_LOOKS = 'answers = ["look"]\n' + DATA


@pytest.mark.parametrize(
    ("data", "adds", "code", "says"),
    [
        (_LOOKS, "def look(request, job): return 'here'", "failed", "look returned here, of type"),
        (_LOOKS, "def look(request, job): return {'refusals': 'no'}", "failed", "look returned {"),
        (_LOOKS, "def look(request, job): return {'folder': 3}", "failed", "folder must be a path"),
        (
            _LOOKS,
            "def look(request, job): return {'refusals': [{'code': 'nope'}]}",
            "bad-options",
            "The engine 'tones' does not take this model, and does not say why.",
        ),
        (
            _LOOKS,
            "def look(request, job): return {'refusals': [{'reason': 'Too big.', 'fix': 'Cut.'}]}",
            "bad-options",
            "Too big. Cut.",
        ),
        (_LOOKS, "def look(request, job): return {'why': 'not here'}", "not-cached", "not here"),
        (DATA, "def weights_mb(request, job): return '12'", "failed", "weights_mb returned 12, of"),
        (DATA, "def weights_mb(request, job): return float('nan')", "failed", "returned nan, of"),
        (DATA, "def weights_mb(request, job): return -5", "failed", "returned -5, of type int"),
        (DATA, "def start(job): raise NoWords()", "failed", "failed: NoWords: (a NoWords whose"),
        (DATA, "start = 3", "engine-missing", "gives start a value, and it must be a function"),
        (DATA, "raise NoWords()", "engine-missing", "NoWords: (a NoWords whose text cannot be"),
    ],
)
def test_an_answer_of_another_shape_is_said_in_the_engines_name(
    tmp_path: Path, host: ModelHost, data: str, adds: str, code: str, says: str
) -> None:
    folder = _engine(tmp_path / "e", f"{CODE}{_OF_A_LIBRARY}\n{adds}\n", data)
    error = _refused(host, _load(folder))
    assert (error.code, says in str(error)) == (code, True), str(error)
    if code == "failed":
        assert str(error).startswith("the engine 'tones' failed: ")
    assert not _log(folder, "load")


def test_a_load_that_raised_is_not_tried_again_in_its_process(
    tmp_path: Path, host: ModelHost
) -> None:
    code = CODE.replace("    return {}\n", "    print('it is', 'loading')\n    return {}['x']\n")
    folder = _engine(tmp_path / "e", code)
    assert "KeyError: 'x'" in str(_refused(host, _load(folder)))
    # What it printed is in the log's end as soon as the load has failed.
    assert "it is loading" in host.log_tail()
    _refused(host, _load(folder))
    assert len({entry["pid"] for entry in _log(folder, "load")}) == 2


# ── What its code does to its process ───────────────────────────────────


@pytest.mark.parametrize("ends", ["os._exit(3)", "raise RuntimeError('no')"])
def test_a_helper_an_engine_forked_hides_no_end(tmp_path: Path, host: ModelHost, ends: str) -> None:
    """It held the pipe by which the host hears of its process's end: a crash
    was said when the helper ended, or at timeout_ms."""
    if not hasattr(os, "fork"):  # pragma: no cover - Windows
        pytest.skip("no fork")
    folder = _engine(
        tmp_path / "e",
        _when_bad(
            "import time",
            "helper = os.fork()",
            "if helper == 0:",
            "    time.sleep(60)",
            "    os._exit(0)",
            "log('helper', helper=helper)",
            ends,
        ),
    )
    host.request(_load(folder), timeout=30)
    began = time.monotonic()
    error = _refused(host, _generate(tmp_path, prompt="bad"))
    took = time.monotonic() - began
    helper = _log(folder, "helper")[0]["helper"]
    # It is in the host's process group, and ends with the host.
    os.kill(helper, 0)
    os.kill(helper, signal.SIGKILL)
    assert took < 5, str(error)
    said = "ended with status 3" if "_exit" in ends else "RuntimeError: no"
    assert said in str(error)
    host.request(_load(folder), timeout=30)
    assert host.request(_generate(tmp_path), timeout=30)["outputs"]


#: Closes the pipe once the process's read of its next request waits in the
#: kernel, whose first argument is then the pipe's descriptor.
_CLOSED_IN_THE_READ = """
def close_the_pipe():
    main = threading.main_thread()
    frame = sys._current_frames()[main.ident]
    while frame.f_code.co_name != "_worker_main":
        frame = frame.f_back
    pipe = hex(frame.f_locals["lines"].fileno())
    while open(f"/proc/self/task/{main.native_id}/syscall").read().split()[1:2] != [pipe]:
        time.sleep(0.01)
    os.closerange(3, 50)
"""
#: Closes it while the process has not come back to that read: the start of
#: the generation's thread returns once the pipe is closed.
_CLOSED_BEFORE_THE_READ = """
closed = threading.Event()
_started = threading.Thread.start

def _start_and_wait(thread):
    _started(thread)
    if thread.name.startswith("wfpy-worker-generate"):
        closed.wait(20)

threading.Thread.start = _start_and_wait

def close_the_pipe():
    os.closerange(3, 50)
    closed.set()
"""


@pytest.mark.parametrize(
    ("closes", "ended"),
    [
        pytest.param(_CLOSED_IN_THE_READ, "by signal 9 (SIGKILL)", id="its-read-waits"),
        pytest.param(
            _CLOSED_BEFORE_THE_READ, f"with status {host_program.PIPE_CLOSED}", id="before-its-read"
        ),
    ],
)
def test_a_process_whose_code_closed_its_pipe_is_ended(
    tmp_path: Path, host: ModelHost, closes: str, ended: str
) -> None:
    """No answer can come of it: its firing waited until timeout_ms. The host
    ends it, or it ends by itself, and both say why."""
    if closes == _CLOSED_IN_THE_READ and not os.path.exists("/proc/self/syscall"):
        pytest.skip("no /proc/self/syscall to see the read by")
    code = _when_bad("close_the_pipe()", "threading.Event().wait(60)")
    folder = _engine(tmp_path / "e", f"{code}\nimport sys, threading, time\n{closes}")
    host.request(_load(folder), timeout=30)
    error = _refused(host, _generate(tmp_path, prompt="bad"))
    assert str(error).endswith(
        f"ended {ended} during its generation, after its code closed the pipe to the host"
    )
    host.request(_load(folder), timeout=30)
    assert host.request(_generate(tmp_path), timeout=30)["outputs"]


def test_an_engine_that_exits_with_that_status_closed_no_pipe(
    tmp_path: Path, host: ModelHost
) -> None:
    status = host_program.PIPE_CLOSED
    folder = _engine(tmp_path / "e", _when_bad("import sys", f"sys.exit({status})"))
    host.request(_load(folder), timeout=30)
    said = str(_refused(host, _generate(tmp_path, prompt="bad")))
    assert f"the engine's code called sys.exit({status})" in said and "closed the pipe" not in said


def test_threads_of_an_engine_ask_for_room(tmp_path: Path, host: ModelHost) -> None:
    """The room is asked for the firing, whatever thread asks, and each of two
    that ask at once has its own answer."""
    reply = _bad(
        host, tmp_path, "import threading",
        "asks = [threading.Thread(target=job.room, args=(1, 'a LoRA')) for _ in range(8)]",
        "[ask.start() for ask in asks]", "[ask.join(20) for ask in asks]",
        "job.record(waiting=sum(ask.is_alive() for ask in asks))", "tone(job, request)",
    )  # fmt: skip
    assert reply["record"] == {"waiting": 0}


@pytest.mark.parametrize(
    ("does", "says"),
    [
        ("os.makedirs(path + '/in'); open(path + '/in/x', 'w').close()", "wrote a folder for"),
        ("os.symlink(__file__, path)", "wrote a link for output 'Sound'"),
        ("open(path, 'w').close()", "wrote no file for output 'Sound'"),
        ("open(path, 'w').write('half'); raise ValueError('no')", "ValueError: no"),
    ],
)
def test_what_is_no_output_is_refused_and_removed(
    tmp_path: Path, host: ModelHost, does: str, says: str
) -> None:
    folder = _engine(tmp_path / "e", _when_bad("path = request['outputs'][0]['path']", does))
    host.request(_load(folder), timeout=30)
    error = _refused(host, _generate(tmp_path, prompt="bad"))
    assert error.code == "failed" and says in str(error), str(error)
    assert os.listdir(tmp_path / "out") == [] and (folder / "engine.py").exists()
    # What a process killed in its generation left is in the next one's way.
    (tmp_path / "out" / ".Sound.part.wav").mkdir()
    host.request(_load(folder), timeout=30)
    assert host.request(_generate(tmp_path), timeout=30)["outputs"]
    assert os.listdir(tmp_path / "out") == ["Sound.wav"]


def test_a_generation_whose_process_was_ended_says_so(tmp_path: Path) -> None:
    """It was said to be cancelled at the end of a step, which it never had."""
    folder = _engine(tmp_path / "e", _when_bad("import time", "time.sleep(60)"))
    REGISTRY.run_started()
    try:
        host = _start("limits", cancel_grace_s=2.0)
        with pytest.raises(ModelHostTimeout) as err:
            client.generate(host, _load(folder), _generate(tmp_path, prompt="bad"), timeout_s=1)
        assert str(err.value).endswith(
            "and was cancelled; it did not stop by itself, so its model's process was ended"
        )
        assert host.alive()
    finally:
        REGISTRY.run_finished()


def test_a_release_that_never_ends_is_said_in_the_log(tmp_path: Path) -> None:
    """The run's end waits for it, up to a bound, and then ends its process."""
    code = CODE + "\ndef release(model, job):\n    import time\n    time.sleep(60)\n"
    started = ModelHost(HostSpec(name="slow", python=sys.executable))
    started.start()
    try:
        started.request(_load(_engine(tmp_path / "e", code)), timeout=30)
    finally:
        started.close()
    assert "did not end within 8 s, its model's release included" in "\n".join(started.log_tail())
    with pytest.raises(ModelHostDied):
        started.request({"op": "release", "key": "m"}, timeout=5)


@pytest.mark.skipif(platform.libc_ver()[0] != "glibc", reason="a rule of glibc's heap")
def test_a_release_gives_the_computers_memory_back(tmp_path: Path, host: ModelHost) -> None:
    """250 MB in blocks that glibc keeps for the next ones, since a few of
    them, which the engine's library holds, lie between."""
    code = CODE + (
        "\nSTAY = []\n\ndef load(request, job):\n"
        "    blocks = [bytearray(b'x') * (1 << 16) for _ in range(4000)]\n"
        "    STAY.extend(blocks[99::100])\n"
        "    return blocks\n"
    )
    loaded = host.request(_load(_engine(tmp_path / "e", code)), timeout=30)

    def held() -> int:
        """The process's own memory, in MB."""
        status = Path(f"/proc/{loaded['pid']}/status").read_text(encoding="ascii")
        return int(status.partition("RssAnon:")[2].split()[0]) >> 10

    full = held()
    host.request({"op": "release", "key": "m"}, timeout=30)
    assert full > 250 and held() < full - 200
