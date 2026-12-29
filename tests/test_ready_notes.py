"""wfpy's note that a model is on this machine, by its engine's own look
(`wfpy._ready_notes`): what it holds to the disk, one fact changed at a time,
and which agents' asks it has an answer for."""

from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path
from typing import Any, Callable

import pytest

from wfpy import _ready_notes
from wfpy._ready_notes import HASHED_BYTES, Noted, Question

#: What an agent asks, as `wfpy._engines.Ask.said` says it, with its kind.
ASK: dict[str, Any] = {
    "agent": "painter",
    "kind": "image",
    "inputs": ["text"],
    "options": {"size": "1024x1024", "steps": 20},
}
READS = ["size", "seconds"]


class Place:
    """An engine, a model in a cache as the hub's library lays it out (a small
    file that names the version, links to blobs), and wfpy's own cache."""

    def __init__(self, base: Path) -> None:
        self.engine = base / "engine"
        (self.engine / "inner").mkdir(parents=True)
        (self.engine / "engine.toml").write_text("contract = 1\n")
        (self.engine / "engine.py").write_text("def load(request, job): ...\n")
        (self.engine / "inner" / "more.py").write_text("ONE = 1\n")
        self.model = base / "hub" / "snapshots" / "c1"
        self.model.mkdir(parents=True)
        self.ref = base / "hub" / "main"
        self.ref.write_text("c1")
        self.blob = base / "hub" / "b1"
        self.blob.write_bytes(b"w" * (HASHED_BYTES + 1))
        self.weights = self.model / "weights.safetensors"
        self.weights.symlink_to(self.blob)
        self.plain = self.model / "plain.bin"
        self.plain.write_bytes(b"p" * (HASHED_BYTES + 5))
        self.environ = {"HOME": str(base / "home"), "HF_HOME": str(base / "hub"), "SECRET": "x"}
        self.table: dict[str, Any] = {"dtype": "float16", "token_env": "HF_TOKEN"}
        self.python = str(base / "python")
        self.revision: str | None = None

    def asked(self) -> Question:
        return _ready_notes.question(
            engine_folder=str(self.engine),
            what="model",
            model={"model": "org/m", "revision": self.revision},
            table=self.table,
            python=self.python,
            cache_env=["HF_HOME"],
            environ=self.environ,
        )

    def answer(self) -> dict[str, Any]:
        files = [str(path) for path in (self.ref, self.weights, self.plain)]
        return {"folder": str(self.model), "files": files}

    def write(self, *asks: dict[str, Any], **more: Any) -> bool:
        answer = {**self.answer(), **more}
        # Later than every file of it, whatever the clock's grain.
        since = time.time() + 60
        return _ready_notes.write(self.asked(), answer, asks, READS, self.environ, since)

    def read(self) -> Noted | None:
        return _ready_notes.read(self.asked(), self.environ)

    def note(self) -> Path:
        [note] = Path(_ready_notes.notes_folder(self.environ)).iterdir()
        return note


@pytest.fixture
def place(tmp_path: Path) -> Place:
    return Place(tmp_path)


def _later(path: Path) -> None:
    """Another time of a file, whatever the grain of the disk's clock."""
    now = path.stat()
    os.utime(path, ns=(now.st_atime_ns, now.st_mtime_ns + 1_000_000))


def test_a_note_says_what_the_look_said_until_something_changes(place: Place) -> None:
    assert place.read() is None
    assert place.write(ASK)
    noted = place.read()
    assert noted is not None
    size = 2 + (HASHED_BYTES + 1) + (HASHED_BYTES + 5)
    assert (noted.folder, noted.file) == (str(place.model), None)
    assert (noted.files, noted.bytes) == (3, size)
    assert noted.new([ASK], READS) == []


def _rewritten(place: Place) -> None:
    place.plain.write_bytes(b"q" * (HASHED_BYTES + 5))
    _later(place.plain)


def _relinked(place: Place) -> None:
    other = place.blob.with_name("b2")
    shutil.copy2(place.blob, other)
    place.weights.unlink()
    place.weights.symlink_to(other)


def _another_python(place: Place) -> None:
    """The same path, another interpreter behind it."""
    Path(place.python).symlink_to(place.blob)


@pytest.mark.parametrize(
    "change",
    [
        pytest.param(lambda p: p.ref.write_text("c2"), id="the version, of the same size"),
        pytest.param(_rewritten, id="a large file, of the same size"),
        pytest.param(_relinked, id="where a file links to"),
        pytest.param(lambda p: p.blob.unlink(), id="the weights are gone"),
        pytest.param(lambda p: p.plain.write_bytes(b""), id="a file is cut"),
        pytest.param(lambda p: _later(p.engine / "engine.py"), id="the engine's code"),
        pytest.param(lambda p: _later(p.engine / "inner" / "more.py"), id="a module of it"),
        pytest.param(lambda p: (p.engine / "new.py").write_text(""), id="a file more in it"),
        pytest.param(lambda p: p.table.update(dtype="bfloat16"), id="the table"),
        pytest.param(lambda p: setattr(p, "revision", "v2"), id="the revision"),
        pytest.param(lambda p: p.environ.update(HF_HOME="/other"), id="the cache's variable"),
        pytest.param(lambda p: setattr(p, "python", "/other/python"), id="the host's Python"),
        pytest.param(_another_python, id="the interpreter behind its path"),
    ],
)
def test_a_note_holds_to_each_thing_it_rests_on(
    place: Place, change: Callable[[Place], Any]
) -> None:
    assert place.write(ASK) and place.read() is not None
    change(place)
    assert place.read() is None


def test_a_model_whose_folder_is_gone_is_not_here(place: Place, tmp_path: Path) -> None:
    """Though every file its look rested on is still there."""
    made = tmp_path / "made"
    made.mkdir()
    assert place.write(ASK, folder=str(made)) and place.read() is not None
    made.rmdir()
    assert place.read() is None


@pytest.mark.parametrize(
    "change",
    [
        pytest.param(lambda p: p.table.update(token_env="OTHER"), id="a token's variable"),
        pytest.param(lambda p: p.environ.update(SECRET="y"), id="a variable not the cache's"),
        pytest.param(lambda p: (p.engine / "__pycache__").mkdir(), id="what Python compiled"),
        pytest.param(lambda p: (p.model / "more.txt").write_text(""), id="a file it rests not on"),
    ],
)
def test_a_note_holds_to_nothing_else(place: Place, change: Callable[[Place], Any]) -> None:
    assert place.write(ASK)
    change(place)
    if (place.engine / "__pycache__").is_dir():
        (place.engine / "__pycache__" / "engine.pyc").write_bytes(b"x")
    assert place.read() is not None


@pytest.mark.parametrize(
    ("edit", "new"),
    [
        ({"options": {"size": "1024x1024", "steps": 50, "guidance": 3.0}}, False),
        ({"agent": "another"}, False),
        ({"options": {"size": "512x512"}}, True),
        ({"options": {}}, True),
        ({"inputs": ["text", "reference"]}, True),
        ({"kind": "video"}, True),
        ({"options": {"size": {1, 2}}}, True),
    ],
)
def test_an_agents_edit_is_asked_where_the_look_reads_it(
    place: Place, edit: dict[str, Any], new: bool
) -> None:
    assert place.write(ASK)
    noted = place.read()
    assert noted is not None
    ask = {**ASK, **edit}
    assert noted.new([ASK, ask], READS) == ([ask] if new else [])


def test_the_asks_of_later_looks_are_added_while_the_note_holds(place: Place) -> None:
    video, sound = ({**ASK, "kind": kind} for kind in ("video", "audio"))
    assert place.write(ASK) and place.write(video)
    noted = place.read()
    assert noted is not None and noted.new([ASK, video, sound], READS) == [sound]
    # What an engine that was edited said before is not its answer any more.
    _later(place.engine / "engine.py")
    assert place.write(sound)
    noted = place.read()
    assert noted is not None and noted.new([ASK, video, sound], READS) == [ASK, video]
    # Nor is what was said of other files of the model.
    place.ref.write_text("c2")
    assert place.write(video)
    noted = place.read()
    assert noted is not None and noted.new([ASK, video, sound], READS) == [ASK, sound]


@pytest.mark.parametrize("count", [_ready_notes.MOST_ASKS + 5])
def test_a_note_keeps_the_last_asks(place: Place, count: int) -> None:
    asks = [{**ASK, "options": {"size": f"{n}x{n}"}} for n in range(count)]
    assert place.write(*asks)
    noted = place.read()
    assert noted is not None and noted.new(asks, READS) == asks[:5]


def _pipe(place: Place) -> dict[str, Any]:
    """Opening one waits for whoever writes into it."""
    os.mkfifo(place.model / "pipe")
    return {"files": [str(place.model / "pipe")]}


def _nowhere(place: Place) -> dict[str, Any]:
    (Path(place.environ["HOME"])).write_text("a file where the cache's folder goes")
    return {}


@pytest.mark.parametrize(
    "answer",
    [
        pytest.param(lambda p: {"files": []}, id="rests on no file"),
        pytest.param(lambda p: {"files": [str(p.model)]}, id="a folder"),
        pytest.param(_pipe, id="a named pipe"),
        pytest.param(lambda p: {"files": ["main"]}, id="a relative path"),
        pytest.param(lambda p: {"files": [str(p.model / "gone")]}, id="a file not there"),
        pytest.param(lambda p: {"files": ["/a\0b"]}, id="no path at all"),
        pytest.param(_nowhere, id="a cache that cannot be written"),
    ],
)
def test_what_cannot_be_held_to_the_disk_is_not_noted(
    place: Place, answer: Callable[[Place], dict[str, Any]]
) -> None:
    assert not place.write(ASK, **answer(place))
    assert place.read() is None


def test_a_file_that_changed_while_the_look_read_it_is_not_noted(place: Place) -> None:
    before = place.ref.stat().st_ctime
    asked, answer = place.asked(), place.answer()
    assert not _ready_notes.write(asked, answer, [ASK], READS, place.environ, before)
    assert place.read() is None


def test_an_engine_of_too_many_files_has_no_note(
    place: Place, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_ready_notes, "MOST_FILES", 3)
    assert place.write(ASK) and place.read() is not None
    (place.engine / "four.py").write_text("")
    assert place.asked().engine == ""
    assert not place.write(ASK)
    assert place.read() is None


def test_links_from_the_engines_folder_into_itself_are_read_once(place: Place) -> None:
    for name in ("back", "again"):
        (place.engine / "inner" / name).symlink_to(place.engine)
    (place.engine / "nowhere").symlink_to(place.engine / "gone")
    assert place.write(ASK) and place.read() is not None


@pytest.mark.parametrize(
    "edit",
    [
        {"v": 2},
        {"files": []},
        {"files": "all"},
        {"files": [["/a", 1]]},
        {"files": [["/a", "1", None, None, None]]},
        {"files": [[1, 1, None, None, None]]},
        {"asks": None},
        {"folder": 3},
        {"file": ["x"]},
        {"engine": ""},
    ],
)
def test_a_note_that_does_not_read_as_one_is_none(place: Place, edit: dict[str, Any]) -> None:
    assert place.write(ASK)
    note = place.note()
    note.write_text(json.dumps({**json.loads(note.read_text()), **edit}))
    assert place.read() is None
    note.write_text("[" * 100_000)
    assert place.read() is None
    # And the next look's is written in its place.
    assert place.write(ASK) and place.read() is not None


def test_a_note_says_nothing_of_the_table_or_the_environment(place: Place) -> None:
    """They may hold what is nobody's to read: the note has their hash."""
    place.table["voice"] = "a-private-voice"
    assert place.write(ASK)
    text = place.note().read_text()
    assert str(place.model) in text
    for private in ("a-private-voice", "HF_TOKEN", "HF_HOME", place.environ["HOME"]):
        assert private not in text
    assert place.note().stat().st_mode & 0o077 == 0


def test_notes_are_in_the_persons_cache() -> None:
    folder = _ready_notes.notes_folder
    assert folder({"HOME": "/home/me"}) == "/home/me/.cache/wfpy/ready"
    assert folder({"HOME": "/home/me", "XDG_CACHE_HOME": "/big"}) == "/big/wfpy/ready"
    assert folder({"HOME": "/home/me", "XDG_CACHE_HOME": "here"}) == "/home/me/.cache/wfpy/ready"
