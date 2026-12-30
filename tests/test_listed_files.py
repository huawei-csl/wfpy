"""The files an engine lists: wfpy's store of them and its fetch
(``wfpy._listed_files``), against HTTP servers this file starts on 127.0.0.1.

What a server was asked is part of what is tested: how many requests, from
which byte, and with which token. A server that stops sending waits for the
test (``Server.release``), never for a time.
"""

from __future__ import annotations

import ast
import builtins
import contextlib
import errno
import hashlib
import http.server
import io
import json
import os
import re
import shutil
import signal
import socket
import ssl
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

from wfpy import _listed_files as lf
from wfpy import _model_host

#: A bound for what must happen, far past what it takes.
DEADLINE_S = 30.0

ONE = bytes(range(256)) * 4096  # 1 MiB
TWO = hashlib.sha256(b"two").digest() * 5000
SECRET = "hf_" + "a1B2" * 8


def sha(body: bytes) -> str:
    return hashlib.sha256(body).hexdigest()


# ── The server ────────────────────────────────────────────────────────────

Answer = Callable[["Handler", bytes], None]


class Server(http.server.ThreadingHTTPServer):
    """Serves ``bodies`` by path. ``answers`` holds, for a path, how each
    request of it is answered, the last one for every request after."""

    daemon_threads = True
    block_on_close = False

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), Handler)
        self.bodies: dict[str, bytes] = {}
        self.answers: dict[str, list[Answer]] = {}
        #: Each request: its path and its headers.
        self.asked: list[tuple[str, dict[str, str]]] = []
        self.stalled = threading.Event()
        self.release = threading.Event()
        self._guard = threading.Lock()
        threading.Thread(target=self.serve_forever, args=(0.02,), daemon=True).start()

    def url(self, path: str = "") -> str:
        return f"http://127.0.0.1:{self.server_address[1]}{path}"

    def put(self, path: str, body: bytes, *answers: Answer) -> dict[str, Any]:
        """A file at ``path``: its entry of an engine's list."""
        self.bodies[path], self.answers[path] = body, list(answers) or [ranges]
        return {"url": self.url(path), "bytes": len(body), "sha256": sha(body)}

    def ranges_asked(self, path: str = "") -> list[str | None]:
        return [headers.get("Range") for at, headers in self.asked if not path or at == path]

    def tokens(self) -> list[str | None]:
        return [headers.get("Authorization") for _, headers in self.asked]

    def next_answer(self, path: str) -> Answer:
        with self._guard:
            answers = self.answers.get(path) or [status(404)]
            return answers.pop(0) if len(answers) > 1 else answers[0]

    def handle_error(self, request: Any, client_address: Any) -> None:
        pass  # a client that went away

    def end(self) -> None:
        self.release.set()
        self.shutdown()
        self.server_close()


class Handler(http.server.BaseHTTPRequestHandler):
    server: Server
    protocol_version = "HTTP/1.1"

    def log_message(self, *args: Any) -> None:
        pass

    def do_GET(self) -> None:
        self.server.asked.append((self.path, dict(self.headers)))
        self.close_connection = True
        self.server.next_answer(self.path)(self, self.server.bodies.get(self.path, b""))

    def head(self, code: int, **headers: Any) -> None:
        self.send_response(code)
        for name, value in headers.items():
            self.send_header(name.replace("_", "-"), str(value))
        self.end_headers()

    def start(self, body: bytes) -> bytes:
        """The head of an answer that gives ranges, and what follows it."""
        asked = self.headers.get("Range")
        if not asked:
            self.head(200, Content_Length=len(body))
            return body
        first = int(asked.removeprefix("bytes=").removesuffix("-"))
        if first >= len(body):
            self.head(416, Content_Range=f"bytes */{len(body)}", Content_Length=0)
            return b""
        said = f"bytes {first}-{len(body) - 1}/{len(body)}"
        self.head(206, Content_Range=said, Content_Length=len(body) - first)
        return body[first:]


def ranges(handler: Handler, body: bytes) -> None:
    handler.wfile.write(handler.start(body))


def no_ranges(handler: Handler, body: bytes) -> None:
    handler.head(200, Content_Length=len(body))
    handler.wfile.write(body)


def stops_after(count: int) -> Answer:
    def answer(handler: Handler, body: bytes) -> None:
        handler.wfile.write(handler.start(body)[:count])

    return answer


def stalls_after(count: int) -> Answer:
    """Sends ``count`` bytes, says so, and the rest once the test lets it."""

    def answer(handler: Handler, body: bytes) -> None:
        rest = handler.start(body)
        handler.wfile.write(rest[:count])
        handler.server.stalled.set()
        handler.server.release.wait(DEADLINE_S)
        handler.wfile.write(rest[count:])

    return answer


def says_nothing(handler: Handler, body: bytes) -> None:
    handler.server.stalled.set()
    handler.server.release.wait(DEADLINE_S)


def wrong(handler: Handler, body: bytes) -> None:
    ranges(handler, b"\0" * len(body))


def status(code: int) -> Answer:
    return lambda handler, body: handler.head(code, Content_Length=0)


def redirect(url: str, code: int = 302) -> Answer:
    return lambda handler, body: handler.head(code, Location=url, Content_Length=0)


def says(code: int, body: bytes = b"", **headers: Any) -> Answer:
    def answer(handler: Handler, _: bytes) -> None:
        handler.head(code, **headers)
        handler.wfile.write(body)

    return answer


@pytest.fixture
def new_server() -> Iterator[Callable[[], Server]]:
    servers: list[Server] = []

    def new() -> Server:
        servers.append(Server())
        return servers[-1]

    yield new
    for server in servers:
        server.end()


@pytest.fixture
def server(new_server: Callable[[], Server]) -> Server:
    return new_server()


@pytest.fixture(autouse=True)
def _plain_environment(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    # Where the notes and the links go when a cache takes none.
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.delenv("XDG_CACHE_HOME", raising=False)
    monkeypatch.delenv(lf.LINKS_ENV, raising=False)
    for name in list(os.environ):
        if name.lower().endswith("_proxy") or name in (lf.CACHE_ENV, "SSL_CERT_FILE"):
            monkeypatch.delenv(name)
    monkeypatch.setattr(lf, "_PAUSES", (0.0,) * len(lf._PAUSES))


def listed(
    cache: Path,
    files: dict[str, Any],
    model: str = "m",
    engine: str = "e",
    unwritten: dict[str, Any] | None = None,
) -> lf.Listed:
    return lf.Listed(engine, model, files, str(cache), unwritten=unwritten)


def in_files(cache: Path) -> list[str]:
    """What is there but the notes of what a read of each whole file found."""
    names = os.listdir(cache / "files") if (cache / "files").is_dir() else []
    assert not [name for name in names if name.endswith(".tmp")]
    return sorted(name for name in names if not name.endswith(".checked"))


def place(cache: Path, body: bytes, other: bytes | None = None) -> Path:
    """The file of ``body`` put there by hand, or other bytes in its place."""
    path = cache / "files" / sha(body)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(body if other is None else other)
    return path


def note_of(whole: Path, folder: Path | None = None) -> Path:
    """Where the note of the file at ``whole``, as it is now, is: beside it, or
    in ``folder``."""
    return (folder or whole.parent) / f"{whole.name}.{lf._identity(lf._seen(str(whole)))}.checked"


def keep(cache: Path, body: bytes, part: bytes) -> Path:
    """A partial file of ``body``, as a stopped fetch leaves one."""
    path = cache / "files" / (sha(body) + ".wfpy-partial")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(part)
    return path


def until(what: Callable[[], Any]) -> None:
    end = time.monotonic() + DEADLINE_S
    while not what():
        assert time.monotonic() < end, "it never came"
        time.sleep(0.01)


# ── The list ──────────────────────────────────────────────────────────────

GOOD = {"url": "https://files.test/x", "bytes": 3, "sha256": "ab" * 32}


@pytest.mark.parametrize(
    "name",
    [
        "/etc/passwd",
        "..",
        "../x",
        "a/../../x",
        "a/./x",
        "a//x",
        "a/",
        "",
        "..\\x",
        "C:x",
        "C:/x",
        ".. /x",
        "a. /x",
        "a\nb",
        "a\0b",
        7,
    ],
)
def test_a_name_that_leaves_the_folder_is_refused(tmp_path: Path, name: Any) -> None:
    with pytest.raises(lf.Refused) as refused:
        listed(tmp_path / "cache", {name: GOOD})
    assert "name" in refused.value.message
    assert "\n" not in refused.value.message
    assert not (tmp_path / "cache").exists()


@pytest.mark.parametrize(
    ("change", "said"),
    [
        ({"sha256": "ab" * 31}, "sha256"),
        ({"sha256": "zz" * 32}, "sha256"),
        ({"sha256": "ab" * 32 + "\n"}, "sha256"),
        ({"sha256": None}, "sha256"),
        ({"bytes": 0}, "bytes"),
        ({"bytes": -1}, "bytes"),
        ({"bytes": True}, "bytes"),
        ({"bytes": 1.5}, "bytes"),
        ({"bytes": "3"}, "bytes"),
        ({"url": None}, "url"),
        ({"url": "http://files.test/x"}, "https"),
        ({"url": "http://127.0.0.1.files.test/x"}, "https"),
        ({"url": "ftp://files.test/x"}, "https"),
        ({"url": "file:///etc/passwd"}, "https"),
        ({"url": "https:///x"}, "server"),
        ({"url": "https://me:pw@files.test/x"}, "password"),
        ({"url": "https://files.test:no/x"}, "address"),
        ({"url": "https://files..test/x"}, "address"),
        ({"url": "https://files.test/a b"}, "space"),
        ({"url": "https://files.test/a\r\nHost: b"}, "space"),
    ],
)
def test_an_entry_that_cannot_be_used_is_refused(
    tmp_path: Path, change: dict[str, Any], said: str
) -> None:
    with pytest.raises(lf.Refused) as refused:
        listed(tmp_path / "cache", {"net.pth": {**GOOD, **change}})
    assert said in refused.value.message
    assert refused.value.code == "failed"
    assert "pw" not in refused.value.message
    assert not (tmp_path / "cache").exists()


@pytest.mark.parametrize(
    ("files", "said"),
    [
        ({}, "no files"),
        ({"a": None}, "url, bytes and sha256"),
        ({"a": GOOD, "A": GOOD}, "capital"),
        ({"a": GOOD, "a/b": GOOD}, "inside"),
        ({"x/y/z": GOOD, "x/y": GOOD}, "inside"),
        ({"a": GOOD, "b": {**GOOD, "bytes": 4}}, "two sizes"),
    ],
)
def test_files_that_cannot_be_together_are_refused(files: dict[str, Any], said: str) -> None:
    with pytest.raises(lf.Refused, match=said):
        listed(Path("/nowhere"), files)


def test_the_folder_is_the_lists(tmp_path: Path) -> None:
    files = {"a": GOOD, "b/c": {**GOOD, "sha256": "cd" * 32}}
    folder = listed(tmp_path, files).folder
    assert Path(folder).parent == tmp_path / "e"
    assert Path(folder).name.startswith("m-") and len(Path(folder).name) == 10
    same = {name: {**entry, "url": "https://b.test/"} for name, entry in reversed(files.items())}
    same["a"]["sha256"] = same["a"]["sha256"].upper()
    assert listed(tmp_path, same).folder == folder
    assert listed(tmp_path, {**files, "a": {**GOOD, "sha256": "ef" * 32}}).folder != folder
    assert listed(tmp_path, {"A2": GOOD, "b/c": files["b/c"]}).folder != folder


@pytest.mark.parametrize("name", ["../../x", "/x", "org/model", "..", "a\0b", "", "files", "Files"])
def test_an_engines_and_a_models_name_stay_in_the_cache(tmp_path: Path, name: str) -> None:
    folder = Path(listed(tmp_path, {"a": GOOD}, model=name, engine=name).folder)
    assert folder.parent.parent == tmp_path
    assert folder.resolve() == folder
    assert folder.parent.name.casefold() != "files"


def test_the_cache_is_the_hosts(tmp_path: Path) -> None:
    assert lf.cache_root({"HOME": "/home/me"}) == "/home/me/.cache/wfpy/models"
    assert lf.cache_root({"HOME": "/home/me", "WFPY_MODEL_CACHE": ""}).startswith("/home/me/")
    assert lf.cache_root({"HOME": "/home/me", "WFPY_MODEL_CACHE": "/big"}) == "/big"
    assert lf.cache_root({"HOME": "/home/me", "WFPY_MODEL_CACHE": "~/m"}) == "/home/me/m"


# ── The store ─────────────────────────────────────────────────────────────


def test_a_look_says_what_is_left_and_writes_nothing(tmp_path: Path, server: Server) -> None:
    files = {"one": server.put("/1", ONE), "two": server.put("/2", TWO)}
    model = listed(tmp_path / "cache", files)
    look = model.look()
    assert (look["here"], look["missing"]) == (False, ["one", "two"])
    assert look["bytesLeft"] == look["bytesTotal"] == len(ONE) + len(TWO)
    assert not (tmp_path / "cache").exists()

    keep(tmp_path / "cache", ONE, ONE[:1000])
    keep(tmp_path / "cache", TWO, TWO + b"more")  # no part of it
    place(tmp_path / "cache", TWO, TWO[:-1])  # not all of it
    look = model.look()
    assert look["missing"] == ["one", "two"]
    assert [file["name"] for file in look["wrong"]] == ["two"]
    assert (look["partialsKept"], look["bytesKept"]) == (1, 1000)
    assert look["bytesLeft"] == len(ONE) + len(TWO) - 1000

    place(tmp_path / "cache", TWO)
    look = model.look()
    assert (look["missing"], look["unchecked"], look["filesHave"]) == (["one"], ["two"], 0)
    assert (look["bytesHave"], look["bytesUnchecked"]) == (0, len(TWO))
    assert sorted(os.listdir(tmp_path / "cache")) == ["files"]
    model.check()
    look = model.look()
    assert (look["missing"], look["filesHave"], look["bytesHave"]) == (["one"], 1, len(TWO))
    assert (look["unchecked"], look["bytesUnchecked"], look["wrong"]) == ([], 0, [])
    assert not os.path.exists(look["folder"])
    assert not server.asked


def refuse(*args: Any, **kwargs: Any) -> Any:
    raise OSError(errno.EPERM, "not here")


@pytest.mark.parametrize("way", ["symlink", "hard link", "copy"])
def test_the_folder_is_made_by_the_first_way_the_disk_allows(
    tmp_path: Path, server: Server, monkeypatch: pytest.MonkeyPatch, way: str
) -> None:
    if way != "symlink":
        monkeypatch.setattr(os, "symlink", refuse)
    if way == "copy":
        monkeypatch.setattr(os, "link", refuse)
    files = {"one": server.put("/1", ONE), "in/two": server.put("/2", TWO)}
    files["in/deeper/again"] = files["one"]
    model = listed(tmp_path / "cache", files)
    folder = Path(model.fetch()["folder"])
    assert (folder / "one").read_bytes() == (folder / "in/deeper/again").read_bytes() == ONE
    assert (folder / "in/two").read_bytes() == TWO
    whole = tmp_path / "cache" / "files" / sha(ONE)
    assert (folder / "one").is_symlink() == (way == "symlink")
    assert (folder / "one").samefile(whole) == (way != "copy")
    assert model.look()["here"]
    assert len(server.asked) == 2  # one content of two names is fetched once
    assert os.listdir(folder.parent) == [folder.name]
    if way == "symlink":
        # A cache moved whole still holds.
        shutil.move(tmp_path / "cache", tmp_path / "moved")
        moved = listed(tmp_path / "moved", files)
        assert Path(moved.folder, "in/two").read_bytes() == TWO


def test_a_folder_is_whole_or_absent(
    tmp_path: Path, server: Server, monkeypatch: pytest.MonkeyPatch
) -> None:
    files = {"one": server.put("/1", ONE), "two": server.put("/2", TWO)}
    model = listed(tmp_path, files)
    seen: list[bool] = []

    def fails_at_the_second(self: lf.Listed, file: Any, path: str, *rest: Any) -> None:
        seen.append(os.path.exists(self.folder))
        if len(seen) % 2 == 0:
            raise OSError(errno.ENOSPC, "No space left on device")
        real(self, file, path, *rest)

    real = lf.Listed._link
    with monkeypatch.context() as patched:
        patched.setattr(lf.Listed, "_link", fails_at_the_second)
        with pytest.raises(lf.Refused, match="No space left"):
            model.fetch()
    # In the cache, and then in the person's own folder for it.
    assert seen == [False] * 4
    (own,) = at_home(tmp_path / "home")
    assert os.listdir(tmp_path / "e") == os.listdir(own / "e") == []

    # The files are here: the folder is made with no request.
    assert model.look()["here"]
    asked = len(server.asked)
    assert model.make_folder() == model.folder
    assert len(server.asked) == asked


def test_a_folder_that_is_not_whole_is_made_again(tmp_path: Path, server: Server) -> None:
    files = {"one": server.put("/1", ONE), "two": server.put("/2", TWO)}
    model = listed(tmp_path, files)
    folder = Path(model.fetch()["folder"])
    # Its bytes gone, a link leads nowhere: only they are fetched again.
    (tmp_path / "files" / sha(TWO)).unlink()
    assert model.look()["missing"] == ["two"]
    with pytest.raises(lf.Refused, match="'two' is not on this machine"):
        model.make_folder()
    model.fetch()
    assert (folder / "two").read_bytes() == TWO
    # A link to another file of its size, and one a killed process left.
    (folder / "one").unlink()
    (tmp_path / "other").write_bytes(b"x" * len(ONE))
    (folder / "one").symlink_to(tmp_path / "other")
    left = folder.parent / f".{folder.name}.0011.tmp"
    left.mkdir()
    model.make_folder()
    assert (folder / "one").read_bytes() == ONE
    assert os.listdir(folder.parent) == [folder.name]
    assert [at for at, _ in server.asked] == ["/1", "/2", "/2"]


def test_a_copy_is_held_to_its_hash(
    tmp_path: Path, server: Server, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = listed(tmp_path, {"one": server.put("/1", ONE)})
    whole = place(tmp_path, ONE)
    model.check()
    shutil.rmtree(model.folder)
    # A disk that gives back other bytes and says nothing of it.
    whole.write_bytes(b"x" * len(ONE))
    seen = lf._seen(str(whole))
    assert seen is not None
    model._note(model._once[0], seen, sha(ONE))
    assert model.look()["here"]
    monkeypatch.setattr(os, "symlink", refuse)
    monkeypatch.setattr(os, "link", refuse)
    with pytest.raises(lf.Refused, match="other bytes"):
        model.make_folder()
    assert not os.path.exists(model.folder)
    assert Path(model.fetch()["folder"], "one").read_bytes() == ONE


# ── Files placed by hand ──────────────────────────────────────────────────


def reads(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The files read for their hash from here on, by their hash."""
    read: list[str] = []
    real = lf._Run.read

    def counted(self: Any, path: str, *args: Any, **kwargs: Any) -> Any:
        read.append(os.path.basename(path))
        return real(self, path, *args, **kwargs)

    monkeypatch.setattr(lf._Run, "read", counted)
    return read


def test_a_file_placed_by_hand_is_read_once_and_then_is_here(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    files = {"one": {**GOOD, "bytes": len(ONE), "sha256": sha(ONE)}}
    model, read = listed(tmp_path, files), reads(monkeypatch)
    place(tmp_path, ONE)
    look = model.look()
    assert (look["here"], look["missing"], look["unchecked"]) == (False, [], ["one"])
    with pytest.raises(lf.Refused, match="'one' is not checked yet"):
        model.make_folder()
    assert not read and not os.path.exists(model.folder)  # a look reads no file

    said: list[dict[str, Any]] = []
    last = model.check(progress=said.append)
    assert (said[0]["bytesDone"], said[0]["filesDone"], said[0]["toCheck"]) == (0, 0, len(ONE))
    assert (last["bytesDone"], last["filesDone"], last["checked"]) == (len(ONE), 1, len(ONE))
    assert (last["written"], last["received"], last["restarted"]) == (0, 0, [])
    assert model.look()["here"] and Path(model.folder, "one").read_bytes() == ONE
    for _ in range(2):
        again = listed(tmp_path, files)
        assert again.check()["toCheck"] == 0 and again.fetch()["checked"] == 0
        assert again.make_folder() == model.folder
    assert read == [sha(ONE)]


def test_a_file_wfpy_fetched_is_not_read_again(
    tmp_path: Path, server: Server, monkeypatch: pytest.MonkeyPatch
) -> None:
    read = reads(monkeypatch)
    model = listed(tmp_path, {"one": server.put("/1", ONE)})
    model.fetch()
    assert model.look()["here"] and model.check()["toCheck"] == 0
    assert read == []


@pytest.mark.parametrize(
    "way", ["written into", "its time put back", "another in its place", "touched"]
)
def test_a_file_changed_since_its_check_is_read_again(
    tmp_path: Path, server: Server, monkeypatch: pytest.MonkeyPatch, way: str
) -> None:
    """A fetched one too. The folder's link leads to it, so the folder is no
    proof of what it holds."""
    model = listed(tmp_path, {"one": server.put("/1", ONE)})
    folder = Path(model.fetch()["folder"])
    whole, read = tmp_path / "files" / sha(ONE), reads(monkeypatch)
    was, other = whole.stat(), b"x" * len(ONE)
    if way == "written into":
        whole.write_bytes(other)
        os.utime(whole, ns=(was.st_atime_ns, was.st_mtime_ns + 1_000_000_000))
    elif way == "its time put back":
        clock = tmp_path / "clock"  # which some systems move every few ms only
        until(lambda: clock.write_text("x") and clock.stat().st_ctime_ns > was.st_ctime_ns)
        whole.write_bytes(other)
        os.utime(whole, ns=(was.st_atime_ns, was.st_mtime_ns))
        assert whole.stat().st_mtime_ns == was.st_mtime_ns
    elif way == "another in its place":
        (tmp_path / "new").write_bytes(other)
        os.utime(tmp_path / "new", ns=(was.st_atime_ns, was.st_mtime_ns))
        os.replace(tmp_path / "new", whole)
    else:
        os.utime(whole, ns=(was.st_atime_ns, was.st_mtime_ns + 1_000_000_000))
    assert (folder / "one").stat().st_size == len(ONE)
    look = model.look()
    assert (look["here"], look["unchecked"]) == (False, ["one"])
    with pytest.raises(lf.Refused, match="not checked yet"):
        model.make_folder()
    model.check()
    assert read == [sha(ONE)]
    assert model.look()["here"] == (way == "touched")
    if way != "touched":
        with pytest.raises(lf.Refused, match="'one' is not on this machine"):
            model.make_folder()


def test_no_time_left_is_said_while_a_file_is_read_for_its_hash(
    tmp_path: Path, server: Server, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A file gone on with is read whole at its end: nothing arrives, the speed
    falls, and a time left made from it grew from 3 minutes to 44."""
    monkeypatch.setattr(lf, "_SAY_S", 0.0)
    keep(tmp_path, ONE, ONE[: len(ONE) // 2])
    states: list[dict[str, Any]] = []
    listed(tmp_path, {"one": server.put("/1", ONE, ranges)}).fetch(progress=states.append)
    left = {
        bool(state["checking"]): _model_host._progress_fields(state, 1.0)["secondsLeft"]
        for state in states[:-1]
    }
    assert left[True] is None and left[False] is not None


def test_a_file_changed_after_its_check_is_one_to_check(tmp_path: Path) -> None:
    """Between the check and the look after it: neither missing nor wrong."""
    model = listed(tmp_path, {"one": {**GOOD, "bytes": len(ONE), "sha256": sha(ONE)}})
    path = place(tmp_path, ONE)
    model.check()
    os.utime(path, ns=(5, 5))
    look = model.look()
    assert (look["unchecked"], look["missing"], look["wrong"]) == (["one"], [], [])


def test_a_file_that_is_another_is_said_once_and_left_alone(
    tmp_path: Path, server: Server, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The likely one: a file saved under its neighbour's name, of one size."""
    read, other = reads(monkeypatch), TWO[::-1]
    files = {"one": server.put("/1", ONE), "two": server.put("/2", TWO)}
    model = listed(tmp_path, files)
    place(tmp_path, ONE)
    whole = place(tmp_path, TWO, other)
    last = model.check()
    why = "the file placed by hand is not the one the engine lists"
    assert last["restarted"] == [{"name": "two", "why": why}]
    assert (last["filesDone"], last["bytesDone"]) == (1, len(ONE))
    look = model.look()
    assert (look["here"], look["missing"], look["unchecked"]) == (False, ["two"], [])
    assert look["wrong"] == [{"name": "two", "path": str(whole), "note": str(note_of(whole))}]
    assert model.check()["toCheck"] == 0 and sorted(read) == sorted([sha(ONE), sha(TWO)])
    assert whole.read_bytes() == other and not server.asked
    # A fetch asks for that one alone, and the right one takes its place.
    assert Path(model.fetch()["folder"], "two").read_bytes() == TWO
    assert [at for at, _ in server.asked] == ["/2"]


def test_a_fetch_reads_what_was_placed_before_it_asks_for_the_rest(
    tmp_path: Path, server: Server
) -> None:
    files = {"one": server.put("/1", ONE), "two": server.put("/2", TWO)}
    place(tmp_path, ONE)
    last = listed(tmp_path, files).fetch()
    assert [at for at, _ in server.asked] == ["/2"]
    assert (last["filesDone"], last["bytesDone"]) == (2, len(ONE) + len(TWO))
    assert (last["filesCached"], last["checked"], last["written"]) == (0, len(ONE), len(TWO))


def test_a_check_that_is_cancelled_keeps_what_it_read_to_the_end(
    tmp_path: Path, server: Server, monkeypatch: pytest.MonkeyPatch
) -> None:
    files = {"one": server.put("/1", ONE), "two": server.put("/2", TWO)}
    for body in (ONE, TWO):
        place(tmp_path, body)
    model, done = listed(tmp_path, files), []
    with pytest.raises(lf.Cancelled):
        model.check(
            progress=lambda state: done.append(state["filesDone"]),
            cancelled=lambda: bool(done and done[-1]),
        )
    look = model.look()
    assert (look["filesHave"], look["unchecked"]) == (1, ["two"])
    assert in_files(tmp_path) == sorted([sha(ONE), sha(TWO)])  # no lock left


def test_a_file_that_changes_while_it_is_read_is_not_taken(
    tmp_path: Path, server: Server, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Somebody still copies it: of the right size already, on some systems."""
    monkeypatch.setattr(lf, "_SAY_S", 0.0)
    model, whole = listed(tmp_path, {"one": server.put("/1", ONE)}), place(tmp_path, ONE)

    def writes(state: dict[str, Any]) -> None:
        if not state["checking"]:
            return
        with open(whole, "r+b") as fp:
            fp.write(b"changed")
        os.utime(whole, ns=(1, 1))

    with pytest.raises(lf.Refused, match="changed while wfpy read it"):
        model.check(progress=writes)
    assert not model.look()["here"]


# ── A cache that cannot be written ────────────────────────────────────────

not_root = pytest.mark.skipif(
    not hasattr(os, "geteuid") or os.geteuid() == 0, reason="root writes whatever the rights say"
)


@contextlib.contextmanager
def shut(cache: Path) -> Iterator[None]:
    """Nothing can be written in ``cache``, as on a disk mounted read-only, and
    nothing of it is another at the end."""
    folders = [cache, *(path for path in cache.rglob("*") if path.is_dir())]
    there = _tree(cache)
    for folder in folders:
        folder.chmod(0o555)
    try:
        yield
        assert _tree(cache) == there
    finally:
        for folder in folders:
            folder.chmod(0o755)


def at_home(home: Path) -> list[Path]:
    """What wfpy keeps in the cache folder of ``home`` for caches that cannot
    be written, one folder each."""
    stores = home / ".cache" / "wfpy" / "stores"
    return sorted(stores.iterdir()) if stores.is_dir() else []


def _tree(cache: Path) -> list[tuple[str, int, int]]:
    paths = sorted(cache.rglob("*"))
    return [(str(path), path.lstat().st_mtime_ns, path.lstat().st_ino) for path in paths]


def temporary_in(root: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """``root`` made the one folder for temporary ones, and the temporary
    folder a host of this process's environment may make there."""
    root.mkdir()
    monkeypatch.setattr(lf, "temporary_folders", lambda _, name: [str(root / name)])
    monkeypatch.setenv(lf.LINKS_ENV, str(root / "wfpy-links-of-the-host"))
    return root / "wfpy-links-of-the-host"


@not_root
def test_a_cache_that_cannot_be_written_is_read_as_it_is(tmp_path: Path, server: Server) -> None:
    """Its files are held to their hash all the same, and what is found is kept
    in the person's own cache folder, as it would be beside the file: no other
    process reads them again."""
    cache, files = tmp_path / "team" / "models", {"one": server.put("/1", ONE)}
    files["two"] = server.put("/2", TWO)
    whole = place(cache, ONE)
    place(cache, TWO, TWO[::-1])
    unwritten: dict[str, Any] = {}
    model = listed(cache, files, unwritten=unwritten)
    with shut(cache):
        assert model.cannot_write() == "Permission denied"
        assert model.look()["unchecked"] == ["one", "two"] and not at_home(tmp_path / "home")
        state = model.check()
        assert (state["checked"], state["filesDone"]) == (len(ONE) + len(TWO), 1)
        look = listed(cache, files).look()
        assert (look["unchecked"], look["missing"], look["filesHave"]) == ([], ["two"], 1)
        assert [file["name"] for file in look["wrong"]] == ["two"]
        assert model.check()["checked"] == 0
        assert not unwritten
    (own,) = at_home(tmp_path / "home")
    assert re.fullmatch(r"models-[0-9a-f]{8}", own.name)
    notes = [path for path in own.rglob("*") if path.is_file()]
    wholes = [whole, whole.with_name(sha(TWO))]
    assert sorted(notes) == sorted(note_of(each, own / "files") for each in wholes)
    # The same note as one beside the file.
    note_of(whole, own / "files").replace(tmp_path / "ours")
    model.check()
    assert json.loads(note_of(whole).read_text()) == json.loads((tmp_path / "ours").read_text())


def _takes_nothing(cache: Path, number: int, monkeypatch: pytest.MonkeyPatch) -> None:
    """Every write in ``cache`` is refused with the error ``number``, and the
    rights there say nothing of it: a disk mounted read-only for the person who
    owns its files, one of FUSE that has no write, a quota, a full disk."""
    real_mkdir, real_open, real_opened, real_link = os.mkdir, os.open, builtins.open, os.symlink

    def refuses(path: Any) -> None:
        if Path(os.fsdecode(path)).is_relative_to(cache):
            raise OSError(number, os.strerror(number), str(path))

    def mkdir(path: Any, *args: Any, **kwargs: Any) -> None:
        if not os.path.isdir(path):
            refuses(path)
        real_mkdir(path, *args, **kwargs)

    def opens(path: Any, flags: int, *args: Any, **kwargs: Any) -> int:
        if flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT):
            refuses(path)
        return real_open(path, flags, *args, **kwargs)

    def opened(path: Any, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
        if not isinstance(path, int) and set(mode) & set("wxa+"):
            refuses(path)
        return real_opened(path, mode, *args, **kwargs)

    def symlink(to: Any, path: Any, *args: Any, **kwargs: Any) -> None:
        refuses(path)
        real_link(to, path, *args, **kwargs)

    monkeypatch.setattr(os, "mkdir", mkdir)
    monkeypatch.setattr(os, "open", opens)
    monkeypatch.setattr(builtins, "open", opened)
    monkeypatch.setattr(os, "symlink", symlink)


@pytest.mark.parametrize("why", ["EROFS", "ENOSYS", "EIO", "ENOSPC", "EDQUOT"])
def test_whatever_error_a_cache_refuses_a_write_with_its_model_is_used(
    tmp_path: Path, server: Server, monkeypatch: pytest.MonkeyPatch, why: str
) -> None:
    """The next place is taken, and what is said before a run is what the run
    finds: a place for the links, and none for a file to fetch."""
    cache, files = tmp_path / "team", {"one": server.put("/1", ONE), "two": server.put("/2", TWO)}
    place(cache, ONE)
    place(cache, TWO)
    before, number = _tree(cache), getattr(errno, why)
    _takes_nothing(cache, number, monkeypatch)
    model = listed(cache, files)
    assert model.cannot_write() == os.strerror(number)
    assert model.check()["checked"] == len(ONE) + len(TWO)
    (own,) = at_home(tmp_path / "home")
    assert model.look()["here"] and len(list((own / "files").glob("*.checked"))) == 2
    assert model.no_place() == ""
    folder = Path(model.make_folder())
    assert folder.is_relative_to(own) and (folder / "one").read_bytes() == ONE
    assert _tree(cache) == before
    # No pull into it is named (`fetch_fault`), but of a full disk, which can
    # be made room on: the pull says that it is full.
    assert model.looks_shut() == (why not in ("ENOSPC", "EDQUOT"))
    (cache / "files" / sha(ONE)).unlink()
    with pytest.raises(lf.Refused, match=f"wfpy cannot write in .* Detail: {os.strerror(number)}"):
        listed(cache, files).fetch()
    assert not server.asked


@not_root
def test_a_cache_whose_path_leads_elsewhere_on_each_machine_has_one_folder_of_links(
    tmp_path: Path, server: Server
) -> None:
    """Two machines with one home, where the cache's path is a link to another
    disk on each: neither takes the folder away that the other loads from."""
    files = {"one": server.put("/1", ONE), "in/two": server.put("/2", TWO)}
    at, seen = tmp_path / "models", set()
    for machine in ("a", "b"):
        for body in (ONE, TWO):
            place(tmp_path / machine, body)
    for machine in ("a", "b", "a", "b"):
        at.unlink(missing_ok=True)
        at.symlink_to(tmp_path / machine)
        model = listed(at, files)
        with shut(tmp_path / machine):
            model.check()
            folder = Path(model.make_folder())
        seen.add((folder, folder.stat().st_ino))
        for name, body in (("one", ONE), ("in/two", TWO)):
            assert os.readlink(folder / name) == str(at / "files" / sha(body))
            assert (folder / name).samefile(tmp_path / machine / "files" / sha(body))
    ((folder, _),) = seen
    assert folder.is_relative_to(tmp_path / "home")


def test_the_note_that_says_a_file_is_another_is_named(tmp_path: Path, server: Server) -> None:
    """A note is of a file as the disk has it, and an image of a disk built with
    fixed times gives two files the same: the right one, in the place of the
    wrong one, is known by the note of that. It is read again without it."""
    model = listed(tmp_path, {"one": server.put("/1", ONE)})
    note = note_of(place(tmp_path, ONE))
    model.check()
    note.write_text(note.read_text().replace(sha(ONE), sha(ONE[::-1])))
    (wrong,) = model.look()["wrong"]
    assert wrong["note"] == str(note)
    assert _missing(model).endswith(
        f" is not one: the engine lists other content for it. If you have put the right file "
        f"there since, remove {note} and wfpy checks the file again"
    )
    note.unlink()
    assert model.look()["unchecked"] == ["one"] and model.check()["checked"] == len(ONE)
    assert model.look()["here"]
    # One of another size is known by that alone.
    place(tmp_path, ONE, b"short")
    assert model.look()["wrong"][0]["note"] == "" and "remove" not in _missing(model)


@not_root
@pytest.mark.parametrize("change", ["written-over", "another-file", "its-rights", "its-size"])
def test_a_file_changed_after_its_note_in_another_folder_is_read_again(
    tmp_path: Path, server: Server, monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    """By the rule of a note beside the file; the other files are not."""
    cache, files = tmp_path / "team", {"one": server.put("/1", ONE), "two": server.put("/2", TWO)}
    whole = place(cache, ONE)
    place(cache, TWO)
    with shut(cache):
        listed(cache, files).check()
        assert listed(cache, files).look()["here"]
    at = whole.stat()
    if change == "written-over":
        whole.write_bytes(ONE[::-1])
        os.utime(whole, ns=(at.st_atime_ns, at.st_mtime_ns))
    elif change == "another-file":
        shutil.copy2(whole, cache / "copy")
        os.replace(cache / "copy", whole)
    elif change == "its-rights":
        whole.chmod(0o600)
    else:
        whole.write_bytes(ONE[:-1])
    read = reads(monkeypatch)
    with shut(cache):
        look = listed(cache, files).look()
        assert look["unchecked"] == ([] if change == "its-size" else ["one"])
        listed(cache, files).check()
        look = listed(cache, files).look()
        assert look["here"] == (change in ("another-file", "its-rights")) and not look["unchecked"]
        assert [file["name"] for file in look["wrong"]] == ([] if look["here"] else ["one"])
        listed(cache, files).check()
    assert read == ([] if change == "its-size" else [whole.name])


@not_root
def test_two_caches_that_cannot_be_written_have_a_folder_each(
    tmp_path: Path, server: Server, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Of one name and with the same files, one of them wrong in the second: a
    note is of its own cache's file, wherever it is found."""
    files = {"one": server.put("/1", ONE), "two": server.put("/2", TWO)}
    caches = [tmp_path / team / "models" for team in ("a", "b")]
    place(caches[0], ONE)
    place(caches[1], ONE, ONE[::-1])
    for cache in caches:
        place(cache, TWO)
        os.utime(cache / "files" / sha(ONE), ns=(1, 1))
    read = reads(monkeypatch)
    with shut(caches[0]), shut(caches[1]):
        owns: list[Path] = []
        for cache in (*caches, *caches):
            listed(cache, files).check()
            owns += [own for own in at_home(tmp_path / "home") if own not in owns]
        assert len(owns) == 2 and len(read) == 4  # each file once
        looks = [listed(cache, files).look() for cache in caches]
        assert [look["here"] for look in looks] == [True, False]
        assert [file["name"] for file in looks[1]["wrong"]] == ["one"]
        for note in (owns[1] / "files").iterdir():
            note.unlink()
        for note in (owns[0] / "files").iterdir():
            shutil.copy2(note, owns[1] / "files")
        assert listed(caches[1], files).look()["unchecked"] == ["one", "two"]


@not_root
def test_two_machines_with_one_home_read_their_own_files_once(
    tmp_path: Path, server: Server, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each has files of its own at the same path. Their notes are side by
    side in the home, and a change of machine reads nothing."""
    files = {"one": server.put("/1", ONE), "two": server.put("/2", TWO)}
    machines = [tmp_path / name for name in ("a", "b", "c")]
    for machine in machines:
        for body in (ONE, TWO):
            place(machine, body)
    models, read = tmp_path / "models", reads(monkeypatch)
    for machine in (*machines, *reversed(machines), *machines):
        machine.rename(models)
        with shut(models):
            assert listed(models, files).check()["filesDone"] == 2
            assert listed(models, files).look()["here"]
        models.rename(machine)
    assert sorted(read) == sorted([sha(ONE), sha(TWO)] * 3)
    (own,) = at_home(tmp_path / "home")
    assert len(list((own / "files").iterdir())) == 6


def test_the_last_eight_notes_of_a_file_are_kept(
    tmp_path: Path, server: Server, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Beside the file too, each time it is another."""
    model, whole = listed(tmp_path, {"one": server.put("/1", ONE)}), place(tmp_path, ONE)
    others = tmp_path / "files" / f"{sha(TWO)}.0.checked"
    others.write_text("another file's")
    notes: list[Path] = []
    for n in range(10):
        os.utime(whole, ns=(n, n))
        model.check()
        notes.append(note_of(whole))
        os.utime(notes[-1], (n + 1, n + 1))  # the order they were written in
    left = sorted((tmp_path / "files").glob("*.checked"))
    assert left == sorted([others, *notes[2:]])
    read = reads(monkeypatch)
    assert model.check()["filesDone"] == 1 and not read


def test_a_note_holds_where_the_disk_has_another_number(
    tmp_path: Path, server: Server, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A network disk, or one mounted again, has another device number on each
    machine and at each mount: what its owner's pull found is for everybody."""
    model = listed(tmp_path, {"one": server.put("/1", ONE)})
    place(tmp_path, ONE)
    model.check()
    real = os.stat

    def mounted_again(path: Any, *args: Any, **kwargs: Any) -> os.stat_result:
        at = real(path, *args, **kwargs)
        extra = {name: getattr(at, name) for name in ("st_atime_ns", "st_mtime_ns", "st_ctime_ns")}
        return os.stat_result((*at[:2], at.st_dev + 1, *at[3:]), extra)

    monkeypatch.setattr(os, "stat", mounted_again)
    assert os.stat(tmp_path).st_dev != real(tmp_path).st_dev
    assert model.look()["here"]


@not_root
def test_a_process_keeps_what_it_found_where_no_folder_takes_it(
    tmp_path: Path, server: Server
) -> None:
    """The person's own cache folder cannot be written either: another process
    reads the files again, or is told."""
    cache, files = tmp_path / "team", {"one": server.put("/1", ONE), "two": server.put("/2", TWO)}
    whole, home = place(cache, ONE), tmp_path / "home"
    place(cache, TWO, TWO[::-1])
    home.mkdir()
    known: dict[str, Any] = {}
    model = listed(cache, files, unwritten=known)
    with shut(cache), shut(home):
        assert model.notes_said() == {"notKept": True}
        assert model.check()["checked"] == len(ONE) + len(TWO)
        look = model.look()
        assert (look["unchecked"], look["missing"], look["filesHave"]) == ([], ["two"], 1)
        assert model.check()["checked"] == 0
        # A wrong file known here alone is read again by the next run: no
        # note is named that one would have to remove.
        assert [file["note"] for file in look["wrong"]] == [""]
        assert listed(cache, files).look()["unchecked"] == ["one", "two"]
        told = json.loads(json.dumps(known))
        assert listed(cache, files, unwritten=told).look() == look
    # What was found is of the file as it was.
    whole.write_bytes(ONE[::-1])
    assert model.look()["unchecked"] == ["one"]
    whole.unlink()
    assert model.look()["missing"] == ["one", "two"]


@not_root
def test_a_check_says_where_it_keeps_what_it_finds(tmp_path: Path, server: Server) -> None:
    cache, home = tmp_path / "team", tmp_path / "home"
    model = listed(cache, {"one": server.put("/1", ONE)})
    place(cache, ONE)
    home.mkdir()
    assert model.notes_said() == {}
    with shut(cache):
        with shut(home):
            assert model.notes_said() == {"notKept": True}
        said = model.notes_said()
        (own,) = at_home(home)
        assert said == {"notesIn": str(own / "files")}
        assert not list((own / "files").iterdir())  # tried, and nothing left
        model.check()
        note = note_of(cache / "files" / sha(ONE), own / "files")
        assert list((own / "files").iterdir()) == [note]


@pytest.mark.parametrize(
    ("environ", "root"),
    [
        ({"HOME": "/h"}, "/h/.cache/wfpy"),
        ({"HOME": "/h", "XDG_CACHE_HOME": "/x"}, "/x/wfpy"),
        ({"HOME": "/h", "XDG_CACHE_HOME": ""}, "/h/.cache/wfpy"),
        # As the XDG specification says of one that is not absolute.
        ({"HOME": "/h", "XDG_CACHE_HOME": "x"}, "/h/.cache/wfpy"),
        ({}, "/theirs/.cache/wfpy"),
    ],
)
def test_the_persons_own_folder_is_read_of_the_environment(
    monkeypatch: pytest.MonkeyPatch, environ: dict[str, str], root: str
) -> None:
    monkeypatch.setattr(os.path, "expanduser", lambda path: path.replace("~", "/theirs"))
    assert lf.own_root(environ) == root
    # A home nobody knows is no folder of the one wfpy runs in.
    monkeypatch.setattr(os.path, "expanduser", lambda path: path)
    assert os.path.isabs(lf.own_root({}))


def _missing(model: lf.Listed) -> str:
    return _model_host.listed_missing(model.look())


@not_root
def test_a_cache_that_is_not_there_is_said_as_that(
    tmp_path: Path, server: Server, monkeypatch: pytest.MonkeyPatch
) -> None:
    """First of all, where somebody named it; the person's own cache, which a
    first download makes, only where it cannot be made."""
    files = {"one": server.put("/1", ONE)}
    missing = "1 of its 1 files is missing (one), 1 MB"
    model = listed(tmp_path / "disk" / "models", files)
    assert _missing(model) == missing
    (tmp_path / "disk").mkdir()
    with shut(tmp_path / "disk"):
        assert _missing(model) == f"the folder {model.cache} is not there: {missing}"
        assert " ".join(model.shut_said()) == (
            f"The folder {model.cache} is not there and wfpy cannot make it, so it cannot "
            "download the files. If the folder is on another disk, connect that disk. Or set "
            "WFPY_MODEL_CACHE to a folder you can write in."
        )
    # A link to a disk that is not connected, and a file in the place of it.
    at, disk = Path(model.cache), tmp_path / "unplugged" / "models"
    for put, said in (
        (lambda: at.symlink_to(disk), f"{at} (a link to {disk})"),
        (lambda: at.write_text("a file"), f"{at} (a file has that name)"),
    ):
        put()
        assert _missing(model) == f"the folder {said} is not there: {missing}"
        assert model.looks_shut() and " ".join(model.shut_said()) == (
            f"The folder {said} is not there and wfpy cannot make it, so it cannot download the "
            "files. If the folder is on another disk, connect that disk. Or set WFPY_MODEL_CACHE "
            "to a folder you can write in."
        )
        at.unlink()
    monkeypatch.setenv(lf.CACHE_ENV, model.cache)
    assert _missing(model) == f"the folder {model.cache} is not there: {missing}"
    Path(model.cache).mkdir()
    assert _missing(model) == missing


@not_root
@pytest.mark.parametrize("closed", ["the-disk", "the-files", "a-file"])
def test_what_the_person_may_not_open_is_said_as_that(
    tmp_path: Path, server: Server, closed: str
) -> None:
    """And never as files that are missing, which nobody can see there."""
    disk = tmp_path / "disk"
    model = listed(disk / "models", {"one": server.put("/1", ONE), "two": server.put("/2", TWO)})
    place(disk / "models", ONE)
    place(disk / "models", TWO)
    model.check()
    at = {
        "the-disk": disk,
        "the-files": disk / "models" / "files",
        "a-file": disk / "models" / "files" / sha(TWO),
    }[closed]
    rights = at.stat().st_mode
    at.chmod(0)
    try:
        look, said = model.look(), _missing(model)
        assert not look["here"] and look["closed"] == str(at)
        if closed == "a-file":
            assert said == (
                f"you may not read the file {at}, so wfpy counts it as missing: 1 of its 2 files "
                "is missing (two), 156 KB"
            )
        else:
            assert said == f"you may not open the folder {at}, so wfpy cannot see the model's files"
        assert " ".join(model.shut_said()) == (
            f"You may not open {at}, so wfpy cannot download the files there. Ask whoever owns it "
            "to let you read it, or set WFPY_MODEL_CACHE to another folder."
        )
    finally:
        at.chmod(rights)


@pytest.mark.parametrize("home", ["takes-it", "takes-none"])
def test_a_note_that_cannot_be_written_stops_nothing(
    tmp_path: Path, server: Server, monkeypatch: pytest.MonkeyPatch, home: str
) -> None:
    """The cache takes the files, and not what was found of one."""
    files = {"one": server.put("/1", ONE), "two": server.put("/2", TWO)}
    if home == "takes-none":
        (tmp_path / "home").write_text("a file")
    place(tmp_path, TWO)
    real = os.replace

    def takes_no_note(old: str, new: str) -> None:
        if new.startswith(str(tmp_path / "files")) and new.endswith(".checked"):
            raise OSError(errno.ENOSPC, "No space left on device")
        real(old, new)

    monkeypatch.setattr(os, "replace", takes_no_note)
    unwritten: dict[str, Any] = {}
    folder = Path(listed(tmp_path, files, unwritten=unwritten).fetch()["folder"])
    assert (folder / "one").read_bytes() == ONE and (folder / "two").read_bytes() == TWO
    assert server.ranges_asked() == [None]
    wholes = {str(tmp_path / "files" / sha(body)) for body in (ONE, TWO)}
    assert set(unwritten) == (wholes if home == "takes-none" else set())
    assert listed(tmp_path, files, unwritten=unwritten).look()["here"]
    assert not [name for name in os.listdir(tmp_path / "files") if name.endswith(".tmp")]


@not_root
@pytest.mark.parametrize("cache", ["with-a-file", "empty", "not-there"])
def test_a_fetch_into_a_cache_that_cannot_be_written_asks_for_nothing(
    tmp_path: Path, server: Server, cache: str
) -> None:
    place(tmp_path / "team" / "cache", TWO)
    if cache != "with-a-file":
        (tmp_path / "team" / "cache" / "files" / sha(TWO)).unlink()
        (tmp_path / "team" / "cache" / "files").rmdir()
    if cache == "not-there":
        (tmp_path / "team" / "cache").rmdir()
    model = listed(
        tmp_path / "team" / "cache", {"one": server.put("/1", ONE), "two": server.put("/2", TWO)}
    )
    assert not model.looks_shut()
    with shut(tmp_path / "team"):
        assert model.looks_shut()
        with pytest.raises(lf.Refused) as refused:
            model.fetch()
    assert (refused.value.code, refused.value.message) == (
        "download-failed",
        (
            f"The folder {model.cache} is not there and wfpy cannot make it, so it cannot "
            "download the files. If the folder is on another disk, connect that disk. Or set "
            "WFPY_MODEL_CACHE to a folder you can write in."
            if cache == "not-there"
            else f"wfpy cannot write in {model.cache}/files, where it keeps such files, so it "
            "cannot download them. Ask whoever owns that folder to put the files there, or set "
            "WFPY_MODEL_CACHE to another folder."
        )
        + " Detail: Permission denied.",
    )
    assert not server.asked
    assert not model.looks_shut() and model.fetch()["filesDone"] == 2


@not_root
def test_a_cache_that_cannot_be_written_has_its_links_elsewhere(
    tmp_path: Path, server: Server
) -> None:
    """In the person's own folder for the cache, beside the notes, and made
    again where the files are others. The files stay where they are."""
    files = {"one": server.put("/1", ONE), "in/two": server.put("/2", TWO)}
    models = [listed(tmp_path / cache, files) for cache in ("team", "other")]
    home, folders = tmp_path / "home", []
    for model in models:
        place(Path(model.cache), ONE)
        place(Path(model.cache), TWO)
        with shut(Path(model.cache)):
            model.check()
            assert not [path for path in home.rglob("e/*") if path not in folders]
            folders.append(Path(model.make_folder()))
            made = folders[-1].stat().st_ino
            assert model.make_folder() == str(folders[-1])
            assert folders[-1].stat().st_ino == made  # made once
            assert model.where() == str(Path(model.cache, "files"))
        for name, body in (("one", ONE), ("in/two", TWO)):
            path = folders[-1] / name
            assert path.is_symlink() and path.read_bytes() == body
            assert path.resolve() == Path(model.cache, "files", sha(body)).resolve()
    assert sorted(folder.parent for folder in folders) == [own / "e" for own in at_home(home)]
    # Links and notes, and nothing of the size of a file.
    kept = [path for path in home.rglob("*") if path.is_file() and not path.is_symlink()]
    assert len(kept) == 4 and max(path.stat().st_size for path in kept) < 200
    # A pull of whoever owns it makes the folder there, which is taken then.
    models[0].check()
    assert models[0].make_folder() == models[0].folder == models[0].where()


@not_root
def test_a_model_whose_links_can_be_made_nowhere_is_refused(
    tmp_path: Path, server: Server, monkeypatch: pytest.MonkeyPatch
) -> None:
    model, home = listed(tmp_path / "team", {"one": server.put("/1", ONE)}), tmp_path / "home"
    place(tmp_path / "team", ONE)
    home.mkdir()
    temporary_in(tmp_path / "theirs", monkeypatch)
    with shut(tmp_path / "team"), shut(home), shut(tmp_path / "theirs"):
        model.check()
        with pytest.raises(lf.Refused) as refused:
            model.make_folder()
        nowhere = model.no_place()
    # The place, and why, of the cache, of the home and of a temporary folder.
    own = f"{home}/.cache/wfpy/stores/team-"
    (at,) = [each for each in nowhere.split("; ") if each.startswith(own)]
    assert at.endswith("/e/m-423254f9: Permission denied")
    temporary = tmp_path / "theirs"
    assert nowhere == f"{model.folder}: Permission denied; {at}; {temporary}: Permission denied"
    assert (refused.value.code, refused.value.message) == (
        "failed",
        "wfpy loads a model from a folder of links to its files, and it has no place to make that "
        "folder. Set TMPDIR to a folder you can write in, then try again. Detail: "
        f"{nowhere}.",
    )


@not_root
def test_links_that_no_folder_of_the_person_takes_are_in_the_hosts_temporary_one(
    tmp_path: Path, server: Server, monkeypatch: pytest.MonkeyPatch
) -> None:
    """For this person alone, and found again by the host's next process."""
    files = {"one": server.put("/1", ONE), "in/two": server.put("/2", TWO)}
    known: dict[str, Any] = {}
    model, home = listed(tmp_path / "team", files, unwritten=known), tmp_path / "home"
    for body in (ONE, TWO):
        place(tmp_path / "team", body)
    home.mkdir()
    temporary = temporary_in(tmp_path / "theirs", monkeypatch)
    # The first place of the list is not there, as a TMPDIR that was removed.
    gone = str(tmp_path / "gone" / temporary.name)
    monkeypatch.setenv(lf.LINKS_ENV, os.pathsep.join([gone, str(temporary)]))
    with shut(tmp_path / "team"), shut(home):
        model.check()
        assert model.no_place() == "" and os.listdir(tmp_path / "theirs") == []
        folder = Path(model.make_folder())
        assert folder.is_relative_to(temporary) and temporary.stat().st_mode & 0o777 == 0o700
        for name, body in (("one", ONE), ("in/two", TWO)):
            assert (folder / name).is_symlink() and (folder / name).read_bytes() == body
        made = folder.stat().st_ino
        assert listed(tmp_path / "team", files, unwritten=known).make_folder() == str(folder)
        assert folder.stat().st_ino == made
        # One that another process of the host made, and somebody's link to a
        # folder that would take them: it is not followed.
        shutil.rmtree(temporary)
        temporary.mkdir(0o700)
        assert model.make_folder() == str(folder)
        shutil.rmtree(temporary)
        (tmp_path / "somebodys").mkdir()
        temporary.symlink_to(tmp_path / "somebodys")
        with pytest.raises(lf.Refused, match="no place to make that folder"):
            model.make_folder()
        assert os.listdir(tmp_path / "somebodys") == []


def test_a_place_is_tried_only_for_a_model_that_has_no_folder(
    tmp_path: Path, server: Server, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = listed(tmp_path / "cache", {"one": server.put("/1", ONE)})
    model.fetch()
    monkeypatch.setattr(lf.Listed, "_takes_none", refuse)
    assert model.no_place() == ""


def test_the_temporary_folders_are_those_of_the_hosts_environment(tmp_path: Path) -> None:
    mine = str(tmp_path)
    environ = {"TMPDIR": mine, "TEMP": "relative", "TMP": str(tmp_path / "gone")}
    found = lf.temporary_folders(environ, "x")
    assert found[0] == os.path.join(mine, "x")
    assert set(found[1:]) <= {"/tmp/x", "/var/tmp/x", "/usr/tmp/x"}
    assert lf.temporary_folders({"TMPDIR": f"{mine}{os.pathsep}b"}, "x") == found[1:]


@not_root
def test_a_cache_with_no_links_of_this_disk_gets_no_copy_elsewhere(
    tmp_path: Path, server: Server, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Gigabytes copied into a home, or a hard link, which changes a file of
    somebody else, are no way out."""

    def no_links(*_: Any) -> None:
        raise OSError(errno.EPERM, "Operation not permitted")

    model = listed(tmp_path / "team", {"one": server.put("/1", ONE)})
    whole = place(tmp_path / "team", ONE)
    monkeypatch.setattr(os, "symlink", no_links)
    with shut(tmp_path / "team"):
        model.check()
        with pytest.raises(lf.Refused, match="Operation not permitted"):
            model.make_folder()
        assert whole.stat().st_nlink == 1
    (own,) = at_home(tmp_path / "home")
    assert [path for path in own.rglob("*") if path.is_file()] == [note_of(whole, own / "files")]


@pytest.mark.parametrize(
    "noted",
    [
        "",
        "{}",
        "[]",
        "[" * 200_000,
        "NaN",
        '{"bytes": "many"}',
        '{"bytes": Infinity}',
        '{"mtimeNs": 1e400}',
        '{"inode": null}',
        '{"changedNs": true}',
        '{"sha256": 7}',
        "\xff",
    ],
)
def test_a_note_that_does_not_read_is_none(tmp_path: Path, server: Server, noted: str) -> None:
    """Whatever it holds, a note of ours with one key changed included."""
    model, whole = listed(tmp_path, {"one": server.put("/1", ONE)}), place(tmp_path, ONE)
    model.check()
    note = note_of(whole)
    ours = json.loads(note.read_text())
    note.write_text(json.dumps(ours))
    assert model.look()["here"]
    if noted.startswith('{"'):
        noted = json.dumps(ours)[:-1] + ", " + noted[1:]
    note.write_bytes(noted.encode("latin-1"))
    assert model.look()["unchecked"] == ["one"]
    model.check()
    assert model.look()["here"]


def test_what_a_killed_process_left_of_a_file_goes_with_the_next_look_at_it(
    tmp_path: Path, server: Server
) -> None:
    model, whole = listed(tmp_path, {"one": server.put("/1", ONE)}), place(tmp_path, ONE)
    note, old, young, others = (
        Path(f"{whole}{end}")
        for end in (".7.checked.01.tmp", ".0a.incomplete", ".0b.incomplete", "0.7.checked.01.tmp")
    )
    for path in (note, old, young, others):
        path.write_text("x")
    os.utime(old, (1, 1))
    model.check()
    assert [path.exists() for path in (note, old, young, others)] == [False, False, True, True]


@pytest.mark.parametrize("right", [True, False])
def test_a_file_placed_after_the_look_is_read_too(
    tmp_path: Path, server: Server, monkeypatch: pytest.MonkeyPatch, right: bool
) -> None:
    """And its place taken where it is not the listed one."""
    real, read = lf.Listed._check_room, reads(monkeypatch)

    def then_placed(self: lf.Listed, missing: Any) -> None:
        real(self, missing)
        place(tmp_path, ONE, None if right else b"x" * len(ONE))

    monkeypatch.setattr(lf.Listed, "_check_room", then_placed)
    folder = listed(tmp_path, {"one": server.put("/1", ONE)}).fetch()["folder"]
    assert (read, len(server.asked)) == ([sha(ONE)], 0 if right else 1)
    assert Path(folder, "one").read_bytes() == ONE


def test_a_file_put_into_a_models_folder_is_not_taken_for_the_listed_one(
    tmp_path: Path, server: Server
) -> None:
    model = listed(tmp_path, {"one": server.put("/1", ONE)})
    inside = Path(model.fetch()["folder"], "one")
    inside.unlink()
    inside.write_bytes(b"x" * len(ONE))
    assert Path(model.make_folder(), "one").read_bytes() == ONE


@not_root
@pytest.mark.parametrize("cache", ["takes-links", "takes-none"])
@pytest.mark.parametrize("way", ["symlink", "hard link"])
def test_a_folder_leads_to_the_file_the_caches_name_leads_to_now(
    tmp_path: Path, server: Server, monkeypatch: pytest.MonkeyPatch, cache: str, way: str
) -> None:
    """The cache's file is a link, or a name, turned from a bad file to a good
    copy of the same size and time: the folder made before led to the bad one."""
    team, files = tmp_path / "team", {"one": server.put("/1", ONE)}
    if way == "hard link":
        if cache == "takes-none":
            pytest.skip("only a symbolic link is made outside the cache")
        monkeypatch.setattr(os, "symlink", refuse)
    model, whole = listed(team, files), place(team, ONE)
    bad, good = team / "bad", team / "good"
    whole.rename(good)
    bad.write_bytes(ONE)

    def turn(to: Path) -> None:
        os.utime(to, ns=(1, 1))
        with contextlib.suppress(FileNotFoundError):
            whole.unlink()
        if way == "symlink":
            subprocess.run(["ln", "-s", str(to), str(whole)], check=True)
        else:
            os.link(to, whole)

    around = shut(team) if cache == "takes-none" else contextlib.nullcontext()
    turn(bad)
    with around:
        model.check()
        inside = Path(model.make_folder(), "one")
        assert inside.samefile(bad)
        if way == "symlink":  # to the cache's name for it, wherever that leads
            assert inside.parent.joinpath(os.readlink(inside)).parent.samefile(team / "files")
    # Bad only now, of the size and the time it had.
    bad.write_bytes(ONE[::-1])
    os.utime(bad, ns=(1, 1))
    turn(good)
    around = shut(team) if cache == "takes-none" else contextlib.nullcontext()
    with around:
        model.check()
        inside = Path(model.make_folder(), "one")
        assert inside.samefile(good) and inside.read_bytes() == ONE


def test_a_copy_is_not_made_again(
    tmp_path: Path, server: Server, monkeypatch: pytest.MonkeyPatch
) -> None:
    """On a disk with no links a copy stands for its file: gigabytes, which the
    next load does not copy again. Its folder says which it has."""
    monkeypatch.setattr(os, "symlink", refuse)
    monkeypatch.setattr(os, "link", refuse)
    model = listed(tmp_path, {"one": server.put("/1", ONE), "in/two": server.put("/2", TWO)})
    folder = Path(model.fetch()["folder"])
    made = [(folder / name).stat().st_ino for name in ("one", "in/two")]
    assert model.make_folder() == str(folder)
    assert [(folder / name).stat().st_ino for name in ("one", "in/two")] == made
    # A copy of a file that was another then is none of this one.
    whole = tmp_path / "files" / sha(ONE)
    os.utime(whole, ns=(1, 1))
    model.check()
    assert (folder / "one").stat().st_ino != made[0]


def test_what_two_models_share_is_fetched_once(tmp_path: Path, server: Server) -> None:
    shared = server.put("/1", ONE)
    small = listed(tmp_path, {"net": server.put("/2", TWO), "vae": shared}, model="small")
    large = listed(tmp_path, {"net": server.put("/3", TWO[1:]), "ext/vae": shared}, model="large")
    small.fetch()
    assert large.look()["missing"] == ["net"]
    said = large.fetch()
    assert (said["filesCached"], said["bytesCached"]) == (1, len(ONE))
    assert [at for at, _ in server.asked] == ["/2", "/1", "/3"]
    # A later version of the list, one file changed: a folder of its own.
    newer = listed(tmp_path, {"net": server.put("/4", TWO[2:]), "ext/vae": shared}, model="large")
    assert newer.fetch()["folder"] != large.folder
    assert [at for at, _ in server.asked][3:] == ["/4"]
    assert large.look()["here"] and small.look()["here"]


# ── The fetch ─────────────────────────────────────────────────────────────


def test_a_fetch(tmp_path: Path, server: Server) -> None:
    model = listed(tmp_path, {"one": server.put("/1", ONE)})
    said = model.fetch()
    assert Path(said["folder"], "one").read_bytes() == ONE
    assert in_files(tmp_path) == [sha(ONE)]
    ((_, headers),) = server.asked
    assert "Range" not in headers and "Authorization" not in headers
    assert headers["User-Agent"] == "wfpy"
    assert headers["Accept-Encoding"] == "identity"  # the file's own bytes
    # Whole, it asks nothing more.
    assert model.fetch()["filesCached"] == 1
    assert len(server.asked) == 1


def test_a_fetch_goes_on_where_one_stopped(
    tmp_path: Path, server: Server, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = listed(tmp_path, {"one": server.put("/1", ONE, stops_after(300_000), ranges)})
    with monkeypatch.context() as patched:
        patched.setattr(lf, "_PAUSES", ())
        with pytest.raises(lf.Refused) as refused:
            model.fetch()
    assert refused.value.code == "download-failed"
    assert "300,000 of its 1,048,576 bytes are kept" in refused.value.message
    assert in_files(tmp_path) == [sha(ONE) + ".wfpy-partial"]
    assert model.look()["bytesLeft"] == len(ONE) - 300_000
    assert not os.path.exists(model.folder)

    said = model.fetch()
    assert server.ranges_asked() == [None, "bytes=300000-"]
    assert (said["received"], said["bytesKept"]) == (len(ONE) - 300_000, 300_000)
    assert (said["checked"], said["restarted"]) == (len(ONE), [])
    assert Path(said["folder"], "one").read_bytes() == ONE
    assert in_files(tmp_path) == [sha(ONE)]


def test_a_connection_that_ends_is_asked_again(tmp_path: Path, server: Server) -> None:
    """More often than a file that does not move is: each brought some."""
    times = len(lf._PAUSES) + 3
    entry = server.put("/1", ONE, *[stops_after(1000)] * times, ranges)
    said = listed(tmp_path, {"one": entry}).fetch()
    assert server.ranges_asked()[1:] == [f"bytes={1000 * n}-" for n in range(1, times + 1)]
    # Every byte came through this process: the hash needs no second read.
    assert (said["received"], said["checked"]) == (len(ONE), 0)


@pytest.mark.parametrize(
    "answer",
    [
        stops_after(0),
        # No ranges, and always cut at one place: bytes arrive, none new.
        lambda handler, body: (handler.head(200), handler.wfile.write(body[:5000])),
        status(500),
        status(503),
        status(429),
        says(206, ONE, Content_Range=f"bytes 7-{len(ONE) - 1}/{len(ONE)}"),
        lambda handler, body: handler.wfile.write(b"what?\r\n\r\n"),
        lambda handler, body: None,
    ],
    ids=["nothing", "cut", "500", "503", "429", "part-not-asked", "no-http", "closed"],
)
def test_a_file_that_does_not_move_is_given_up(
    tmp_path: Path, server: Server, answer: Answer
) -> None:
    model = listed(tmp_path, {"one": server.put("/1", ONE, answer)})
    with pytest.raises(lf.Refused, match="'one' did not arrive whole. 127.0.0.1: ") as refused:
        model.fetch()
    assert refused.value.code == "download-failed"
    assert len(server.asked) == len(lf._PAUSES) + 1
    assert sha(ONE) not in in_files(tmp_path)


def test_a_server_out_of_order_for_a_moment(tmp_path: Path, server: Server) -> None:
    entry = server.put("/1", ONE, status(503), status(500), ranges)
    listed(tmp_path, {"one": entry}).fetch()
    assert len(server.asked) == 3


def test_no_server_at_all(tmp_path: Path) -> None:
    with socket.socket() as taken:
        taken.bind(("127.0.0.1", 0))  # bound and not listening
        url = f"http://127.0.0.1:{taken.getsockname()[1]}/1"
        with pytest.raises(lf.Refused, match="Check the network") as refused:
            listed(tmp_path, {"one": {**GOOD, "url": url}}).fetch()
    assert "kept" not in refused.value.message
    assert in_files(tmp_path) == []


@pytest.mark.parametrize(
    "answer",
    [
        no_ranges,
        # Chunked, so its size is not said.
        lambda handler, body: (
            handler.head(200, Transfer_Encoding="chunked"),
            handler.wfile.write(b"%x\r\n%s\r\n0\r\n\r\n" % (len(body), body)),
        ),
    ],
    ids=["its-size", "chunked"],
)
def test_a_server_that_ignores_a_range_starts_the_file_again(
    tmp_path: Path, server: Server, answer: Answer
) -> None:
    keep(tmp_path, ONE, ONE[:400_000])
    said = listed(tmp_path, {"one": server.put("/1", ONE, answer)}).fetch()
    assert server.ranges_asked() == ["bytes=400000-"]
    assert [again["name"] for again in said["restarted"]] == ["one"]
    assert (said["received"], said["bytesKept"], said["written"]) == (len(ONE), 0, len(ONE))
    assert Path(said["folder"], "one").read_bytes() == ONE


@pytest.mark.parametrize(
    "refusal",
    [
        status(416),
        says(416, Content_Range=f"bytes */{len(ONE)}", Content_Length=0),
        says(206, ONE[5:], Content_Range=f"bytes 5-{len(ONE) - 1}/{len(ONE)}"),
        says(206, ONE, Content_Length=len(ONE)),
    ],
    ids=["416", "416-its-size", "another-part", "no-content-range"],
)
def test_a_range_a_server_does_not_give_starts_the_file_again(
    tmp_path: Path, server: Server, refusal: Answer
) -> None:
    keep(tmp_path, ONE, ONE[:400_000])
    said = listed(tmp_path, {"one": server.put("/1", ONE, refusal, ranges)}).fetch()
    assert server.ranges_asked() == ["bytes=400000-", None]
    assert len(said["restarted"]) == 1
    assert Path(said["folder"], "one").read_bytes() == ONE


def test_wrong_bytes_once(tmp_path: Path, server: Server) -> None:
    said = listed(tmp_path, {"one": server.put("/1", ONE, wrong, ranges)}).fetch()
    assert server.ranges_asked() == [None, None]
    assert [again["name"] for again in said["restarted"]] == ["one"]
    assert Path(said["folder"], "one").read_bytes() == ONE


def test_wrong_bytes_always(tmp_path: Path, server: Server) -> None:
    model = listed(tmp_path, {"one": server.put("/1", ONE, wrong), "two": server.put("/2", TWO)})
    with pytest.raises(lf.Refused, match="not the file the engine lists") as refused:
        model.fetch()
    assert refused.value.code == "download-failed"
    assert sha(b"\0" * len(ONE)) in refused.value.message
    assert len(server.asked) == 2
    assert in_files(tmp_path) == []  # nothing wrong is kept, nothing has a name
    assert not os.path.exists(model.folder)


def test_a_kept_part_that_is_wrong_is_fetched_again(tmp_path: Path, server: Server) -> None:
    keep(tmp_path, ONE, b"z" * 400_000)
    said = listed(tmp_path, {"one": server.put("/1", ONE)}).fetch()
    assert server.ranges_asked() == ["bytes=400000-", None]
    assert Path(said["folder"], "one").read_bytes() == ONE
    assert (said["bytesKept"], said["written"]) == (0, len(ONE))


def test_a_kept_part_longer_than_the_file(tmp_path: Path, server: Server) -> None:
    keep(tmp_path, ONE, ONE + b"z")
    said = listed(tmp_path, {"one": server.put("/1", ONE)}).fetch()
    assert server.ranges_asked() == [None]
    assert "longer" in said["restarted"][0]["why"]
    assert Path(said["folder"], "one").read_bytes() == ONE


@pytest.mark.parametrize("way", [os.symlink, os.link], ids=["symbolic", "hard"])
def test_a_kept_part_that_is_a_link_is_not_written_through(
    tmp_path: Path, server: Server, way: Callable[[Any, Any], None]
) -> None:
    mine = tmp_path / "mine.txt"
    mine.write_text("a text of mine")
    part = keep(tmp_path, ONE, b"")
    model = listed(tmp_path, {"one": server.put("/1", ONE)})
    part.unlink()
    way(mine, part)
    assert model.look()["bytesKept"] == 0
    said = model.fetch()
    assert server.ranges_asked() == [None]
    assert said["restarted"][0]["why"].startswith("the part kept is a link to another file")
    assert Path(said["folder"], "one").read_bytes() == ONE
    way(mine, part)
    assert model.discard() == {"partialsKept": 0, "bytesKept": 0}
    assert not os.path.lexists(part) and mine.read_text() == "a text of mine"


def test_a_lock_that_is_a_link_is_not_written_through(tmp_path: Path, server: Server) -> None:
    mine = tmp_path / "mine.txt"
    mine.write_text("a text of mine")
    whole = place(tmp_path, ONE)
    os.symlink(mine, f"{whole}.lock")
    listed(tmp_path, {"one": server.put("/1", ONE)}).check()
    assert mine.read_text() == "a text of mine"


def test_a_kept_part_that_is_all_of_it_asks_nothing(tmp_path: Path, server: Server) -> None:
    keep(tmp_path, ONE, ONE)
    said = listed(tmp_path, {"one": server.put("/1", ONE)}).fetch()
    assert server.asked == []
    assert said["checked"] == len(ONE)
    assert in_files(tmp_path) == [sha(ONE)]


def chunked(body: bytes, kind: str) -> Answer:
    sent = b"%x\r\n%s\r\n0\r\n\r\n" % (len(body), body)
    return says(200, sent, Transfer_Encoding="chunked", Content_Type=kind)


PAGE = b"<html>Log in</html>"
HTML = "text/html; charset=utf-8"


@pytest.mark.parametrize("kept", [True, False])
@pytest.mark.parametrize(
    "answer",
    [
        says(200, PAGE, Content_Type=HTML, Content_Length=len(PAGE)),
        chunked(PAGE, HTML),
        chunked(PAGE * 100_000, HTML),
        says(200, PAGE, Content_Type=HTML),
        says(200, b"\n<!DOCTYPE html>", Content_Length=16),
        says(200, PAGE),
        says(200, b"10\r\n" + PAGE, Transfer_Encoding="chunked"),
    ],
    ids=["its-size", "chunked", "longer", "to-its-end", "its-size-no-type", "no-type", "cut"],
)
def test_a_page_in_place_of_the_file_is_said_and_costs_nothing(
    tmp_path: Path, server: Server, answer: Answer, kept: bool
) -> None:
    """A login page, or a licence to accept: sent with status 200."""
    part = keep(tmp_path, ONE, ONE[:400_000] if kept else b"")
    entry = server.put("/1", ONE, answer)
    model = listed(tmp_path, {"one": entry})
    with pytest.raises(lf.Refused) as refused:
        model.fetch()
    had = " What had arrived of it before is kept (400,000 bytes)." if kept else ""
    assert refused.value.message == (
        "127.0.0.1 sent a web page in place of 'one'. It may want you to sign in or to accept a "
        f"licence first.{had} Open this address in a browser to see what it asks, then download "
        f"the model again: {entry['url']}"
    )
    assert len(server.asked) == 2
    assert in_files(tmp_path) == ([part.name] if kept else [])
    assert not kept or part.read_bytes() == ONE[:400_000]
    server.answers["/1"] = [ranges]
    model.fetch()
    assert server.ranges_asked()[2:] == ["bytes=400000-" if kept else None]


@pytest.mark.parametrize(
    ("answer", "said", "asked"),
    [
        (chunked(b"{}", "application/json"), "127.0.0.1 sent 2 bytes that are not it", 2),
        (chunked(ONE[::-1], "x/y"), "127.0.0.1 sent 1,048,576 bytes that are not it", 2),
        (says(200, ONE[:9]), "the connection ended early. 400,000 of its", 1 + len(lf._PAUSES)),
        (says(200, b"9\r\n123", Transfer_Encoding="chunked"), "did not arrive whole", 5),
    ],
    ids=["another", "of-its-size", "cut", "cut-chunk"],
)
def test_an_answer_of_no_length_does_not_cost_what_is_kept(
    tmp_path: Path, server: Server, answer: Answer, said: str, asked: int
) -> None:
    part = keep(tmp_path, ONE, ONE[:400_000])
    model, states = listed(tmp_path, {"one": server.put("/1", ONE, answer)}), []
    with pytest.raises(lf.Refused) as refused:
        model.fetch(progress=states.append)
    assert said in refused.value.message and "kept" in refused.value.message
    assert len(server.asked) == asked
    assert in_files(tmp_path) == [part.name] and part.read_bytes() == ONE[:400_000]
    assert model.look()["bytesKept"] == 400_000
    assert all(state["bytesDone"] <= len(ONE) for state in states)
    # Nor a figure: a server that then gives the rest is gone on with.
    server.answers["/1"] = [answer, ranges]
    last = model.fetch()
    assert (last["bytesKept"], last["written"]) == (400_000, len(ONE) - 400_000)


@pytest.mark.parametrize(
    "answer",
    [
        says(200, b"another file of it.", Content_Length=19),
        says(416, Content_Range="bytes */19", Content_Length=0),
        says(206, b"x", Content_Range="bytes 400000-400000/400001", Content_Length=1),
    ],
    ids=["200", "416", "206"],
)
def test_a_file_of_another_size_does_not_cost_what_is_kept(
    tmp_path: Path, server: Server, answer: Answer
) -> None:
    part = keep(tmp_path, ONE, ONE[:400_000])
    entry = server.put("/1", ONE, answer)
    model = listed(tmp_path, {"one": entry})
    with pytest.raises(lf.Refused, match="the listed one has 1,048,576"):
        model.fetch()
    assert len(server.asked) == 2
    assert part.read_bytes() == ONE[:400_000]
    server.answers["/1"] = [ranges]
    model.fetch()
    assert server.ranges_asked()[2:] == ["bytes=400000-"]


@pytest.mark.parametrize("code", [404, 410])
def test_a_file_that_is_gone(tmp_path: Path, server: Server, code: int) -> None:
    model = listed(tmp_path, {"one": server.put("/1", ONE, status(code))})
    with pytest.raises(lf.Refused, match="has no 'one' at the address") as refused:
        model.fetch()
    assert refused.value.code == "download-failed"
    assert len(server.asked) == 1
    assert in_files(tmp_path) == []


@pytest.mark.parametrize("code", [401, 403])
def test_a_file_not_given_to_everybody(tmp_path: Path, server: Server, code: int) -> None:
    model = listed(tmp_path, {"one": server.put("/1", ONE, status(code))})
    with pytest.raises(lf.Refused, match="no token was sent") as refused:
        model.fetch()
    assert refused.value.code == "no-access"
    with pytest.raises(lf.Refused, match="did not accept the token") as refused:
        model.fetch(token=SECRET, token_origin=server.url())
    assert SECRET not in refused.value.message
    with pytest.raises(lf.Refused, match="The token is for hub.test, so") as refused:
        model.fetch(token=SECRET, token_origin="https://hub.test")
    assert refused.value.code == "no-access"
    assert server.tokens() == [None, f"Bearer {SECRET}", None]


# ── The token and the redirects ───────────────────────────────────────────


def test_the_token_goes_to_one_server_of_a_list(
    tmp_path: Path, new_server: Callable[[], Server]
) -> None:
    hub, other = new_server(), new_server()  # they differ in their port alone
    files = {"one": hub.put("/1", ONE), "two": other.put("/2", TWO), "3": hub.put("/3", b"3")}
    listed(tmp_path, files).fetch(token=SECRET, token_origin=hub.url())
    assert hub.tokens() == [f"Bearer {SECRET}"] * 2
    assert other.tokens() == [None]
    assert SECRET not in str(other.asked)


@pytest.mark.parametrize("origin", [None, ""])
def test_a_token_with_no_server_is_refused(
    tmp_path: Path, server: Server, origin: str | None
) -> None:
    model = listed(tmp_path, {"one": server.put("/1", ONE)})
    with pytest.raises(lf.Refused, match="not the server it is for") as refused:
        model.fetch(token=SECRET, token_origin=origin)
    assert SECRET not in refused.value.message
    assert server.asked == []
    model.fetch(token_origin=server.url())  # a server with no token asks for nothing
    assert server.tokens() == [None]


@pytest.mark.parametrize(
    "origin",
    ["hub.test", "http://hub.test", "https://hub.test/org/model", "https://hub.test?x", "https://"],
)
def test_the_server_of_a_token_is_a_server(tmp_path: Path, server: Server, origin: str) -> None:
    with pytest.raises(lf.Refused, match="token is for"):
        listed(tmp_path, {"one": server.put("/1", ONE)}).fetch(token=SECRET, token_origin=origin)
    assert server.asked == []


def test_an_origin_is_read_as_an_address_is() -> None:
    at = lf._origin(lf._address("https://hub.test/a/one", "it"))
    for origin, same in [
        ("https://Hub.Test:443/", True),
        ("https://hub.test:8443", False),
        ("https://www.hub.test", False),
        ("https://hub.test.", False),
    ]:
        token = lf._token_for(SECRET, origin)
        assert token is not None and (token.origin == at) is same, origin


def test_the_token_goes_to_the_listed_origin(tmp_path: Path, server: Server) -> None:
    entry = server.put("/1", ONE, redirect("/2", 307))
    server.put("/2", ONE)
    listed(tmp_path, {"one": entry}).fetch(token=f" {SECRET}\n", token_origin=server.url())
    assert [at for at, _ in server.asked] == ["/1", "/2"]
    assert server.tokens() == [f"Bearer {SECRET}"] * 2


@pytest.mark.parametrize("code", [301, 302, 303, 307, 308])
def test_the_token_goes_no_further_than_a_redirect_to_another_origin(
    tmp_path: Path, new_server: Callable[[], Server], code: int
) -> None:
    first, other = new_server(), new_server()
    entry = first.put("/1", ONE, redirect(other.url("/2"), code))
    other.put("/2", ONE)
    keep(tmp_path, ONE, ONE[:1000])
    listed(tmp_path, {"one": entry}).fetch(token=SECRET, token_origin=first.url())
    assert first.tokens() == [f"Bearer {SECRET}"]
    assert other.tokens() == [None]
    assert SECRET not in str(other.asked)
    assert other.ranges_asked() == ["bytes=1000-"]  # what is asked goes along


def test_the_token_does_not_come_back_with_a_redirect_back(
    tmp_path: Path, new_server: Callable[[], Server]
) -> None:
    first, other = new_server(), new_server()
    entry = first.put("/1", ONE, redirect(other.url("/2")))
    other.put("/2", b"", redirect(first.url("/3")))
    first.put("/3", ONE)
    listed(tmp_path, {"one": entry}).fetch(token=SECRET, token_origin=first.url())
    assert first.tokens() == [f"Bearer {SECRET}", None]
    assert other.tokens() == [None]


def test_the_token_is_not_added_where_a_redirect_comes_to_its_server(
    tmp_path: Path, new_server: Callable[[], Server]
) -> None:
    hub, other = new_server(), new_server()
    entry = other.put("/1", ONE, redirect(hub.url("/2")))
    hub.put("/2", ONE)
    listed(tmp_path, {"one": entry}).fetch(token=SECRET, token_origin=hub.url())
    assert other.tokens() == hub.tokens() == [None]


def test_the_token_is_each_files_own_again(
    tmp_path: Path, new_server: Callable[[], Server]
) -> None:
    """A redirect of one request does not take it from the next one."""
    first, other = new_server(), new_server()
    other.put("/2", ONE, stops_after(1000), ranges)
    entry = first.put("/1", ONE, redirect(other.url("/2")))
    listed(tmp_path, {"one": entry}).fetch(token=SECRET, token_origin=first.url())
    assert first.tokens() == [f"Bearer {SECRET}"] * 2
    assert other.tokens() == [None, None]


@pytest.mark.parametrize("token", ["hf_abc\r\nX: y", "hf_a b", "hf_é"])
def test_a_token_that_cannot_be_sent_is_not_said(
    tmp_path: Path, server: Server, token: str
) -> None:
    with pytest.raises(lf.Refused, match="token") as refused:
        listed(tmp_path, {"one": server.put("/1", ONE)}).fetch(
            token=token, token_origin=server.url()
        )
    assert "hf_" not in refused.value.message
    assert server.asked == []


@pytest.mark.parametrize("code", [401, 403])
def test_a_refusal_where_a_redirect_leads(
    tmp_path: Path, new_server: Callable[[], Server], code: int
) -> None:
    first, other = new_server(), new_server()
    entry = first.put("/1", ONE, redirect(other.url("/2?signature=S3CRET")))
    other.put("/2?signature=S3CRET", b"", status(code))
    with pytest.raises(lf.Refused, match="the listed address only") as refused:
        listed(tmp_path, {"one": entry}).fetch(token=SECRET, token_origin=first.url())
    assert "S3CRET" not in refused.value.message


@pytest.mark.parametrize(
    "where", ["http://files.test/x", "ftp://files.test/x", "file:///etc/passwd", "http://[/x"]
)
def test_a_redirect_to_an_address_wfpy_does_not_ask(
    tmp_path: Path, server: Server, where: str
) -> None:
    with pytest.raises(lf.Refused, match="the new address") as refused:
        listed(tmp_path, {"one": server.put("/1", ONE, redirect(where))}).fetch()
    assert refused.value.code == "download-failed"
    assert len(server.asked) == 1


def test_a_redirect_from_https_stays_on_https() -> None:
    file = lf._File("one", GOOD["url"], 3, GOOD["sha256"])
    at = lf._address("https://files.test/a/one", "it")
    assert lf._redirected(at, "../b é", file).geturl() == "https://files.test/b%20%E9"
    assert lf._redirected(at, "https://cdn.test/x", file).hostname == "cdn.test"
    with pytest.raises(lf.Refused, match="https"):
        lf._redirected(at, "http://127.0.0.1:8000/x", file)


def test_redirects_have_an_end(tmp_path: Path, server: Server) -> None:
    with pytest.raises(lf.Refused, match="leads only to others"):
        listed(tmp_path, {"one": server.put("/1", ONE, redirect("/1"))}).fetch()
    assert len(server.asked) == lf._REDIRECTS + 1


# ── Waits ─────────────────────────────────────────────────────────────────


def test_a_server_that_stalls_is_left(tmp_path: Path, server: Server) -> None:
    model = listed(tmp_path, {"one": server.put("/1", ONE, stalls_after(1000), stalls_after(0))})
    with pytest.raises(lf.Refused, match="nothing arrived for 0.3 s"):
        model.fetch(read_s=0.3)
    assert server.ranges_asked()[:2] == [None, "bytes=1000-"]
    assert len(server.asked) == len(lf._PAUSES) + 1
    assert model.look()["bytesKept"] == 1000


def test_a_head_sent_a_byte_at_a_time_is_bounded(
    tmp_path: Path, server: Server, monkeypatch: pytest.MonkeyPatch
) -> None:
    def drips(handler: Handler, body: bytes) -> None:
        handler.wfile.write(b"HTTP/1.1 200 OK\r\nX: ")
        while not handler.server.release.wait(0.02):
            handler.wfile.write(b"x")

    monkeypatch.setattr(lf, "_PAUSES", ())
    model = listed(tmp_path, {"one": server.put("/1", ONE, drips)})
    with pytest.raises(lf.Refused, match="did not arrive"):
        model.fetch(read_s=0.5)
    assert not server.release.is_set()


class Watched:
    """A fetch's socket. ``waits`` is set by a read that found nothing though
    it began after the server had sent all it will (``sent``): the fetch is
    then inside a wait, whatever the speed of either."""

    def __init__(
        self, sock: socket.socket, sent: Callable[[], bool], waits: threading.Event
    ) -> None:
        self.settimeout = sock.settimeout
        self._sock, self._sent, self._waits = sock, sent, waits

    def recv_into(self, buffer: Any) -> int:
        assert not self._waits.is_set(), "it read again after the cancel"
        sent = self._sent()
        try:
            return self._sock.recv_into(buffer)
        except TimeoutError:
            if sent:
                self._waits.set()
            raise


@pytest.mark.parametrize("count", [None, 0, 300_000], ids=["head", "first-byte", "later"])
def test_a_cancel_while_nothing_arrives(
    tmp_path: Path, server: Server, monkeypatch: pytest.MonkeyPatch, count: int | None
) -> None:
    """The cancel is set inside the wait and nowhere before it: a look at it
    between two pieces would hide a wait that has none."""
    holds = says_nothing if count is None else stalls_after(count)
    model = listed(tmp_path, {"one": server.put("/1", ONE, holds, ranges)})
    part = tmp_path / "files" / (sha(ONE) + ".wfpy-partial")
    waits, wire = threading.Event(), lf._Wire

    def sent() -> bool:
        return server.stalled.is_set() and lf._size(str(part)) == (count or 0)

    monkeypatch.setattr(lf, "_Wire", lambda sock, *given: wire(Watched(sock, sent, waits), *given))
    with pytest.raises(lf.Cancelled):
        model.fetch(cancelled=waits.is_set, read_s=2 * DEADLINE_S)
    assert not server.release.is_set()
    # What arrived, and nothing else: no lock, no empty file.
    assert in_files(tmp_path) == ([part.name] if count else [])
    assert not count or part.read_bytes() == ONE[:count]
    assert not os.path.exists(model.folder)
    waits.clear()
    model.fetch()
    assert server.ranges_asked() == [None, f"bytes={count}-" if count else None]


class Lookup:
    """The system's lookup of ``localhost``, which answers once the test lets
    it."""

    def __init__(self, real: Callable[..., Any]) -> None:
        self.real = real
        self.asked = 0
        self.answers = threading.Event()
        self.found: list[Any] = []

    def __call__(self, host: str, *given: Any, **named: Any) -> Any:
        if host != "localhost":
            return self.real(host, *given, **named)
        self.asked += 1
        assert self.answers.wait(DEADLINE_S), "nobody let it answer"
        return self.found or self.real("127.0.0.1", *given, **named)


@pytest.fixture
def lookup(monkeypatch: pytest.MonkeyPatch) -> Iterator[Lookup]:
    it = Lookup(socket.getaddrinfo)
    monkeypatch.setattr(socket, "getaddrinfo", it)
    yield it
    it.answers.set()


def by_name(entry: dict[str, Any]) -> dict[str, Any]:
    return {**entry, "url": entry["url"].replace("127.0.0.1", "localhost")}


def test_a_name_nobody_answers_for(
    tmp_path: Path, server: Server, lookup: Lookup, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(lf, "_PAUSES", ())
    model = listed(tmp_path, {"one": by_name(server.put("/1", ONE))})
    with pytest.raises(lf.Refused, match="did not say within 0.2 s where localhost is") as refused:
        model.fetch(connect_s=0.2)
    assert refused.value.code == "download-failed"
    with pytest.raises(lf.Cancelled):  # set by the lookup itself, the second one
        model.fetch(cancelled=lambda: lookup.asked == 2, connect_s=DEADLINE_S)
    assert server.asked == []
    assert in_files(tmp_path) == []


def test_a_name_answered_late_is_asked_once(
    tmp_path: Path, server: Server, lookup: Lookup, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A try past its bound leaves the lookup, and the next waits for it."""
    monkeypatch.setattr(lf, "_PAUSES", (0.0,) * 100)
    tries = 0
    ask = lf._Net.ask

    def counted(*given: Any) -> None:
        nonlocal tries
        tries += 1
        if tries == 3:
            lookup.answers.set()
        ask(*given)

    monkeypatch.setattr(lf._Net, "ask", counted)
    files = {"one": by_name(server.put("/1", ONE)), "two": by_name(server.put("/2", TWO))}
    listed(tmp_path, files).fetch(connect_s=0.05)
    assert tries >= 4
    assert lookup.asked == 2  # one a file: an answer is not kept for the next
    assert len(server.asked) == 2


def test_each_address_of_a_name_is_tried(tmp_path: Path, server: Server, lookup: Lookup) -> None:
    lookup.answers.set()
    entry = by_name(server.put("/1", ONE))
    with socket.socket() as taken:
        taken.bind(("127.0.0.1", 0))  # bound and not listening
        lookup.found = [
            (socket.AF_INET, socket.SOCK_STREAM, 0, "", at)
            for at in (taken.getsockname(), server.server_address)
        ]
        listed(tmp_path, {"one": entry}).fetch()
    assert lookup.asked == len(server.asked) == 1
    assert server.asked[0][1]["Host"] == f"localhost:{server.server_address[1]}"


def test_a_cancel_between_two_tries_and_in_the_check(tmp_path: Path, server: Server) -> None:
    model = listed(tmp_path, {"one": server.put("/1", ONE, status(503))})
    with pytest.raises(lf.Cancelled):
        model.fetch(cancelled=lambda: len(server.asked) == 2)
    assert len(server.asked) == 2

    part = keep(tmp_path, ONE, ONE)
    with pytest.raises(lf.Cancelled):
        model.fetch(cancelled=lambda: True)
    assert part.read_bytes() == ONE


# ── How far it is ─────────────────────────────────────────────────────────


def test_a_fetch_says_how_far_it_is(
    tmp_path: Path, server: Server, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(lf, "_SAY_S", 0.0)
    keep(tmp_path, ONE, ONE[:400_000])
    place(tmp_path, TWO)
    files = {"one": server.put("/1", ONE), "two": server.put("/2", TWO)}
    listed(tmp_path, files).check()
    said: list[dict[str, Any]] = []
    last = listed(tmp_path, files).fetch(progress=said.append)
    first = said[0]
    assert (first["filesTotal"], first["filesCached"], first["filesDone"]) == (2, 1, 1)
    assert (first["bytesKept"], first["written"], first["partialsKept"]) == (400_000, 0, 1)
    assert first["largestLeft"] == {"name": "one", "bytes": len(ONE)}
    assert said[1]["file"]["name"] == "one"
    assert 400_000 < said[1]["file"]["bytesDone"] == said[1]["inFlight"]

    # The host's own reading of a download process's line, field for field.
    read = [_model_host._progress_fields(state, None) for state in said]
    done = [event["bytesDone"] for event in read]
    assert done == sorted(done) and done[0] == len(TWO) + 400_000
    assert done == [state["bytesDone"] for state in said]
    assert (read[-1]["bytesDone"], read[-1]["percent"]) == (len(ONE) + len(TWO), 100.0)
    assert (read[-1]["filesDone"], read[-1]["bytesReceived"]) == (2, len(ONE) - 400_000)
    assert _model_host._downloaded_fields(last, 1.0)["bytesDone"] == len(ONE) + len(TWO)

    # No byte arrives during the check, and a figure moves all the same.
    checks = [event["checking"] for event in read if event["checking"]]
    assert checks and checks[-1] == {"name": "one", "bytes": len(ONE), "bytesChecked": len(ONE)}
    assert last["checking"] is None and last["file"] is None


def test_a_long_check_moves_a_figure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(lf, "_SAY_S", 0.0)
    monkeypatch.setattr(lf, "_BLOCK", 4096)
    keep(tmp_path, ONE, ONE)
    said: list[dict[str, Any]] = []
    listed(tmp_path, {"one": {**GOOD, "bytes": len(ONE), "sha256": sha(ONE)}}).fetch(
        progress=said.append
    )
    checked = [state["checked"] for state in said if state["checking"]]
    assert checked == list(range(4096, len(ONE) + 1, 4096))


# ── The disk ──────────────────────────────────────────────────────────────


def test_a_disk_that_takes_a_part_of_each_write_is_gone_on_with(
    tmp_path: Path, server: Server, monkeypatch: pytest.MonkeyPatch
) -> None:
    """As one that fills does, before it refuses."""

    class Short(io.FileIO):
        def write(self, block: Any) -> int:
            return super().write(memoryview(block)[:1000])

    def opened(path: str, mode: str = "r", **given: Any) -> Any:
        if mode == "ab":
            return Short(path, mode, opener=given["opener"])
        return open(path, mode, **given)

    monkeypatch.setattr(lf, "open", opened, raising=False)
    folder = listed(tmp_path, {"one": server.put("/1", ONE)}).fetch()["folder"]
    assert Path(folder, "one").read_bytes() == ONE
    assert server.ranges_asked() == [None]


def test_a_disk_too_small_is_said_before_the_first_byte(
    tmp_path: Path, server: Server, monkeypatch: pytest.MonkeyPatch
) -> None:
    keep(tmp_path, ONE, ONE[:1000])
    model = listed(tmp_path, {"one": server.put("/1", ONE)})
    usage = shutil.disk_usage(tmp_path)
    left = len(ONE) - 1000
    monkeypatch.setattr(shutil, "disk_usage", lambda path: usage._replace(free=left - 1))
    with pytest.raises(lf.Refused, match="disk is too full"):
        model.fetch()
    assert server.asked == []
    monkeypatch.setattr(shutil, "disk_usage", lambda path: usage._replace(free=left))
    model.fetch()


def test_an_error_of_the_disk_is_not_the_networks(
    tmp_path: Path, server: Server, monkeypatch: pytest.MonkeyPatch
) -> None:
    def full(self: Any, block: bytes) -> None:
        with lf._disk(self.path):
            raise OSError(errno.ENOSPC, "No space left on device")

    model = listed(tmp_path, {"one": server.put("/1", ONE)})
    monkeypatch.setattr(lf._Partial, "add", full)
    with pytest.raises(lf.Refused, match="could not be written or read: No space left"):
        model.fetch()
    assert len(server.asked) == 1  # asking again would not help
    (tmp_path / "taken").write_text("a file")
    with pytest.raises(
        lf.Refused, match=r"\(a file has that name\) is not there .* Detail: Not a directory"
    ):
        listed(tmp_path / "taken", {"one": server.put("/1", ONE)}).fetch()


class Saves:
    """``os.fsync``, which ends once the test lets it: ``sizes`` holds the
    size of the file at each."""

    def __init__(self, real: Callable[[int], None]) -> None:
        self.real = real
        self.sizes: list[int] = []
        self.ends = threading.Event()

    def __call__(self, fd: int) -> None:
        self.sizes.append(os.fstat(fd).st_size)
        assert self.ends.wait(DEADLINE_S), "nobody let it end"
        self.real(fd)


@pytest.fixture
def saves(monkeypatch: pytest.MonkeyPatch) -> Iterator[Saves]:
    it = Saves(os.fsync)
    monkeypatch.setattr(os, "fsync", it)
    yield it
    it.ends.set()


def test_a_disk_that_takes_its_time_is_said(
    tmp_path: Path, server: Server, saves: Saves, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(lf, "_SAY_S", 0.0)
    whole = tmp_path / "files" / sha(ONE)
    lock = f"{whole}.lock"
    said: list[dict[str, Any]] = []

    def progress(state: dict[str, Any]) -> None:
        if state["saving"]:
            assert not whole.exists()
            if not said:
                os.utime(lock, (1, 1))
            said.append(state)
            if lf._mtime(lock) > 1:  # a process that waits for this one sees it at work
                saves.ends.set()

    last = listed(tmp_path, {"one": server.put("/1", ONE)}).fetch(progress=progress)
    assert len(said) >= 2
    assert (said[0]["saving"], said[0]["bytesDone"], said[0]["filesDone"]) == ("one", len(ONE), 0)
    assert last["saving"] is None and last["filesDone"] == 1
    assert whole.read_bytes() == ONE


def test_a_cancel_while_the_disk_writes(tmp_path: Path, server: Server, saves: Saves) -> None:
    model = listed(tmp_path, {"one": server.put("/1", ONE)})
    with pytest.raises(lf.Cancelled):
        model.fetch(cancelled=lambda: bool(saves.sizes))
    assert not saves.ends.is_set()
    assert in_files(tmp_path) == [sha(ONE) + ".wfpy-partial"]
    saves.ends.set()
    said = model.fetch()
    assert Path(said["folder"], "one").read_bytes() == ONE
    assert len(server.asked) == 1


def test_a_file_is_saved_as_it_comes(
    tmp_path: Path, server: Server, saves: Saves, monkeypatch: pytest.MonkeyPatch
) -> None:
    """What the disk has left to write at the end is little."""
    monkeypatch.setattr(lf, "_SYNC", 300_000)
    monkeypatch.setattr(lf, "_BLOCK", 50_000)
    saves.ends.set()
    said = listed(tmp_path, {"one": server.put("/1", ONE)}).fetch()
    assert Path(said["folder"], "one").read_bytes() == ONE
    assert saves.sizes[-1] == len(ONE)
    shares = [size - before for before, size in zip([0, *saves.sizes], saves.sizes, strict=False)]
    assert len(shares) == 4 and max(shares) < 350_000
    assert len(server.asked) == 1


def test_a_disk_that_fails_at_the_end_gives_no_file(
    tmp_path: Path, server: Server, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(fd: int) -> None:
        raise OSError(errno.EIO, "Input/output error")

    monkeypatch.setattr(os, "fsync", broken)
    with pytest.raises(lf.Refused, match="could not be written or read: Input/output error"):
        listed(tmp_path, {"one": server.put("/1", ONE)}).fetch()
    assert in_files(tmp_path) == [sha(ONE) + ".wfpy-partial"]
    assert len(server.asked) == 1


# ── Discard ───────────────────────────────────────────────────────────────


def test_a_discard_removes_what_stopped_downloads_kept(tmp_path: Path, server: Server) -> None:
    shared = server.put("/1", ONE)
    other = listed(tmp_path, {"vae": shared}, model="other")
    other.fetch()
    model = listed(tmp_path, {"vae": shared, "net": server.put("/2", TWO)})
    assert model.discard() == {"partialsKept": 0, "bytesKept": 0}
    keep(tmp_path, TWO, TWO[:777])
    apart = keep(tmp_path, b"of no list", b"of")
    assert model.discard() == {"partialsKept": 1, "bytesKept": 777}
    assert in_files(tmp_path) == sorted([sha(ONE), apart.name])
    assert other.look()["here"]
    assert listed(tmp_path / "none", {"vae": shared}).discard()["partialsKept"] == 0


def test_a_discard_during_a_fetch_removes_nothing(tmp_path: Path, server: Server) -> None:
    files = {"one": server.put("/1", ONE), "two": server.put("/2", TWO)}
    parts = [keep(tmp_path, ONE, ONE[:10]), keep(tmp_path, TWO, TWO[:10])]
    held = lf._Lock(str(tmp_path / "files" / sha(TWO)) + ".lock")
    assert held.take() is True
    model = listed(tmp_path, files)
    with pytest.raises(lf.Refused, match="fetching 'two' now") as refused:
        model.discard()
    assert refused.value.code == "in-flight"
    assert all(part.exists() for part in parts)
    held.release()
    assert model.discard() == {"partialsKept": 2, "bytesKept": 20}
    assert in_files(tmp_path) == []


# ── Two processes at once ─────────────────────────────────────────────────

#: A download process as the host will have one: this module loaded by its
#: path under ``-I``, a line for each thing said.
CHILD = """
import importlib.util, json, sys
where, request = sys.argv[1], json.loads(sys.argv[2])
spec = importlib.util.spec_from_file_location("wfpy_listed_files", where)
lf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lf)
lf._SAY_S = 0.0
say = lambda line: print(json.dumps(line), flush=True)
model = lf.Listed("e", "m", request["files"], request["cache"])
try:
    said = model.fetch(progress=lambda state: say({"progress": state}), **request["with"])
    say({"ok": True, "folder": said["folder"], "wfpy": "wfpy" in sys.modules})
except lf.Refused as exc:
    say({"ok": False, "code": exc.code, "message": exc.message})
"""


class Child:
    def __init__(self, cache: Path, files: dict[str, Any], **given: Any) -> None:
        request = {"cache": str(cache), "files": files, "with": given}
        self.process = subprocess.Popen(
            [sys.executable, "-I", "-c", CHILD, lf.__file__, json.dumps(request)],
            stdout=subprocess.PIPE,
            text=True,
        )
        self.said: list[dict[str, Any]] = []
        self._reader = threading.Thread(target=self._read, daemon=True)
        self._reader.start()

    def _read(self) -> None:
        assert self.process.stdout is not None
        for line in self.process.stdout:
            self.said.append(json.loads(line))

    def states(self) -> list[dict[str, Any]]:
        return [line["progress"] for line in list(self.said) if "progress" in line]

    def end(self) -> dict[str, Any]:
        self.process.wait(DEADLINE_S)
        self._reader.join(DEADLINE_S)
        return self.said[-1]

    def kill(self) -> None:
        self.process.kill()
        self.process.wait(DEADLINE_S)
        self._reader.join(DEADLINE_S)
        assert self.process.stdout is not None
        self.process.stdout.close()


@pytest.fixture
def child() -> Iterator[Callable[..., Child]]:
    children: list[Child] = []

    def start(*args: Any, **kwargs: Any) -> Child:
        children.append(Child(*args, **kwargs))
        return children[-1]

    yield start
    for one in children:
        one.kill()


def test_two_fetches_at_once(tmp_path: Path, server: Server, child: Callable[..., Child]) -> None:
    files = {"one": server.put("/1", ONE, stalls_after(300_000)), "two": server.put("/2", TWO)}
    first = child(tmp_path, files)
    assert server.stalled.wait(DEADLINE_S)
    second = child(tmp_path, files)
    until(lambda: any(state["waiting"] == "one" for state in second.states()))
    server.release.set()
    ends = [first.end(), second.end()]
    assert [end["ok"] for end in ends] == [True, True], ends
    assert not any(end["wfpy"] for end in ends)
    assert Path(ends[0]["folder"], "one").read_bytes() == ONE
    # Each file asked for once, whichever process asked.
    assert sorted(at for at, _ in server.asked) == ["/1", "/2"]
    assert in_files(tmp_path) == sorted([sha(ONE), sha(TWO)])
    assert os.listdir(tmp_path / "e") == [Path(ends[0]["folder"]).name]
    last = second.states()[-1]
    assert last["bytesCached"] + last["bytesKept"] + last["written"] == len(ONE) + len(TWO)


def test_a_fetch_that_does_not_move_is_not_waited_for(
    tmp_path: Path, server: Server, child: Callable[..., Child]
) -> None:
    files = {"one": server.put("/1", ONE, stalls_after(300_000))}
    first = child(tmp_path, files)
    until(lambda: any(state["inFlight"] == 300_000 for state in first.states()))
    with pytest.raises(lf.Refused, match="Another wfpy is fetching 'one' now") as refused:
        listed(tmp_path, files).fetch(wait_s=0.3)
    assert refused.value.code == "in-flight"
    with pytest.raises(lf.Refused, match="fetching 'one'"):
        listed(tmp_path, files).discard()
    server.release.set()
    assert first.end()["ok"]
    assert len(server.asked) == 1


def test_a_fetch_that_moves_is_waited_for(
    tmp_path: Path, server: Server, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Past the bound: it is counted from the last sign of the other."""
    monkeypatch.setattr(lf, "_SAY_S", 0.0)
    entry = server.put("/1", ONE)
    part = keep(tmp_path, ONE, ONE[:1])
    held = lf._Lock(str(tmp_path / "files" / sha(ONE)) + ".lock")
    assert held.take() is True
    began, waits = time.monotonic(), 0

    def progress(state: dict[str, Any]) -> None:
        nonlocal waits
        if state["waiting"] and held._fd is not None:
            waits += 1
            if time.monotonic() - began > 2.0:
                held.release()
            elif waits % 2:
                part.write_bytes(ONE[: waits + 1])
            else:
                held._beat = 0.0
                held.beat()

    said = listed(tmp_path, {"one": entry}).fetch(progress=progress, wait_s=1.0)
    assert waits > 2 and time.monotonic() - began > 2.0
    assert server.ranges_asked() == [f"bytes={said['bytesKept']}-"]
    assert Path(said["folder"], "one").read_bytes() == ONE


@pytest.mark.parametrize("found", ["placed", "kept part"])
def test_a_wait_for_one_that_checks_moves_with_its_read(
    tmp_path: Path, server: Server, monkeypatch: pytest.MonkeyPatch, found: str
) -> None:
    """The other one reads a file placed by hand, or the part it went on from,
    for its hash. What it has read is this one's figure too, and nothing is
    read twice."""
    monkeypatch.setattr(lf, "_SAY_S", 0.0)
    monkeypatch.setattr(lf, "_POLL_S", 0.0)
    read, states = reads(monkeypatch), []
    model = listed(tmp_path, {"one": server.put("/1", ONE)})
    whole = place(tmp_path, ONE)
    if found == "kept part":
        whole.rename(f"{whole}.wfpy-partial")
    held = lf._Lock(f"{whole}.lock")
    assert held.take()
    steps = [0, 300_000, 700_000, 900_000]  # it says how far it is once a second

    def progress(state: dict[str, Any]) -> None:
        states.append(state)
        if not state["waiting"] or held._fd is None:
            return
        assert len(states) < 1000, "its figures do not move"
        if state["checked"] in steps[:-1] and state["checking"]:
            held._beat = 0.0
            held.beat(steps[steps.index(state["checked"]) + 1])
        elif not state["checking"]:
            held.beat(0)
        else:
            if found == "kept part":
                os.rename(f"{whole}.wfpy-partial", whole)
            seen = lf._seen(str(whole))
            assert seen is not None
            model._note(model._once[0], seen, sha(ONE))
            held.release()

    last = model.fetch(progress=progress)
    waited = [state for state in states if state["waiting"]]
    assert [state["checking"] for state in waited][1:] == [
        {"name": "one", "bytes": len(ONE), "bytesChecked": done} for done in steps
    ]
    assert [state["checked"] for state in waited] == [0, *steps]
    if found == "placed":
        assert [state["bytesDone"] for state in waited] == [0, *steps]
    read_in_all = len(ONE) if found == "placed" else steps[-1]
    assert (last["filesDone"], last["checked"], last["checking"]) == (1, read_in_all, None)
    assert last["waiting"] is None and last["bytesDone"] == len(ONE)
    assert not read and not server.asked


def test_a_check_goes_on_alone_where_the_other_was_killed_in_its_own(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Its figures begin again at the file's start, and count it once."""
    monkeypatch.setattr(lf, "_SAY_S", 0.0)
    model = listed(tmp_path, {"one": {**GOOD, "bytes": len(ONE), "sha256": sha(ONE)}})
    held = lf._Lock(f"{place(tmp_path, ONE)}.lock")
    assert held.take()
    held.beat(300_000)

    def progress(state: dict[str, Any]) -> None:
        if state["checked"] == 300_000 and held._fd is not None:
            held.release()

    last = model.check(progress=progress)
    assert (last["filesDone"], last["checked"], last["bytesDone"]) == (1, len(ONE), len(ONE))


def test_a_wait_for_one_that_checks_and_stands_still_ends(tmp_path: Path) -> None:
    model = listed(tmp_path, {"one": {**GOOD, "bytes": len(ONE), "sha256": sha(ONE)}})
    held = lf._Lock(f"{place(tmp_path, ONE)}.lock")
    assert held.take()
    held.beat(300_000)
    with pytest.raises(lf.Refused, match="^Another wfpy is checking 'one' now, and this one did"):
        model.check(wait_s=0.0)
    held.beat()
    with pytest.raises(lf.Refused, match="^Another wfpy is fetching 'one' now, and this one did"):
        model.check(wait_s=0.0)
    held.release()


@not_root
def test_of_two_runs_one_reads_a_file_of_a_cache_that_cannot_be_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The other waits for the note, which is in the person's own folder, as
    the lock is; a file of another machine at that path is not waited for."""
    monkeypatch.setattr(lf, "_SAY_S", 0.0)
    monkeypatch.setattr(lf, "_POLL_S", 0.0)
    cache = tmp_path / "team"
    files = {"one": {**GOOD, "bytes": len(ONE), "sha256": sha(ONE)}}
    model, whole = listed(cache, files), place(cache, ONE)
    read, waited = reads(monkeypatch), []
    with shut(cache):
        held = model._own_lock(model._once[0])
        assert Path(held.path).parent == at_home(tmp_path / "home")[0] / "files"
        assert held.take()
        held.beat(300_000)

        def progress(state: dict[str, Any]) -> None:
            if state["waiting"] and held._fd is not None:
                waited.append(state["checked"])
                if waited[-1] == 300_000:
                    seen = lf._seen(str(whole))
                    assert seen is not None
                    model._note(model._once[0], seen, sha(ONE))
                    held.release()

        assert listed(cache, files).check(progress=progress)["filesDone"] == 1
    assert waited[-1] == 300_000 and not read
    os.utime(whole, ns=(1, 1))  # as another machine's is another file
    with shut(cache):
        assert model._own_lock(model._once[0]).path != held.path


@not_root
def test_a_run_that_stands_still_in_its_check_holds_up_no_other(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One stopped by a Ctrl-Z, say: after the wait the other reads the file
    itself, which needs nobody's leave."""
    cache, read = tmp_path / "team", reads(monkeypatch)
    model = listed(cache, {"one": {**GOOD, "bytes": len(ONE), "sha256": sha(ONE)}})
    place(cache, ONE)
    with shut(cache):
        held = model._own_lock(model._once[0])
        assert held.take()
        held.beat(300_000)
        assert model.check(wait_s=0.2)["checked"] == len(ONE)
        assert read == [sha(ONE)] and model.look()["here"]
        held.release()


@not_root
@pytest.mark.skipif(sys.platform == "win32", reason="no SIGKILL")
def test_a_run_killed_in_its_check_holds_up_no_other(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Its lock is the system's, which lets go of it as the process ends; the
    file of it that is left is nobody's."""
    cache, read = tmp_path / "team", reads(monkeypatch)
    model = listed(cache, {"one": {**GOOD, "bytes": len(ONE), "sha256": sha(ONE)}})
    place(cache, ONE)
    code = (
        "import sys, importlib.util as u\n"
        "spec = u.spec_from_file_location('lf', sys.argv[1]); lf = u.module_from_spec(spec)\n"
        "spec.loader.exec_module(lf)\n"
        "assert lf._Lock(sys.argv[2]).take()\n"
        "print('taken', flush=True); sys.stdin.read()\n"
    )
    with shut(cache):
        lock = model._own_lock(model._once[0]).path
        with subprocess.Popen(
            [sys.executable, "-I", "-c", code, lf.__file__, lock],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        ) as other:  # fmt: skip
            assert other.stdout is not None and other.stdout.readline() == b"taken\n"
            assert lf._Lock(lock).take() is False
            other.kill()
        assert os.path.exists(lock)
        assert model.check(wait_s=0)["checked"] == len(ONE)
    assert read == [sha(ONE)] and not os.path.exists(lock)


def test_a_try_of_the_cache_is_not_undone_by_another_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Which removes the file of the try as one that a killed process left."""
    model, real = listed(tmp_path, {"one": {**GOOD}}), os.unlink

    def swept_first(path: str) -> None:
        real(path)
        real(path)

    monkeypatch.setattr(os, "unlink", swept_first)
    assert model.cannot_write() == ""


@pytest.mark.parametrize("found", ["placed", "kept part"])
def test_a_process_that_checks_says_how_far_it_is_to_those_that_wait(
    tmp_path: Path, server: Server, monkeypatch: pytest.MonkeyPatch, found: str
) -> None:
    monkeypatch.setattr(lf, "_BLOCK", 400_000)
    real, said = lf._Lock.beat, []

    def beat(self: lf._Lock, checked: int | None = None) -> None:
        self._beat = 0.0
        real(self, checked)
        said.append(self.checked())

    monkeypatch.setattr(lf._Lock, "beat", beat)
    model = listed(tmp_path, {"one": server.put("/1", ONE)})
    whole = place(tmp_path, ONE)
    if found == "kept part":
        whole.rename(f"{whole}.wfpy-partial")
    model.fetch()
    assert said[:4] == [400_000, 800_000, len(ONE), None]


@pytest.mark.skipif(sys.platform == "win32", reason="no SIGKILL")
def test_a_fetch_killed_outright_is_gone_on_from(
    tmp_path: Path, server: Server, child: Callable[..., Child]
) -> None:
    files = {"one": server.put("/1", ONE, stalls_after(700_000), ranges)}
    first = child(tmp_path, files)
    part = tmp_path / "files" / (sha(ONE) + ".wfpy-partial")
    until(lambda: any(state["inFlight"] == 700_000 for state in first.states()))
    os.kill(first.process.pid, signal.SIGKILL)
    first.process.wait(DEADLINE_S)
    # Every byte it said it had is on the disk.
    assert part.read_bytes() == ONE[:700_000]
    assert sha(ONE) not in in_files(tmp_path)

    said = listed(tmp_path, files).fetch(wait_s=0)  # its lock is nobody's
    assert server.ranges_asked() == [None, "bytes=700000-"]
    assert Path(said["folder"], "one").read_bytes() == ONE
    assert in_files(tmp_path) == [sha(ONE)]


def test_a_lock_removed_as_it_is_taken_is_taken_anew(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Between the open of a lock file and its lock, its holder removed it:
    a lock on a file with no name keeps nobody out."""
    path = str(tmp_path / "x.lock")
    holder, second, third = lf._Lock(path), lf._Lock(path), lf._Lock(path)
    assert holder.take() is True
    real = lf._locked

    def released_first(fd: int) -> bool:
        holder.release()
        return real(fd)

    monkeypatch.setattr(lf, "_locked", released_first)
    assert second.take() is True
    assert second._fd is not None and lf._is_named(second._fd, path)
    assert third.take() is False
    second.release()
    assert third.take() is True
    third.release()
    assert os.listdir(tmp_path) == []


def test_a_disk_without_locks(
    tmp_path: Path, server: Server, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each fetch has a partial file of its own there, and none is mixed."""

    def no_locks(fd: int) -> bool:
        raise OSError(errno.ENOLCK, "No locks available")

    monkeypatch.setattr(lf, "_locked", no_locks)
    entry = server.put("/1", ONE, stalls_after(1000), ranges)
    model = listed(tmp_path, {"one": entry})
    shared = keep(tmp_path, ONE, b"another's")
    first: list[Any] = []

    def fetch_first() -> None:
        try:
            first.append(model.fetch(cancelled=lambda: server.release.is_set()))
        except lf.Cancelled:
            first.append("cancelled")

    thread = threading.Thread(target=fetch_first)
    thread.start()
    assert server.stalled.wait(DEADLINE_S)
    until(lambda: len(in_files(tmp_path)) == 2)
    assert [name.endswith(".incomplete") for name in in_files(tmp_path)].count(True) == 1
    with pytest.raises(lf.Refused, match="nothing was removed"):
        model.discard()  # one was written just now
    said = model.fetch()
    assert Path(said["folder"], "one").read_bytes() == ONE
    server.release.set()
    thread.join(DEADLINE_S)
    assert first == ["cancelled"]
    assert server.ranges_asked() == [None, None]
    assert shared.read_bytes() == b"another's"
    assert in_files(tmp_path) == sorted([sha(ONE), shared.name])

    # What a killed one left is removed once nobody has written it for long.
    left = tmp_path / "files" / f"{sha(ONE)}.0011223344556677.incomplete"
    left.write_bytes(b"12345")
    os.utime(left, (1, 1))
    assert model.discard() == {"partialsKept": 2, "bytesKept": 5 + len(b"another's")}
    assert in_files(tmp_path) == [sha(ONE)]


# ── https, and proxies ────────────────────────────────────────────────────


class Proxy:
    """A proxy that takes ``CONNECT``: what it was sent before the tunnel,
    and the tunnel, to ``leads_to``, or a refusal."""

    def __init__(self, leads_to: tuple[str, int] | None = None) -> None:
        self.heads: list[str] = []
        self.leads_to = leads_to
        self._door = socket.create_server(("127.0.0.1", 0))
        self.port = self._door.getsockname()[1]
        threading.Thread(target=self._serve, daemon=True).start()

    def _serve(self) -> None:
        while True:
            try:
                asker, _ = self._door.accept()
            except OSError:
                return
            threading.Thread(target=self._one, args=(asker,), daemon=True).start()

    def _one(self, asker: socket.socket) -> None:
        with asker:
            head = b""
            while b"\r\n\r\n" not in head:
                piece = asker.recv(4096)
                if not piece:
                    return
                head += piece
            self.heads.append(head.decode())
            if self.leads_to is None:
                asker.sendall(b"HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\n\r\n")
                return
            with socket.create_connection(self.leads_to) as there:
                asker.sendall(b"HTTP/1.1 200 OK\r\n\r\n")
                back = threading.Thread(target=self._copy, args=(there, asker), daemon=True)
                back.start()
                self._copy(asker, there)
                back.join(DEADLINE_S)

    @staticmethod
    def _copy(one: socket.socket, other: socket.socket) -> None:
        try:
            while piece := one.recv(65536):
                other.sendall(piece)
            other.shutdown(socket.SHUT_WR)
        except OSError:
            pass

    def end(self) -> None:
        self._door.close()


@pytest.fixture
def new_proxy() -> Iterator[Callable[..., Proxy]]:
    proxies: list[Proxy] = []

    def new(*args: Any) -> Proxy:
        proxies.append(Proxy(*args))
        return proxies[-1]

    yield new
    for proxy in proxies:
        proxy.end()


def test_this_machine_is_never_asked_through_a_proxy(
    tmp_path: Path, server: Server, new_proxy: Callable[..., Proxy], monkeypatch: pytest.MonkeyPatch
) -> None:
    proxy = new_proxy()
    for name in ("http_proxy", "https_proxy", "all_proxy"):
        monkeypatch.setenv(name, f"http://127.0.0.1:{proxy.port}")
    listed(tmp_path, {"one": server.put("/1", ONE)}).fetch()
    assert proxy.heads == []
    assert lf._proxy("127.0.0.1", 443) is None


def test_a_proxy_learns_the_servers_name_and_no_token(
    tmp_path: Path, new_proxy: Callable[..., Proxy], monkeypatch: pytest.MonkeyPatch
) -> None:
    proxy = new_proxy()
    monkeypatch.setattr(lf, "_PAUSES", ())
    monkeypatch.setenv("https_proxy", f"http://me:p%40ss@127.0.0.1:{proxy.port}")
    entry = {**GOOD, "url": "https://files.test/one?key=S3CRET"}
    with pytest.raises(lf.Refused, match="403 Forbidden") as refused:
        listed(tmp_path, {"one": entry}).fetch(token=SECRET, token_origin="https://files.test")
    (head,) = proxy.heads
    assert head.startswith("CONNECT files.test:443 ")
    assert "Proxy-Authorization: Basic bWU6cEBzcw==" in head  # me:p@ss
    assert SECRET not in head and "S3CRET" not in head
    assert "p@ss" not in refused.value.message and "p%40ss" not in refused.value.message
    monkeypatch.setenv("no_proxy", "files.test")
    assert lf._proxy("files.test", 443) is None


@pytest.mark.parametrize("scheme", ["socks5", "https"])
def test_a_proxy_wfpy_cannot_use(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, scheme: str
) -> None:
    monkeypatch.setenv("https_proxy", f"{scheme}://me:hidden@proxy.test:1080")
    with pytest.raises(lf.Refused, match="proxy") as refused:
        listed(tmp_path, {"one": GOOD}).fetch()
    assert "hidden" not in refused.value.message


@pytest.fixture
def secure(
    tmp_path_factory: pytest.TempPathFactory, new_server: Callable[[], Server]
) -> tuple[Server, Path]:
    """A server on https, and the certificate it has, which names 127.0.0.1
    and files.test and which nothing trusts."""
    openssl = shutil.which("openssl")
    if openssl is None:
        pytest.skip("no openssl to make a certificate")
    where = tmp_path_factory.mktemp("tls")
    cert, key = where / "cert.pem", where / "key.pem"
    made = subprocess.run(
        [openssl, "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "2"]
        + ["-keyout", str(key), "-out", str(cert), "-subj", "/CN=files.test"]
        + ["-addext", "subjectAltName=DNS:files.test,IP:127.0.0.1"],
        capture_output=True,
    )
    if made.returncode:
        pytest.skip("this openssl makes no certificate with names")
    server = new_server()
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(cert, key)
    server.socket = context.wrap_socket(server.socket, server_side=True)
    return server, cert


def by_https(entry: dict[str, Any]) -> dict[str, Any]:
    return {**entry, "url": entry["url"].replace("http://", "https://")}


def test_a_certificate_nobody_vouches_for(tmp_path: Path, secure: tuple[Server, Path]) -> None:
    server, _ = secure
    model = listed(tmp_path, {"one": by_https(server.put("/1", ONE))})
    with pytest.raises(lf.Refused, match="certificate of 127.0.0.1 could not be checked"):
        model.fetch(token=SECRET, token_origin=server.url().replace("http:", "https:"))
    assert server.asked == []


def test_a_fetch_by_https(
    tmp_path: Path,
    server: Server,
    secure: tuple[Server, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reads that wait and go on, a cancel, a redirect down to http."""
    safe, cert = secure
    monkeypatch.setenv("SSL_CERT_FILE", str(cert))
    model = listed(tmp_path, {"one": by_https(safe.put("/1", ONE, stalls_after(300_000)))})
    looks = 0

    def cancelled() -> bool:
        nonlocal looks
        looks += safe.stalled.is_set()
        if looks == 5:  # waits of the stalled read were tried again
            safe.release.set()
        return False

    origin = safe.url().replace("http:", "https:")
    said = model.fetch(cancelled=cancelled, token=SECRET, token_origin=origin)
    assert Path(said["folder"], "one").read_bytes() == ONE
    assert safe.tokens() == [f"Bearer {SECRET}"]  # one request: no read was lost

    server.put("/2", TWO)
    down = by_https(safe.put("/2", TWO, redirect(server.url("/2"))))
    with pytest.raises(lf.Refused, match="must begin with https"):
        listed(tmp_path, {"two": down}).fetch()
    assert server.asked == []


def test_a_fetch_through_a_proxys_tunnel(
    tmp_path: Path,
    secure: tuple[Server, Path],
    new_proxy: Callable[..., Proxy],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    server, cert = secure
    proxy = new_proxy(server.server_address)
    monkeypatch.setenv("SSL_CERT_FILE", str(cert))
    monkeypatch.setenv("all_proxy", f"127.0.0.1:{proxy.port}")
    entry = {**server.put("/1", ONE), "url": "https://files.test/1"}
    said = listed(tmp_path, {"one": entry}).fetch(token=SECRET, token_origin="https://files.test")
    assert Path(said["folder"], "one").read_bytes() == ONE
    assert server.asked[0][1]["Host"] == "files.test"
    assert server.tokens() == [f"Bearer {SECRET}"]
    assert SECRET not in "".join(proxy.heads)


# ── Where it runs ─────────────────────────────────────────────────────────


def test_the_module_needs_the_standard_library_alone() -> None:
    """It runs on the host's Python, where wfpy may not be."""
    tree = ast.parse(Path(lf.__file__).read_text(encoding="utf-8"), feature_version=(3, 10))
    names = {
        name.split(".")[0]
        for node in ast.walk(tree)
        if isinstance(node, (ast.Import, ast.ImportFrom))
        for name in (
            [alias.name for alias in node.names]
            if isinstance(node, ast.Import)
            else ["." * node.level + (node.module or "")]
        )
    }
    assert names <= sys.stdlib_module_names


def test_its_codes_are_the_hosts(tmp_path: Path) -> None:
    source = ast.parse(Path(lf.__file__).read_text(encoding="utf-8"))
    codes = {
        node.args[0].value
        for node in ast.walk(source)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "Refused"
        and isinstance(node.args[0], ast.Constant)
    }
    assert codes == {"failed", "download-failed", "in-flight", "no-access", "not-cached"}
    assert codes <= set(_model_host.ERROR_CODES)
