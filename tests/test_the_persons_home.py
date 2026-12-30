"""A session of the tests writes nothing in the home of whoever runs it.

wfpy keeps its notes of the models that are here, and the files of a model it
fetched, in ``.cache/wfpy``, and reads its person's settings in
``.config/wfpy``: the tests' own go to a home of theirs
(``conftest.nothing_in_the_persons_home``). A session is run here with a home
this file made, of tests that write in each of those places in each way a test
can, and that home is as it was after it."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

TESTS = Path(__file__).resolve().parent

#: Tests that write where wfpy does: before any test, in a test, in a process a
#: test starts, and in a test that takes one of the variables away.
WRITERS = '''
import os
import subprocess
import sys
from pathlib import Path

import pytest

WRITE = """
import os, sys
from pathlib import Path
from wfpy import _listed_files, _ready_notes, connectors

places = [
    Path(_ready_notes.notes_folder(os.environ)),
    Path(_listed_files.cache_root(os.environ)),
    connectors.user_file().parent,
]
for place in places:
    place.mkdir(parents=True, exist_ok=True)
    (place / (sys.argv[1] + ".written")).write_text("by a test")
"""


def write(name):
    sys.argv[1:] = [name]
    exec(compile(WRITE, "write", "exec"), {})


@pytest.fixture(scope="module", autouse=True)
def of_the_module():
    write("module")


def test_here(monkeypatch):
    monkeypatch.setattr(sys, "argv", list(sys.argv))
    write("here")


def test_in_a_process_of_its_own():
    subprocess.run([sys.executable, "-c", WRITE, "child"], check=True)


@pytest.mark.parametrize("name", ["XDG_CACHE_HOME", "XDG_CONFIG_HOME"])
def test_without_a_variable(monkeypatch, name):
    monkeypatch.setattr(sys, "argv", list(sys.argv))
    monkeypatch.delenv(name, raising=False)
    write("without-" + name)
'''


def _listing(folder: Path) -> dict[str, bytes | None]:
    return {
        str(path.relative_to(folder)): path.read_bytes() if path.is_file() else None
        for path in sorted(folder.rglob("*"))
    }


@pytest.mark.parametrize("person", ["home", "home-and-xdg"])
def test_a_session_of_the_tests_leaves_the_persons_home_as_it_was(
    tmp_path: Path, person: str
) -> None:
    home, own = tmp_path / "home", tmp_path / "own"
    cache, config = home / ".cache", home / ".config"
    env = {**os.environ, "HOME": str(home)}
    env.pop("WFPY_MODEL_CACHE", None)
    for name in ("XDG_CACHE_HOME", "XDG_CONFIG_HOME"):
        env.pop(name, None)
    if person == "home-and-xdg":
        cache, config = home / "a cache", home / "settings"
        env.update(XDG_CACHE_HOME=str(cache), XDG_CONFIG_HOME=str(config))
    # What the person has there stays, to the byte.
    for file in (cache / "wfpy/ready/theirs.json", config / "wfpy/connectors.toml"):
        file.parent.mkdir(parents=True)
        file.write_text("# theirs\n")
    before = _listing(home)
    env["PYTHONPATH"] = os.pathsep.join([str(TESTS.parent / "src"), str(TESTS)])
    writers = tmp_path / "test_writers.py"
    writers.write_text(WRITERS)
    # The suite's own fixtures, and a temporary folder that is not this session's.
    args = ["-q", "-p", "no:cacheprovider", "-p", "conftest", f"--basetemp={own}", str(writers)]
    done = subprocess.run(
        [sys.executable, "-m", "pytest", *args],
        cwd=tmp_path, env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True,
        timeout=120,
    )  # fmt: skip
    assert done.returncode == 0, done.stdout + done.stderr
    assert "4 passed" in done.stdout, done.stdout
    # They did write, five times in each of the three places.
    assert len(list(own.rglob("*.written"))) == 15, _listing(own)
    assert _listing(home) == before
