"""A session of the tests writes nothing in the home of whoever runs it.

wfpy keeps the files of a model it fetched and its notes of the models that are
here in ``.cache/wfpy``, and reads its person's settings in ``.config/wfpy``; a
model host's hub keeps the models it downloads in ``.cache/huggingface``. The
tests' own go to a home of theirs (``conftest.nothing_in_the_persons_home``). A
session is run here with a home this file made, of tests that write in each of
those places in each way a test can, and that home is as it was after it."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

import engine_package

TESTS = Path(__file__).resolve().parent

#: Tests that write where wfpy and a host's hub do: before any test, in a test,
#: in a process a test starts, with a variable taken away or set to nothing,
#: as a project's table of a host can (``env = { HF_HOME = "" }``). And one that
#: drives a real agent, which has its person's home.
WRITERS = """
import os
import subprocess
import sys
from pathlib import Path

import pytest

WRITE = '''
import os, sys
from pathlib import Path
from wfpy import _listed_files, _ready_notes, connectors
sys.path.insert(0, os.environ["STUBS"])
from huggingface_hub import constants

places = [
    Path(constants.HF_HUB_CACHE),
    Path(_listed_files.cache_root(os.environ)),
    Path(_listed_files.own_root(os.environ)),
    Path(_ready_notes.notes_folder(os.environ)),
    connectors.user_file().parent,
]
for place in places:
    place.mkdir(parents=True, exist_ok=True)
    (place / (sys.argv[1] + ".written")).write_text("by a test")
'''


def write(name):
    subprocess.run([sys.executable, "-c", WRITE, name], check=True)


@pytest.fixture(scope="module", autouse=True)
def of_the_module():
    write("module")


def test_here(monkeypatch):
    for name in os.environ["THEIR_NAMES"].split():
        assert name not in os.environ or os.environ[name] != os.environ.get("THEIR_" + name)
    monkeypatch.setattr(sys, "argv", ["", "here"])
    monkeypatch.setattr(sys, "path", list(sys.path))
    exec(compile(WRITE, "write", "exec"), {})


@pytest.mark.parametrize("name", ["XDG_CACHE_HOME", "XDG_CONFIG_HOME"])
def test_without_a_variable(monkeypatch, name):
    monkeypatch.delenv(name)
    write("without-" + name)


@pytest.mark.parametrize("name", ["HF_HOME", "HF_HUB_CACHE", "WFPY_MODEL_CACHE"])
def test_with_a_variable_of_nothing(monkeypatch, name):
    monkeypatch.setenv(name, "")
    write("no-" + name)


def test_of_a_real_agent(in_the_persons_home):
    from wfpy import connectors

    names = os.environ["THEIR_NAMES"].split()
    assert [os.environ.get(name) for name in names] == [os.environ.get("THEIR_" + n) for n in names]
    assert not connectors.user_file().exists()
"""

#: Where a person's caches and settings are, by the variables they set.
PERSONS = {
    "home": {},
    "xdg": {"XDG_CACHE_HOME": "a cache", "XDG_CONFIG_HOME": "settings"},
    "hub-home": {"HF_HOME": "big/hf", "WFPY_MODEL_CACHE": "big/wfpy"},
    "hub-cache": {"HF_HUB_CACHE": "big/hub", "HUGGINGFACE_HUB_CACHE": "old/hub"},
}
_NAMES = ("HOME", *(name for person in PERSONS.values() for name in person))


def _listing(folder: Path) -> dict[str, bytes | None]:
    return {
        str(path.relative_to(folder)): path.read_bytes() if path.is_file() else None
        for path in sorted(folder.rglob("*"))
    }


@pytest.mark.parametrize("person", PERSONS)
def test_a_session_of_the_tests_leaves_the_persons_home_as_it_was(
    tmp_path: Path, person: str
) -> None:
    home, own = tmp_path / "home", tmp_path / "own"
    sets = {name: str(home / folder) for name, folder in PERSONS[person].items()}
    theirs = {"HOME": str(home), **sets}
    env = {name: value for name, value in os.environ.items() if name not in _NAMES}
    env.update(theirs, STUBS=str(engine_package.STUBS), THEIR_NAMES=" ".join(_NAMES))
    env.update({f"THEIR_{name}": value for name, value in theirs.items()})
    env["PYTHONPATH"] = os.pathsep.join([str(TESTS.parent / "src"), str(TESTS.parent), str(TESTS)])
    # What the person has there stays, to the byte.
    settings = Path(sets.get("XDG_CONFIG_HOME", home / ".config"))
    for file in (settings / "wfpy/connectors.toml", *(Path(x) / "theirs" for x in sets.values())):
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text("# theirs\n")
    before = _listing(home)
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
    assert "7 passed" in done.stdout, done.stdout
    # They did write, seven times in each of the five places.
    assert len(list(own.rglob("*.written"))) == 7 * 5, _listing(own)
    assert _listing(home) == before


@pytest.mark.skipif(os.name != "posix", reason="the system says a user's home")
def test_the_stand_in_hub_refuses_the_cache_of_whoever_runs_it(tmp_path: Path) -> None:
    """A process that has no ``HOME`` finds that home all the same. Nothing
    was written there: it is refused as the hub is imported."""

    def imported(**env: str) -> subprocess.CompletedProcess[str]:
        code = "from huggingface_hub import constants; print(constants.HF_HUB_CACHE)"
        return subprocess.run(
            [sys.executable, "-c", code],
            cwd=engine_package.STUBS, env=env, capture_output=True, text=True,
        )  # fmt: skip

    refused = imported()
    assert refused.returncode == 1 and "the cache of whoever runs it, " in refused.stderr
    given = imported(HF_HOME=str(tmp_path / "hf"))
    assert (given.returncode, given.stdout) == (0, f"{tmp_path}/hf/hub\n"), given.stderr
