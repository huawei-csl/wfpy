"""What ``wfpy run`` prints of a run: at its end, the files its viewers were
given and its outputs (`cli._print_outputs`,
`_run_finalization.files_of_viewers`), and at an agent's firing, the file it
is given (`runner._step_agent`). Each row is a run of its own process, read
as a person or a program reads it."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from wfpy import _model_host

SRC = Path(__file__).resolve().parents[1] / "src"

VIEWERS = "=== Files shown by viewers ==="
OUTPUTS = "=== Workflow outputs ==="

#: Nodes of every shape: `Write` makes a file and a text of a word, `Thrice`
#: gives a word three times.
NODES = """\
import wfpy
from wfpy import (
    File, Port, Resource, action, agent, connect, guard, loop, task, viewer, workflow
)


@task
class Write:
    class Ports:
        Word = Port[str](direction="in")
        Made = Port[File](direction="out")
        Note = Port[str](direction="out")

    @action(consumes={"Word": 1}, produces={"Made": 1, "Note": 1})
    def write(self, Word):
        path = wfpy.run_out_dir() / "work" / f"{Word}.txt"
        path.write_text(Word)
        return File(str(path)), f"a note of {Word}"


@task
class Thrice:
    class Ports:
        Word = Port[str](direction="in")
        Words = Port[str](direction="out")

    word: str = ""
    given: int = 0

    @action(consumes={"Word": 1}, produces={"Words": 1})
    @guard(lambda self, Word: self.given in (0, 3))
    def first(self, Word):
        self.word, self.given = Word, 1
        return f"{Word}1"

    @action(consumes={}, produces={"Words": 1})
    @guard(lambda self: 0 < self.given < 3)
    def next(self):
        self.given += 1
        return f"{self.word}{self.given}"


@viewer
class Show:
    class Ports:
        In = Port[File](direction="in")


@viewer
class Read:
    class Ports:
        In = Port[str](direction="in")


"""


class Ran:
    def __init__(self, done: subprocess.CompletedProcess[str], folder: Path) -> None:
        self.code, self.out, self.err = done.returncode, done.stdout, done.stderr
        self.folder = folder

    def end(self) -> str:
        """What is printed from the first heading on."""
        found = re.search(r"^===", self.out, re.M)
        return self.out[found.start() :] if found else ""


@pytest.fixture
def ran(tmp_path: Path) -> Callable[..., Ran]:
    """``wfpy run`` of a workflow ``top`` with *body* after the nodes."""

    def run(body: str, *args: str) -> Ran:
        root = tmp_path / "project"
        root.mkdir(exist_ok=True)
        (root / "pyproject.toml").write_text("")
        (root / "flow.py").write_text(NODES + body, encoding="utf-8")
        env = {k: v for k, v in os.environ.items() if not k.startswith(("WFPY_", "WF_"))}
        env.update(PYTHONPATH=str(SRC), XDG_CONFIG_HOME=str(tmp_path / "config"))
        command = [sys.executable, "-m", "wfpy.cli", "run", "flow.py", "--workflow", "top"]
        command += ["--out-dir", str(tmp_path / "out"), "--run-id", "r", *args]
        done = subprocess.run(
            command, capture_output=True, text=True, env=env, cwd=root, timeout=120
        )
        return Ran(done, tmp_path / "out" / "r")

    return run


OUTPUTS_ONLY = """\
@workflow(inputs={"Word": str}, outputs={"Note": str})
def top():
    write = Write()
    connect("Word", write.Word)
    connect(write.Note, "Note")
"""

VIEWERS_ONLY = """\
@workflow(inputs={"Word": str})
def top():
    write = Write()
    show_file = Show()
    connect("Word", write.Word)
    connect(write.Made, show_file.In)
"""

BOTH = """\
@workflow(inputs={"Word": str}, outputs={"Note": str})
def top():
    write = Write()
    show_file = Show()
    connect("Word", write.Word)
    connect(write.Made, show_file.In)
    connect(write.Note, "Note")
"""

#: The viewers are given texts, one the path of a file: a text all the same.
NEITHER = """\
@workflow(inputs={"Word": str, "Path": str})
def top():
    write = Write()
    read = Read()
    path = Read()
    connect("Word", write.Word)
    connect(write.Note, read.In)
    connect("Path", path.In)
"""


def test_a_run_with_outputs_says_them_as_before(ran: Callable[..., Ran]) -> None:
    done = ran(OUTPUTS_ONLY, "-i", "Word=fox")
    assert done.code == 0, done.err
    assert done.end() == f"{OUTPUTS}\n  Note: a note of fox\n"
    assert f"\n\n{OUTPUTS}\n" in done.out


def test_a_run_of_viewers_says_their_files(ran: Callable[..., Ran]) -> None:
    done = ran(VIEWERS_ONLY, "-i", "Word=fox")
    assert done.code == 0, done.err
    assert done.end() == f"{VIEWERS}\n  show_file: {done.folder / 'work' / 'fox.txt'}\n"
    assert f"\n\n{VIEWERS}\n" in done.out


def test_the_outputs_come_last(ran: Callable[..., Ran]) -> None:
    """A program reads the outputs as what follows their heading."""
    done = ran(BOTH, "-i", "Word=fox")
    file = done.folder / "work" / "fox.txt"
    assert done.end() == (f"{VIEWERS}\n  show_file: {file}\n\n{OUTPUTS}\n  Note: a note of fox\n")


def test_a_run_with_neither_has_no_heading(ran: Callable[..., Ran]) -> None:
    done = ran(NEITHER, "-i", "Word=fox", "-i", f"Path={SRC / 'wfpy' / 'cli.py'}")
    assert done.code == 0, done.err
    assert "===" not in done.out
    assert "[wfpy][task] write finished" in done.out


def test_an_output_with_no_value_is_still_said(ran: Callable[..., Ran]) -> None:
    done = ran(BOTH)  # no input: nothing fires
    assert done.code == 0, done.err
    assert done.end() == f"{OUTPUTS}\n  Note: (no output)\n"


@pytest.mark.parametrize("trace", [(), ("--no-queue-trace",)], ids=["trace", "no-trace"])
def test_a_nested_viewer_is_said_by_its_path(ran: Callable[..., Ran], trace: Any) -> None:
    """Two of one workflow, a file the nested workflow makes, one it hands
    its viewer from its own input, and one of the run's input, given as a
    path of the folder the run is started in."""
    done = ran(
        """\
@workflow(inputs={"Word": str, "Doc": File}, outputs={"Made": File})
def inner():
    write = Write()
    made = Show()
    doc = Show()
    connect("Word", write.Word)
    connect(write.Made, made.In)
    connect("Doc", doc.In)
    connect(write.Made, "Made")


@workflow(inputs={"One": str, "Two": str, "Doc": File})
def top():
    a = inner()
    b = inner()
    show_b = Show()
    show_doc = Show()
    connect("One", a.Word)
    connect("Two", b.Word)
    connect("Doc", a.Doc)
    connect("Doc", show_doc.In)
    connect(b.Made, show_b.In)
""",
        "-i", "One=fox", "-i", "Two=owl", "-i", "Doc=pyproject.toml", *trace,
    )  # fmt: skip
    assert done.code == 0, done.err
    said = dict(line.strip().split(": ") for line in done.end().splitlines()[1:])
    doc = str(done.folder.parents[1] / "project" / "pyproject.toml")
    assert list(said) == ["a/made", "a/doc", "b/made", "show_b", "show_doc"]
    assert said["a/doc"] == said["show_doc"] == doc
    assert Path(said["a/made"]).read_text() == "fox"
    assert Path(said["b/made"]).read_text() == Path(said["show_b"]).read_text() == "owl"


MANY = """\
@workflow(inputs={"Doc": File})
def inner():
    from_its_input = Show()
    connect("Doc", from_its_input.In)


@workflow(inputs={"Word": str}, outputs={"Made": File})
def maker():
    write = Write()
    connect("Word", write.Word)
    connect(write.Made, "Made")


@workflow(inputs={"Word": str})
def top():
    thrice = Thrice()
    write = Write()
    show_each = Show()
    nested = inner()
    makes = maker()
    show_made = Show()
    connect(thrice.Words, makes.Word)
    connect(makes.Made, show_made.In)
    connect("Word", thrice.Word)
    connect(thrice.Words, write.Word)
    connect(write.Made, show_each.In)
    connect(write.Made, nested.Doc)
"""


def test_each_file_of_a_viewer_is_said_in_order(ran: Callable[..., Ran]) -> None:
    """Where the run keeps the last one alone (a nested workflow's own input,
    whose hand-over the journal does not hold), the line says so."""
    done = ran(MANY, "-i", "Word=fox")
    assert done.code == 0, done.err
    lines = done.end().splitlines()[1:]
    made = [line.split(": ", 1)[1] for line in lines if line.startswith("  show_made: ")]
    assert [Path(path).read_text() for path in made] == ["fox1", "fox2", "fox3"]
    assert lines[:4] == [
        f"  show_each: {done.folder / 'work' / 'fox1.txt'}",
        f"  show_each: {done.folder / 'work' / 'fox2.txt'}",
        f"  show_each: {done.folder / 'work' / 'fox3.txt'}",
        f"  nested/from_its_input: {done.folder / 'work' / 'fox3.txt'} (the last of 3)",
    ]


def test_a_file_of_a_loop_is_said_by_its_whole_path(ran: Callable[..., Ran]) -> None:
    """A ``loop`` gives its items as the workflow writes them, here a path of
    the folder the run is started in, and the run keeps the last one."""
    done = ran(
        """\
@workflow()
def top():
    show_item = Show()
    items = loop([File("flow.py"), File("pyproject.toml")])
    with items:
        connect(items.item, show_item.In)
"""
    )
    assert done.code == 0, done.err
    file = done.folder.parents[1] / "project" / "pyproject.toml"
    assert done.end() == f"{VIEWERS}\n  show_item: {file} (the last of 2)\n"


def test_what_is_no_file_is_not_said(ran: Callable[..., Ran]) -> None:
    """A folder is said, on a port of any type, and a file given twice once;
    a file that is gone and an address are not."""
    done = ran(
        """\
@task
class Give:
    class Ports:
        Word = Port[str](direction="in")
        Folder = Port[Resource](direction="out")
        Gone = Port[File](direction="out")
        Web = Port[Resource](direction="out")
        One = Port[File](direction="out")
        Same = Port[File](direction="out")

    @action(
        consumes={"Word": 1}, produces={"Folder": 1, "Gone": 1, "Web": 1, "One": 1, "Same": 1}
    )
    def give(self, Word):
        folder = wfpy.run_out_dir() / "work" / "report"
        folder.mkdir()
        (folder / "a.txt").write_text(Word)
        gone = wfpy.run_out_dir() / "work" / "gone.txt"
        gone.write_text(Word)
        return (
            Resource(str(folder), kind="folder"), File(str(gone)),
            Resource("https://files.test/x", kind="url"),
            File(str(folder / "a.txt")), File(str(folder / "a.txt")),
        )


@task
class Remove:
    class Ports:
        In = Port[File](direction="in")

    @action(consumes={"In": 1})
    def remove(self, In):
        import os

        os.unlink(In.path if isinstance(In, File) else In)


@viewer
class Any:
    class Ports:
        In = Port[object](direction="in")


@workflow(inputs={"Word": str})
def top():
    give = Give()
    remove = Remove()
    folder = Any()
    gone = Show()
    web = Any()
    twice = Show()
    connect("Word", give.Word)
    connect(give.Folder, folder.In)
    connect(give.Gone, remove.In)
    connect(give.Gone, gone.In)
    connect(give.Web, web.In)
    connect(give.One, twice.In)
    connect(give.Same, twice.In)
""",
        "-i",
        "Word=fox",
    )
    assert done.code == 0, done.err
    assert done.end().splitlines() == [
        VIEWERS,
        f"  folder: {done.folder / 'work' / 'report'}",
        f"  twice: {done.folder / 'work' / 'report' / 'a.txt'}",
    ]


def test_a_run_that_fails_says_neither(ran: Callable[..., Ran]) -> None:
    """Its viewer had been given its file: what a failed run prints is its
    error."""
    done = ran(
        """\
@task
class Fail:
    class Ports:
        In = Port[File](direction="in")
        Out = Port[str](direction="out")

    @action(consumes={"In": 1}, produces={"Out": 1})
    def fail(self, In):
        raise RuntimeError("the task's own fault")


@workflow(inputs={"Word": str}, outputs={"Out": str})
def top():
    write = Write()
    show_file = Show()
    fail = Fail()
    connect("Word", write.Word)
    connect(write.Made, show_file.In)
    connect(write.Made, fail.In)
    connect(fail.Out, "Out")
""",
        "-i",
        "Word=fox",
    )
    assert done.code == 1
    assert "===" not in done.out
    assert "the task's own fault" in done.err and "show_file" not in done.err


def test_a_journal_nobody_can_read_leaves_the_last_file(
    ran: Callable[..., Ran], tmp_path: Path
) -> None:
    """What is said of a finished run does not fail it."""
    done = ran(
        """\
@task
class Spoil:
    class Ports:
        In = Port[File](direction="in")

    @action(consumes={"In": 1})
    def spoil(self, In):
        journal = wfpy.run_out_dir() / "run.wf-journal.jsonl"
        journal.unlink()
        journal.mkdir()


@workflow(inputs={"Word": str})
def top():
    write = Write()
    spoil = Spoil()
    show_file = Show()
    connect("Word", write.Word)
    connect(write.Made, spoil.In)
    connect(write.Made, show_file.In)
""",
        "-i",
        "Word=fox",
    )
    assert done.code == 0, done.err
    assert done.end() == f"{VIEWERS}\n  show_file: {done.folder / 'work' / 'fox.txt'}\n"


def test_the_runs_files_are_as_they_were(ran: Callable[..., Ran]) -> None:
    """Said on the terminal alone: the record and the ledger, which programs
    read, have no key for it."""
    done = ran(BOTH, "-i", "Word=fox")
    record = json.loads((done.folder / "run.wf-run.json").read_text(encoding="utf-8"))
    ledger = json.loads((done.folder.parent / "run-log.jsonl").read_text(encoding="utf-8"))
    assert list(record["outputs"]) == ["Note"]
    assert not [key for key in {**record, **ledger} if "view" in key.lower()]


# ── The line of a file an agent is given ──────────────────────────────────

PAINTED = """\
@agent(prompt="{in.Subject}", transport="local", model="fake:test", options={"size": "16x16"})
class Painter:
    class Ports:
        Subject = Port[str](direction="in")
        Reference = Port[File](direction="in", ext=".png")
        Image = Port[File](direction="out", ext=".png")


@agent(prompt="Say what is in the picture", transport="mock")
class Judge:
    class Ports:
        Image = Port[File](direction="in", ext=".png")
        Out = Port[str](direction="out")


@workflow(inputs={"Subject": str, "Reference": File}, outputs={"Said": str})
def top():
    paint = Painter()
    show_image = Show()
    judge = Judge()
    connect("Subject", paint.Subject)
    connect("Reference", paint.Reference)
    connect(paint.Image, show_image.In)
    connect(paint.Image, judge.Image)
    connect(judge.Out, "Said")
"""


def test_a_generation_agents_file_is_not_said_to_be_unread(
    ran: Callable[..., Ran], tmp_path: Path
) -> None:
    """Its model reads it. An agent that converses is given the path, as its
    line goes on saying."""
    picture = tmp_path / "reference.png"
    picture.write_bytes(_model_host._png(8, 8, bytes((10, 20, 30)), "{}"))
    done = ran(PAINTED, "-i", "Subject=a fox", "-i", f"Reference={picture}")
    assert done.code == 0, done.err
    size = f"{picture.stat().st_size} B"
    lines = done.out.splitlines()
    assert f"[wfpy][agent] paint.Reference: {size} (image/png)" in lines
    (judged,) = [line for line in lines if line.startswith("[wfpy][agent] judge.Image: ")]
    assert judged.endswith("B (image/png, binary: given by path, not read)")
    (shown,) = [line for line in lines if line.startswith("  show_image: ")]
    assert Path(shown.split(": ", 1)[1]).read_bytes().startswith(b"\x89PNG")
