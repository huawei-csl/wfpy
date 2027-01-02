"""What ``wfpy run`` prints of a run: at its end, the files its viewers were
given (`_viewer_files`) and its outputs (`cli._print_outputs`), and at an
agent's firing, the file it is given (`runner._step_agent`). Each row is a run
of its own process, read as a person or a program reads it; the last ones ask
which firings leave a file, in this process."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import fake_engine
import wfpy
from wfpy import File, Port, _viewer_files, connect, runner, task, viewer, workflow
from wfpy._stop_runtime import the_process_is_the_run

SRC = Path(__file__).resolve().parents[1] / "src"

VIEWERS = "=== Files shown by viewers ==="
SINCE = "=== Files shown by viewers since the run was resumed ==="
OUTPUTS = "=== Workflow outputs ==="

#: Nodes of every shape: `Write` makes a file and a text of a word, `Thrice`
#: gives a word three times, `Name` makes a file of a name given with its
#: escapes, and `once_shown` returns once `show_file` has fired.
NODES = """\
import wfpy
from wfpy import (
    File, Port, Resource, action, agent, connect, guard, task, viewer, workflow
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


@task
class Name:
    class Ports:
        Name = Port[str](direction="in")
        Made = Port[File](direction="out")

    @action(consumes={"Name": 1}, produces={"Made": 1})
    def make(self, Name):
        path = wfpy.run_out_dir() / "work" / Name.encode().decode("unicode_escape")
        path.write_text("made")
        return File(str(path))


def once_shown():
    import time

    journal = wfpy.run_out_dir() / "run.wf-journal.jsonl"
    until = time.monotonic() + 60
    while '"show_file"' not in journal.read_text():
        assert time.monotonic() < until
        time.sleep(0.01)


@viewer
class Show:
    class Ports:
        In = Port[File](direction="in")


@viewer
class Read:
    class Ports:
        In = Port[str](direction="in")


"""

#: ``wfpy run`` as a shell starts it: a Ctrl-C is Python's to handle, which a
#: process started by one in the background would ignore.
MAIN = """\
import signal

signal.signal(signal.SIGINT, signal.default_int_handler)
%s
from wfpy.cli import main

main()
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
    """``wfpy run`` of a workflow ``top`` with *body* after the nodes: *first*,
    code run before it; *env*, variables of its own; *run_id*, its folder."""

    def run(
        body: str,
        *args: str,
        first: str = "",
        env: dict[str, str] | None = None,
        run_id: str = "r",
        out: str = "out",
    ) -> Ran:
        root = tmp_path / "project"
        root.mkdir(exist_ok=True)
        (root / "pyproject.toml").write_text("")
        (root / "flow.py").write_text(NODES + body, encoding="utf-8")
        env = {
            **{k: v for k, v in os.environ.items() if not k.startswith(("WFPY_", "WF_"))},
            "PYTHONPATH": str(SRC),
            "PYTHONIOENCODING": "utf-8",
            "XDG_CONFIG_HOME": str(tmp_path / "config"),
            **(env or {}),
        }
        command = [sys.executable, "-c", MAIN % first, "run", "flow.py", "--workflow", "top"]
        command += ["--out-dir", str(tmp_path / out), "--run-id", run_id, *args]
        done = subprocess.run(
            command,
            capture_output=True,
            encoding=env["PYTHONIOENCODING"],
            env=env,
            cwd=root,
            timeout=120,
        )
        return Ran(done, tmp_path / out / run_id)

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


@pytest.mark.parametrize("trace", [(), ("--no-queue-trace",)], ids=["trace", "no-trace"])
def test_each_file_of_a_viewer_is_said_in_order(ran: Callable[..., Ran], trace: Any) -> None:
    """Whatever the run keeps, and a nested workflow's own input too, whose
    hand-over is no line of the journal."""
    done = ran(MANY, "-i", "Word=fox", *trace)
    assert done.code == 0, done.err
    lines = done.end().splitlines()[1:]
    made = [line.split(": ", 1)[1] for line in lines if line.startswith("  show_made: ")]
    assert [Path(path).read_text() for path in made] == ["fox1", "fox2", "fox3"]
    files = [done.folder / "work" / f"fox{n}.txt" for n in (1, 2, 3)]
    assert lines[:6] == [
        *(f"  show_each: {file}" for file in files),
        *(f"  nested/from_its_input: {file}" for file in files),
    ]


def test_each_file_a_node_sends_is_said_by_its_whole_path(ran: Callable[..., Ran]) -> None:
    """A node gives its files as it writes them, here by paths of the folder
    the run is started in. The viewer's name is one a file of the run writes
    escaped."""
    done = ran(
        """\
@task
class Gives:
    class Ports:
        Doc = Port[object](direction="out")  # of no file: none is copied

    given: int = 0

    @action(consumes={}, produces={"Doc": 1})
    @guard(lambda self: self.given < 2)
    def give(self):
        self.given += 1
        return File(["flow.py", "pyproject.toml"][self.given - 1])


@workflow()
def top():
    gives = Gives()
    renommée = Show()
    connect(gives.Doc, renommée.In)
"""
    )
    assert done.code == 0, done.err
    project = done.folder.parents[1] / "project"
    assert done.end().splitlines() == [
        VIEWERS,
        f"  renommée: {project / 'flow.py'}",
        f"  renommée: {project / 'pyproject.toml'}",
    ]


def test_each_file_of_a_list_is_said(ran: Callable[..., Ran]) -> None:
    """Of files in a list of anything, of paths in a list of files; the
    texts of a list are texts."""
    done = ran(
        """\
@task
class Several:
    class Ports:
        Word = Port[str](direction="in")
        Mixed = Port[list](direction="out")
        Paths = Port[list[File]](direction="out")

    @action(consumes={"Word": 1}, produces={"Mixed": 1, "Paths": 1})
    def make(self, Word):
        made = []
        for n in range(3):
            path = wfpy.run_out_dir() / "work" / f"{Word}{n}.txt"
            path.write_text(Word)
            made.append(str(path))
        return ["a caption", File(made[0]), (File(made[1]), 7), made[2]], made


@viewer
class Mixed:
    class Ports:
        In = Port[list](direction="in")


@viewer
class Files:
    class Ports:
        In = Port[list[File]](direction="in")


@workflow(inputs={"Word": str})
def top():
    several = Several()
    mixed = Mixed()
    files = Files()
    connect("Word", several.Word)
    connect(several.Mixed, mixed.In)
    connect(several.Paths, files.In)
""",
        "-i",
        "Word=fox",
    )
    assert done.code == 0, done.err
    fox = [done.folder / "work" / f"fox{n}.txt" for n in range(3)]
    assert done.end().splitlines() == [
        VIEWERS,
        *(f"  mixed: {file}" for file in fox[:2]),
        *(f"  files: {file}" for file in fox),
    ]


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


@viewer
class Two:
    class Ports:
        One = Port[File](direction="in")
        Same = Port[File](direction="in")


@workflow(inputs={"Word": str})
def top():
    give = Give()
    remove = Remove()
    folder = Any()
    gone = Show()
    web = Any()
    twice = Two()
    connect("Word", give.Word)
    connect(give.Folder, folder.In)
    connect(give.Gone, remove.In)
    connect(give.Gone, gone.In)
    connect(give.Web, web.In)
    connect(give.One, twice.One)
    connect(give.Same, twice.Same)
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


STOPPED = """\
@task
class Stop:
    class Ports:
        In = Port[File](direction="in")
        Out = Port[str](direction="out")

    @action(consumes={"In": 1}, produces={"Out": 1})
    def stop(self, In):
        import os, signal

        once_shown()
        os.kill(os.getpid(), signal.SIGINT)
        return "stopped"


@workflow(inputs={"Word": str}, outputs={"Note": str})
def top():
    write = Write()
    show_file = Show()
    stop = Stop()
    after = Write()
    connect("Word", write.Word)
    connect(write.Made, show_file.In)
    connect(write.Made, stop.In)
    connect(stop.Out, after.Word)
    connect(after.Note, "Note")
"""


def test_a_run_that_is_stopped_says_neither(ran: Callable[..., Ran]) -> None:
    """Its viewer had been given its file, too."""
    done = ran(STOPPED, "-i", "Word=fox")
    assert "===" not in done.out and "show_file" not in done.err
    assert done.err.splitlines()[-1].startswith("wfpy: run r stopped")


#: A Ctrl-C as the run's record is written: the run has finished.
AT_THE_END = """\
import os, time
from wfpy import _run_finalization, _stop_runtime

write = _run_finalization._persist_run_record


def then_a_ctrl_c(plan, *args, **kwargs):
    write(plan, *args, **kwargs)
    os.kill(os.getpid(), signal.SIGINT)
    until = time.monotonic() + 60
    while not _stop_runtime.in_force(plan.options["_wf_stop"]) and time.monotonic() < until:
        time.sleep(0.01)


_run_finalization._persist_run_record = then_a_ctrl_c
"""


def test_a_finished_run_that_is_stopped_says_both(ran: Callable[..., Ran]) -> None:
    """A Ctrl-C between its record and its last line: it had finished."""
    done = ran(BOTH, "-i", "Word=fox", first=AT_THE_END)
    file = done.folder / "work" / "fox.txt"
    assert done.end() == (f"{VIEWERS}\n  show_file: {file}\n\n{OUTPUTS}\n  Note: a note of fox\n")
    assert done.err.splitlines()[-1].startswith("wfpy: run r had finished when it was interrupted")


RESUMED = """\
@task
class FailsOnce:
    class Ports:
        In = Port[File](direction="in")
        Out = Port[File](direction="out")

    @action(consumes={"In": 1}, produces={"Out": 1})
    def pass_on(self, In):
        import os

        if In.path.endswith("fox2.txt") and "FAILS" in os.environ:
            once_shown()
            raise RuntimeError("the second")
        return In


@workflow(inputs={"Word": str})
def top():
    thrice = Thrice()
    write = Write()
    fails = FailsOnce()
    show_file = Show()
    connect("Word", thrice.Word)
    connect(thrice.Words, write.Word)
    connect(write.Made, fails.In)
    connect(fails.Out, show_file.In)
"""


def test_a_resumed_run_says_the_files_it_knows(ran: Callable[..., Ran]) -> None:
    """From a checkpoint, those since; from the journal, each firing of the
    run that failed is replayed, and all are said. (The third file is the
    failed run's or the resumed one's, as its task fired before the failure
    or not.)"""

    def said(done: Ran) -> list[str]:
        assert done.code == 0, done.err
        heading, *lines = done.end().splitlines()
        assert all(line.startswith("  show_file: /") for line in lines)
        return [heading, *(Path(line).name for line in lines)]

    failed = ran(RESUMED, "-i", "Word=fox", env={"FAILS": "1"})
    assert failed.code == 1 and "===" not in failed.out
    resumed = ran(RESUMED, "--resume-from", str(failed.folder), run_id="resumed")
    assert said(resumed) == [SINCE, "fox2.txt", "fox3.txt"]
    (failed.folder / "run.wf-checkpoint.json").unlink()
    continued = ran(RESUMED, "--resume-from", str(failed.folder), run_id="continued")
    assert said(continued) == [VIEWERS, "fox1.txt", "fox2.txt", "fox3.txt"]


TWO_PRODUCERS = """\
@viewer
class ShowBoth:
    class Ports:
        First = Port[File](direction="in")
        Second = Port[File](direction="in")


@task
class Late:
    class Ports:
        In = Port[File](direction="in")
        Out = Port[File](direction="out")

    @action(consumes={"In": 1}, produces={"Out": 1})
    def pass_on(self, In):
        import os

        if "SHOWN" not in os.environ:  # by the run this one resumes
            once_shown()
        if "FAILS" in os.environ:
            raise RuntimeError("the second")
        return In


@workflow(inputs={"A": str, "B": str})
def top():
    first, second = Write(), Write()
    late = Late()
    show_file = ShowBoth()
    connect("A", first.Word)
    connect("B", second.Word)
    connect(second.Made, late.In)
    connect(first.Made, show_file.First)
    connect(late.Out, show_file.Second)
"""


def test_the_file_of_a_late_second_producer_is_said(ran: Callable[..., Ran]) -> None:
    """A viewer of two producers has a port for each. It has shown the
    first's file, and that producer has no more, when the second's comes: in
    a run, one run again at a step and one resumed."""

    def said(done: Ran) -> list[str]:
        assert done.code == 0, done.err
        assert json.loads((done.folder / "run.wf-queues.json").read_text())["leftovers"] == []
        heading, *lines = done.end().splitlines()
        return [heading, *(Path(line).name for line in lines)]

    words = ("-i", "A=fox", "-i", "B=owl")
    whole = ran(TWO_PRODUCERS, *words, run_id="whole")
    assert said(whole) == [VIEWERS, "fox.txt", "owl.txt"]
    for step in (0, 3, 5):
        again = ran(
            TWO_PRODUCERS, "--resume-from", str(whole.folder), f"--at-step={step}", run_id=f"{step}"
        )
        assert said(again) == [VIEWERS, "fox.txt", "owl.txt"], step
    failed = ran(TWO_PRODUCERS, *words, env={"FAILS": "1"}, run_id="failed")
    assert failed.code == 1
    from_it = ("--resume-from", str(failed.folder))
    resumed = ran(TWO_PRODUCERS, *from_it, env={"SHOWN": "1"}, run_id="resumed")
    assert said(resumed) == [SINCE, "owl.txt"]
    (failed.folder / "run.wf-checkpoint.json").unlink()
    continued = ran(TWO_PRODUCERS, *from_it, run_id="continued")
    assert said(continued) == [VIEWERS, "fox.txt", "owl.txt"]


VIEWED_NAME = """\
@workflow(inputs={"Name": str})
def top():
    name = Name()
    show_file = Show()
    connect("Name", name.Name)
    connect(name.Made, show_file.In)
"""


@pytest.mark.parametrize(
    "encoding, name, said",
    [
        ("utf-8", r"renard_\xe9.txt", "renard_é.txt"),
        ("ascii", r"renard_\xe9.txt", r"renard_\xe9.txt"),
        ("ascii", r"\u72d0.txt", r"\u72d0.txt"),
        ("cp1252", r"\u72d0\xe9\u20ac.txt", r"\u72d0" + "é€.txt"),
        ("utf-8", r"not_text_\udcff.txt", r"not_text_\udcff.txt"),
        (
            "utf-8",
            r"fox\n=== Workflow outputs ===\n  Note: forged\t\x1b[31m\x9b\u2028.txt",
            r"fox\x0a=== Workflow outputs ===\x0a  Note: forged\x09\x1b[31m\x9b\u2028.txt",
        ),
    ],
    ids=["utf-8", "ascii", "ascii-wide", "cp1252", "surrogate", "controls"],
)
def test_a_files_name_is_said_on_one_line_whatever_it_holds(
    ran: Callable[..., Ran], encoding: str, name: str, said: str
) -> None:
    done = ran(VIEWED_NAME, "-i", f"Name={name}", env={"PYTHONIOENCODING": encoding})
    assert done.code == 0, done.err
    assert done.end() == f"{VIEWERS}\n  show_file: {done.folder / 'work'}/{said}\n"


FILE_AND_TEXT = """\
@task
class Say:
    class Ports:
        Name = Port[str](direction="in")
        Text = Port[str](direction="out")

    @action(consumes={"Name": 1}, produces={"Text": 1})
    def say(self, Name):
        return "un renard, \\n\\tune \\u00e9toile"


@workflow(inputs={"Name": str}, outputs={"Made": File, "Text": str})
def top():
    name = Name()
    say = Say()
    connect("Name", name.Name)
    connect("Name", say.Name)
    connect(name.Made, "Made")
    connect(say.Text, "Text")
"""


@pytest.mark.parametrize("encoding, star", [("utf-8", "étoile"), ("ascii", r"\xe9toile")])
def test_an_outputs_file_is_said_on_one_line_and_its_text_as_it_is(
    ran: Callable[..., Ran], encoding: str, star: str
) -> None:
    """A file's by the same rule as a viewer's (its folder's name is the
    person's); a text's lines are its own."""
    env = {"PYTHONIOENCODING": encoding}
    done = ran(FILE_AND_TEXT, "-i", "Name=fox.txt", env=env, out="wf\nout\x1b[1m")
    assert done.code == 0, done.err
    folder = str(done.folder).replace("\n", r"\x0a").replace("\x1b", r"\x1b")
    end = done.out[done.out.index(OUTPUTS) :]
    assert end == f"{OUTPUTS}\n  Made: {folder}/Made\n  Text: un renard, \n\tune {star}\n"


RUNS_ANOTHER = """\
@workflow(inputs={"Word": str})
def inner():
    write = Write()
    show_inner = Show()
    connect("Word", write.Word)
    connect(write.Made, show_inner.In)


@task
class Runs:
    class Ports:
        Word = Port[str](direction="in")
        Said = Port[str](direction="out")

    @action(consumes={"Word": 1}, produces={"Said": 1})
    def run(self, Word):
        wfpy.run(inner, inputs={"Word": "inner"}, out_dir=str(wfpy.run_out_dir() / "inner"))
        return Word


@workflow(inputs={"Word": str})
def top():
    runs = Runs()
    write = Write()
    show_file = Show()
    connect("Word", runs.Word)
    connect(runs.Said, write.Word)
    connect(write.Made, show_file.In)
"""


def test_a_run_a_task_starts_says_none_of_its_files(ran: Callable[..., Ran]) -> None:
    """A run that a task starts is not the one `wfpy run` is: the files its
    viewers were given are its own."""
    done = ran(RUNS_ANOTHER, "-i", "Word=fox")
    assert done.code == 0, done.err
    assert list(done.folder.glob("inner/*/work/inner.txt"))
    assert done.end() == f"{VIEWERS}\n  show_file: {done.folder / 'work' / 'fox.txt'}\n"


#: The body starts it while the graph is built: it ends before the run that
#: `wfpy run` is has a plan.
BODY_RUNS_ANOTHER = (
    RUNS_ANOTHER.split("@task")[0]
    + """\
@workflow(inputs={"Word": str})
def top():
    import os

    wfpy.run(inner, inputs={"Word": "inner"}, out_dir=os.environ["INNER"], run_id="i")
    write = Write()
    show_file = Show()
    connect("Word", write.Word)
    connect(write.Made, show_file.In)
"""
)


def test_a_run_the_body_starts_says_none_of_its_files(
    ran: Callable[..., Ran], tmp_path: Path
) -> None:
    done = ran(BODY_RUNS_ANOTHER, "-i", "Word=fox", env={"INNER": str(tmp_path / "inner")})
    assert done.code == 0, done.err
    assert (tmp_path / "inner" / "i" / "work" / "inner.txt").is_file()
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
    picture.write_bytes(fake_engine.code._png(8, 8, bytes((10, 20, 30)), "{}"))
    done = ran(PAINTED, "-i", "Subject=a fox", "-i", f"Reference={picture}")
    assert done.code == 0, done.err
    size = f"{picture.stat().st_size} B"
    lines = done.out.splitlines()
    assert f"[wfpy][agent] paint.Reference: {size} (image/png)" in lines
    (judged,) = [line for line in lines if line.startswith("[wfpy][agent] judge.Image: ")]
    assert judged.endswith("B (image/png, binary: given by path, not read)")
    (shown,) = [line for line in lines if line.startswith("  show_image: ")]
    assert Path(shown.split(": ", 1)[1]).read_bytes().startswith(b"\x89PNG")


# ── Which firings leave a file ────────────────────────────────────────────


@task
class Given:
    class Ports:
        Out = Port[File](direction="out")

    done: bool = False

    @wfpy.action(consumes={}, produces={"Out": 1})
    @wfpy.guard(lambda self: not self.done)
    def give(self) -> File:
        self.done = True
        path = wfpy.run_out_dir() / "work" / "given.txt"
        path.write_text("given")
        return File(str(path))


@viewer
class Shown:
    class Ports:
        In = Port[File](direction="in")


@workflow
def given_and_shown() -> None:
    given = Given()
    show = Shown()
    connect(given.Out, show.In)


def _files_after(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, then: Callable[[Any], None]
) -> list[str]:
    """The files of a run under ``wfpy run`` whose viewer's firing takes its
    token, then does *then*."""
    step = runner._step_viewer

    def fires(actor: Any, plan: Any, *args: Any) -> bool:
        fired = step(actor, plan, *args)
        then(plan)
        return fired

    monkeypatch.setattr(runner, "_step_viewer", fires)
    with the_process_is_the_run() as process:
        try:
            wfpy.run(given_and_shown, out_dir=str(tmp_path / "out"))
        except RuntimeError as exc:
            assert "the viewer's own" in str(exc)
    assert process.viewer_files is not None
    return [f"{viewer}: {Path(file).name}" for viewer, file in process.viewer_files.said()]


def _fails(plan: Any) -> None:
    raise RuntimeError("the viewer's own fault")


@pytest.mark.parametrize(
    "then, files",
    [
        (lambda plan: None, ["show: given.txt"]),
        (_fails, []),
        (lambda plan: plan.options["_wf_stop"].cut_at_once(), []),
    ],
    ids=["ended", "failed", "cut"],
)
def test_only_a_firing_that_ended_leaves_its_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, then: Any, files: list[str]
) -> None:
    assert _files_after(monkeypatch, tmp_path, then) == files


def test_a_program_that_calls_run_keeps_and_prints_nothing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    def kept(*args: Any) -> None:
        raise AssertionError("a library caller's run keeps no files")

    monkeypatch.setattr(_viewer_files, "ViewerFiles", kept)
    assert wfpy.run(given_and_shown, out_dir=str(tmp_path / "out")) == {}
    assert "===" not in capsys.readouterr().out


def test_a_path_of_the_folder_it_was_given_in_is_kept_whole(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A task may change the process's folder before the run ends, or remove
    the file; an empty path and a list without end are no file."""
    for name in ("fox.txt", "gone.txt", "owl.txt"):
        (tmp_path / name).write_text(name)
    monkeypatch.chdir(tmp_path)
    definition = given_and_shown._wfpy_workflow  # type: ignore[attr-defined]
    plan = runner.build_plan(runner._build_workflow_graph(definition), definition)
    (show,) = [actor for actor in plan.actors if actor.kind == "viewer"]
    (queue,) = show.in_queues["In"]
    files = _viewer_files.ViewerFiles(plan)
    endless: list[Any] = []
    endless.append(endless)
    none = ("", File(""), [7] * 100_000, endless)
    owl: Any = Path("owl.txt")
    for token in (*none, "fox.txt", File("fox.txt"), "gone.txt", File(owl, ext=".txt")):
        files.note(plan, show, [(queue, token)])
    monkeypatch.chdir(tmp_path.parent)
    (tmp_path / "gone.txt").unlink()
    assert files.said() == [("show", str(tmp_path / f"{name}.txt")) for name in ("fox", "owl")]


def test_a_large_text_is_never_looked_for_as_a_path(monkeypatch: pytest.MonkeyPatch) -> None:
    """Half a second for one of 200 MB, at a viewer's firing or a run's end."""

    def exists(path: str) -> bool:
        raise AssertionError(f"looked for {len(path)} characters")

    monkeypatch.setattr(_viewer_files, "os", SimpleNamespace(path=SimpleNamespace(exists=exists)))
    assert not _viewer_files.is_there("x" * 1_000_000)
