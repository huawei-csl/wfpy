"""The files a run makes for the ports of its nodes, whatever a port is named.

A name is never a path: with any name at all the run gives its outputs, each
file is in the folder of the run, and two names have two files.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from wfpy import File, Port, agent, run
from wfpy._agent_io_runtime import _materialize_agent_file_outputs
from wfpy._agent_staging_runtime import _stage_cli_inputs
from wfpy._agent_validation_runtime import validation_file_name
from wfpy._file_names import MOST_BYTES, name_part, output_file
from wfpy.cli import _find_workflows, _load_module

NAMES = {
    "a slash": "the/doc",
    "up": "../x",
    "up and up": "../../../../../x",
    "absolute": "/ABSOLUTE/x",
    "backslash": "..\\x",
    "NUL": "a\0b",
    "newline": "a\nb",
    "dot": ".",
    "dots": "..",
    "long": "é" * 200,
    "surrogate": "a\ud800",
    "none": "",
    "a space": "the doc",
    "plain": "Doc",
}


@pytest.mark.parametrize("name", NAMES.values(), ids=NAMES)
def test_a_name_is_one_part_of_a_files_name(tmp_path: Path, name: str) -> None:
    part = name_part(name)
    file = tmp_path / part
    file.write_text("x")
    assert file.parent == tmp_path and [f.name for f in tmp_path.iterdir()] == [part]
    assert len(part.encode()) <= MOST_BYTES + 9 and part.isprintable()
    assert output_file(tmp_path, "a", name, 3, ".md").name == f"a__{part}__3.md"


def test_a_name_a_file_can_have_is_kept() -> None:
    for name in ("Doc", "the doc", "données", "a.b", ".x", "a:b", "a-b", "x" * MOST_BYTES):
        assert name_part(name) == name


def test_two_names_have_two_files() -> None:
    names = [*NAMES.values(), "the_doc", "the\\doc", "the\ndoc", "_", "__", "é" * 201]
    assert len({name_part(name) for name in names}) == len(names)
    assert name_part("the/doc") == name_part("the/doc") == "the_doc-36c9f1cb"


FLOW = """
import os
from pathlib import Path
from wfpy import File, Port, action, agent, connect, task, tool, workflow

HERE = Path(__file__).parent
NAME = {name!r}


@task
class Give:
    class Ports:
        In = Port[str](direction="in")
        A = Port[File](direction="out", ext=".txt", name=NAME)

    @action(consumes={{"In": 1}}, produces={{"A": 1}})
    def go(self, text: str) -> str:
        (HERE / "given.txt").write_text(text)
        return str(HERE / "given.txt")


@agent(transport="codex-cli", prompt="Say it")
class Say:
    class Ports:
        A = Port[File](direction="in", name=NAME)
        B = Port[File](direction="out", ext=".txt", name=NAME)


@tool(cmd="cp", args=["{{in.A}}", "{{out.B}}"])
class Copy:
    class Ports:
        A = Port[File](direction="in", name=NAME)
        B = Port[File](direction="out", ext=".txt", name=NAME)


@workflow(inputs={{"In": str}}, outputs={{NAME: File(ext=".txt"), "Said": File(ext=".txt")}})
def child():
    g = Give()
    s = Say()
    c = Copy()
    connect("In", g.In)
    connect(g.A, c.A)
    connect(g.A, s.A)
    connect(c.B, NAME)
    connect(s.B, "Said")


@workflow(
    inputs={{"In": str}},
    outputs={{NAME: File(ext=".txt"), NAME + "/text": str, "Said": File(ext=".txt")}},
)
def flow():
    c = child()
    connect("In", c.In)
    connect(getattr(c, NAME), NAME)
    connect(c.Said, "Said")
    connect("In", NAME + "/text")
"""


@pytest.mark.parametrize(
    "name", [n for n in NAMES.values() if n], ids=[k for k in NAMES if k != "none"]
)
def test_every_file_of_a_run_is_in_its_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    """A task's, a tool's and an agent's, a nested workflow's and the run's
    own, of a file and of text."""
    project = tmp_path / "a" / "b" / "project"
    project.mkdir(parents=True)
    source = project / "flow.py"
    source.write_text(FLOW.format(name=name), encoding="utf-8")
    flow = _find_workflows(_load_module(str(source)))["flow"]
    monkeypatch.setattr("wfpy.runner._invoke_agent", lambda *a, **k: ("said", [], None, {}))

    out = run(flow, {"In": "hi"}, out_dir=project / "runs", run_id="r")

    assert out[name + "/text"] == ["hi"]
    given = {port: Path(str(out[port][0])) for port in (name, "Said")}
    assert {port: file.read_text() for port, file in given.items()} == {name: "hi", "Said": "said"}
    folder = project / "runs" / "r"
    files = [file for file in tmp_path.rglob("*") if file.is_file()]
    made = {file.relative_to(folder).as_posix() for file in files if file.is_relative_to(folder)}
    made = {f for f in made if not f.startswith(("run.wf", "agent-debug/"))}
    part, text = name_part(name), name_part(name + "/text")
    inner = "work/c__wf"
    (staged,) = [f for f in made if f.startswith(f"work/agent-inputs/s/{part}__g__")]
    assert made == {
        f"{part}.txt",
        "Said.txt",
        f"{text}.json",
        f"work/c__{part}__0.txt",
        "work/c__Said__0.txt",
        f"{inner}/g__{part}__0.txt",
        f"{inner}/c__{part}__0.txt",
        f"{inner}/s__{part}__0.txt",
        staged,
    }
    outside = {f.name for f in files if not f.is_relative_to(folder) and f.suffix != ".pyc"}
    assert outside == {"flow.py", "given.txt", "run-log.jsonl"}


@pytest.mark.parametrize("name", NAMES.values(), ids=NAMES)
def test_the_files_an_agent_is_given_are_in_its_folder(tmp_path: Path, name: str) -> None:
    """Named after the port, and one a JSON input names after its keys."""
    source, staged = tmp_path / "source", tmp_path / "work" / "staged"
    source.mkdir()
    staged.mkdir(parents=True)
    (source / "x.txt").write_text("the text")
    listed: dict[str, Any] = {name: {"path": str(source / "x.txt")}}
    (source / "list.json").write_text(json.dumps(listed))
    files = {name: {"path": str(source / "list.json")}}

    _stage_cli_inputs(files, {}, staged, {})

    given = Path(files[name]["path"])
    assert given.parent == staged
    ((_, inner),) = json.loads(given.read_text()).items()
    assert Path(inner["path"]).parent == staged
    assert Path(inner["path"]).read_text() == "the text"
    assert {f.parent for f in tmp_path.rglob("*") if f.is_file()} == {source, staged}


CHECKED = """
import sys
from wfpy import File, Port, agent, connect, workflow

SAY = "import sys; open(sys.argv[1], 'a').write(sys.argv[2] + chr(10))"
CHECK = {{"cmd": sys.executable, "args": ["-c", SAY, {log!r}, "{{file}}"]}}


@agent(prompt="Say it", useSkill=False, output_validators=[CHECK])
class Say:
    class Ports:
        In = Port[str](direction="in")
        A = Port[File](direction="out", ext=".xml", name={name!r}, validate=["xml.wellFormed"])


@workflow(inputs={{"In": str}}, outputs={{"Out": File(ext=".xml")}})
def flow():
    s = Say()
    connect("In", s.In)
    connect(s.A, "Out")
"""


@pytest.mark.parametrize("name", ["the/doc", "../x", "/ABSOLUTE/x", ".."])
def test_an_agents_file_is_checked_whatever_its_port_is_named(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    """By the agent's `output_validators`, and by the port's `validate`."""
    log, source = tmp_path / "log.txt", tmp_path / "flow.py"
    source.write_text(CHECKED.format(name=name, log=str(log)), encoding="utf-8")
    flow = _find_workflows(_load_module(str(source)))["flow"]
    monkeypatch.setenv("WF_PORT_VALIDATION_MODE", "enforce")
    said = ["<a/>", "<a>"]
    monkeypatch.setattr("wfpy.runner._invoke_agent", lambda *a, **k: (said.pop(0), [], None, {}))

    out = run(flow, {"In": "hi"}, out_dir=tmp_path / "runs", run_id="good")
    with pytest.raises(RuntimeError, match="Output validation failed on s"):
        run(flow, {"In": "hi"}, out_dir=tmp_path / "runs", run_id="bad")

    assert Path(str(out["Out"][0])).read_text() == "<a/>"
    checked = [Path(line) for line in log.read_text().splitlines()]
    work = tmp_path / "runs" / "good" / "work"
    assert checked[0] == work / f"s__{name_part(name)}__0.xml"


class _Named:
    def __init__(self, ext: str) -> None:
        self.ext = ext


@pytest.mark.parametrize("name", ["the/doc", "../x", ".."])
def test_the_file_an_agent_saved_its_reply_in_is_found(tmp_path: Path, name: str) -> None:
    """Its reply tells of the code, and the file it was told to save has it."""
    code = "int main(void) { return 0; }\n" * 10
    (tmp_path / validation_file_name(name, _Named(".c"))).write_text(code)
    (tmp_path / "kernel.c").write_text("another\n" * 20)

    @agent(prompt="x", useSkill=False)
    class Say:
        class Ports:
            A = Port[File](direction="out", ext=".c", name=name)

    meta = Say._wfpy_meta  # type: ignore[attr-defined]
    told = "The code is written."
    made = _materialize_agent_file_outputs(
        meta.output_ports, {}, told, "s", 0, tmp_path, {}, meta.agent_spec, is_multi_output=False
    )
    assert Path(made[name]).parent == tmp_path and Path(made[name]).read_text() == code


TOKENS = """
from wfpy import Port, action, connect, task, workflow


@task
class Give:
    class Ports:
        In = Port[str](direction="in")
        A = Port[list](direction="out", name="\u00e9")
        B = Port[list](direction="out", name="\u00e8")

    @action(consumes={"In": 1}, produces={"A": 1, "B": 1})
    def go(self, text: str) -> dict:
        return {"A": [1], "B": [2]}


@task
class Take:
    class Ports:
        A = Port[list](direction="in", name="\u00e9")
        B = Port[list](direction="in", name="\u00e8")
        Out = Port[str](direction="out")

    @action(consumes={"A": 1, "B": 1}, produces={"Out": 1})
    def go(self, a: list, b: list) -> str:
        return f"{a} {b}"


@workflow(inputs={"In": str}, outputs={"Out": str})
def flow():
    a = Give()
    b = Take()
    connect("In", a.In)
    connect(a.A, b.A)
    connect(a.B, b.B)
    connect(b.Out, "Out")
"""


def test_the_tokens_of_two_queues_are_in_two_files(tmp_path: Path) -> None:
    """What the queue trace and the viewer show of a value that is no text."""
    source = tmp_path / "flow.py"
    source.write_text(TOKENS, encoding="utf-8")
    flow = _find_workflows(_load_module(str(source)))["flow"]
    assert run(flow, {"In": "hi"}, out_dir=tmp_path / "runs", run_id="r") == {"Out": ["[1] [2]"]}
    (trace,) = tmp_path.rglob("run.wf-queues.json")
    queues = json.loads(trace.read_text(encoding="utf-8"))["steps"][0]["queueSizes"]
    shown = {
        queue["queueId"]: json.loads(Path(queue["lastToken"]).read_text())
        for queue in queues
        if queue["queueId"].startswith("a.")
    }
    assert shown == {"a.é-->b.é": [1], "a.è-->b.è": [2]}
