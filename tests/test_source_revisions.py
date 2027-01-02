"""A drawing says which text of each file it shows (``meta.sourceRevisions``),
and an edit made on it gives the word back (``expectedRevision``).

The id of a block is its number in the workflow's body. Where the file had just
changed and its diagram was not drawn again yet, an edit of ``block:1`` was made
on another block, without a word. With the word of the drawing it is refused:
the word is that of the text that was drawn, read before the file is imported.
All that a drawing shows of a file is of that one text, whoever saves the file
while the drawing is made.
"""

from __future__ import annotations

import json
import linecache
import sys
from pathlib import Path
from typing import Any

import pytest

from wfpy import cli, rewrite
from wfpy._source_bytes import revision_of
from wfpy.sidecar import _handle_request

TASK = """from wfpy import Port, connect, task, workflow


@task
class A:
    class Ports:
        In = Port[str](direction="in")
        Out = Port[str](direction="out")

    def action(self, x: str) -> str:
        return x


"""
BLOCK = """@workflow(inputs={"Text": str}, outputs={"Result": str})
def flow(fast: bool = True):
    a = A()
    connect("Text", a.In)
    if fast:
        connect(a.Out, "Result")
"""
PARENT = """from child import flow
from wfpy import connect, workflow


@workflow(inputs={"Text": str}, outputs={"Result": str})
def top(fast: bool = True):
    if fast:
        inner = flow()
    connect("Text", inner.Text)
    connect(inner.Result, "Result")
"""
OF_A_CLASS = """from wfpy import Port, workflow


@workflow
class Flow:
    class Ports:
        Text = Port[str](direction="in")
        Result = Port[str](direction="out")

    connections = [("Text", "Result")]
"""
REFUSED = (
    "The file has changed since this diagram was drawn. Wait for the new drawing, then try again."
)


def _plan(
    file: Path, *options: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> dict[str, Any]:
    """The document that `wfpy plan` prints of the file, named from its folder."""
    monkeypatch.chdir(file.parent)
    for name in ("child", file.stem):  # another test's of the name
        sys.modules.pop(name, None)
    argv = ["wfpy", "plan", file.name, "--format", "graph", *options]
    monkeypatch.setattr(sys, "argv", argv)
    cli.main()
    document: dict[str, Any] = json.loads(capsys.readouterr().out)
    return document


def _ask(file: Path, op: str, **args: Any) -> Any:
    return _handle_request({"file": str(file), "op": op, "args": args})


def _word(file: Path) -> str:
    return revision_of(file.read_text(encoding="utf-8"))


#: The file, and the options of `wfpy plan` that draw it.
DRAWN: dict[str, tuple[str, tuple[str, ...]]] = {
    "plain": (TASK + BLOCK, ()),
    "unbuilt": (TASK + BLOCK.replace("= True", "= False"), ("--unbuilt",)),
    "hierarchy": (TASK + BLOCK, ("--hierarchy",)),
    "a-class": (OF_A_CLASS, ()),
    "a-body-that-stops": (TASK + BLOCK + "    nothing_here()\n", ("--best-effort",)),
    "a-refused-body": (TASK + BLOCK + "    connect('Text', a.In)\n", ("--best-effort",)),
    "no-import": ("import not_there\n" + TASK + BLOCK, ("--best-effort",)),
    "a-syntax-fault": (TASK + BLOCK + "    x = = 3\n", ("--best-effort",)),
}


@pytest.mark.parametrize("form", DRAWN)
def test_every_drawing_says_the_text_it_shows(
    tmp_path: Path, form: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    text, options = DRAWN[form]
    file = tmp_path / "drawn_flow.py"
    file.write_text(text, encoding="utf-8")
    graph = _plan(file, *options, monkeypatch=monkeypatch, capsys=capsys)["graph"]
    assert graph["meta"]["sourceRevisions"] == {str(file): _word(file)}
    frames = [frame for frame in graph["subgraphs"] if frame["id"] != "scope:root"]
    assert [frame["source"]["file"] for frame in frames] == [str(file)] * len(frames)
    assert bool(frames) == (form != "a-class")

    answer = _ask(file, "exportWorkflowGraph", workflow="Flow" if form == "a-class" else "flow")
    assert answer.diagnostic["graph"]["meta"]["sourceRevisions"] == {str(file): _word(file)}
    assert answer.revision == _word(file)


def test_a_drawing_says_each_file_of_its_workflows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The graph of the whole has the file of each workflow below it, and the
    graph of a nested one has its own."""
    child, parent = tmp_path / "child.py", tmp_path / "parent_flow.py"
    child.write_text(TASK + BLOCK, encoding="utf-8")
    parent.write_text(PARENT, encoding="utf-8")
    of_child = {str(child): _word(child)}
    both = {str(parent): _word(parent), **of_child}

    document = _plan(parent, "--hierarchy", monkeypatch=monkeypatch, capsys=capsys)
    assert document["graph"]["meta"]["sourceRevisions"] == both
    (inner,) = document["hierarchy"]["children"]
    assert inner["graph"]["graph"]["meta"]["sourceRevisions"] == of_child

    alone = _plan(parent, "--workflow", "flow", monkeypatch=monkeypatch, capsys=capsys)
    assert alone["graph"]["meta"]["sourceRevisions"] == of_child

    exported = _ask(parent, "exportWorkflowGraph", workflow="top").diagnostic["graph"]
    assert exported["meta"]["sourceRevisions"] == both
    (nested,) = exported["children"]
    assert nested["graph"]["meta"]["sourceRevisions"] == of_child


#: What saves the file again with a block above the one it has, as a person does
#: while its diagram is being drawn.
SAVED_AGAIN = (
    "__import__('pathlib').Path(__file__).write_text(__import__('pathlib')"
    ".Path(__file__).with_name('next.txt').read_text())\n"
)
#: Where: as the file is imported, as the body runs, and before its import fails.
MEANWHILE = {
    "at-the-import": SAVED_AGAIN + TASK + BLOCK,
    "in-the-body": TASK + BLOCK + "    " + SAVED_AGAIN,
    "before-the-import-fails": SAVED_AGAIN + "import not_there\n" + TASK + BLOCK,
}


@pytest.mark.parametrize("when", MEANWHILE)
def test_the_word_is_of_the_text_from_before_the_import(
    tmp_path: Path, when: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A file that is saved while it is drawn: the word is the old text's, so an
    edit made on that drawing is refused, and one made on the next is not."""
    file = tmp_path / "saved_flow.py"
    file.write_text(MEANWHILE[when], encoding="utf-8")
    first = "    if not fast:\n        pass\n"
    saved = TASK + BLOCK.replace("    a = A()\n", first + "    a = A()\n")
    (tmp_path / "next.txt").write_text(saved, encoding="utf-8")
    old = _word(file)

    drawn = _plan(file, "--best-effort", monkeypatch=monkeypatch, capsys=capsys)["graph"]
    assert file.read_text(encoding="utf-8") == saved
    assert drawn["meta"]["sourceRevisions"] == {str(file): old}

    edit = {"workflow": "flow", "scope": "block:1", "title": "not fast"}
    answer = _ask(file, "updateScope", **edit, expectedRevision=old)
    assert (answer.status, answer.message) == ("error", REFUSED)
    assert answer.diagnostic == {
        "code": "concurrent_source_modification",
        "expectedRevision": old,
        "actualRevision": _word(file),
    }
    assert file.read_text(encoding="utf-8") == saved

    again = _plan(file, "--best-effort", monkeypatch=monkeypatch, capsys=capsys)["graph"]
    edit["scope"] = "block:2"
    answer = _ask(
        file, "updateScope", **edit, expectedRevision=again["meta"]["sourceRevisions"][str(file)]
    )
    assert answer.status == "ok"
    assert file.read_text(encoding="utf-8") == saved.replace("    if fast:", "    if not fast:")


#: Saves each file again that has its next text beside it, and none otherwise.
SAVES = """for next_text in __import__('pathlib').Path(__file__).parent.glob('*.next'):
    next_text.with_suffix('.py').write_text(next_text.read_text())
"""
#: A node at the top of the body, and the text in which it is moved into the part
#: that is not built, below lines that move everything.
AT_THE_TOP = """@workflow(inputs={"Text": str}, outputs={"Result": str})
def flow(fast: bool = True):
    a = A()
    free = A()
    connect("Text", a.In)
    if fast:
        connect(a.Out, "Result")
    else:
        other = made()
        connect(a.Out, other.In)
"""
IN_THE_PART = (
    AT_THE_TOP.replace("    free = A()\n", "")
    .replace("    a = A()\n", "    # One line,\n    # and one more.\n    a = A()\n")
    .replace("        other =", "        free = A()\n        other =")
)
HELPER = "def made():\n    return A()\n\n\n"
AGENT = """from wfpy import agent


@agent(prompt="say" + " it", transport="mock", mock_outputs={"Out": "said"})
class Draws:
    class Ports:
        In = Port[str](direction="in")
        Out = Port[str](direction="out")


"""
#: The file of the tasks with other lines above them, which one of them has too.
NEXT_TASK = TASK.replace("@task", "@task\nclass Early:\n    pass\n\n\n@task", 1)
#: What a run that stops has below the body, by the form of the plan; and where
#: the files are saved: as the file is imported, and as the body runs.
PLANS = {
    "plain": "",
    "--unbuilt": "",
    "--hierarchy": "",
    "--hierarchy --unbuilt": "",
    "--best-effort": "    nothing_here()\n",
    "--best-effort --unbuilt": "    connect('Text', a.In)\n",
    "--best-effort --hierarchy": "\n\nimport not_there\n",
}
SAVED_AT = [
    (form, nested, when)
    for form in PLANS
    for nested in (False, True)
    for when in ("at-the-import", "in-the-body")
    if (not nested or "--hierarchy" in form)
    and not ("import" in PLANS[form] and (nested or when == "in-the-body"))
]


@pytest.mark.parametrize(("form", "nested", "when"), SAVED_AT)
def test_a_drawing_shows_one_text_of_each_file(
    tmp_path: Path,
    form: str,
    nested: bool,
    when: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The nodes were of the text that was imported, and the parts not built, the
    lines and the expressions of the one the file had by then: a node that was
    moved between the two was drawn in both places. Each is the drawing of the
    file that nobody saves, whole."""
    parts = tmp_path / "parts_of_it.py"
    parts.write_text(TASK + HELPER + AGENT, encoding="utf-8")
    head = "from wfpy import connect, workflow\nfrom parts_of_it import A, Draws, made\n\n\n"

    def text(body: str) -> str:
        body = body.replace("    a = A()\n", "    a = Draws()\n") + PLANS[form]
        if when == "at-the-import":
            return head + SAVES + "\n\n" + body
        saves = "".join(f"    {line}\n" for line in SAVES.splitlines())
        return head + body.replace(" = True):\n", f" = True):\n{saves}")

    file = child = tmp_path / "drawn_flow.py"
    if nested:
        child = tmp_path / "child.py"
        file.write_text(PARENT, encoding="utf-8")
    child.write_text(text(AT_THE_TOP), encoding="utf-8")

    def plan() -> dict[str, Any]:
        sys.modules.pop("parts_of_it", None)
        options = form.split() if form != "plain" else []
        return _plan(file, *options, monkeypatch=monkeypatch, capsys=capsys)

    words = {str(one): _word(one) for one in (file, child)}
    alone = plan()
    assert len(alone["graph"]["nodes"]) > 2
    child.with_suffix(".next").write_text(text(IN_THE_PART), encoding="utf-8")
    parts.with_suffix(".next").write_text(NEXT_TASK + HELPER + AGENT, encoding="utf-8")
    drawn = plan()
    assert child.read_text(encoding="utf-8") == text(IN_THE_PART)
    assert drawn["graph"]["meta"]["sourceRevisions"] == words
    assert drawn == alone
    assert plan() != alone


def test_the_sidecars_drawing_shows_one_text_of_each_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A nested workflow's file is read for its ports, and again for its graph."""
    child, parent = tmp_path / "child.py", tmp_path / "parent_flow.py"
    child.write_text(TASK + BLOCK, encoding="utf-8")
    parent.write_text(PARENT, encoding="utf-8")
    alone = _ask(parent, "exportWorkflowGraph", workflow="top").diagnostic["graph"]
    draw = rewrite.engine_to_draw

    def saved_first(file: str) -> Any:
        child.write_text(TASK + BLOCK.replace("Text", "Words"), encoding="utf-8")
        return draw(file)

    monkeypatch.setattr(rewrite, "engine_to_draw", saved_first)
    assert _ask(parent, "exportWorkflowGraph", workflow="top").diagnostic["graph"] == alone
    monkeypatch.undo()
    assert _ask(parent, "exportWorkflowGraph", workflow="top").diagnostic["graph"] != alone


def test_a_file_that_the_project_writes_and_reloads_is_imported_as_it_is(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """One text of each file is the drawing's rule, and no rule of what a
    person's module imports. Python's own lines of the files are as before."""
    made = """import importlib, pathlib
written = pathlib.Path(__file__).with_name("written_tasks.py")
written.write_text("first = 1")
import written_tasks
written.write_text(written.with_name("tasks.txt").read_text())
importlib.reload(written_tasks)
A = written_tasks.A
"""
    (tmp_path / "tasks.txt").write_text(TASK, encoding="utf-8")
    file = tmp_path / "drawn_flow.py"
    file.write_text("from wfpy import connect, workflow\n" + made + BLOCK, encoding="utf-8")
    sys.modules.pop("written_tasks", None)
    graph = _plan(file, monkeypatch=monkeypatch, capsys=capsys)["graph"]
    (node,) = [node for node in graph["nodes"] if node["label"] == "a"]
    line = TASK.splitlines().index("class A:") + 1
    definition = {"file": str(tmp_path / "written_tasks.py"), "line": line}
    assert node["meta"]["referencedSource"] == definition
    assert not [name for name in linecache.cache if Path(name).parent == tmp_path]


def test_an_edit_goes_on_from_the_answer_of_the_one_before(tmp_path: Path) -> None:
    """Before the new drawing is there, the `revision` of an answer is the word
    for the file the edit left, whatever form the word is given in."""
    file = tmp_path / "edited_flow.py"
    file.write_text(TASK + BLOCK, encoding="utf-8")
    edits = [
        ("updateScope", {"scope": "block:1", "title": "not fast"}),
        ("editScope", {"scope": "block:1", "edit": "add-else"}),
        ("createScope", {"kind": "if", "title": "fast", "nodeScope": "block:1.else"}),
        ("deleteNode", {"name": "a", "nodeId": "node:scope:root:a"}),
    ]
    word = _word(file)
    for op, args in edits:
        answer = _ask(file, op, workflow="flow", **args, expectedRevision=word)
        assert (answer.status, answer.message) == ("ok", "ok"), op
        assert answer.revision == _word(file) != word, op
        word = answer.revision
    bare = word.removeprefix("sha256:")
    args = {"workflow": "flow", "scope": "block:1", "title": "fast", "expectedRevision": bare}
    assert _ask(file, "updateScope", **args).status == "ok"
    assert _ask(file, "updateScope", **args).message == REFUSED


def test_a_module_that_wfpy_did_not_import_has_no_word(tmp_path: Path) -> None:
    """A program that imports the file itself and exports its graph: what the file
    holds by then may not be what was imported, and nothing is said."""
    import importlib.util

    from wfpy.graph import export_graph_json
    from wfpy.runner import _build_workflow_graph

    file = tmp_path / "of_a_program.py"
    file.write_text(TASK + BLOCK, encoding="utf-8")
    spec = importlib.util.spec_from_file_location("of_a_program", file)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    graph = export_graph_json(_build_workflow_graph(module.flow._wfpy_workflow))["graph"]
    assert "meta" not in graph
