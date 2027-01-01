"""``None`` is a value as any other.

An action that returns ``None`` for a port whose type takes it sends a token
whose value is ``None``, and that token fires its consumer: nothing between the
two reads ``None`` as "no token". One row for each place a token goes through.
What a port of another type does with it is in `test_node_rules.py`.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

import wfpy
from wfpy import File, Port, action, connect, guard, if_, loop, run, task, viewer, workflow
from wfpy._node_rules import NodeRuleBroken

#: What each firing below took, in the order they fired.
TOOK: list[tuple[str, Any]] = []


@pytest.fixture(autouse=True)
def _none_taken() -> None:
    TOOK.clear()


@task
class Give:
    """Sends each of `values`, one a firing."""

    values: list
    sent: int = 0

    class Ports:
        Out = Port[object](direction="out")

    @action(consumes={}, produces={"Out": 1})
    @guard(lambda self: self.sent < len(self.values))
    def give(self) -> Any:
        self.sent += 1
        return self.values[self.sent - 1]


@task
class GiveDoc:
    """The same, on a port of files."""

    values: list
    sent: int = 0

    class Ports:
        Doc = Port[File | None](direction="out", ext=".txt")

    @action(consumes={}, produces={"Doc": 1})
    @guard(lambda self: self.sent < len(self.values))
    def give(self) -> Any:
        self.sent += 1
        return self.values[self.sent - 1]


@task
class Pass:
    """Two actions, told apart by a guard that is asked with the token."""

    class Ports:
        In = Port[str | None](direction="in")
        Out = Port[str | None](direction="out")

    @action(consumes={"In": 1}, produces={"Out": 1})
    @guard(lambda self, value: value is None)
    def none(self, value: str | None) -> str | None:
        TOOK.append(("none", value))
        return value

    @action(consumes={"In": 1}, produces={"Out": 1})
    @guard(lambda self, value: value is not None)
    def text(self, value: str | None) -> str | None:
        TOOK.append(("text", value))
        return value


@task
class Inferred:
    class Ports:
        In = Port[object](direction="in")
        Out = Port[object](direction="out")

    def action(self, value: object) -> object:
        TOOK.append(("inferred", value))
        return value


@task
class Pair:
    class Ports:
        In = Port[object](direction="in")
        Out = Port[list](direction="out")

    @action(consumes={"In": 2}, produces={"Out": 1})
    def pair(self, one: object, other: object) -> list[object]:
        return [one, other]


@task
class Keep:
    """An action that sends on no port, and is given None."""

    class Ports:
        In = Port[object](direction="in")

    @action(consumes={"In": 1})
    def keep(self, value: object) -> None:
        TOOK.append(("keep", value))


@task
class Word:
    word: str
    sent: bool = False

    class Ports:
        Out = Port[str](direction="out")

    @action(consumes={}, produces={"Out": 1})
    @guard(lambda self: not self.sent)
    def say(self) -> str:
        self.sent = True
        return self.word


@task
class Either:
    """The one of two branches that ran."""

    class Ports:
        Then = Port[str](direction="in")
        Else = Port[str](direction="in")
        Out = Port[str](direction="out")

    @action(consumes={"Then": 1}, produces={"Out": 1})
    def from_then(self, value: str) -> str:
        return value

    @action(consumes={"Else": 1}, produces={"Out": 1})
    def from_else(self, value: str) -> str:
        return value


@viewer
class Show:
    class Ports:
        In = Port[File | None](direction="in")


@workflow(inputs={"In": object}, outputs={"Out": object})
def inner() -> None:
    p = Pass()
    connect("In", p.In)
    connect(p.Out, "Out")


@workflow(outputs={"Doc": File(ext=".txt")})
def documents() -> None:
    g = GiveDoc(values=[None])
    connect(g.Doc, "Doc")


# --- through each kind of node -----------------------------------------------


def _a_guard() -> None:
    g, p = Give(values=[None, "a", None]), Pass()
    connect(g.Out, p.In)
    connect(p.Out, "Out")


def _an_inferred_action() -> None:
    g, i = Give(values=[None]), Inferred()
    connect(g.Out, i.In)
    connect(i.Out, "Out")


def _two_tokens() -> None:
    g, p = Give(values=[None, None, 1, None]), Pair()
    connect(g.Out, p.In)
    connect(p.Out, "Out")


def _a_nested_workflow() -> None:
    g, c = Give(values=[None, "a"]), inner()
    connect(g.Out, c.In)
    connect(c.Out, "Out")


def _a_nested_workflows_file() -> None:
    c, i = documents(), Inferred()
    connect(c.Doc, i.In)
    connect(i.Out, "Out")


def _an_if() -> None:
    g = Give(values=[None])
    c, e = if_(g.Out), Either()
    with c.then:
        yes = Word(word="then")
        connect(yes.Out, e.Then)
    with c.else_:
        no = Word(word="else")
        connect(no.Out, e.Else)
    connect(e.Out, "Out")


def _an_ifs_result() -> None:
    g = Give(values=[None])
    c = if_(g.Out)
    connect(g.Out, c.from_else)
    connect(c.result, "Out")


def _a_loops_items() -> None:
    each = loop([None, "a"])
    with each:
        p = Pass()
        connect(each.item, p.In)
        connect(p.Out, "Out")


def _a_list_with_none_sent_to_a_loop() -> None:
    g = Give(values=[["a", None]])
    each = loop(g.Out)
    with each:
        p = Pass()
        connect(each.item, p.In)
        connect(p.Out, "Out")


THROUGH: dict[str, tuple[Callable[[], None], Any]] = {
    "a guard, asked with it": (_a_guard, [None, "a", None]),
    "an inferred action": (_an_inferred_action, [None]),
    "an action that takes two": (_two_tokens, [[None, None], [1, None]]),
    "a nested workflow, in and out": (_a_nested_workflow, [None, "a"]),
    "a nested workflow's output of files": (_a_nested_workflows_file, [None]),
    "an if_, as a condition: false": (_an_if, ["else"]),
    "an if_'s result": (_an_ifs_result, [None]),
    "a loop's items": (_a_loops_items, [None, "a"]),
    "a list sent to a loop": (_a_list_with_none_sent_to_a_loop, ["a", None]),
}


def _leftovers(folder: Path) -> list[Any]:
    trace = json.loads((folder / "run.wf-queues.json").read_text(encoding="utf-8"))
    return list(trace["leftovers"])


@pytest.mark.parametrize("workers", [1, 4])
@pytest.mark.parametrize("place", THROUGH)
def test_none_goes_through_as_any_value(tmp_path: Path, place: str, workers: int) -> None:
    body, sent = THROUGH[place]
    flow = workflow(outputs={"Out": object})(body)
    assert run(flow, out_dir=tmp_path, run_id="r", max_workers=workers) == {"Out": sent}
    assert _leftovers(tmp_path / "r") == []
    record = json.loads((tmp_path / "r" / "run.wf-run.json").read_text(encoding="utf-8"))
    assert record["outputs"] == {"Out": sent}


def test_an_action_that_sends_nothing_takes_none(tmp_path: Path) -> None:
    @workflow()
    def flow() -> None:
        g, k = Give(values=[None, None]), Keep()
        connect(g.Out, k.In)

    run(flow, out_dir=tmp_path, run_id="r")
    assert TOOK == [("keep", None), ("keep", None)]


def test_a_viewer_is_given_none(tmp_path: Path) -> None:
    @workflow()
    def flow() -> None:
        g, s = GiveDoc(values=[None, None]), Show()
        connect(g.Doc, s.In)

    run(flow, out_dir=tmp_path, run_id="r")
    assert _leftovers(tmp_path / "r") == []
    lines = (tmp_path / "r" / "run.wf-journal.jsonl").read_text(encoding="utf-8").splitlines()
    fired = [entry for entry in map(json.loads, lines) if entry.get("actor") == "s"]
    assert sum(count for entry in fired for _queue, count, _digest in entry["consumed"]) == 2


def test_none_sent_to_a_loop_is_no_list(tmp_path: Path) -> None:
    """It is read, as any value a loop cannot go through: never an empty list."""

    @workflow(outputs={"Out": object})
    def flow() -> None:
        g = Give(values=[None])
        each = loop(g.Out)
        with each:
            p = Pass()
            connect(each.item, p.In)
            connect(p.Out, "Out")

    with pytest.raises(TypeError, match="^g.Out sent None to the loop each, which needs a list"):
        run(flow, out_dir=tmp_path)


def test_an_agent_is_given_none_as_null(tmp_path: Path, mock_invoke_agent: dict[str, Any]) -> None:
    from wfpy import agent

    @agent(prompt="p", model="m")
    class Ask:
        class Ports:
            Text = Port[str | None](direction="in")
            Doc = Port[File | None](direction="in", ext=".txt")
            Out = Port[str](direction="out")

    @workflow(outputs={"Out": object})
    def flow() -> None:
        g, d, a = Give(values=[None]), GiveDoc(values=[None]), Ask()
        connect(g.Out, a.Text)
        connect(d.Doc, a.Doc)
        connect(a.Out, "Out")

    assert run(flow, out_dir=tmp_path) == {"Out": ["ok"]}
    assert mock_invoke_agent["payload"]["inputs"] == {"Text": None, "Doc": None}


# --- a workflow's own inputs and outputs -------------------------------------


@workflow(inputs={"In": str | None}, outputs={"Out": object})
def passes() -> None:
    p = Pass()
    connect("In", p.In)
    connect(p.Out, "Out")


def test_a_workflows_input_may_be_none(tmp_path: Path) -> None:
    assert run(passes, {"In": None}, out_dir=tmp_path / "none") == {"Out": [None]}
    assert run(passes, {}, out_dir=tmp_path / "not-given") == {"Out": None}


def test_none_on_an_output_of_files_is_no_file(tmp_path: Path) -> None:
    """It stays None beside the files, and none is looked for by its text."""
    note = tmp_path / "note.txt"
    note.write_text("a note", encoding="utf-8")

    @workflow(outputs={"Doc": File(ext=".txt")})
    def flow() -> None:
        g = GiveDoc(values=[str(note), None])
        connect(g.Doc, "Doc")

    given, none = run(flow, out_dir=tmp_path / "out", run_id="two")["Doc"]
    assert none is None and Path(given).read_text(encoding="utf-8") == "a note"
    assert run(documents, out_dir=tmp_path / "out", run_id="one") == {"Doc": [None]}
    left = {path.name for path in (tmp_path / "out" / "one").iterdir()}
    assert not {name for name in left if name.startswith("Doc")}


FLOW = """\
from wfpy import Port, action, connect, guard, task, workflow


@task
class Pass:
    class Ports:
        In = Port[str | None](direction="in")
        Out = Port[str | None](direction="out")
        Never = Port[str](direction="out")

    @action(consumes={"In": 1}, produces={"Out": 1})
    def go(self, value):
        return value

    @action(consumes={"In": 1}, produces={"Never": 1})
    @guard(lambda self, value: False)
    def never(self, value):
        return "never"


@workflow(inputs={"In": str | None}, outputs={"Out": object, "Never": object})
def flow():
    p = Pass()
    connect("In", p.In)
    connect(p.Out, "Out")
    connect(p.Never, "Never")
"""


def test_wfpy_run_tells_none_from_no_output(tmp_path: Path) -> None:
    path = tmp_path / "flow.py"
    path.write_text(FLOW, encoding="utf-8")
    env = {**os.environ, "PYTHONPATH": str(Path(wfpy.__file__).resolve().parents[1])}
    done = subprocess.run(
        [sys.executable, "-m", "wfpy.cli", "run", str(path), "-i", "In=null"],
        capture_output=True,
        text=True,
        env=env,
        cwd=tmp_path,
        timeout=120,
    )
    assert done.returncode == 0, done.stderr
    lines = [line.strip() for line in done.stdout.splitlines()]
    assert "Out: None" in lines and "Never: (no output)" in lines


# --- a run again, and an earlier run's outputs ---------------------------------

FAILS = {"now": True}


@task
class Fails:
    """Fails at its second token while `FAILS` says so."""

    fired: int = 0

    class Ports:
        In = Port[object](direction="in")
        Out = Port[object](direction="out")

    @action(consumes={"In": 1}, produces={"Out": 1})
    def go(self, value: object) -> Any:
        TOOK.append(("fails", value))
        if FAILS["now"] and self.fired == 1:
            raise ValueError("its own")
        self.fired += 1
        return value


@workflow(outputs={"Out": object})
def three_nones() -> None:
    g, f, c = Give(values=[None, None, None]), Fails(), inner()
    connect(g.Out, f.In)
    connect(f.Out, c.In)
    connect(c.Out, "Out")


@pytest.mark.parametrize("how", ["from its checkpoint", "from its journal", "at its last step"])
def test_a_none_that_waited_is_there_on_a_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, how: str
) -> None:
    monkeypatch.setitem(FAILS, "now", True)
    with pytest.raises(ValueError, match="its own"):
        run(three_nones, out_dir=tmp_path, run_id="stopped", max_workers=1)
    folder = tmp_path / "stopped"
    waiting = {entry["queueId"]: entry["count"] for entry in _leftovers(folder)}
    assert waiting.get("g.Out-->f.In", 0) >= 1
    monkeypatch.setitem(FAILS, "now", False)
    options: dict[str, Any] = {}
    if how == "from its journal":
        (folder / "run.wf-checkpoint.json").unlink()
    elif how == "at its last step":
        trace = json.loads((folder / "run.wf-queues.json").read_text(encoding="utf-8"))
        options["at_step"] = trace["stepCount"]
    again = run(three_nones, out_dir=tmp_path, run_id="again", resume_from=folder, **options)
    assert again == {"Out": [None, None, None]}
    assert _leftovers(tmp_path / "again") == []


def test_an_earlier_runs_none_is_a_token(tmp_path: Path) -> None:
    @workflow(outputs={"Out": object, "Never": object})
    def child() -> None:
        g = Give(values=[None])
        connect(g.Out, "Out")
        never = Give(values=[])
        connect(never.Out, "Never")

    assert run(child, out_dir=tmp_path, run_id="kept") == {"Out": [None], "Never": None}

    @workflow(outputs={"Out": object, "Never": object})
    def parent() -> None:
        c, i, j = child(instance=str(tmp_path / "kept")), Inferred(), Inferred()
        connect(c.Out, i.In)
        connect(c.Never, j.In)
        connect(i.Out, "Out")
        connect(j.Out, "Never")

    assert run(parent, out_dir=tmp_path, run_id="shown") == {"Out": [None], "Never": None}


# --- a node with nothing to send ------------------------------------------------


def test_an_action_with_nothing_to_send_does_not_fire(tmp_path: Path) -> None:
    """The two ways to write it: a guard for each case, or a port that takes
    None and a consumer that reads it. A None on a port of texts is neither."""

    @task
    class Even:
        class Ports:
            In = Port[int](direction="in")
            Out = Port[int](direction="out")

        @action(consumes={"In": 1}, produces={"Out": 1})
        @guard(lambda self, value: value % 2 == 0)
        def even(self, value: int) -> int:
            return value

        @action(consumes={"In": 1})
        @guard(lambda self, value: value % 2 == 1)
        def odd(self, value: int) -> None:
            pass

    @task
    class Skips:
        class Ports:
            In = Port[int](direction="in")
            Out = Port[int](direction="out")

        @action(consumes={"In": 1}, produces={"Out": 1})
        def go(self, value: int) -> int | None:
            return value if value % 2 == 0 else None

    def flow_of(kind: Any) -> Any:
        @workflow(outputs={"Out": object})
        def flow() -> None:
            g, n = Give(values=[2, 3, 4]), kind()
            connect(g.Out, n.In)
            connect(n.Out, "Out")

        return flow

    assert run(flow_of(Even), out_dir=tmp_path / "even") == {"Out": [2, 4]}
    with pytest.raises(NodeRuleBroken, match='^n.go returned None for its port "Out", which takes'):
        run(flow_of(Skips), out_dir=tmp_path / "skips")
