"""A resume refused for a run that another wfpy made.

A run's checkpoint and its journal record the wfpy that made it
(`wfpyVersion`). Where the graph of the source is not the run's, a run of
the same wfpy has had its wiring changed; a run of another wfpy may have the
same source, read by that wfpy into another graph (1.5.0 names a node made
without a name from its definition, and gives a nested workflow's output port
no queue of its own). Before, both were told that their wiring changed.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

import wfpy
from wfpy import Port, action, connect, guard, run, task, workflow
from wfpy._checkpoint_runtime import GRAPH_SCHEME, graph_fingerprint
from wfpy._validation_runtime import told_to_the_person
from wfpy.runner import _build_workflow_graph, build_plan


class _Broken:
    on = True


@task
class Count:
    _sent: bool = False

    class Ports:
        Out = Port[int](direction="out")

    @guard(lambda self: not self._sent)
    @action(consumes={}, produces={"Out": 1})
    def go(self) -> int:
        self._sent = True
        return 2


@task
class Gate:
    class Ports:
        In = Port[int](direction="in")
        Out = Port[int](direction="out")

    @action(consumes={"In": 1}, produces={"Out": 1})
    def go(self, n: int) -> int:
        if _Broken.on:
            raise ValueError("gate is broken")
        return n


@workflow(outputs={"Out": int})
def flow() -> None:
    c, g = Count(), Gate()
    connect(c.Out, g.In)
    connect(g.Out, "Out")


def _failed_run(tmp_path: Path) -> Path:
    _Broken.on = True
    with pytest.raises(ValueError, match="gate is broken"):
        run(flow, out_dir=str(tmp_path), run_id="first", max_workers=1)
    return tmp_path / "first"


def _as_made_by(
    run_dir: Path,
    version: str | None,
    graph: str = "the graph another wfpy read",
    scheme: int | None = None,
) -> None:
    """The run as another wfpy would have written it: its version (none
    before 1.5.0), its graph's scheme (none before `GRAPH_SCHEME` 2), and a
    graph that wfpy read from the same source."""

    def changed(record: dict[str, Any]) -> dict[str, Any]:
        record = dict(record)
        record.pop("wfpyVersion", None)
        record.pop("graphScheme", None)
        if version is not None:
            record["wfpyVersion"] = version
        if scheme is not None:
            record["graphScheme"] = scheme
        record["graph"] = graph
        return record

    checkpoint = run_dir / "run.wf-checkpoint.json"
    checkpoint.write_text(json.dumps(changed(json.loads(checkpoint.read_text()))))
    journal = run_dir / "run.wf-journal.jsonl"
    head, *rest = journal.read_text().splitlines()
    header = {"header": changed(json.loads(head)["header"])}
    journal.write_text("\n".join([json.dumps(header), *rest]) + "\n")


def test_a_run_records_the_wfpy_that_made_it(tmp_path: Path) -> None:
    run_dir = _failed_run(tmp_path)
    checkpoint = json.loads((run_dir / "run.wf-checkpoint.json").read_text())
    head = json.loads((run_dir / "run.wf-journal.jsonl").read_text().splitlines()[0])["header"]
    assert checkpoint["wfpyVersion"] == head["wfpyVersion"] == wfpy.__version__


@pytest.mark.parametrize(
    ("version", "made_by"),
    # A version no wfpy is (a PEP 440 local label): never the running one.
    [(None, "a wfpy before 1.5.0"), ("0.0.0+not.this.wfpy", "wfpy 0.0.0+not.this.wfpy")],
    ids=["before-1.5.0", "another-version"],
)
@pytest.mark.parametrize("at_step", [None, 1], ids=["checkpoint", "at-step"])
def test_a_run_of_another_wfpy_is_told_so(
    tmp_path: Path, version: str | None, made_by: str, at_step: int | None
) -> None:
    run_dir = _failed_run(tmp_path)
    _as_made_by(run_dir, version)
    _Broken.on = False
    try:
        with pytest.raises(ValueError) as refused:
            run(flow, out_dir=str(tmp_path), resume_from=str(run_dir), at_step=at_step)
    finally:
        _Broken.on = True
    where = run_dir / "run.wf-checkpoint.json" if at_step is None else run_dir
    assert str(refused.value) == (
        f"{where}: the workflow's graph is not the run's (its actors, their kinds or its "
        f"connections). The run was made by {made_by}, and this is wfpy {wfpy.__version__}, "
        "whose graph of the same source can differ: wfpy 1.5.0 names a node made "
        "without a name (in a comprehension, in a "
        "connect()) from its definition, and any other by the name the statement that "
        "makes it binds it to, which a later second name does not change, numbers the "
        "nodes that a loop makes in the order they are made, gives a nested "
        "workflow's output port no queue of its own, and has no if_() and no loop(). "
        "If the source did not change, run the workflow "
        "again from its start: a resume, at a step too, takes the graph the run had. If it "
        "did, an action's code can change before a resume; its wiring cannot."
    )


@pytest.mark.parametrize("scheme", [None, 3], ids=["earlier", "a-build-of-1.5.0"])
@pytest.mark.parametrize("how", ["checkpoint", "journal", "at step 1"])
def test_a_run_of_another_wfpy_with_no_construct_goes_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, how: str, scheme: int | None
) -> None:
    """A wfpy that had `if_()` and `loop()` made it, of a workflow with neither:
    its files say so in no way but the number a build of 1.5.0 wrote beside
    them (`controlScheme`), which nothing reads."""
    run_dir = _failed_run(tmp_path)
    checkpoint, journal = run_dir / "run.wf-checkpoint.json", run_dir / "run.wf-journal.jsonl"
    state = json.loads(checkpoint.read_text())
    header, *entries = [json.loads(line) for line in journal.read_text().splitlines()]
    for said in (state, header["header"]):
        assert "controlScheme" not in said
        said["wfpyVersion"] = "0.0.0+not.this.wfpy"
        if scheme is not None:
            said["controlScheme"] = scheme
    checkpoint.write_text(json.dumps(state))
    journal.write_text("".join(json.dumps(line) + "\n" for line in [header, *entries]))
    if how == "journal":
        checkpoint.unlink()
    monkeypatch.setattr(_Broken, "on", False)
    at_step = 1 if how == "at step 1" else None
    out = tmp_path / "new"
    assert run(flow, out_dir=out, run_id="again", resume_from=run_dir, at_step=at_step) == {
        "Out": [2]
    }
    lines = (out / "again" / "run.wf-journal.jsonl").read_text().splitlines()[1:]
    fired = [(json.loads(line)["actor"], "replayed" in json.loads(line)) for line in lines]
    assert fired == ([("g", False)] if how == "checkpoint" else [("c", True), ("g", False)])


#: Each place that says it, at the top and in a nested workflow, whose nodes the
#: record does not name.
_SAYS_A_CONSTRUCT = [
    (depth, how)
    for depth in ("top", "child")
    for how in ("checkpoint", "journal", "record", "at step 0", "at step 1")
    if (depth, how) != ("child", "record")
]


@pytest.mark.parametrize(("depth", "how"), _SAYS_A_CONSTRUCT)
def test_a_run_made_with_if_or_loop_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, depth: str, how: str
) -> None:
    """A run of a wfpy that had them: of the two no state was saved, each firing
    of one said ``control``, and the record said the kind of each at the top.
    Nothing is made for the run that is refused."""
    monkeypatch.setattr(_Broken, "on", True)
    body = flow if depth == "top" else nested
    with pytest.raises(ValueError, match="gate is broken"):
        run(body, out_dir=tmp_path, run_id="old", max_workers=1)
    old = tmp_path / "old"
    checkpoint, journal = old / "run.wf-checkpoint.json", old / "run.wf-journal.jsonl"
    if how == "checkpoint":
        state = json.loads(checkpoint.read_text())
        plan = state["plan"] if depth == "top" else state["plan"]["actors"]["ch"]["subPlan"]
        plan["actors"]["i"] = {"fireCount": 1}
        checkpoint.write_text(json.dumps(state))
    elif how == "record":
        checkpoint.unlink()
        record = json.loads((old / "run.wf-run.json").read_text())
        record["actors"][0]["entityKind"] = "control-if"
        (old / "run.wf-run.json").write_text(json.dumps(record))
    else:
        checkpoint.unlink()
        fired = {"seq": 2, "actor": "i" if depth == "top" else "ch/i", "fireCount": 1}
        with journal.open("a") as lines:
            lines.write(json.dumps({**fired, "control": "if", "consumed": [], "produced": []}))
            lines.write("\n")
    monkeypatch.setattr(_Broken, "on", False)
    at_step = int(how[-1]) if how.startswith("at step") else None
    with pytest.raises(ValueError) as refused:
        run(body, out_dir=tmp_path, run_id="new", resume_from=old, at_step=at_step)
    assert str(refused.value) == (
        "This run was made with if_() or loop(), which wfpy no longer has. Start the "
        "workflow again."
    )
    assert told_to_the_person(refused.value) and not (tmp_path / "new").exists()


def test_a_run_of_this_wfpy_whose_wiring_changed_is_told_so(tmp_path: Path) -> None:
    run_dir = _failed_run(tmp_path)
    _as_made_by(run_dir, wfpy.__version__, scheme=GRAPH_SCHEME)
    with pytest.raises(ValueError) as refused:
        run(flow, out_dir=str(tmp_path), resume_from=str(run_dir))
    assert str(refused.value).endswith(
        "the workflow's graph changed since the run (its actors, their kinds or its "
        "connections). An action's code can change before a resume; its wiring cannot."
    )


@workflow(inputs={"In": int}, outputs={"Out": int})
def child() -> None:
    g = Gate()
    connect("In", g.In)
    connect(g.Out, "Out")


@workflow(outputs={"Out": int})
def nested() -> None:
    c, ch = Count(), child()
    connect(c.Out, ch.In)
    connect(ch.Out, "Out")


#: The graph a wfpy before the nested output's own queue was removed (the
#: main branch at dfe51d0, which wrote the checkpoint and the journal this
#: one reads) recorded for `nested`: its child had the queue
#: ``g.Out-->WF.Out``. Read from a run of that wfpy.
_EARLIER_GRAPH = "sha256:f9ed896cc83a4812d273a7055ffc1dfe4ba246ebff1eada605503e566a45cfef"


def _fingerprint() -> str:
    wf_def = nested._wfpy_workflow  # type: ignore[attr-defined]
    return graph_fingerprint(build_plan(_build_workflow_graph(wf_def), wf_def))


@pytest.mark.parametrize(
    "version", [None, "same"], ids=["released-before-1.5.0", "a-build-of-1.5.0"]
)
@pytest.mark.parametrize("at_step", [None, 1], ids=["checkpoint", "at-step"])
def test_a_run_whose_nested_output_had_a_queue_is_refused(
    tmp_path: Path, version: str | None, at_step: int | None
) -> None:
    """A run of a wfpy whose nested workflow's output port had a queue of its
    own, its checkpoint or its journal, is refused, in `graph_changed`'s
    words for a graph of another wfpy: no migration. A released wfpy before
    1.5.0 recorded no version; a build of 1.5.0 before the change records
    the version that runs and no `graphScheme`, and is told it was another
    build, never that its wiring changed."""
    assert _fingerprint() != _EARLIER_GRAPH
    _Broken.on = True
    with pytest.raises(ValueError, match="gate is broken"):
        run(nested, out_dir=str(tmp_path), run_id="first", max_workers=1)
    run_dir = tmp_path / "first"
    _as_made_by(run_dir, None if version is None else wfpy.__version__, _EARLIER_GRAPH)
    _Broken.on = False
    try:
        with pytest.raises(ValueError) as refused:
            run(nested, out_dir=str(tmp_path), resume_from=str(run_dir), at_step=at_step)
    finally:
        _Broken.on = True
    said = str(refused.value)
    where = run_dir / "run.wf-checkpoint.json" if at_step is None else run_dir
    made_by = (
        "a wfpy before 1.5.0" if version is None else f"another build of wfpy {wfpy.__version__}"
    )
    assert said.startswith(
        f"{where}: the workflow's graph is not the run's (its actors, their kinds or its "
        f"connections). The run was made by {made_by}, and this is wfpy {wfpy.__version__}, "
    ), said
    assert "no queue of its own" in said and "changed since the run" not in said, said


@workflow(outputs={"Out": int})
def looped() -> None:
    c = Count()
    previous = c.Out
    for _ in range(2):
        g = Gate()
        connect(previous, g.In)
        previous = g.Out
    connect(previous, "Out")


#: The graph of `looped` in a build of 1.5.0 before the nodes of a loop were
#: numbered as they are made (8fdfcfe), which named them `c`, `gate`, `g`.
_EARLIER_LOOPED = "sha256:4a8f3681bd9141cb0159da62898d9dac034d96769893882a7fa671a165f21739"


@pytest.mark.parametrize("at_step", [None, 1], ids=["checkpoint", "at-step"])
def test_a_run_whose_loops_nodes_had_other_names_is_told_another_wfpy_made_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, at_step: int | None
) -> None:
    """And one that this wfpy made goes on."""
    monkeypatch.setattr(_Broken, "on", True)
    with pytest.raises(ValueError, match="gate is broken"):
        run(looped, out_dir=str(tmp_path), run_id="first", max_workers=1)
    run_dir = tmp_path / "first"
    monkeypatch.setattr(_Broken, "on", False)
    given = run(looped, out_dir=str(tmp_path), resume_from=str(run_dir), at_step=at_step)
    assert given == {"Out": [2]}
    _as_made_by(run_dir, wfpy.__version__, _EARLIER_LOOPED, scheme=3)
    with pytest.raises(ValueError) as refused:
        run(looped, out_dir=str(tmp_path), resume_from=str(run_dir), at_step=at_step)
    said = str(refused.value)
    assert f"The run was made by another build of wfpy {wfpy.__version__}, " in said
    assert "numbers the nodes that a loop makes in the order they are made" in said
    assert "changed since the run" not in said


def test_a_run_records_the_scheme_of_its_graph(tmp_path: Path) -> None:
    run_dir = _failed_run(tmp_path)
    checkpoint = json.loads((run_dir / "run.wf-checkpoint.json").read_text())
    head = json.loads((run_dir / "run.wf-journal.jsonl").read_text().splitlines()[0])["header"]
    assert checkpoint["graphScheme"] == head["graphScheme"] == GRAPH_SCHEME == 4


@task
class Split:
    class Ports:
        In = Port[int](direction="in")
        A = Port[int](direction="out")
        B = Port[str](direction="out")

    @action(consumes={"In": 1}, produces={"A": 1, "B": 1})
    def go(self, n: int) -> Any:
        return n, str(n)


@workflow(inputs={"In": int}, outputs={"A": int, "B": str})
def split() -> None:
    s = Split()
    connect("In", s.In)
    connect(s.A, "A")
    connect(s.B, "B")


@workflow(inputs={"In": int}, outputs={"Out": int, "B": str})
def splits() -> None:
    c, g = split(), Gate()
    connect("In", c.In)
    connect(c.A, g.In)
    connect(g.Out, "Out")
    connect(c.B, "B")


@pytest.mark.parametrize("how", ["checkpoint", "journal", "at step 1", "at step 0"])
def test_what_an_earlier_run_left_out_is_said_at_its_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], how: str
) -> None:
    """wfpy let a firing leave a port of its `produces` without a value, and
    the run stopped later: what it carries on with has no such value. The
    journal of a run that could not do so says so in its header."""
    monkeypatch.setattr(_Broken, "on", True)
    with pytest.raises(ValueError, match="gate is broken"):
        run(splits, {"In": 2}, out_dir=tmp_path, run_id="old")
    old = tmp_path / "old"
    monkeypatch.setattr(_Broken, "on", False)
    resumed = {"at step 1": {"at_step": 1}, "at step 0": {"at_step": 0}}.get(how, {})
    whole = run(splits, resume_from=old, out_dir=tmp_path / "whole", **resumed)
    assert whole == {"Out": [2], "B": ["2"]}
    assert "sent nothing" not in capsys.readouterr().err

    # As the wfpy before made it: no value on `c/s.B`, and no word of it.
    checkpoint, journal = old / "run.wf-checkpoint.json", old / "run.wf-journal.jsonl"
    state = json.loads(checkpoint.read_text())
    (kept,) = [q for q in state["plan"]["queues"] if q["id"] == "c.B-->WF.B"]
    kept["tokens"] = []
    checkpoint.write_text(json.dumps(state))
    header, *entries = [json.loads(line) for line in journal.read_text().splitlines()]
    assert header["header"].pop("sendsOnEveryPort") is True
    (fired,) = [entry for entry in entries if entry["actor"] == "c/s"]
    fired["produced"] = [sent for sent in fired["produced"] if "B" not in sent[0]]
    assert len(fired["produced"]) == 1
    journal.write_text("".join(json.dumps(line) + "\n" for line in [header, *entries]))
    if how == "journal":
        checkpoint.unlink()

    result = run(splits, resume_from=old, out_dir=tmp_path / "new", **resumed)
    said = [line for line in capsys.readouterr().err.splitlines() if "sent nothing" in line]
    if how == "at step 0":
        assert (result, said) == ({"Out": [2], "B": ["2"]}, []), "every firing runs again"
        return
    assert result == {"Out": [2], "B": None}
    assert said == [
        'wfpy: c/s sent nothing on its port "B" at 1 firing of the run this one carries on from, '
        "and what waits for those values gets none. A run refuses that now: mend the node, and "
        "run that run again from its start (--at-step=0) to have them."
    ]


@task
class Route:
    class Ports:
        In = Port[int](direction="in")
        Low = Port[int](direction="out")
        High = Port[int](direction="out")

    @action(consumes={"In": 1}, produces={"Low": 1})
    @guard(lambda self, n: n < 5)
    def low(self, n: int) -> int:
        return n

    @action(consumes={"In": 1}, produces={"High": 1})
    @guard(lambda self, n: n >= 5)
    def high(self, n: int) -> int:
        return n


@workflow(inputs={"In": int}, outputs={"Out": int, "High": int})
def routes() -> None:
    r, g = Route(), Gate()
    connect("In", r.In)
    connect(r.Low, g.In)
    connect(g.Out, "Out")
    connect(r.High, "High")


@pytest.mark.parametrize("flow_of", [routes, splits], ids=["another action", "a run of this wfpy"])
def test_a_firing_that_left_nothing_out_is_not_said_to(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    flow_of: Any,
) -> None:
    """One that sent on the port of the action it was, where another action of
    the node reads the same and sends elsewhere; and each firing of a run that
    says in its header that they all sent."""
    monkeypatch.setattr(_Broken, "on", True)
    with pytest.raises(ValueError, match="gate is broken"):
        run(flow_of, {"In": 2}, out_dir=tmp_path, run_id="old")
    journal = tmp_path / "old" / "run.wf-journal.jsonl"
    header, *entries = [json.loads(line) for line in journal.read_text().splitlines()]
    if flow_of is routes:
        del header["header"]["sendsOnEveryPort"]
    else:
        for entry in entries:
            entry["produced"] = []
    journal.write_text("".join(json.dumps(line) + "\n" for line in [header, *entries]))
    monkeypatch.setattr(_Broken, "on", False)
    result = run(flow_of, resume_from=tmp_path / "old", out_dir=tmp_path / "new")
    assert result["Out"] == [2]
    assert "sent nothing" not in capsys.readouterr().err
