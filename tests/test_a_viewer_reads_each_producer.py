"""A viewer shows what each producer of its port sends, whichever of them
sends, and in whatever order.

A port has a queue for each producer connected into it. The scheduler asked
whether the first of them held a token, for every kind of node: a viewer
whose first producer had sent its last, or sent nothing, was not fired for
the others' tokens, which stayed on their queues at the run's end
(``leftovers``) and were never shown. Only a producer whose token came while
the first's still waited was read.

No row goes by a time: a producer sends once the viewer has fired as many
times as its *turn* says, which its guard reads in the run's journal, and the
viewer's firing is what makes the scheduler ask it again.
"""

from __future__ import annotations

import itertools
import json
import os
import time
from pathlib import Path
from typing import Any

import pytest

import wfpy
from wfpy import (
    Port,
    action,
    agent,
    connect,
    guard,
    run,
    streamblocks,
    task,
    tool,
    viewer,
    workflow,
)
from wfpy.runner import _build_workflow_graph, _is_actor_maybe_ready, build_plan


def _shown(folder: Path) -> list[list[str]]:
    """What each firing of the viewer ``show`` took, by its producers' names
    and in the order taken, from the run's journal."""
    lines = (folder / "run.wf-journal.jsonl").read_text(encoding="utf-8").splitlines()
    return [
        [name for queue, count, _ in entry["consumed"] for name in [queue.split(".")[0]] * count]
        for entry in map(json.loads, lines)
        if entry.get("actor") == "show"
    ]


def _leftovers(folder: Path) -> list[dict[str, Any]]:
    trace = json.loads((folder / "run.wf-queues.json").read_text(encoding="utf-8"))
    left: list[dict[str, Any]] = trace["leftovers"]
    return left


def _steps(folder: Path) -> int:
    return len(json.loads((folder / "run.wf-queues.json").read_text(encoding="utf-8"))["steps"])


@task
class Send:
    """Sends one token once the viewer has fired *turn* times; never, if -1."""

    turn: int

    class Ports:
        Out = Port[str](direction="out")

    _sent: bool = False

    @action(consumes={}, produces={"Out": 1})
    @guard(lambda self: not self._sent and 0 <= self.turn <= len(_shown(wfpy.run_out_dir())))
    def send(self) -> str:
        self._sent = True
        return f"turn {self.turn}"


@viewer
class Show:
    class Ports:
        In = Port[str](direction="in")


def _three(order: str) -> Any:
    """Three producers of one viewer's port, connected ``p``, ``q``, ``r``;
    those of *order* send, each once the one before it was shown."""

    @workflow(outputs={})
    def flow() -> None:
        p, q, r = (Send(turn=order.find(name)) for name in "pqr")
        show = Show()
        connect(p.Out, show.In)
        connect(q.Out, show.In)
        connect(r.Out, show.In)

    return flow


ORDERS = ["".join(o) for n in (1, 2, 3) for o in itertools.permutations("pqr", n)]


@pytest.mark.parametrize("workers", [None, 1])
@pytest.mark.parametrize("order", ORDERS)
def test_each_token_is_shown_whoever_sends_it(
    tmp_path: Path, order: str, workers: int | None
) -> None:
    run(_three(order), out_dir=tmp_path, run_id="r", max_workers=workers)
    assert _shown(tmp_path / "r") == [[name] for name in order]
    assert _leftovers(tmp_path / "r") == []


def test_a_firing_takes_what_waits_in_the_order_of_the_connections(tmp_path: Path) -> None:
    """With one worker the producers fire before the viewer, which is made
    last: all three tokens wait at its one firing."""

    @workflow(outputs={})
    def flow() -> None:
        p, q, r = Send(turn=0), Send(turn=0), Send(turn=0)
        show = Show()
        connect(r.Out, show.In)
        connect(p.Out, show.In)
        connect(q.Out, show.In)

    run(flow, out_dir=tmp_path, run_id="r", max_workers=1)
    assert _shown(tmp_path / "r") == [["r", "p", "q"]]
    assert _leftovers(tmp_path / "r") == []


@pytest.mark.parametrize("workers", [None, 1])
@pytest.mark.parametrize("order", ["pqr", "rqp", "qp"])
def test_a_run_again_at_each_step_shows_the_same(
    tmp_path: Path, order: str, workers: int | None
) -> None:
    flow = _three(order)
    run(flow, out_dir=tmp_path, run_id="first", max_workers=workers)
    steps = _steps(tmp_path / "first")
    assert steps == 2 * len(order)
    for step in range(steps + 1):
        again = tmp_path / f"at{step}"
        run(
            flow,
            out_dir=tmp_path,
            run_id=again.name,
            resume_from=str(tmp_path / "first"),
            at_step=step,
            max_workers=workers,
        )
        assert _shown(again) == [[name] for name in order], step
        assert _leftovers(again) == [], step


@pytest.mark.parametrize("sends", ["pqr", "qr", "r"])
@pytest.mark.parametrize("by", ["checkpoint", "journal"])
def test_a_resumed_run_shows_what_waited(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sends: str, by: str
) -> None:
    """The run fails with the tokens of *sends* on the viewer's queues, and
    the viewer not fired: its resume takes them, in the connections' order."""
    monkeypatch.setenv("FAILS", "1")

    @task
    class Fail:
        class Ports:
            Out = Port[str](direction="out")

        _done: bool = False

        @action(consumes={}, produces={"Out": 1})
        @guard(lambda self: not self._done)
        def fail(self) -> str:
            if "FAILS" in os.environ:
                raise RuntimeError("on purpose")
            self._done = True
            return "done"

    @workflow(outputs={"Out": str})
    def flow() -> None:
        p, q, r = (Send(turn=0 if name in sends else -1) for name in "pqr")
        fail = Fail()  # with one worker: after the producers, before the viewer
        show = Show()
        connect(p.Out, show.In)
        connect(q.Out, show.In)
        connect(r.Out, show.In)
        connect(fail.Out, "Out")

    with pytest.raises(RuntimeError, match="on purpose"):
        run(flow, out_dir=tmp_path, run_id="failed", max_workers=1)
    failed = tmp_path / "failed"
    assert _shown(failed) == []
    assert [left["queueId"] for left in _leftovers(failed)] == [
        f"{name}.Out-->show.In" for name in sends
    ]
    if by == "journal":
        (failed / "run.wf-checkpoint.json").unlink()
    monkeypatch.delenv("FAILS")
    run(flow, out_dir=tmp_path, run_id="on", resume_from=str(failed), max_workers=1)
    assert _shown(tmp_path / "on") == [list(sends)]
    assert _leftovers(tmp_path / "on") == []


@task
class SendAfter:
    """Sends once the viewer has fired *turn* times, waiting inside its
    firing: a nested workflow fires once, and ends with nothing to fire."""

    turn: int

    class Ports:
        Out = Port[str](direction="out")

    _sent: bool = False

    @action(consumes={}, produces={"Out": 1})
    @guard(lambda self: not self._sent)
    def send(self) -> str:
        until = time.monotonic() + 60
        while len(_shown(wfpy.run_out_dir())) < self.turn:
            assert time.monotonic() < until, "the viewer never fired"
            time.sleep(0.01)
        self._sent = True
        return f"turn {self.turn}"


@workflow(outputs={"Out": str})
def child(turn: int) -> None:
    send = SendAfter(turn=turn)
    connect(send.Out, "Out")


def test_the_outputs_of_two_nested_workflows_are_shown(tmp_path: Path) -> None:
    """The second child's token is shown before the first child sends."""

    @workflow(outputs={})
    def flow() -> None:
        first, second = child(1), child(0)
        show = Show()
        connect(first.Out, show.In)
        connect(second.Out, show.In)

    run(flow, out_dir=tmp_path, run_id="r")
    assert _shown(tmp_path / "r") == [["second"], ["first"]]
    assert _leftovers(tmp_path / "r") == []


@pytest.mark.parametrize("order", ["pq", "qp", "p", "q"])
def test_a_streamblocks_instance_waits_for_one_token_of_each(tmp_path: Path, order: str) -> None:
    """The other kind that reads every producer fires on one token of each,
    whichever comes last, as it did. The viewer reads the first to send
    alone: its firing is the other's turn."""

    @streamblocks(facade="instance", network="net.py", run=False)
    class Design:
        class Ports:
            stimulus = Port[str](direction="in")
            out = Port[str](direction="out")

    @workflow(outputs={"Out": str})
    def flow() -> None:
        p, q = (Send(turn=order.find(name)) for name in "pq")
        show, design = Show(), Design()
        connect((p if order[0] == "p" else q).Out, show.In)
        connect(p.Out, design.stimulus)
        connect(q.Out, design.stimulus)
        connect(design.out, "Out")

    out = run(flow, out_dir=tmp_path, run_id="r")
    both = len(order) == 2
    assert [Path(value).name for value in out["Out"] or []] == ["net.py"] * both
    assert [left["queueId"] for left in _leftovers(tmp_path / "r")] == (
        [] if both else [f"{order}.Out-->design.stimulus"]
    )


@task
class ATask:
    class Ports:
        In = Port[str](direction="in")

    @action(consumes={"In": 1})
    def take(self, text: str) -> None:
        return None


@tool(cmd="true")
class ATool:
    class Ports:
        In = Port[str](direction="in")


@agent(prompt="say", transport="mock")
class AnAgent:
    class Ports:
        In = Port[str](direction="in")
        Out = Port[str](direction="out")


@workflow(inputs={"In": str})
def a_child() -> None:
    show = Show()
    connect("In", show.In)


@pytest.mark.parametrize(
    "node, every",
    [(Show, True), (ATask, False), (ATool, False), (AnAgent, False), (a_child, False)],
)
def test_which_producers_the_scheduler_looks_at(node: Any, every: bool) -> None:
    """Each kind's first producer, and a viewer's others."""

    @workflow(outputs={})
    def flow() -> None:
        p, q = Send(turn=0), Send(turn=0)
        n = node()
        connect(p.Out, n.In)
        connect(q.Out, n.In)

    plan = build_plan(_build_workflow_graph(flow._wfpy_workflow))
    actor = next(a for a in plan.actors if a.name == "n")
    first, second = actor.in_queues["In"]
    assert not _is_actor_maybe_ready(actor)
    second.enqueue("token")
    assert _is_actor_maybe_ready(actor) is every
    first.enqueue("token")
    assert _is_actor_maybe_ready(actor)
