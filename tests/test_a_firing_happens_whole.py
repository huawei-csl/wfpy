"""A firing happened or did not: there is no third state.

It happened: its inputs consumed, its outputs queued, its journal entry
written. It did not: its inputs back, no output of it left, nothing
journalled. A firing that failed after it queued its output used to be
given back its input and keep its output, and a resume from its checkpoint
fired it again: its output came out twice. Each test here breaks one point
of a firing after its action returned, checks the checkpoint of the run
that failed, mends the point and resumes: the output comes out once.
"""

from __future__ import annotations

import json
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest

import wfpy._invoke_runtime as invoke_runtime
import wfpy._journal_runtime as journal_runtime
import wfpy._step_external_runtime as external_runtime
import wfpy._tokens as tokens
import wfpy.runner as runner
from wfpy import File, Port, action, agent, connect, guard, if_, loop, run, task, tool, workflow
from wfpy._checkpoint_runtime import decode
from wfpy._node_rules import NodeRuleBroken


class Broken(Exception):
    """The failure a test puts at one point of a firing."""


@task
class Bang:
    class Ports:
        In = Port[str](direction="in")
        Out = Port[str](direction="out")

    @action(consumes={"In": 1}, produces={"Out": 1})
    def go(self, In: str) -> str:
        return In + "!"


@task
class Ask:
    class Ports:
        In = Port[str](direction="in")
        Out = Port[str](direction="out")

    @action(consumes={"In": 1}, produces={"Out": 1})
    def go(self, In: str) -> str:
        return In + "?"


@workflow(inputs={"Text": str}, outputs={"Out": str})
def two() -> None:
    a, b = Bang(), Ask()
    connect("Text", a.In)
    connect(a.Out, b.In)
    connect(b.Out, "Out")


@task
class Both:
    """Two output ports: its second is queued after its first."""

    class Ports:
        In = Port[str](direction="in")
        Out = Port[str](direction="out")
        Copy = Port[str](direction="out")

    @action(consumes={"In": 1}, produces={"Out": 1, "Copy": 1})
    def go(self, In: str) -> tuple[str, str]:
        return In + "!", In + "="


@workflow(inputs={"Text": str}, outputs={"Out": str, "Copy": str})
def fork() -> None:
    a, b = Both(), Ask()
    connect("Text", a.In)
    connect(a.Out, b.In)
    connect(b.Out, "Out")
    connect(a.Copy, "Copy")


@tool(
    cmd=sys.executable,
    args=[
        "-c",
        "import sys; open(sys.argv[2], 'w').write(sys.argv[1] + '!')",
        "{in.In}",
        "{out.Out}",
    ],
)
class Write:
    class Ports:
        In = Port[str](direction="in")
        Out = Port[File](direction="out", ext=".txt")


@workflow(inputs={"Text": str}, outputs={"Out": File(ext=".txt")})
def written() -> None:
    a = Write()
    connect("Text", a.In)
    connect(a.Out, "Out")


@agent(prompt="say it", transport="mock", mock_outputs={"Out": "said"})
class Say:
    """No input port: it fires once, from its budget, not from a token."""

    class Ports:
        Out = Port[str](direction="out")


@workflow(outputs={"Out": str})
def said() -> None:
    a, b = Say(), Ask()
    connect(a.Out, b.In)
    connect(b.Out, "Out")


@workflow(inputs={"Text": str}, outputs={"Out": str})
def inner() -> None:
    a = Bang()
    connect("Text", a.In)
    connect(a.Out, "Out")


@workflow(inputs={"Text": str}, outputs={"Out": str})
def outer() -> None:
    c, b = inner(), Ask()
    connect("Text", c.Text)
    connect(c.Out, b.In)
    connect(b.Out, "Out")


def _checkpoint(run_dir: Path) -> dict[str, Any]:
    return json.loads((run_dir / "run.wf-checkpoint.json").read_text())


def _queues(saved: dict[str, Any]) -> dict[str, list[Any]]:
    return {q["id"]: [decode(t) for t in q["tokens"]] for q in saved["queues"]}


def _fail_then_resume(
    wf: Any, tmp_path: Path, inputs: dict[str, Any] | None, mend: Any
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run *wf* to its failure, mend it, resume: the checkpoint of the
    failed run, and the outputs of the resumed one."""
    out = tmp_path / "wf-out"
    with pytest.raises(Broken):
        run(wf, inputs, out_dir=str(out), run_id="first")
    checkpoint = _checkpoint(out / "first")
    assert checkpoint["resumable"] is True
    mend()
    outputs = run(wf, out_dir=str(out), run_id="second", resume_from=str(out / "first"))
    return checkpoint, outputs


def _break_say(monkeypatch: pytest.MonkeyPatch, starts: str) -> Any:
    """`say` of the runner raises at the line that starts with *starts*."""
    real = runner.say
    broken = {"on": True}

    def say(*values: Any, **kwargs: Any) -> None:
        if broken["on"] and values and str(values[0]).startswith(starts):
            raise Broken(f"the line {starts!r}")
        real(*values, **kwargs)

    monkeypatch.setattr(runner, "say", say)
    return lambda: broken.update(on=False)


def test_a_failure_at_the_line_after_the_action_leaves_no_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The reviewer's case: the action returned, its output was queued, the
    line printed at the firing's end failed. The output is not left beside
    the input given back, and the firing's count is put back."""
    mend = _break_say(monkeypatch, "[wfpy][task] a finished")
    checkpoint, outputs = _fail_then_resume(two, tmp_path, {"Text": "x"}, mend)

    queues = _queues(checkpoint["plan"])
    assert queues["WF.Text-->a.In"] == ["x"]
    assert queues["a.Out-->b.In"] == []
    assert checkpoint["plan"]["actors"]["a"]["fireCount"] == 0
    assert outputs == {"Out": ["x!?"]}


def test_a_failure_between_two_output_ports_leaves_neither(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The first port's token was queued when the second's failed (its
    overlay record, as a copy of a file can): neither is left."""
    real = tokens._record_edge_token
    broken = {"on": True}

    def record(plan: Any, q: Any, value: Any) -> None:
        if broken["on"] and q.from_port == "Copy":
            raise Broken("the second port")
        real(plan, q, value)

    monkeypatch.setattr(tokens, "_record_edge_token", record)
    checkpoint, outputs = _fail_then_resume(
        fork, tmp_path, {"Text": "x"}, lambda: broken.update(on=False)
    )

    queues = _queues(checkpoint["plan"])
    assert queues["WF.Text-->a.In"] == ["x"]
    assert queues["a.Out-->b.In"] == []
    assert queues["a.Copy-->WF.Copy"] == []
    assert outputs == {"Out": ["x!?"], "Copy": ["x="]}


def _break_the_journal(monkeypatch: pytest.MonkeyPatch, *, replayed: bool) -> Any:
    """`Journal.record` raises for actor ``a`` (its replayed entry, or its
    live one); the returned call mends it."""
    real = journal_runtime.Journal.record
    broken = {"on": True}

    def record(self: Any, plan: Any, actor: Any, *args: Any, **kwargs: Any) -> int:
        if broken["on"] and actor.name == "a" and bool(kwargs.get("replayed")) == replayed:
            raise Broken("the journal")
        return real(self, plan, actor, *args, **kwargs)

    monkeypatch.setattr(journal_runtime.Journal, "record", record)
    return lambda: broken.update(on=False)


#: Each firing of `Counted`, by its input.
FIRED: list[str] = []


@task
class Counted:
    class Ports:
        In = Port[str](direction="in")
        Out = Port[str](direction="out")

    @action(consumes={"In": 1}, produces={"Out": 1})
    def go(self, In: str) -> str:
        FIRED.append(In)
        return In + "!"


@workflow(inputs={"Text": str}, outputs={"Out": str})
def counted() -> None:
    a, b = Counted(), Ask()
    connect("Text", a.In)
    connect(a.Out, b.In)
    connect(b.Out, "Out")


def test_a_journal_entry_that_cannot_be_written_leaves_the_firing_done(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The journal is the record of a firing, not part of what it did: a
    firing whose body returned has happened, whatever the entry's write
    does. Its output is queued, its input stays consumed, the error is
    raised after it, and the resume fires it no more."""
    FIRED.clear()
    mend = _break_the_journal(monkeypatch, replayed=False)
    checkpoint, outputs = _fail_then_resume(counted, tmp_path, {"Text": "x"}, mend)

    queues = _queues(checkpoint["plan"])
    assert queues["WF.Text-->a.In"] == []
    assert queues["a.Out-->b.In"] == ["x!"]
    assert checkpoint["plan"]["actors"]["a"]["fireCount"] == 1
    assert outputs == {"Out": ["x!?"]}
    assert FIRED == ["x"]
    # The record says the same: the run failed at the firing's node, by the
    # write's error, and no firing of it failed (it ended).
    error = checkpoint["failed"]
    assert "the journal" in error["message"] and error["entityInstancePath"] == ["a"]
    assert error["firingsFailedOrStopped"] == [], error


@agent(prompt="answer {in.In}", transport="mock", mock_outputs={"Out": "said"}, stateful=True)
class Talk:
    class Ports:
        In = Port[str](direction="in")
        Out = Port[str](direction="out")


@workflow(inputs={"Text": str}, outputs={"Out": str})
def talked() -> None:
    a, b = Talk(), Ask()
    connect("Text", a.In)
    connect(a.Out, b.In)
    connect(b.Out, "Out")


def test_an_agents_turn_whose_entry_fails_is_not_asked_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A stateful agent's reply is paid for and its conversation keeps the
    turn: an entry that cannot be written leaves the firing done, and the
    resume does not call the agent again."""
    calls: list[str] = []
    real = invoke_runtime.invoke_mock_agent

    def invoke(*args: Any, **kwargs: Any) -> Any:
        calls.append("call")
        return real(*args, **kwargs)

    monkeypatch.setattr(invoke_runtime, "invoke_mock_agent", invoke)
    mend = _break_the_journal(monkeypatch, replayed=False)
    out = tmp_path / "wf-out"
    with pytest.raises(Broken):
        run(talked, {"Text": "x"}, out_dir=str(out), run_id="first")
    assert calls == ["call"]
    checkpoint = _checkpoint(out / "first")
    queues = _queues(checkpoint["plan"])
    assert queues["WF.Text-->a.In"] == [] and queues["a.Out-->b.In"] == ["said"]
    assert len(decode(checkpoint["plan"]["actors"]["a"]["chatHistory"])) == 2

    mend()
    outputs = run(talked, out_dir=str(out), run_id="second", resume_from=str(out / "first"))
    assert outputs == {"Out": ["said?"]}
    assert calls == ["call"]


class Conversing:
    """Stands in for a model: answers the item n with 10 times n, and the item
    ``fail_on`` with a text no port of numbers takes while ``broken`` is set,
    to the repair prompts too; records the history each firing's first request
    was sent."""

    def __init__(self, fail_on: int) -> None:
        self.broken = True
        self.fail_on = fail_on
        self.sent: list[tuple[int, list[str]]] = []
        self.item = 0

    def __call__(self, _spec: Any, payload_text: str, _verbose: bool, **kwargs: Any) -> Any:
        try:
            self.item = json.loads(payload_text)["inputs"]["In"]
            history = kwargs.get("prior_history") or []
            self.sent.append((self.item, [m["content"] for m in history]))
        except (ValueError, KeyError, TypeError):
            pass  # a repair prompt, of the item before
        wrong = self.broken and self.item == self.fail_on
        reply = "about twenty" if wrong else str(10 * self.item)
        messages = [
            {"role": "user", "content": f"item {self.item}"},
            {"role": "assistant", "content": reply},
        ]
        return reply, messages, None, {}


@task
class Two:
    _n: int = 0

    class Ports:
        Out = Port[int](direction="out")

    @action(consumes={}, produces={"Out": 1})
    @guard(lambda self: self._n < 2)
    def emit(self) -> int:
        self._n += 1
        return self._n


@agent(prompt="Answer.", use_skill=False, transport="http", stateful=True)
class Keeps:
    class Ports:
        In = Port[int](direction="in")
        Out = Port[int](direction="out")


@workflow(outputs={"Out": int})
def kept() -> None:
    t, k = Two(), Keeps()
    connect(t.Out, k.In)
    connect(k.Out, "Out")


@pytest.mark.parametrize("by", ["checkpoint", "journal"])
def test_a_stateful_agents_firing_that_failed_leaves_no_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, by: str
) -> None:
    """Its second firing is refused after the model was asked three times:
    the firing did not happen, so its six messages go back with its token,
    and a resume fires it again with the history of the first firing alone.
    The agent no longer reads its own failed attempt."""
    model = Conversing(fail_on=2)
    monkeypatch.setattr(runner, "_invoke_agent", model)
    out = tmp_path / "wf-out"
    with pytest.raises(NodeRuleBroken, match="^k.Out takes int"):
        run(kept, out_dir=str(out), run_id="first")
    checkpoint = _checkpoint(out / "first")
    assert _queues(checkpoint["plan"])["t.Out-->k.In"] == [2]
    history = decode(checkpoint["plan"]["actors"]["k"]["chatHistory"])
    assert [m["content"] for m in history] == ["item 1", "10"]
    record = json.loads((out / "first" / "run.wf-run.json").read_text())
    (saved,) = [a for a in record["actors"] if a["instanceName"] == "k"]
    assert [m["content"] for m in saved["chatHistory"]] == ["item 1", "10"]
    if by == "journal":
        (out / "first" / "run.wf-checkpoint.json").unlink()

    model.broken = False
    outputs = run(kept, out_dir=str(out), run_id="second", resume_from=str(out / "first"))
    assert outputs == {"Out": [10, 20]}
    resumed = json.loads((out / "second" / "run.wf-run.json").read_text())
    assert ("resumedFromJournal" in resumed) == (by == "journal")
    assert model.sent == [(1, []), (2, ["item 1", "10"]), (2, ["item 1", "10"])]


def test_no_firing_starts_on_the_output_of_a_firing_whose_entry_failed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The order the reviewer of pull request 153 met once, forced: a firing
    whose entry could not be written has queued its output, and its error
    reaches the scheduler only when its worker has returned, which a loaded
    machine delays past the scheduler's next look (0.1 s at most). No
    firing starts on that output meanwhile: the run is failing from the
    moment the write failed (``_wf_failing``), so the checkpoint holds the
    output on its queue and no consumer's entry comes without its
    producer's."""
    real = runner._atomic_firing.raise_unjournalled

    def late(self: Any) -> None:
        if self.unjournalled is not None:
            time.sleep(0.5)
        real(self)

    monkeypatch.setattr(runner._atomic_firing, "raise_unjournalled", late)
    test_an_agents_turn_whose_entry_fails_is_not_asked_again(tmp_path, monkeypatch)
    lines = (tmp_path / "wf-out" / "first" / "run.wf-journal.jsonl").read_text().splitlines()
    assert [json.loads(line).get("actor") for line in lines[1:]] == []


@task
class Twice:
    """A source of two values."""

    sent: int = 0

    class Ports:
        Out = Port[str](direction="out")

    @action(consumes={}, produces={"Out": 1})
    @guard(lambda self: self.sent < 2)
    def go(self) -> str:
        self.sent += 1
        return f"v{self.sent}"


@workflow(inputs={"Text": str}, outputs={"Out": str})
def child() -> None:
    a, b = Bang(), Ask()
    connect("Text", a.In)
    connect(a.Out, b.In)
    connect(b.Out, "Out")


@workflow(inputs={"Text": str}, outputs={"Out": str})
def middle() -> None:
    c, z = child(), Bang()
    connect("Text", c.Text)
    connect(c.Out, z.In)
    connect(z.Out, "Out")


@workflow(outputs={"Out": str})
def closed() -> None:
    """No input: its one firing is all it does."""
    o, a = Twice(), Bang()
    connect(o.Out, a.In)
    connect(a.Out, "Out")


@workflow(inputs={"Text": str}, outputs={"Nested": str, "Beside": str})
def one_child() -> None:
    c, beside = child(), Bang()
    connect("Text", c.Text)
    connect(c.Out, "Nested")
    connect("Text", beside.In)
    connect(beside.Out, "Beside")


@workflow(inputs={"Text": str}, outputs={"Nested": str, "Beside": str})
def a_child_in_a_child() -> None:
    m, beside = middle(), Bang()
    connect("Text", m.Text)
    connect(m.Out, "Nested")
    connect("Text", beside.In)
    connect(beside.Out, "Beside")


@workflow(inputs={"Text": str}, outputs={"Nested": str, "Beside": str})
def a_child_with_no_input() -> None:
    c, beside = closed(), Bang()
    connect(c.Out, "Nested")
    connect("Text", beside.In)
    connect(beside.Out, "Beside")


@workflow(inputs={"Text": str}, outputs={"Nested": str, "Beside": str})
def a_child_in_a_branch() -> None:
    beside, chosen = Bang(), if_(True)
    with chosen.then:
        c = child()
        connect("Text", c.Text)
        connect(c.Out, chosen.from_then)
    connect(chosen.result, "Nested")
    connect("Text", beside.In)
    connect(beside.Out, "Beside")


@workflow(inputs={"Text": str}, outputs={"Nested": str, "Beside": str})
def a_child_in_a_body() -> None:
    beside, each = Bang(), loop(["p", "q"])
    with each:
        c = child()
        connect(each.item, c.Text)
    connect(c.Out, "Nested")
    connect("Text", beside.In)
    connect(beside.Out, "Beside")


def _fired(run_dir: Path) -> list[tuple[str, int]]:
    """Each firing of the run's journal but `beside`'s, by its node and count."""
    lines = (run_dir / "run.wf-journal.jsonl").read_text().splitlines()
    entries = [entry for line in lines if "actor" in (entry := json.loads(line))]
    return [(e["actor"], e["fireCount"]) for e in entries if e["actor"] != "beside"]


def _steps(run_dir: Path) -> list[tuple[str, int]]:
    """Each step of the run's trace but `beside`'s, by its node and count."""
    steps = json.loads((run_dir / "run.wf-queues.json").read_text())["steps"]
    named = [(s["actorInstanceName"], s["actorFireCount"]) for s in steps]
    return [step for step in named if step[0] != "beside"]


@pytest.mark.parametrize(
    "flow",
    [one_child, a_child_in_a_child, a_child_with_no_input, a_child_in_a_branch, a_child_in_a_body],
    ids=lambda flow: flow.__name__,
)
def test_a_nested_workflow_at_work_as_the_run_fails_goes_on_in_the_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, flow: Any
) -> None:
    """The entry of a node beside cannot be written while a nested workflow is
    at one of its firings, each in turn. No firing of the run starts any more,
    the nested workflow's neither: what waits in it is not done, and its own
    firing has not ended. The checkpoint says so, and the resume does the rest
    once: the outputs, the firings and the steps of a run that did not fail.
    With the last firing nothing is left to do, and the resume ends it."""
    real = journal_runtime.Journal.record
    out = tmp_path / "wf-out"
    want = run(flow, {"Text": "x"}, out_dir=str(out), run_id="whole")
    assert want["Nested"] and want["Beside"] == ["x!"]
    fired, steps = sorted(_fired(out / "whole")), sorted(_steps(out / "whole"))

    for number, at in enumerate(fired):
        begun, said = threading.Event(), threading.Event()
        failing: list[list[BaseException]] = []

        def record(
            self: Any,
            plan: Any,
            actor: Any,
            *args: Any,
            at: Any = at,
            begun: Any = begun,
            said: Any = said,
            failing: Any = failing,
            **kwargs: Any,
        ) -> int:
            if actor.name == "beside":
                failing.append(plan.options["_wf_failing"])
                said.set()
                assert begun.wait(10)
                raise Broken("the entry")
            if (journal_runtime.actor_path(plan, actor), actor.fire_count) == at:
                begun.set()
                assert said.wait(10)
                by = time.monotonic() + 10
                while not failing[0]:  # until the run is failing
                    assert time.monotonic() < by
                    time.sleep(0.001)
            return real(self, plan, actor, *args, **kwargs)

        monkeypatch.setattr(journal_runtime.Journal, "record", record)
        first, second = f"first{number}", f"second{number}"
        with pytest.raises(Broken):
            run(flow, {"Text": "x"}, out_dir=str(out), run_id=first, max_workers=4)
        monkeypatch.setattr(journal_runtime.Journal, "record", real)
        outputs = run(flow, out_dir=str(out), run_id=second, resume_from=str(out / first))
        assert outputs == want, at
        assert sorted(_fired(out / first) + _fired(out / second)) == fired, at
        assert sorted(_steps(out / first) + _steps(out / second)) == steps, at


def test_a_firings_entry_comes_before_its_outputs_are_queued(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The entry of a firing is written before its outputs are queued: a
    consumer's entry always follows its producer's. Here the producer's
    write waits for the consumer to fire, up to half a second: had the
    output been queued first, the consumer would fire meanwhile, and its
    entry would come first."""
    real = journal_runtime.Journal.record
    consumed = threading.Event()

    def record(self: Any, plan: Any, actor: Any, *args: Any, **kwargs: Any) -> int:
        if actor.name == "a":
            consumed.wait(0.5)
        if actor.name == "b":
            consumed.set()
        return real(self, plan, actor, *args, **kwargs)

    monkeypatch.setattr(journal_runtime.Journal, "record", record)
    out = tmp_path / "wf-out"
    assert run(two, {"Text": "x"}, out_dir=str(out), run_id="r") == {"Out": ["x!?"]}
    lines = (out / "r" / "run.wf-journal.jsonl").read_text().splitlines()
    actors = [json.loads(line)["actor"] for line in lines if '"seq"' in line]
    assert actors == ["a", "b"]


def test_a_tools_failure_after_its_output_was_queued_leaves_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A tool queues its file, then records its result in the shared
    context: a failure there leaves no file in the queue."""
    real = external_runtime._apply_context_patch
    broken = {"on": True}

    def patch(plan: Any, actor: Any, policy: Any, patch: Any, *, source: str) -> Any:
        ops = (patch or {}).get("ops") or []
        result = any((op.get("value") or {}).get("phase") == "result" for op in ops)
        if broken["on"] and result:
            raise Broken("the tool's result")
        return real(plan, actor, policy, patch, source=source)

    monkeypatch.setattr(external_runtime, "_apply_context_patch", patch)
    checkpoint, outputs = _fail_then_resume(
        written, tmp_path, {"Text": "x"}, lambda: broken.update(on=False)
    )

    queues = _queues(checkpoint["plan"])
    assert queues["WF.Text-->a.In"] == ["x"]
    assert queues["a.Out-->WF.Out"] == []
    (path,) = [outputs["Out"]] if not isinstance(outputs["Out"], list) else outputs["Out"]
    assert Path(str(path)).read_text() == "x!"


def test_an_agent_without_input_gets_its_firing_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An agent with no input port fires from its budget: a firing that
    fails after its output was queued gives the budget back with the
    output dropped, so the resume fires it, once."""
    mend = _break_say(monkeypatch, "[wfpy][agent] a step finished")
    checkpoint, outputs = _fail_then_resume(said, tmp_path, None, mend)

    queues = _queues(checkpoint["plan"])
    assert queues["a.Out-->b.In"] == []
    assert checkpoint["plan"]["actors"]["a"]["agentFireBudget"] == 1
    assert outputs == {"Out": ["said?"]}


def test_a_replayed_firing_whose_entry_fails_is_done(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A firing replayed from the journal (`--at-step`) is a firing too:
    its entry's failure leaves it done, and the next resume fires it no
    more."""
    FIRED.clear()
    out = tmp_path / "wf-out"
    run(counted, {"Text": "x"}, out_dir=str(out), run_id="whole")
    assert FIRED == ["x"]
    mend = _break_the_journal(monkeypatch, replayed=True)
    with pytest.raises(Broken):
        run(counted, out_dir=str(out), run_id="replayed", resume_from=str(out / "whole"), at_step=2)
    queues = _queues(_checkpoint(out / "replayed")["plan"])
    assert queues["WF.Text-->a.In"] == []
    assert queues["a.Out-->b.In"] == ["x!"]

    mend()
    outputs = run(counted, out_dir=str(out), run_id="again", resume_from=str(out / "replayed"))
    assert outputs == {"Out": ["x!?"]}
    assert FIRED == ["x"]


def test_a_nested_output_that_cannot_be_passed_on_fails_its_firing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A nested workflow's output port has no queue: the producer's firing
    puts its token on the parent's queue, so one whose passing on fails
    (the copy into the run's folder, here) fails that firing, its input
    given back in the child and nothing on the parent's queue, not lost."""
    real = runner._streamed_output_path
    broken = {"on": True}

    def passed(plan: Any, port_name: str, value: Any, copied: Any = None) -> Any:
        if broken["on"]:
            raise Broken("passing it on")
        return real(plan, port_name, value, copied)

    monkeypatch.setattr(runner, "_streamed_output_path", passed)
    checkpoint, outputs = _fail_then_resume(
        outer, tmp_path, {"Text": "x"}, lambda: broken.update(on=False)
    )

    child = checkpoint["plan"]["actors"]["c"]["subPlan"]
    assert _queues(child) == {"WF.Text-->a.In": ["x"]}
    assert _queues(checkpoint["plan"])["c.Out-->b.In"] == []
    assert outputs == {"Out": ["x!?"]}


def test_a_firing_that_happened_queues_its_outputs_in_the_order_it_put_them() -> None:
    """Held while the firing runs, queued in order when it has happened;
    a producer of another actor appends at once, as before."""

    class Actor:
        chat_history: list[Any] = []
        reply_ends: list[Any] = []
        agent_cli_session_ids: dict[str, str] = {}
        fire_count = 0
        agent_fire_budget = None

    out, other = runner.Queue("out"), runner.Queue("other")
    actor = Actor()
    actor.out_queues = {"Out": [out]}  # type: ignore[attr-defined]
    with runner._atomic_firing(actor) as firing:  # type: ignore[arg-type]
        out.enqueue(1)
        other.enqueue("x")
        out.enqueue(2)
        assert list(out.items) == [] and list(other.items) == ["x"]
    assert list(out.items) == [1, 2]
    assert [(q.id, v) for q, v in firing.put] == [("out", 1), ("other", "x"), ("out", 2)]

    with pytest.raises(Broken):
        with runner._atomic_firing(actor):  # type: ignore[arg-type]
            actor.fire_count += 1
            out.enqueue(3)
            raise Broken("after its output")
    assert list(out.items) == [1, 2] and actor.fire_count == 0
