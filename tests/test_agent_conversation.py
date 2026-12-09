"""An agent's conversation: whose it is when a run is resumed, how much of it
a run keeps, and what `--agent-debug` writes of it.

A stateful agent sends the requests and replies of its earlier firings with
each new request. One that is not stateful keeps them too, to be shown, and
never sends them. The run record, the checkpoint and the firing journal hold
both, so both are bounded, and a resume gives a conversation back only to
the agent that had it.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from wfpy import Port, action, agent, connect, guard, run, task, workflow
from wfpy._checkpoint_runtime import restore_actor_state, resumes_conversation


class Model:
    """Stands in for the model: replies `reply N`, records what each firing
    was sent, and fails on the item `fail_on` while `broken` is set."""

    def __init__(self, fail_on: int | None = None) -> None:
        self.broken = fail_on is not None
        self.fail_on = fail_on
        self.sent: list[dict[str, Any]] = []

    def __call__(self, _spec: Any, payload_text: str, _verbose: bool, **kwargs: Any) -> Any:
        item = json.loads(payload_text)["inputs"]["In"]
        if self.broken and item == self.fail_on:
            raise ValueError(f"broken on {item}")
        history = kwargs.get("prior_history")
        self.sent.append({
            "item": item,
            "history": [m["content"] for m in history] if history else [],
            "session": kwargs.get("cli_session_id"),
        })
        reply = f"reply {item}"
        messages = [
            {"role": "user", "content": f"item {item}"},
            {"role": "assistant", "content": reply},
        ]
        return reply, messages, None, {"opencodeSessionID": f"session {item}"}


def _writer(stateful: bool, budget: int = 50) -> Any:
    """A class named `Writer` each time: the same agent, as a resume sees it."""

    @agent(prompt="Write.", use_skill=False, transport="acp", stateful=stateful,
           context_budget=budget)
    class Writer:
        class Ports:
            In = Port[int](direction="in")
            Out = Port[str](direction="out")

    return Writer


def _graph(writer_class: Any, items: int = 3) -> Any:
    @task
    class Count:
        _n: int = 0

        class Ports:
            Out = Port[int](direction="out")

        @action(consumes={}, produces={"Out": 1})
        @guard(lambda self: self._n < items)
        def emit(self) -> int:
            self._n += 1
            return self._n

    @workflow(outputs={"Out": str})
    def wf() -> None:
        count = Count()
        writer = writer_class()
        connect(count.Out, writer.In)
        connect(writer.Out, "Out")

    return wf


class TestAResumeGivesTheConversationBackToItsOwnAgent:
    """The first run fails on the second item, after the first firing; the
    second resumes it with the agent as stateful as `now`."""

    def resume(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *,
               recorded: bool, now: bool) -> dict[str, Any]:
        model = Model(fail_on=2)
        monkeypatch.setattr("wfpy.runner._invoke_agent", model)
        out = tmp_path / "wf-out"
        with pytest.raises(ValueError, match="broken on 2"):
            run(_graph(_writer(recorded)), out_dir=str(out), run_id="first")
        checkpoint = json.loads((out / "first" / "run.wf-checkpoint.json").read_text())
        saved = checkpoint["plan"]["actors"]["writer"]
        assert (saved["stateful"], saved["entityName"]) == (recorded, "Writer")

        model.broken = False
        outputs = run(_graph(_writer(now)), out_dir=str(out), run_id="second",
                      resume_from=str(out / "first"))
        assert outputs == {"Out": ["reply 1", "reply 2", "reply 3"]}
        return model.sent[1]  # the first firing after the resume

    def test_a_stateful_agent_takes_back_its_own(self, tmp_path, monkeypatch):
        sent = self.resume(tmp_path, monkeypatch, recorded=True, now=True)
        assert sent == {"item": 2, "history": ["item 1", "reply 1"], "session": "session 1"}

    def test_a_history_kept_to_be_shown_is_no_conversation(self, tmp_path, monkeypatch):
        """Recorded by an agent that was not stateful (wfpy's default before):
        its history was never sent, and its last session was one firing's."""
        sent = self.resume(tmp_path, monkeypatch, recorded=False, now=True)
        assert sent == {"item": 2, "history": [], "session": None}

    def test_an_agent_that_is_no_longer_stateful_sends_none(self, tmp_path, monkeypatch):
        sent = self.resume(tmp_path, monkeypatch, recorded=True, now=False)
        assert sent == {"item": 2, "history": [], "session": None}


class TestTheRuleOfAResume:
    def actor(self, make_agent_actor: Any, *, stateful: bool) -> Any:
        actor = make_agent_actor(stateful=stateful, transport="acp")
        return actor

    def saved(self, **kw: Any) -> dict[str, Any]:
        entry = {
            "stateful": True,
            "entityName": "object",  # the class of the fixture's instance
            "chatHistory": [{"role": "user", "content": "hi"}],
            "agentCliSessionIds": {"opencode": "s-1"},
        }
        entry.update(kw)
        return entry

    def test_its_own_conversation_comes_back(self, make_agent_actor):
        actor = self.actor(make_agent_actor, stateful=True)
        restore_actor_state(actor, self.saved())
        assert actor.chat_history == [{"role": "user", "content": "hi"}]
        assert actor.agent_cli_session_ids == {"opencode": "s-1"}

    @pytest.mark.parametrize("saved", [
        {"stateful": False},
        {"stateful": None},  # written before the rule: it does not say
        {"entityName": "Another"},
    ])
    def test_another_s_does_not(self, make_agent_actor, saved):
        entry = self.saved(**saved)
        if entry["stateful"] is None:
            del entry["stateful"]
        actor = self.actor(make_agent_actor, stateful=True)
        assert resumes_conversation(actor, entry) is False
        restore_actor_state(actor, entry)
        assert actor.chat_history == []
        assert actor.agent_cli_session_ids == {}

    def test_a_conversation_that_is_not_its_own_is_said_to_be_dropped(
        self, make_agent_actor, caplog
    ):
        actor = self.actor(make_agent_actor, stateful=True)
        with caplog.at_level("WARNING", logger="wfpy"):
            restore_actor_state(actor, self.saved(entityName="Another"))
        assert "not this agent's" in caplog.text
        assert "Another" in caplog.text

    def test_an_entry_with_no_conversation_leaves_the_agent_as_it_is(self, make_agent_actor):
        """`--resume-chat-from` runs before the checkpoint restore, and the
        checkpoint holds an entry for every actor, fired or not."""
        actor = self.actor(make_agent_actor, stateful=True)
        actor.chat_history = [{"role": "user", "content": "from the record"}]
        actor.agent_cli_session_ids = {"opencode": "s-record"}
        restore_actor_state(actor, {"state": {}})
        assert actor.chat_history == [{"role": "user", "content": "from the record"}]
        assert actor.agent_cli_session_ids == {"opencode": "s-record"}

    def test_an_agent_that_is_not_stateful_gets_its_history_to_show(self, make_agent_actor):
        actor = self.actor(make_agent_actor, stateful=False)
        restore_actor_state(actor, self.saved())
        assert actor.chat_history == [{"role": "user", "content": "hi"}]
        assert actor.agent_cli_session_ids == {}

    def test_what_comes_back_is_kept_to_the_budget(self, make_agent_actor):
        actor = make_agent_actor(stateful=True, context_budget=2, transport="acp")
        history = [{"role": r, "content": str(i)} for i in range(3) for r in ("user", "assistant")]
        restore_actor_state(actor, self.saved(chatHistory=history))
        assert [m["content"] for m in actor.chat_history] == ["2", "2"]


class TestWhatARunKeeps:
    def test_an_agent_that_is_not_stateful_keeps_its_budget(self, tmp_path, monkeypatch):
        """Shown, never sent, and no longer unbounded: each entry of the journal
        held all of it, so the journal grew with the square of the firings."""
        model = Model()
        monkeypatch.setattr("wfpy.runner._invoke_agent", model)
        run(_graph(_writer(False, budget=2), items=5), out_dir=str(tmp_path), run_id="r")

        assert all(sent["history"] == [] for sent in model.sent)
        record = json.loads((tmp_path / "r" / "run.wf-run.json").read_text())
        writer = next(a for a in record["actors"] if a["instanceName"] == "writer")
        assert [m["content"] for m in writer["chatHistory"]] == ["item 5", "reply 5"]
        assert writer["stateful"] is False
        journal = [json.loads(line) for line in
                   (tmp_path / "r" / "run.wf-journal.jsonl").read_text().splitlines()]
        firings = [e for e in journal if e.get("actor") == "writer"]
        assert len(firings) == 5
        assert max(len(e.get("chatHistory") or []) for e in firings) == 2

    def test_agent_debug_writes_what_each_firing_adds(self, tmp_path, monkeypatch):
        model = Model()
        monkeypatch.setattr("wfpy.runner._invoke_agent", model)
        run(_graph(_writer(True)), out_dir=str(tmp_path), run_id="r", agent_debug=True)

        debug = tmp_path / "r" / "agent-debug"
        added = [json.loads((debug / f"writer__chat_history__{n}.json").read_text())
                 for n in range(3)]
        assert [[m["content"] for m in messages] for messages in added] == [
            ["item 1", "reply 1"], ["item 2", "reply 2"], ["item 3", "reply 3"],
        ]
        record = json.loads((tmp_path / "r" / "run.wf-run.json").read_text())
        writer = next(a for a in record["actors"] if a["instanceName"] == "writer")
        assert writer["chatHistory"] == [m for messages in added for m in messages]
