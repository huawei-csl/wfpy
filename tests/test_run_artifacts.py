import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from wfpy.runner import _AgentContextWriter, _plan_has_agents, _record_agent_chat_history
from wfpy._agent_request_runtime import _sanitize_prior_history_for_request


def test_plan_has_agents_detects_nested_agents():
    nested_agent = SimpleNamespace(kind="agent")
    nested_plan = SimpleNamespace(actors=[nested_agent])
    nested_workflow = SimpleNamespace(
        kind="workflow",
        sub_plan=nested_plan,
    )
    root_plan = SimpleNamespace(actors=[nested_workflow])

    assert _plan_has_agents(root_plan) is True


def test_non_stateful_agents_still_record_visible_chat_history():
    actor = SimpleNamespace(name="optimizer", chat_history=[])
    agent_spec = SimpleNamespace(
        stateful=False,
        truncation_strategy="sliding",
        context_budget=2,
    )

    _record_agent_chat_history(
        actor,
        agent_spec,
        [
            {"role": "user", "content": "optimize this kernel"},
            {"role": "assistant", "content": "candidate ready", "thinking": "checked constraints"},
        ],
        verbose=False,
    )

    assert [msg["role"] for msg in actor.chat_history] == ["user", "assistant"]
    assert actor.chat_history[1]["thinking"] == "checked constraints"


@pytest.mark.parametrize(("budget", "kept"), [(2, ["three", "THREE"]), (1, ["THREE"])])
def test_non_stateful_agents_keep_their_context_budget_of_it(budget, kept):
    """A budget too small for a whole exchange still keeps the newest message:
    this history is shown, never sent, so no request starts with it."""
    actor = SimpleNamespace(name="classifier", chat_history=[])
    agent_spec = SimpleNamespace(
        stateful=False, truncation_strategy="sliding", context_budget=budget
    )

    for item in ("one", "two", "three"):
        _record_agent_chat_history(
            actor,
            agent_spec,
            [{"role": "user", "content": item}, {"role": "assistant", "content": item.upper()}],
            verbose=False,
        )

    assert [msg["content"] for msg in actor.chat_history] == kept


def test_prior_history_sanitization_drops_non_request_metadata():
    cleaned = _sanitize_prior_history_for_request(
        "openai",
        [
            {
                "role": "assistant",
                "content": "candidate ready",
                "thinking": "checked constraints",
                "replyTimeMs": 1234,
            }
        ],
    )

    assert cleaned == [{"role": "assistant", "content": "candidate ready"}]


def test_agent_context_writer_updates_for_nested_agent_history(tmp_path):
    agent_spec = SimpleNamespace(
        model="gpt-test",
        stateful=True,
        context_budget=8,
        truncation_strategy="sliding",
    )
    nested_agent = SimpleNamespace(
        kind="agent",
        name="optimizer",
        fire_count=0,
        chat_history=[],
        instance=SimpleNamespace(),
        meta=SimpleNamespace(agent_spec=agent_spec),
    )
    nested_plan = SimpleNamespace(actors=[nested_agent])
    nested_workflow = SimpleNamespace(
        kind="workflow",
        name="optimize",
        sub_plan=nested_plan,
    )
    root_plan = SimpleNamespace(actors=[nested_workflow])
    live_path = tmp_path / "run.wf-agent-context.live.json"

    writer = _AgentContextWriter(
        root_plan,
        "run-1",
        "chunk_o_optimize_composed_workflow",
        "/tmp/root.py",
        live_path,
    )

    writer.write()
    assert not live_path.exists()

    nested_agent.fire_count = 1
    nested_agent.chat_history = [{"role": "user", "content": "optimize this kernel"}]
    writer.write()

    payload = json.loads(live_path.read_text())
    assert payload["runId"] == "run-1"
    assert payload["agents"][0]["instanceName"] == "optimizer"
    assert payload["agents"][0]["chatHistory"][0]["content"] == "optimize this kernel"


def test_a_write_that_outlives_its_cut_removes_its_own_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A stop at once gives up on the record's writes (`cut_writes`), which
    removes the file of each write it finds for `CUT_WAIT_S` at most. A
    write whose file appears after that (a slow disk) finds its folder cut
    and removes its own file: nothing half written is left."""
    import threading

    from wfpy import _run_artifacts

    monkeypatch.setattr(_run_artifacts, "CUT_WAIT_S", 0.05)
    target = tmp_path / "run.wf-run.json"
    entered = threading.Event()
    release = threading.Event()
    write_text = Path.write_text

    def slow(self: Path, text: str, *args: Any, **kwargs: Any) -> int:
        if self.name.endswith(".tmp"):
            entered.set()
            assert release.wait(30)
        return write_text(self, text, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", slow)
    writer = threading.Thread(
        target=_run_artifacts._write_text_atomic, args=(target, '{"half": "written"}')
    )
    writer.start()
    try:
        assert entered.wait(30)
        _run_artifacts.cut_writes(tmp_path)  # gives up after CUT_WAIT_S
        assert not (tmp_path / "run.wf-run.json.tmp").exists()
    finally:
        release.set()
        writer.join(30)
        _run_artifacts._CUT.remove(str(tmp_path))
    assert sorted(p.name for p in tmp_path.iterdir()) == []


def test_a_cut_that_spares_the_stop_lets_its_write_land_and_no_other(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A stop at once that gives up on the run's thread's writes and writes
    the record itself (`cut_writes(..., spare=)`): the run's write, held in
    the middle, never lands and leaves no file, the stop's lands whole
    beside it (a file of its own name, which the run's write never
    removes), and a later cut without the spare gives the stop's up too."""
    import threading

    from wfpy import _run_artifacts

    monkeypatch.setattr(_run_artifacts, "CUT_WAIT_S", 0.05)
    target = tmp_path / "run.wf-run.json"
    entered = threading.Event()
    release = threading.Event()
    write_text = Path.write_text

    def slow(self: Path, text: str, *args: Any, **kwargs: Any) -> int:
        if self.name == "run.wf-run.json.tmp":
            write_text(self, text[: len(text) // 2], *args, **kwargs)
            entered.set()
            assert release.wait(30)
        return write_text(self, text, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", slow)
    landed: list[bool] = []
    runs = threading.Thread(
        target=lambda: landed.append(
            _run_artifacts._write_text_atomic(target, '{"by": "the run"}')
        )
    )
    runs.start()
    try:
        assert entered.wait(30)
        _run_artifacts.cut_writes(tmp_path, spare=threading.get_ident())
        assert _run_artifacts.writes_given_up(tmp_path)
        assert _run_artifacts._write_text_atomic(target, '{"by": "the stop"}') is True
        release.set()
        runs.join(30)
        assert landed == [False]
        assert sorted(p.name for p in tmp_path.iterdir()) == ["run.wf-run.json"]
        assert json.loads(target.read_text()) == {"by": "the stop"}
        _run_artifacts.cut_writes(tmp_path)
        assert _run_artifacts._write_text_atomic(target, '{"by": "late"}') is False
        assert json.loads(target.read_text()) == {"by": "the stop"}
    finally:
        release.set()
        runs.join(30)
        while str(tmp_path) in _run_artifacts._CUT:
            _run_artifacts._CUT.remove(str(tmp_path))
        _run_artifacts._SPARED.pop(str(tmp_path), None)
