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


@pytest.mark.parametrize("indent", [None, 2, 4, "\t"])
def test_a_long_text_is_written_as_the_standard_library_writes_it(indent: Any) -> None:
    """The run's files escape a long text a part at a time (so that one call
    into C does not hold the interpreter's lock for the whole text): the
    text written is the standard library's, escapes and indents included."""
    import math

    from wfpy import _run_artifacts

    part = _run_artifacts._TEXT_PART
    long = ("a\u00e9\"\\\n\U0001f600\x00\ud800" * (part // 3 + 7))[: part * 2 + 5]
    value = {
        "t": [long, "x" * (part + 1), "y" * part, "", 1.5, 2, None, True, {"k": {"n": [long]}}],
        "f": [math.inf, -math.inf, math.nan],
        3: "three",
    }

    class _Plain(json.JSONEncoder):
        default = _run_artifacts._RuntimeJsonEncoder.default

    for ensure_ascii in (True, False):
        got = json.dumps(value, cls=_run_artifacts._RuntimeJsonEncoder, indent=indent,
                         ensure_ascii=ensure_ascii)  # fmt: skip
        want = json.dumps(value, cls=_Plain, indent=indent, ensure_ascii=ensure_ascii)
        assert got == want
    assert _run_artifacts._runtime_json_dumps(value) == json.dumps(value, cls=_Plain, indent=2)
    assert _run_artifacts._runtime_json_dumps_line(value) == json.dumps(value, cls=_Plain)
    assert json.dumps(value, cls=_run_artifacts.PartedJsonEncoder, default=repr) == json.dumps(
        value, default=repr
    )


def test_a_journals_heads_are_what_its_reading_gives_at_every_cut(tmp_path: Path) -> None:
    """What a stop at once reads of the journal without parsing its values
    (`journal_heads`: each whole firing's ``actor``, ``fireCount`` and
    ``seq``) is what `load_journal` gives, the journal cut at any byte: a
    line cut short dropped, a line of another form read whole."""
    from wfpy import _journal_runtime

    lines = [
        {"header": {"workflow": "w", "inputs": {"In": 'a"}\n'}}},
        {"actor": "a", "fireCount": 1, "consumed": [], "produced": [["Out", ['"seq": 9}']]],
         "seq": 1},
        {"actor": 'k/\u00e9"q', "fireCount": 2, "replayed": True, "produced": [], "seq": 2},
        {"actor": "b", "fireCount": 1, "notReplayable": "x" * 300, "seq": 3},
    ]  # fmt: skip
    text = "".join(json.dumps(line) + "\n" for line in lines).encode()
    other = (json.dumps({"seq": 4, "actor": "c", "fireCount": 1}) + "\n").encode()
    for whole in (text, text + other):
        for cut in range(len(whole) + 1):
            (tmp_path / _journal_runtime.JOURNAL).write_bytes(whole[:cut])
            try:
                _, entries = _journal_runtime.load_journal(tmp_path)
            except ValueError:
                continue  # no header whole: neither reads it
            want = [{"actor": e["actor"], "fireCount": e["fireCount"], "seq": e["seq"]}
                    for e in entries]  # fmt: skip
            assert _journal_runtime.journal_heads(tmp_path) == want, cut
            assert _journal_runtime.last_whole_seq(tmp_path) == (want[-1]["seq"] if want else 0)


def test_a_long_text_written_leaves_the_other_threads_running() -> None:
    """The escape of a 60 MB value lets another thread run between its parts
    (one call into C escaped a 30 MB text whole, about 0.2 s of the
    interpreter's lock, during which no other thread of the process ran),
    and a write given up stops at its next part."""
    import threading
    import time

    from wfpy import _run_artifacts

    value = {"steps": [{"tokens": ["1" * 30_000_000]}, {"tokens": ["2" * 30_000_000]}]}
    gaps: list[float] = []
    done = threading.Event()

    def beside() -> None:
        last = time.perf_counter()
        while not done.is_set():
            time.sleep(0.001)
            now = time.perf_counter()
            gaps.append(now - last)
            last = now

    other = threading.Thread(target=beside)
    other.start()
    try:
        text = _run_artifacts._runtime_json_dumps(value)
    finally:
        done.set()
        other.join()
    assert len(text) > 60_000_000
    assert max(gaps) < 0.1, max(gaps)

    parts: list[int] = []
    with _run_artifacts.given_up_when(lambda: len(parts) > 2):
        escape = _run_artifacts._in_parts(lambda t: parts.append(len(t)) or json.dumps(t))
        with pytest.raises(_run_artifacts.WritesGivenUp):
            escape("x" * (_run_artifacts._TEXT_PART * 10))
    assert len(parts) == 3, parts
