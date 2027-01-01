"""The live overlay holds steady for a reader polling it: written whole, gone only after the record.

The IDE polls ``run.wf-viewer.live.json`` every 400ms while a run writes it.
``Path.write_text`` truncates first, so a read in between found the
file empty or cut short, and the run's state blinked off the diagram. And the
live file went at the end of a run before the run was in ``run-log.jsonl``, so
for a moment a reader found only the previous run.

No firing writes it: a thread of its own does, a few times a second where
something changed, and once more as the run ends.
"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any, Callable

import pytest

import wfpy._run_artifacts as artifacts
import wfpy._run_finalization as finalization
from wfpy import Port, action, connect, guard, run, task, workflow
from wfpy._run_artifacts import _ViewerOverlayBase, _ViewerOverlayWriter, _write_text_atomic
from wfpy.runner import FifoPlan


def test_atomic_write_leaves_the_file_whole_and_no_sibling(tmp_path):
    target = tmp_path / "run.wf-viewer.live.json"
    _write_text_atomic(target, json.dumps({"n": 1}))
    _write_text_atomic(target, json.dumps({"n": 2}))
    assert json.loads(target.read_text()) == {"n": 2}
    assert sorted(p.name for p in tmp_path.iterdir()) == ["run.wf-viewer.live.json"]


def test_live_overlay_writer_writes_atomically(tmp_path, make_actor, running_firing):
    base = _ViewerOverlayBase(
        run_id="r", workflow_name="wf", source_path="/wf.py", started_at="t", out_dir="/out"
    )
    plan = FifoPlan(name="wf")
    writer = _ViewerOverlayWriter(plan, base, tmp_path / "live.json")
    writer.mark_running()
    running_firing(plan, make_actor("a"))
    writer.mark_running()
    written = json.loads((tmp_path / "live.json").read_text())
    assert written["active"][0]["entityInstanceName"] == "a"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["live.json"]


@task
class _Doubler:
    class Ports:
        In = Port[int]()
        Out = Port[int]()

    def action(self, x: int) -> int:
        return x * 2


@pytest.mark.parametrize("fails", [False, True])
def test_live_file_goes_only_after_the_run_is_in_the_log(tmp_path, monkeypatch, fails):
    @task
    class Boom:
        class Ports:
            In = Port[int]()
            Out = Port[int]()

        @action(consumes={"In": 1}, produces={"Out": 1})
        def explode(self, x: int) -> int:
            raise RuntimeError("boom")

    @workflow(inputs={"In": int}, outputs={"Out": int})
    def wf():
        node = Boom() if fails else _Doubler()
        connect("In", node.In)
        connect(node.Out, "Out")

    live_path = tmp_path / "run.wf-viewer.live.json"
    seen: list[bool] = []
    original = finalization._persist_run_record

    def record_then_look(*args, **kwargs):
        original(*args, **kwargs)
        # The record is written: the live file must still be there.
        seen.append(live_path.exists())

    monkeypatch.setattr(finalization, "_persist_run_record", record_then_look)

    if fails:
        with pytest.raises(RuntimeError):
            run(wf, inputs={"In": 1}, out_dir=str(tmp_path))
    else:
        assert run(wf, inputs={"In": 1}, out_dir=str(tmp_path))["Out"] == [2]

    assert seen == [True]
    assert not live_path.exists()
    assert (tmp_path / "run-log.jsonl").exists()


# ── When it is written ───────────────────────────────────────────────────

LIVE = "run.wf-viewer.live.json"


def _until(true: Callable[[], Any], what: str) -> Any:
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        if found := true():
            return found
        time.sleep(0.005)
    raise AssertionError(f"not within 30 s: {what}")


@pytest.fixture
def writes(monkeypatch: pytest.MonkeyPatch) -> list[tuple[float, str, dict[str, Any]]]:
    """Each write of the live file: when it began, on which thread, and what
    it says."""
    made: list[tuple[float, str, dict[str, Any]]] = []
    write = artifacts._write_text_atomic

    def noted(path: Path, text: Any, *args: Any, **kwargs: Any) -> bool:
        if path.name == LIVE:
            made.append((time.monotonic(), threading.current_thread().name, json.loads(text)))
        return write(path, text, *args, **kwargs)

    monkeypatch.setattr(artifacts, "_write_text_atomic", noted)
    return made


@task
class _Count:
    upto: int
    _n: int = 0

    class Ports:
        Out = Port[int](direction="out")

    @action(consumes={}, produces={"Out": 1})
    @guard(lambda self: self._n < self.upto)
    def emit(self) -> int:
        self._n += 1
        return self._n


@task
class _Next:
    refuses: int  # raises at this one

    class Ports:
        In = Port[int](direction="in")
        Out = Port[int](direction="out")

    @action(consumes={"In": 1}, produces={"Out": 1})
    def go(self, x: int) -> int:
        if x == self.refuses:
            raise RuntimeError("no more")
        return x


@pytest.mark.parametrize("fails", [False, True])
def test_the_writes_are_of_the_time_and_not_of_the_firings(
    fails: bool, tmp_path: Path, writes: list[tuple[float, str, dict[str, Any]]]
) -> None:
    """A write as the run begins, one a quarter of a second at most while it
    runs, and one as it ends, which says what it ended with."""

    @workflow(outputs={"Out": int})
    def chain():
        last = _Count(upto=20).Out
        for at in range(15):
            node = _Next(refuses=20 if fails and at == 14 else 0)
            connect(last, node.In)
            last = node.Out
        connect(last, "Out")

    began = time.monotonic()
    if fails:
        with pytest.raises(RuntimeError, match="no more"):
            run(chain, out_dir=str(tmp_path), run_id="r", max_workers=1)
    else:
        run(chain, out_dir=str(tmp_path), run_id="r", max_workers=1)
    took = time.monotonic() - began

    assert len(writes) <= 2 + took / artifacts.LIVE_EVERY_S
    assert [by for _, by, _ in writes[1:]] == ["wfpy-live"] * (len(writes) - 1)
    first, last = writes[0][2], writes[-1][2]
    assert first["running"] is True and "active" not in first
    assert not any("lastToken" in edge for edge in first["edges"].values())
    assert last["running"] is not fails and "active" not in last
    final = json.loads((tmp_path / "r" / "run.wf-viewer.json").read_text())["edges"]
    assert last["edges"] == final
    tokens = [Path(edge["lastToken"]).read_text().strip() for edge in final.values()]
    assert sorted(tokens) == ["19"] * fails + ["20"] * (16 - fails)
    assert not (tmp_path / LIVE).exists()
    assert not [t for t in threading.enumerate() if t.name == "wfpy-live"]


def test_a_firing_that_goes_on_is_shown_and_then_the_file_rests(
    tmp_path: Path, writes: list[tuple[float, str, dict[str, Any]]]
) -> None:
    """One begun just after a write, in a nested workflow, is in the file at
    the next look, with its path, while it still runs; nothing is written
    again until something changes, and then that is."""
    began, go_on = threading.Event(), threading.Event()

    @task
    class Long:
        class Ports:
            In = Port[int](direction="in")
            Out = Port[int](direction="out")

        @action(consumes={"In": 1}, produces={"Out": 1})
        def go(self, x: int) -> int:
            began.set()
            assert go_on.wait(60)
            return x

    @workflow(inputs={"In": int}, outputs={"Out": int})
    def inside():
        long = Long()
        connect("In", long.In)
        connect(long.Out, "Out")

    @workflow(outputs={"Out": int})
    def flow():
        c = _Count(upto=1)
        child = inside()
        connect(c.Out, child.In)
        connect(child.Out, "Out")

    running = threading.Thread(
        target=run, args=(flow,), kwargs={"out_dir": str(tmp_path), "run_id": "r"}
    )
    running.start()
    try:
        assert began.wait(30)

        def active() -> list[tuple[list[str], int]]:
            said = json.loads((tmp_path / LIVE).read_text())
            return [(a["entityInstancePath"], a["fireCount"]) for a in said.get("active", [])]

        both = [(["child"], 0), (["child", "long"], 0)]
        _until(lambda: active() == both, "the two firings in the file")
        written = len(writes)
        time.sleep(3 * artifacts.LIVE_EVERY_S)
        assert len(writes) == written, "the same state was written again"
    finally:
        go_on.set()
        running.join(30)
    assert not running.is_alive()
    assert "active" not in writes[-1][2]


def _writer(folder: Path) -> tuple[FifoPlan, _ViewerOverlayWriter]:
    plan = FifoPlan(name="wf")
    plan.edge_info_by_queue_id = {"q": {"queueId": "q", "outPort": "Out", "inPort": "In"}}
    base = _ViewerOverlayBase(
        run_id="r", workflow_name="wf", source_path="/wf.py", started_at="t", out_dir="/out"
    )
    return plan, _ViewerOverlayWriter(plan, base, folder / LIVE)


@pytest.fixture(params=["before-its-file", "after-its-file"])
def held(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> Any:
    """The live thread's first write, held on the disk until let go: before
    its file is made, or with it whole and not yet in its place."""
    write, entered, let_go = Path.write_text, threading.Event(), threading.Event()

    def slow(self: Path, text: str, *args: Any, **kwargs: Any) -> int:
        made = 0 if request.param == "before-its-file" else write(self, text, *args, **kwargs)
        if threading.current_thread().name == "wfpy-live":
            entered.set()
            assert let_go.wait(60)
        return made or write(self, text, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", slow)
    yield entered, let_go
    let_go.set()


def test_the_end_of_the_file_waits_for_no_write_and_no_write_follows_it(
    tmp_path: Path, held: tuple[threading.Event, threading.Event]
) -> None:
    """A stop at once: the last state is asked for without a wait, the file
    removed while a write of it is held, and the write, once let go, leaves
    nothing. Called on the test's own thread, which would hang on a wait."""
    entered, let_go = held
    plan, writer = _writer(tmp_path)
    writer.mark_running()
    plan.edge_last_token_by_queue_id["q"] = 1
    writer.start()
    thread = writer._thread
    assert thread is not None and entered.wait(30)
    writer.finish(running=False, wait=False)
    writer.cleanup()
    assert thread.is_alive() and list(tmp_path.iterdir()) == []
    let_go.set()
    thread.join(30)
    assert not thread.is_alive()
    plan.edge_last_token_by_queue_id["q"] = 2
    writer.mark_running()
    assert list(tmp_path.iterdir()) == []


def test_an_end_that_comes_during_a_write_is_written_after_it(
    tmp_path: Path, held: tuple[threading.Event, threading.Event]
) -> None:
    entered, let_go = held
    plan, writer = _writer(tmp_path)
    writer.start()
    assert entered.wait(30)
    plan.edge_last_token_by_queue_id["q"] = "last"
    writer.finish(running=False, wait=False)
    let_go.set()
    writer.finish(running=False)
    said = json.loads((tmp_path / LIVE).read_text())
    assert said["running"] is False and '"lastToken": "last"' in json.dumps(said)


def test_a_slow_disk_is_written_to_a_fifth_of_the_time(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    writes: list[tuple[float, str, dict[str, Any]]],
) -> None:
    write, took = Path.write_text, 0.1

    def slow(self: Path, *args: Any, **kwargs: Any) -> int:
        time.sleep(took)
        return write(self, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", slow)
    monkeypatch.setattr(artifacts, "LIVE_EVERY_S", 0.01)
    plan, writer = _writer(tmp_path)
    writer.start()
    token = iter(range(1 << 30))

    def four() -> bool:
        plan.edge_last_token_by_queue_id["q"] = next(token)
        return len(writes) >= 4

    _until(four, "four writes")
    writer.finish(running=True)
    writer.cleanup()
    times = [at for at, _, _ in writes[:4]]
    assert min(b - a for a, b in zip(times, times[1:])) >= 5 * took


def test_a_write_the_disk_holds_is_followed_by_a_second_at_most(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    writes: list[tuple[float, str, dict[str, Any]]],
) -> None:
    """What waits for the disk keeps no other thread from running: the next
    write says what runs now soon after it, not four times as long later."""
    write, took = Path.write_text, 1.0

    def slow(self: Path, *args: Any, **kwargs: Any) -> int:
        time.sleep(took)
        return write(self, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", slow)
    plan, writer = _writer(tmp_path)
    writer.start()
    _until(lambda: writes, "a write")
    plan.edge_last_token_by_queue_id["q"] = 1
    _until(lambda: len(writes) == 2, "the next write")
    writer.cleanup()
    assert writes[1][0] - writes[0][0] < 4 * took


def test_a_token_that_cannot_be_said_ends_no_run_and_no_later_write(tmp_path: Path) -> None:
    class Unsaid:
        def __repr__(self) -> str:
            looked.set()
            raise RuntimeError("no words for it")

    looked = threading.Event()
    plan, writer = _writer(tmp_path)
    plan.edge_last_token_by_queue_id["q"] = Unsaid()
    writer.start()
    assert looked.wait(30)
    plan.edge_last_token_by_queue_id["q"] = "said"
    _until((tmp_path / LIVE).exists, "the next write")
    writer.finish(running=True)
    said = json.loads((tmp_path / LIVE).read_text())
    assert [edge["lastToken"] for edge in said["edges"].values()] == ["said"]


def test_a_run_that_can_start_no_thread_for_it_says_its_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refused(self: threading.Thread) -> None:
        raise RuntimeError("can't start new thread")

    plan, writer = _writer(tmp_path)
    with monkeypatch.context() as none_left:
        none_left.setattr(threading.Thread, "start", refused)
        writer.start()
    plan.edge_last_token_by_queue_id["q"] = 7
    writer.finish(running=False)
    said = json.loads((tmp_path / LIVE).read_text())
    assert said["running"] is False and '"lastToken": 7' in json.dumps(said)


def test_a_run_that_fails_after_its_last_firing_says_so(tmp_path: Path) -> None:
    """The thread has made its last write, and ended, when the run fails."""
    _, writer = _writer(tmp_path)
    writer.start()
    writer.finish(running=True)
    assert json.loads((tmp_path / LIVE).read_text())["running"] is True
    writer.finish(running=False, wait=False)  # a stop at once writes its record first
    assert json.loads((tmp_path / LIVE).read_text())["running"] is True
    writer.finish(running=False)
    assert json.loads((tmp_path / LIVE).read_text())["running"] is False
