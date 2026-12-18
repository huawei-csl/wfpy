"""The shared context is read under its lock wherever a firing reads it.

`_apply_context_patch` changes the store on worker threads under
`plan._context_lock`. The journal of a firing, the context view a task is
given before it fires, and `ctx.get` read the same store on other workers
without that lock. A commit landing during such a read raised "dictionary
changed size during iteration" and ended the run; the journal could also
keep a store with a version it did not hold, which a resume at a step then
restored. These check where the lock is held, not a race, so they do not
depend on timing or on a free-threaded build.
"""

from __future__ import annotations

import copy
import threading
from pathlib import Path
from typing import Any

import pytest

import wfpy._journal_runtime as journal_runtime
from wfpy import Port, action, connect, guard, run, task, workflow
from wfpy._context_runtime import (
    _ActionContextFacade,
    _actor_context_policy,
    _build_context_view,
)
from wfpy.runner import FifoPlan

CONTEXT_FIELDS = ("context_store", "context_version", "context_commit_seq")


class _WatchedStore(dict[str, Any]):
    """A context store that notes, at each read, whether the plan's lock is held."""

    def __init__(self, lock: Any, contents: dict[str, Any]) -> None:
        super().__init__(contents)
        self.lock = lock
        self.held: list[bool] = []

    def _note(self) -> None:
        self.held.append(self.lock.locked())

    def items(self) -> Any:
        self._note()
        return super().items()

    def __iter__(self) -> Any:
        self._note()
        return super().__iter__()

    def __contains__(self, key: object) -> bool:
        self._note()
        return super().__contains__(key)

    def __getitem__(self, key: str) -> Any:
        self._note()
        return super().__getitem__(key)

    def __deepcopy__(self, memo: dict[int, Any]) -> dict[str, Any]:
        self._note()
        return copy.deepcopy(dict(super().items()), memo)


def _watched_plan(mode: str = "scoped") -> tuple[FifoPlan, _WatchedStore]:
    plan = FifoPlan(name="ctx")
    plan.context_config["mode"] = mode
    store = _WatchedStore(plan._context_lock, {"global": {"goal": "ship"}})
    plan.context_store = store
    return plan, store


def _notes() -> Any:
    """One task that writes a key of the context at each of its three firings."""

    @task
    class Notes:
        _n: int = 0

        class Ports:
            Out = Port[int](direction="out")

        @action(consumes={}, produces={"Out": 1})
        @guard(lambda self: self._n < 3)
        def emit(self, ctx: Any) -> int:
            self._n += 1
            ctx.set(f"agent.notes.seen_{self._n}", self._n)
            return self._n

    @workflow(outputs={"Out": int})
    def flow() -> None:
        notes = Notes()
        connect(notes.Out, "Out")

    return flow


def test_the_journal_encodes_the_context_under_its_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plans: list[Any] = []
    held: list[bool] = []
    record = journal_runtime.Journal.record
    encode = journal_runtime.encode

    def recording(self: Any, plan: Any, *args: Any, **kwargs: Any) -> int:
        plans.append(plan)
        return record(self, plan, *args, **kwargs)

    def noting(value: Any, where: str) -> Any:
        if where == "context":
            held.append(plans[-1]._context_lock.locked())
        return encode(value, where)

    monkeypatch.setattr(journal_runtime.Journal, "record", recording)
    monkeypatch.setattr(journal_runtime, "encode", noting)

    outputs = run(_notes(), out_dir=str(tmp_path / "out"), run_id="r", max_workers=1)

    assert outputs["Out"] == [1, 2, 3]
    # One worker: the lock is held by the journal or by nobody.
    assert held == [True, True, True]


def test_a_replayed_context_is_put_back_under_its_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    flow = _notes()
    out = tmp_path / "out"
    assert run(flow, out_dir=str(out), run_id="first", max_workers=1)["Out"] == [1, 2, 3]

    held: list[tuple[str, bool]] = []
    replaying = threading.local()
    replay = journal_runtime.Journal.replay_firing

    def noting_replay(self: Any, plan: Any, actor: Any) -> bool | None:
        replaying.on = True
        try:
            return replay(self, plan, actor)
        finally:
            replaying.on = False

    def noting_setattr(self: Any, name: str, value: Any) -> None:
        if name in CONTEXT_FIELDS and getattr(replaying, "on", False):
            held.append((name, self._context_lock.locked()))
        object.__setattr__(self, name, value)

    monkeypatch.setattr(journal_runtime.Journal, "replay_firing", noting_replay)
    monkeypatch.setattr(FifoPlan, "__setattr__", noting_setattr)

    outputs = run(
        flow,
        out_dir=str(out),
        run_id="again",
        resume_from=str(out / "first"),
        at_step=2,
        max_workers=1,
    )

    assert outputs["Out"] == [1, 2, 3]
    # The two firings before step 2 are replayed, each with its context.
    assert held == [(name, True) for name in CONTEXT_FIELDS] * 2


@pytest.mark.parametrize("mode", ["scoped", "full"])
def test_a_context_view_reads_the_store_under_its_lock(make_actor: Any, mode: str) -> None:
    plan, store = _watched_plan(mode)
    actor = make_actor("worker")

    view = _build_context_view(plan, actor, _actor_context_policy(actor))

    assert view == {"global": {"goal": "ship"}}
    # One thread: the lock is held by the view or by nobody.
    assert store.held and store.held == [True] * len(store.held)


def test_ctx_get_reads_the_store_under_its_lock(make_actor: Any) -> None:
    plan, store = _watched_plan()
    actor = make_actor("worker")
    ctx = _ActionContextFacade(plan, actor, _actor_context_policy(actor), {})

    assert ctx.get("global.goal") == "ship"
    assert store.held and store.held == [True] * len(store.held)
