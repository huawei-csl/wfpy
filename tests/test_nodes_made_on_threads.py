"""A node made on a thread that a workflow body starts.

The graph a body builds is held in a context variable (two runs, or two
nested workflows, build at once on two threads), and a thread a body starts
has not its context: on Python 3.14 too, where a thread inherits its
starter's context only on a free-threaded build
(``sys.flags.thread_inherit_context``). A node made there belongs to no
graph. Before, such a node connected in the body was left out of the run in
silence (``{'A': [1], 'B': None}``); one wfpy 1.4 put in its one graph of
the process. It is refused at ``connect()``, with how to make it on such a
thread; and a node made there and never connected is warned of when the
body returns, since 1.4 had it in the graph, where it ran.
"""

from __future__ import annotations

import asyncio
import contextvars
import re
import threading
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest

from wfpy import Port, action, connect, run, task, workflow


@task
class Emit:
    k: int
    _done: bool = False

    class Ports:
        Out = Port[int](direction="out")

    @action(consumes={}, produces={"Out": 1})
    def go(self) -> int | None:
        if self._done:
            return None
        self._done = True
        return self.k


def _two(make: Any) -> Any:
    @workflow(outputs={"A": int, "B": int})
    def wf() -> None:
        a, b = make()
        connect(a.Out, "A")
        connect(b.Out, "B")

    return wf


def _run(flow: Any, tmp_path: Path) -> Any:
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        return run(flow, out_dir=str(tmp_path), run_id="r")


def test_a_node_made_on_a_pool_s_thread_is_refused_at_connect(tmp_path: Path) -> None:
    def make() -> Any:
        with ThreadPoolExecutor(2) as pool:
            return list(pool.map(lambda k: Emit(k=k), [1, 2]))

    with pytest.raises(TypeError) as refused:
        _run(_two(make), tmp_path)
    said = str(refused.value)
    assert "Emit.Out is a port of a Emit node made outside any workflow's body" in said
    assert "or on a thread the body started, which has not its context" in said
    assert "ctx = contextvars.copy_context() in the body, then executor.submit(ctx.run" in said


def test_a_helper_started_with_the_body_s_context_makes_nodes_of_its_graph(
    tmp_path: Path,
) -> None:
    def make() -> Any:
        with ThreadPoolExecutor(2) as pool:
            futures = [pool.submit(contextvars.copy_context().run, Emit, k=k) for k in (1, 2)]
            return [future.result() for future in futures]

    assert _run(_two(make), tmp_path) == {"A": [1], "B": [2]}


def test_asyncio_to_thread_copies_the_body_s_context(tmp_path: Path) -> None:
    def make() -> Any:
        async def both() -> Any:
            return await asyncio.gather(asyncio.to_thread(Emit, k=1), asyncio.to_thread(Emit, k=2))

        return asyncio.run(both())

    assert _run(_two(make), tmp_path) == {"A": [1], "B": [2]}


@pytest.mark.parametrize("kept", [True, False], ids=["kept in a local", "discarded"])
def test_a_node_made_on_a_new_thread_and_never_connected_is_warned_of(
    tmp_path: Path, kept: bool
) -> None:
    @workflow(outputs={"A": int})
    def wf() -> None:
        a = Emit(k=1)
        with ThreadPoolExecutor(1) as pool:
            b = pool.submit(Emit, k=2).result()
        if not kept:
            del b
        connect(a.Out, "A")

    with pytest.warns(UserWarning) as said:
        assert run(wf, out_dir=str(tmp_path), run_id="r") == {"A": [1]}
    lines = [
        re.sub(r"ThreadPoolExecutor-\d+_\d+", "ThreadPoolExecutor-N", str(w.message))
        for w in said
        if "belongs to no graph" in str(w.message)
    ]
    assert lines == [
        "a Emit node made on the thread 'ThreadPoolExecutor-N', which began while wf's body "
        "was built, belongs to no graph: it is not in wf's graph and does not run. A node "
        "belongs to the graph of the workflow body that makes it, on the body's own thread: "
        "make it there, or start the helper with the body's context (ctx = "
        "contextvars.copy_context() in the body, then executor.submit(ctx.run, Emit, ...); "
        "asyncio.to_thread copies it)."
    ], lines


def test_a_node_made_outside_any_body_on_a_thread_alive_before_is_not_warned_of(
    tmp_path: Path,
) -> None:
    """A thread that was running when the build began (another part of the
    program) makes a node outside any body meanwhile: no warning, it is no
    node of the body's."""
    go = threading.Event()
    made = threading.Event()
    elsewhere: list[Any] = []

    def other() -> None:
        go.wait(30)
        elsewhere.append(Emit(k=9))
        made.set()

    thread = threading.Thread(target=other, daemon=True)
    thread.start()

    @workflow(outputs={"A": int})
    def wf() -> None:
        a = Emit(k=1)
        go.set()
        assert made.wait(30)
        connect(a.Out, "A")

    try:
        assert _run(wf, tmp_path) == {"A": [1]}
    finally:
        go.set()
        thread.join(30)


def test_two_builds_on_two_threads_warn_of_nothing(tmp_path: Path) -> None:
    @workflow(outputs={"A": int})
    def wf() -> None:
        a = Emit(k=1)
        connect(a.Out, "A")

    got: dict[str, Any] = {}
    caught: list[Any] = []

    def one(name: str) -> None:
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always")
            got[name] = run(wf, out_dir=str(tmp_path), run_id=name)
        caught.extend(w for w in seen if "belongs to no graph" in str(w.message))

    threads = [threading.Thread(target=one, args=(name,)) for name in ("x", "y")]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(60)
    assert got == {"x": {"A": [1]}, "y": {"A": [1]}}
    assert caught == []
