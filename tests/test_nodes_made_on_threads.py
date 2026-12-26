"""A node made on a thread that a workflow body starts.

The graph a body builds is held in a context variable (two runs, or two
nested workflows, build at once on two threads), and a thread a body starts
has not its context: on Python 3.14 too, where a thread inherits its
starter's context only on a free-threaded build
(``sys.flags.thread_inherit_context``). A node made there belongs to no
graph. Before, such a node connected in the body was left out of the run in
silence (``{'A': [1], 'B': None}``); one wfpy 1.4 put in its one graph of
the process. It is refused at ``connect()``, with how to make it on such a
thread (a copy of the body's context for each call); and a node the body
holds as it returns (a local, or an item of a list, tuple, set or dict a
local holds) that belongs to no graph is warned of, whatever thread made it
and whenever that thread started, since 1.4 had it in the graph, where it
ran. Nothing of it is kept but on the node itself: no record outlives a
build, a refused one included.
"""

from __future__ import annotations

import asyncio
import contextvars
import re
import threading
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest

from wfpy import Port, action, connect, run, task, workflow

_SLOW_S = 0.3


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


@task
class SlowEmit:
    """A node whose making takes a while: two threads are inside the
    making at once."""

    k: int
    _done: bool = False

    class Ports:
        Out = Port[int](direction="out")

    def __init__(self, k: int) -> None:
        self.k = k
        time.sleep(_SLOW_S)

    @action(consumes={}, produces={"Out": 1})
    def go(self) -> int | None:
        if self._done:
            return None
        self._done = True
        return self.k


def _three(make: Any) -> Any:
    @workflow(outputs={"A": int, "B": int, "C": int})
    def wf() -> None:
        a, b, c = make()
        connect(a.Out, "A")
        connect(b.Out, "B")
        connect(c.Out, "C")

    return wf


def _run(flow: Any, tmp_path: Path, run_id: str = "r") -> Any:
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        return run(flow, out_dir=str(tmp_path), run_id=run_id)


def _said(caught: Any) -> list[str]:
    return [
        re.sub(r"ThreadPoolExecutor-\d+_\d+", "ThreadPoolExecutor-N", str(w.message))
        for w in caught
        if "belongs to no graph" in str(w.message)
    ]


def test_a_node_made_on_a_pool_s_thread_is_refused_at_connect(tmp_path: Path) -> None:
    def make() -> Any:
        with ThreadPoolExecutor(3) as pool:
            return list(pool.map(lambda k: Emit(k=k), [1, 2, 3]))

    with pytest.raises(TypeError) as refused:
        _run(_three(make), tmp_path)
    said = str(refused.value)
    assert "Emit.Out is a port of a Emit node made outside any workflow's body" in said
    assert "or on a thread the body started, which has not its context" in said
    assert (
        "needs a copy of the body's context for each call: "
        "executor.submit(contextvars.copy_context().run, Emit, ...)" in said
    )
    assert "ctx.run" not in said


@pytest.mark.parametrize("node", [Emit, SlowEmit], ids=["quick", "slow to make"])
def test_a_copy_of_the_body_s_context_for_each_call_makes_nodes_of_its_graph(
    tmp_path: Path, node: Any
) -> None:
    """The remedy the words give, three makings at once: one context copied
    once could not be entered by two threads at once (``RuntimeError:
    cannot enter context``), the more surely as the making takes longer."""

    def make() -> Any:
        with ThreadPoolExecutor(3) as pool:
            futures = [pool.submit(contextvars.copy_context().run, node, k=k) for k in (1, 2, 3)]
            return [future.result() for future in futures]

    assert _run(_three(make), tmp_path) == {"A": [1], "B": [2], "C": [3]}


def test_one_context_copied_once_cannot_serve_three_threads_at_once(tmp_path: Path) -> None:
    """Why the words say a copy for each call."""

    def make() -> Any:
        ctx = contextvars.copy_context()
        with ThreadPoolExecutor(3) as pool:
            futures = [pool.submit(ctx.run, SlowEmit, k=k) for k in (1, 2, 3)]
            return [future.result() for future in futures]

    with pytest.raises(RuntimeError, match="cannot enter context"):
        _run(_three(make), tmp_path)


def test_asyncio_to_thread_copies_the_body_s_context(tmp_path: Path) -> None:
    def make() -> Any:
        async def three() -> Any:
            return await asyncio.gather(*(asyncio.to_thread(SlowEmit, k=k) for k in (1, 2, 3)))

        return asyncio.run(three())

    assert _run(_three(make), tmp_path) == {"A": [1], "B": [2], "C": [3]}


_POOL_MADE_BEFORE = ThreadPoolExecutor(2, thread_name_prefix="made-before")
_MADE_AT_IMPORT = Emit(k=2)


@pytest.mark.parametrize(
    "how",
    ["a pool of the body", "a pool made before the build", "a list", "a dict", "import"],
)
def test_a_node_the_body_holds_that_belongs_to_no_graph_is_warned_of(
    tmp_path: Path, how: str
) -> None:
    _POOL_MADE_BEFORE.submit(lambda: None).result()  # its thread alive before the build

    @workflow(outputs={"A": int})
    def wf() -> None:
        a = Emit(k=1)
        if how == "a pool of the body":
            with ThreadPoolExecutor(1) as pool:
                b = pool.submit(Emit, k=2).result()
        elif how == "a pool made before the build":
            b = _POOL_MADE_BEFORE.submit(Emit, k=2).result()
        elif how == "a list":
            with ThreadPoolExecutor(1) as pool:
                b = [pool.submit(Emit, k=2).result()]
        elif how == "a dict":
            with ThreadPoolExecutor(1) as pool:
                b = {"made": pool.submit(Emit, k=2).result()}
        else:
            b = _MADE_AT_IMPORT
        connect(a.Out, "A")
        assert b is not None

    with pytest.warns(UserWarning) as caught:
        assert run(wf, out_dir=str(tmp_path), run_id="r") == {"A": [1]}
    said = _said(caught)
    assert len(said) == 1, said
    assert said[0].startswith("the Emit node 'b' that wf's body holds belongs to no graph: ")
    assert "it is not in wf's graph and does not run" in said[0]
    assert "executor.submit(contextvars.copy_context().run, Emit, ...)" in said[0]
    if how == "import":
        assert "made on the thread 'MainThread'" in said[0]
    elif how == "a pool made before the build":
        assert "made on the thread 'made-before_0'" in said[0]
    else:
        assert "made on the thread 'ThreadPoolExecutor-N'" in said[0]


def test_the_warning_is_at_the_line_that_made_the_node(tmp_path: Path) -> None:
    def make_it() -> Any:
        return Emit(k=2)  # the line

    line = make_it.__code__.co_firstlineno + 1

    @workflow(outputs={"A": int})
    def wf() -> None:
        a = Emit(k=1)
        with ThreadPoolExecutor(1) as pool:
            b = pool.submit(make_it).result()
        connect(a.Out, "A")
        assert b is not None

    with pytest.warns(UserWarning) as caught:
        run(wf, out_dir=str(tmp_path), run_id="r")
    (warning,) = [w for w in caught if "belongs to no graph" in str(w.message)]
    assert (warning.filename, warning.lineno) == (__file__, line)


def test_a_node_held_by_nothing_the_body_holds_is_said_by_no_one(tmp_path: Path) -> None:
    """What the warning cannot see: a node made on a helper thread and
    dropped (or held deeper than an item of a local's container). It does
    nothing, as any object made and dropped; wfpy 1.4 had it in its graph."""

    @workflow(outputs={"A": int})
    def wf() -> None:
        a = Emit(k=1)
        with ThreadPoolExecutor(1) as pool:
            pool.submit(Emit, k=2).result()
        connect(a.Out, "A")

    assert _run(wf, tmp_path) == {"A": [1]}


def test_a_node_made_beside_a_build_by_another_part_of_the_program_is_not_said(
    tmp_path: Path,
) -> None:
    """A thread started while the body is built makes a node for its own use
    (a unit check), held by nothing the body holds: no word."""
    go, made = threading.Event(), threading.Event()
    elsewhere: list[Any] = []

    def other() -> None:
        go.wait(30)
        elsewhere.append(Emit(k=9))
        made.set()

    @workflow(outputs={"A": int})
    def wf() -> None:
        a = Emit(k=1)
        threading.Thread(target=other, daemon=True).start()
        go.set()
        assert made.wait(30)
        connect(a.Out, "A")

    assert _run(wf, tmp_path) == {"A": [1]}


def test_no_word_of_a_refused_or_raised_build_outlives_it(tmp_path: Path) -> None:
    """A build that raises (one `connect()` refuses, one whose body raises)
    leaves nothing a later build is told of: before, its record stayed in a
    module list under the graph's ``id()``, which a later graph can take."""

    @workflow(outputs={"Out": int})
    def refused() -> None:
        with ThreadPoolExecutor(1) as pool:
            a = pool.submit(Emit, k=1).result()
        connect(a.Out, "Out")

    @workflow(outputs={"Out": int})
    def raised() -> None:
        made = threading.Thread(target=lambda: Emit(k=7), name="old-helper")
        made.start()
        made.join()
        raise RuntimeError("body failed")

    @workflow(outputs={"Out": int})
    def other() -> None:
        e = Emit(k=2)
        connect(e.Out, "Out")

    with pytest.raises(TypeError):
        run(refused, out_dir=str(tmp_path), run_id="refused")
    with pytest.raises(RuntimeError, match="body failed"):
        run(raised, out_dir=str(tmp_path), run_id="raised")
    for i in range(30):
        assert _run(other, tmp_path, run_id=f"o{i}") == {"Out": [2]}
    import wfpy.graph

    # Nothing of a build is kept at module level.
    assert not [name for name in vars(wfpy.graph) if name in {"_MADE_BESIDE", "_BUILDS"}]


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
