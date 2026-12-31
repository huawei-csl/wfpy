"""The model host's processes: each model a host loads runs in a process of
its own, the model's worker (docs/proposals/generation-agents.md, The pool
in the host). Two agents that name one model share its worker; the host
keeps the pool, the room and the downloads, and holds no model itself. A
worker's end is its model's: a release, a cancel it does not heed, a load
cancelled in the library, and its own death each end that worker and
nothing else.

Every test runs a model host by its path on the interpreter that runs the
tests, with the fake engine. What a test waits for is the protocol's own
events, or a state polled under a deadline. No model host, and no worker of
one, may outlive the tests.
"""

from __future__ import annotations

import contextlib
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Iterator

import pytest

import fake_engine
from wfpy import _model_host_client as client
from wfpy._model_host_client import REGISTRY, HostSpec, ModelHost, ModelHostError

_STARTED: list[Any] = []

pytestmark = pytest.mark.skipif(os.name != "posix", reason="processes found by ps")


def _model_processes(hosts: set[int]) -> dict[int, int]:
    """The workers (``_model_host.py --worker``) of these hosts that run, by
    pid, with the host their command line names."""
    listed = subprocess.run(
        ["ps", "-A", "-ww", "-o", "pid=,args="], capture_output=True, text=True, check=False
    ).stdout
    found: dict[int, int] = {}
    for line in listed.splitlines():
        pid, _, args = line.strip().partition(" ")
        words = args.split()
        if "--worker" in words and words.index("--worker") + 2 < len(words):
            host = words[words.index("--worker") + 2]
            if host.isdigit() and int(host) in hosts:
                found[int(pid)] = int(host)
    return found


@pytest.fixture(scope="module", autouse=True)
def _no_model_host_left() -> Iterator[None]:
    REGISTRY.on_start.append(_STARTED.append)
    try:
        yield
    finally:
        REGISTRY.on_start.remove(_STARTED.append)
    left = [h for h in _STARTED if h.running()]
    for h in left:
        h.kill()
    assert not left, f"model hosts still running after the tests: {[h.pid for h in left]}"
    hosts = {h.pid for h in _STARTED if h.pid}
    assert _until(lambda: not _model_processes(hosts), 10), _model_processes(hosts)


@pytest.fixture(autouse=True)
def _no_host_interpreter_from_the_tester(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("WFPY_MODEL_PYTHON", raising=False)


@contextlib.contextmanager
def _host(name: str, **spec: Any) -> Iterator[ModelHost]:
    """A host of the registry for one test, ended at its end."""
    REGISTRY.run_started()
    try:
        host, _ = REGISTRY.host_for(HostSpec(name=name, python=sys.executable, **spec))
        yield host
    finally:
        REGISTRY.run_finished()


def _load(key: str, **settings: Any) -> dict[str, Any]:
    return {
        "op": "load",
        "key": key,
        "engine": fake_engine.said(),
        "name": key,
        "model": key,
        "table": settings,
    }


def _generate(tmp_path: Path, key: str, label: str) -> dict[str, Any]:
    return {
        "op": "generate",
        "key": key,
        "label": label,
        "prompt": "p",
        "options": {"steps": 4},
        "outputs": [
            {"port": "Image", "ext": ".png", "seed": 1, "path": str(tmp_path / f"{label}.png")}
        ],
    }


def _until(ready: Callable[[], bool], seconds: float = 30.0) -> bool:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if ready():
            return True
        time.sleep(0.02)
    return ready()


def _alive(pid: int) -> bool:
    """Whether ``pid`` runs: a child of this process's host that has exited
    is reaped by the host, so a zombie does not last."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def _workers(host: ModelHost) -> set[int]:
    assert host.pid is not None
    return set(_model_processes({host.pid}))


def test_each_model_runs_in_a_process_of_its_own_and_one_model_in_one() -> None:
    with _host("own-processes") as host:
        a = host.request(_load("a"), timeout=30)
        b = host.request(_load("b"), timeout=30)
        kept = host.request(_load("a"), timeout=30)
        assert a["pid"] != b["pid"] and host.pid not in (a["pid"], b["pid"])
        assert a["startMs"] > 0 and b["startMs"] > 0
        # Two agents that name one model share its process, and its model.
        assert kept["loadMs"] == 0 and "pid" not in kept
        assert _workers(host) == {a["pid"], b["pid"]}


def test_a_release_keeps_the_models_process_warm_for_its_next_load(tmp_path: Path) -> None:
    """A release drops the model inside its process, which stays, empty and
    warm: the next load of the model runs in it, and costs no start."""
    with _host("release-keeps") as host:
        a = host.request(_load("a"), timeout=30)
        host.request(_generate(tmp_path, "a", "a1"), timeout=30)
        assert host.request({"op": "release", "key": "a"}, timeout=30)["released"]
        assert _alive(a["pid"]) and _workers(host) == {a["pid"]}
        again = host.request(_load("a"), timeout=30)
        assert again["pid"] == a["pid"] and "startMs" not in again
        assert again["reload"]["why"] == "by a release"
        host.request(_generate(tmp_path, "a", "a2"), timeout=30)


def test_a_hosts_end_ends_its_empty_processes_too(tmp_path: Path) -> None:
    host_pid = 0
    with _host("end-empty") as host:
        a = host.request(_load("a"), timeout=30)
        host.request({"op": "release", "key": "a"}, timeout=30)
        assert _alive(a["pid"])
        host_pid = int(host.pid or 0)
    assert _until(lambda: not _alive(a["pid"]), 15)
    assert not _model_processes({host_pid})


def test_a_model_whose_process_dies_fails_its_generation_alone(tmp_path: Path) -> None:
    """The generation in flight fails, naming the model, its process and how
    it ended; the host and its other models go on, and the next load of the
    model starts another process."""
    with _host("worker-dies") as host:
        a = host.request(_load("a", exit_at_step=2), timeout=30)
        b = host.request(_load("b"), timeout=30)
        with pytest.raises(ModelHostError) as err:
            host.request(_generate(tmp_path, "a", "a1"), timeout=30)
        assert (
            f"the model's process (pid {a['pid']}) ended with status 71 during its generation"
        ) in str(err.value)
        assert host.running() and _alive(b["pid"])
        host.request(_generate(tmp_path, "b", "b1"), timeout=30)
        again = host.request(_load("a"), timeout=30)
        assert again["pid"] != a["pid"]
        assert again["reload"]["why"] == f"after its process (pid {a['pid']}) ended with status 71"


def test_a_generation_that_ignores_its_cancel_ends_its_models_process_only(
    tmp_path: Path,
) -> None:
    """A step that does not heed a cancel, as a GPU step does not: the host
    kills the model's process at half of ``cancel_grace_s`` and answers the
    generation as cancelled within the grace, so that wfpy keeps it: about
    3 s here, in a grace of 6."""
    with _host("stubborn", cancel_grace_s=6.0) as host:
        a = host.request(_load("a", step_ms=60_000, ignore_cancel=True), timeout=30)
        b = host.request(_load("b"), timeout=30)
        rid = host.submit(_generate(tmp_path, "a", "a1"))
        assert host.wait_started(rid, 30)
        began = time.monotonic()
        host.cancel(rid)
        with pytest.raises(ModelHostError) as err:
            host.wait(rid, 30)
        assert err.value.code == "cancelled"
        assert time.monotonic() - began < 6.0
        assert host.running() and _alive(b["pid"])
        assert _until(lambda: not _alive(a["pid"]))
        again = host.request(_load("a"), timeout=30)
        assert again["pid"] != a["pid"]
        assert again["reload"]["why"] == "after it did not stop once cancelled"


def test_a_load_cancelled_in_the_library_ends_its_models_process_only(tmp_path: Path) -> None:
    """A load in the library offers no point at which to stop: its process
    is killed, and the host answers the load as cancelled. Another model's
    generation, in flight the whole time, finishes."""
    gate = tmp_path / "gate"
    gate.mkdir()
    with _host("load-cancelled", cancel_grace_s=4.0) as host:
        b = host.request(_load("b", step_ms=1000), timeout=30)
        generating = host.submit(_generate(tmp_path, "b", "b1"))
        assert host.wait_started(generating, 30)
        before = _workers(host)
        rid = host.submit(_load("a", gate=str(gate), gated="load"))
        assert _until(lambda: len(_workers(host)) == len(before) + 1)
        (loading,) = _workers(host) - before
        assert _until(lambda: (gate / "load.reached").exists())
        began = time.monotonic()
        host.cancel(rid)
        with pytest.raises(ModelHostError) as err:
            host.wait(rid, 30)
        assert err.value.code == "cancelled"
        # Killed after LOAD_CANCEL_KILL_S, 1 s: answered within the grace.
        assert time.monotonic() - began < 4.0
        assert _until(lambda: not _alive(loading))
        assert host.running() and _alive(b["pid"])
        assert not host.wait_until(generating, lambda p: p.done, 0).done
        assert host.wait(generating, 30)["outputs"]
        assert (tmp_path / "b1.png").exists()


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="PR_SET_PDEATHSIG")
def test_a_host_killed_outright_leaves_no_model_process() -> None:
    """The kernel kills each worker when the host's thread that started it
    ends, which is the host's end: even a worker inside a library's call."""
    with _host("killed-outright") as host:
        a = host.request(_load("a"), timeout=30)
        b = host.request(_load("b", load_ms=0), timeout=30)
        assert host.pid is not None
        os.kill(host.pid, signal.SIGKILL)
        assert _until(lambda: not _alive(a["pid"]) and not _alive(b["pid"]), 10)


def test_a_process_killed_from_outside_is_answered_and_its_waiters_reload(
    tmp_path: Path,
) -> None:
    """The generation in its process fails, naming how the process ended; a
    generation that waited for the model is told it was released, and wfpy
    loads the model again, in a new process, and sends it again."""
    gate = tmp_path / "gate"
    gate.mkdir()
    with _host("killed-from-outside", max_concurrent=2) as host:
        load = _load("a", gate=str(gate), gated="generate")
        a = host.request(load, timeout=30)
        first = host.submit(_generate(tmp_path, "a", "a1"))
        assert _until(lambda: (gate / "generate.reached").exists())
        events: list[dict[str, Any]] = []
        second: list[Any] = []

        def wait_then_generate() -> None:
            try:
                second.append(
                    client.generate(
                        host,
                        {**load, "table": {}},
                        _generate(tmp_path, "a", "a2"),
                        timeout_s=60,
                        on_event=events.append,
                    )
                )
            except BaseException as exc:  # noqa: BLE001 - the test reads it
                second.append(exc)

        waiter = threading.Thread(target=wait_then_generate, daemon=True)
        waiter.start()
        assert _until(lambda: any(e.get("event") == "waiting" for e in events))
        os.kill(a["pid"], signal.SIGKILL)
        with pytest.raises(ModelHostError) as err:
            host.wait(first, 30)
        assert f"process (pid {a['pid']}) ended by signal 9 (SIGKILL)" in str(err.value)
        waiter.join(60)
        assert second and not isinstance(second[0], BaseException), second
        loaded, reply = second[0]
        assert loaded["pid"] != a["pid"] and reply["outputs"]
        assert host.running()


def test_an_interrupted_run_ends_a_load_in_the_library_with_its_process_only(
    tmp_path: Path,
) -> None:
    """A run's Ctrl-C while its model loads in the library: the run stops at
    once, the host kills that model's process, answers, and is kept. (One
    that has not reached the library ends by itself, and its process stays,
    empty and warm.)"""
    gate = tmp_path / "gate"
    gate.mkdir()
    with _host("interrupted-load", cancel_grace_s=4.0) as host:
        b = host.request(_load("b"), timeout=30)
        before = _workers(host)
        generations = client.Generations()
        outcome: list[BaseException] = []

        def fire() -> None:
            try:
                client.generate(
                    host,
                    _load("a", gate=str(gate), gated="load"),
                    _generate(tmp_path, "a", "a1"),
                    timeout_s=600,
                    generations=generations,
                )
            except BaseException as exc:  # noqa: BLE001 - the test reads it
                outcome.append(exc)

        firing = threading.Thread(target=fire, daemon=True)
        firing.start()
        assert _until(lambda: len(_workers(host)) == len(before) + 1)
        (loading,) = _workers(host) - before
        assert _until(lambda: (gate / "load.reached").exists())
        generations.interrupt()
        firing.join(30)
        assert outcome and isinstance(outcome[0], client.ModelHostInterrupted), outcome
        assert _until(lambda: not _alive(loading), 10)
        assert host.running() and _alive(b["pid"])


def test_the_run_says_an_empty_process_ended_for_room() -> None:
    from wfpy._generation_runtime import _ended_empty

    said = _ended_empty({"name": "image-flow", "heldMb": 368, "idleS": 12.4}, "image-base")
    assert said == (
        "ended the process of image-flow, which held no model, to make room for image-base "
        "(368 MB of the device: its CUDA context and what PyTorch kept in it; idle 12.4 s)"
    )


# ── What the host sees of a worker that dies or does not answer ─────────


def test_a_load_whose_process_dies_while_it_waits_for_room_is_answered_at_once(
    tmp_path: Path,
) -> None:
    """The host watches the worker that asked for room while the room is
    waited for: its death answers the load at once, and nothing is released
    for it once the room comes."""
    gate = tmp_path / "gate"
    gate.mkdir()
    with _host("dies-waiting", memory_mb=1000, wait_timeout_s=120) as host:
        a = host.request(_load("a", weights_mb=600, gate=str(gate), gated="generate"), timeout=30)
        generating = host.submit(_generate(tmp_path, "a", "a1"))
        assert _until(lambda: (gate / "generate.reached").exists())
        before = _workers(host)
        rid = host.submit(_load("b", weights_mb=600))
        assert host.wait_for_event("waiting", 1, timeout=30)
        (b_pid,) = _workers(host) - before
        os.kill(b_pid, signal.SIGKILL)
        # Answered while a is still in use, before any room comes.
        assert host.wait_until(rid, lambda p: p.done, 10).done
        with pytest.raises(ModelHostError) as err:
            host.wait(rid, 1)
        assert (
            f"the model's process (pid {b_pid}) ended by signal 9 (SIGKILL) during its load"
        ) in str(err.value)
        (gate / "generate.open").write_text("")
        assert host.wait(generating, 30)["outputs"]
        kept = host.request(_load("a", weights_mb=600), timeout=30)
        assert kept["loadMs"] == 0 and _alive(a["pid"])


def test_a_process_that_dies_between_its_load_and_the_pool_leaves_no_model(
    tmp_path: Path,
) -> None:
    """A worker that dies after its load's reply and before the host puts
    the model in its pool: no entry is made for a dead process, the load is
    answered with its death, and the next load starts another process."""
    gate = tmp_path / "gate"
    gate.mkdir()
    with _host("dies-after-its-load") as host:
        rid = host.submit(_load("a", gate=str(gate), gated="pool"))
        assert _until(lambda: (gate / "pool.reached").exists())
        (pid,) = _workers(host)
        os.kill(pid, signal.SIGKILL)
        # Reaped by the host, whose reader has then seen it end.
        assert _until(lambda: not _alive(pid))
        (gate / "pool.open").write_text("")
        with pytest.raises(ModelHostError) as err:
            host.wait(rid, 30)
        assert f"process (pid {pid}) ended by signal 9 (SIGKILL) during its load" in str(
            err.value
        )
        again = host.request(_load("a"), timeout=30)
        assert again["pid"] != pid and again["loadMs"] > 0
        assert host.request(_generate(tmp_path, "a", "a1"), timeout=30)["outputs"]


def test_the_room_of_a_model_whose_process_died_comes_back(tmp_path: Path) -> None:
    """A model whose process died leaves the pool and its room with it: a
    load of the whole budget fits at once."""
    with _host("dead-model-room", memory_mb=1000, wait_timeout_s=5) as host:
        a = host.request(_load("a", weights_mb=600), timeout=30)
        os.kill(a["pid"], signal.SIGKILL)
        assert _until(lambda: not _alive(a["pid"]))
        b = host.request(_load("b", weights_mb=600), timeout=30)
        assert "madeRoom" not in b and "roomWaitMs" not in b


def test_a_process_that_does_not_answer_its_release_is_killed_past_its_bound() -> None:
    """A release is bounded (``WORKER_RELEASE_S``): a worker that does not
    answer it is killed as one that died, and the reply says so, naming the
    bound."""
    from wfpy import _model_host as host_program

    bound = host_program.WORKER_RELEASE_S
    with _host("release-unanswered") as host:
        a = host.request(_load("a"), timeout=30)
        os.kill(a["pid"], signal.SIGSTOP)
        began = time.monotonic()
        try:
            released = host.request({"op": "release", "key": "a"}, timeout=bound + 30)
        finally:
            with contextlib.suppress(ProcessLookupError):
                os.kill(a["pid"], signal.SIGCONT)
        took = time.monotonic() - began
        assert released["released"]
        assert released["memoryNow"] == (
            f"its process (pid {a['pid']}) did not answer its release within {bound:g} s "
            "(WORKER_RELEASE_S), and was killed: what it held is free"
        )
        assert bound <= took < bound + 10
        assert _until(lambda: not _alive(a["pid"]), 10)
        again = host.request(_load("a"), timeout=30)
        assert again["pid"] != a["pid"]


def test_an_estimate_that_an_engine_does_not_answer_is_ended_at_its_bound(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A run's estimate waits for no engine past ``WORKER_START_S``: the
    process is killed, and the model has no figure, with the reason."""
    from wfpy import _model_host as host_program

    (tmp_path / "engine.py").write_text(
        "import time\n"
        "def weights_mb(request, job): time.sleep(20)\n"
        "def load(request, job): pass\n"
        "def generate(model, request, job): pass\n"
    )
    request = {"key": "k", "name": "slow", "model": "slow", "table": {}}
    request["engine"] = {**fake_engine.said(), "name": "slow", "folder": str(tmp_path)}
    host = _in_process_host(1000)
    engine = host_program._engine_of(request["engine"])
    # Its process is there before the bound is made short.
    worker = host.worker_for("k", engine, "slow", None)
    host.unclaim(worker)
    try:
        monkeypatch.setattr(host_program, "WORKER_START_S", 0.5)
        [item] = host.estimate({"models": [request]})["models"]
        why = "did not answer its estimate within 0.5 s (WORKER_START_S), and was killed"
        assert item["weightsMb"] is None and why in item["why"], item
        assert _until(lambda: not _alive(worker.pid), 10)
    finally:
        host.end_worker(worker, "", kill=True)


# ── The room's count of the workers, on a host in this process ──────────


class _StandIn:
    """A worker as the host's room sees it, with no process: what it holds,
    its claims, and its end, which waits for ``let_end``."""

    def __init__(self, host: Any, key: str, hold_mb: int, claims: int = 0) -> None:
        self.host = host
        self.key = self.label = key
        self.engine = "fake"
        self.ending = False
        self.why = self.ended = self.context_from = self.cuda = ""
        self.context_mb: int | None = hold_mb
        self.reserved_mb = 0
        self.claims = claims
        self.releases = 0
        self.idle_since = time.monotonic()
        self.unanswered = False
        self.pid = 0
        self.ended_for: list[str] = []
        self.let_end = threading.Event()

    def hold_mb(self) -> int:
        return (self.context_mb or 0) + self.reserved_mb

    def end(self, why: str = "") -> None:
        self.ending = True
        self.ended_for.append(why)
        assert self.let_end.wait(30)


def _in_process_host(memory_mb: int) -> Any:
    import io

    from wfpy import _model_host as host_program

    host = host_program.Host(io.StringIO())
    host.name = "in-process"
    host.memory_mb = memory_mb
    return host


def _room(host: Any, key: str, weights_mb: int, seconds: float = 10.0) -> list[Any]:
    """``make_room`` for a load of ``key`` on a thread: what it returned or
    raised, or ``["waiting"]`` if it still waited after ``seconds`` (then
    cancelled)."""
    from wfpy import _model_host as host_program

    job = host_program.Job(host, host_program.Request(key, key), {"key": key, "name": key})
    result: list[Any] = []

    def ask() -> None:
        try:
            result.append(host.make_room(job, weights_mb))
        except BaseException as exc:  # noqa: BLE001 - the test reads it
            result.append(exc)

    thread = threading.Thread(target=ask, daemon=True)
    thread.start()
    thread.join(seconds)
    if thread.is_alive():
        job.cancel.cancelled.set()
        thread.join(10)
        return ["waiting"]
    return result


def test_an_empty_process_a_load_has_claimed_is_not_ended_for_another_loads_room() -> None:
    """A warm worker whose own load has claimed it (and waits behind another
    load for its room) is not ended for that other load's room."""
    from wfpy import _model_host as host_program

    host = _in_process_host(1000)
    claimed = _StandIn(host, "c", 400, claims=1)
    claimed.let_end.set()
    host._workers["c"] = claimed
    (refused,) = _room(host, "d", 700)
    assert isinstance(refused, host_program.HostError) and refused.code == "no-memory"
    assert "the 400 MB that processes of the host with no model hold" in refused.message
    assert not claimed.ended_for and not claimed.ending
    # Once its load has let it go, it is ended for room as any empty worker.
    claimed.claims = 0
    assert _room(host, "e", 700) == [None]
    assert claimed.ended_for == ["to make room for 'e'"]


def test_a_loading_process_is_counted_once() -> None:
    """A load that has its room counts its process's context in its own
    hold, and the worker is not counted again as an empty one."""
    host = _in_process_host(1000)
    host._workers["a"] = _StandIn(host, "a", 400)
    with host._guard:
        host._start_loading("a", 500, 0, "auto", "a", context=400)
    assert _room(host, "b", 100) == [None]
    assert host._loading["b"] == (100, 0, "auto", "b")


def test_an_empty_process_being_ended_is_counted_until_it_has_ended() -> None:
    """An empty worker ended for room holds the device until its process has
    ended: the room counts it, by the tag of its end, the whole time."""
    host = _in_process_host(1000)
    ending = _StandIn(host, "c", 400)
    host._workers["c"] = ending
    result: list[Any] = []
    load = threading.Thread(target=lambda: result.extend(_room(host, "d", 700)), daemon=True)
    load.start()
    try:
        assert _until(lambda: bool(ending.ended_for), 10)
        with host._guard:
            counted = sum(w for _k, w, _c in host._held())
        assert counted == 400
    finally:
        ending.let_end.set()
    load.join(10)
    assert result == [None]
    with host._guard:
        assert host._held() == [("d", 700, 0)]


def test_a_look_at_the_loras_past_its_bound_fails_its_load_and_leaves_the_model(
    tmp_path: Path,
) -> None:
    """A load's look at its LoRAs' files runs in a loaded model's process,
    beside that model's work: past its bound (``WORKER_LOOK_S``) the load
    that asked fails, naming the bound, and the process stays, with the
    generation another firing has in flight."""
    from wfpy import _model_host as host_program

    bound = host_program.WORKER_LOOK_S
    with _host("slow-look") as host:
        # A generation of four steps of 4 s: in flight past the bound.
        a = host.request(_load("a", step_ms=4000), timeout=30)
        generating = host.submit(_generate(tmp_path, "a", "a1"))
        assert host.wait_started(generating, 30)
        look = {
            **_load("a", look_ms=int(bound * 1000) + 5000),
            "loras": [{"name": "detail", "model": "org/detail"}],
        }
        with pytest.raises(ModelHostError) as err:
            host.request(look, timeout=bound + 30)
        assert (
            f"the model's process (pid {a['pid']}) did not answer its look at its LoRAs "
            f"within {bound:g} s (WORKER_LOOK_S)"
        ) in str(err.value)
        assert _alive(a["pid"])
        assert host.wait(generating, 60)["outputs"]


def test_the_hosts_own_end_ends_its_processes_before_it_exits(tmp_path: Path) -> None:
    """A host run by its path, with no wfpy: no group kill comes, and no
    watch of wfpy. Its stdin closed, it ends its processes, the loaded one
    and the empty one, and has reaped them when its own exit is reaped. The
    loaded one releases its model first, which takes 3 s here: the host's
    exit comes after it, where a host that did not end its processes would
    exit at once and leave them to the kernel."""
    import json

    from wfpy import _model_host as host_program

    host = subprocess.Popen(
        [sys.executable, "-I", host_program.__file__],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    assert host.stdin is not None and host.stdout is not None
    pids: list[int] = []

    def ask(message: dict[str, Any]) -> dict[str, Any]:
        assert host.stdin is not None and host.stdout is not None
        host.stdin.write(json.dumps(message) + "\n")
        host.stdin.flush()
        while True:
            line = json.loads(host.stdout.readline())
            if line.get("id") == message["id"] and "event" not in line:
                assert line.get("ok"), line
                return line

    try:
        protocol = host_program.PROTOCOL
        ask({"id": 1, "op": "hello", "protocol": protocol, "host": "own-end", "device": "cpu"})
        gate = tmp_path / "gate"
        gate.mkdir()
        (gate / "release.open").write_text("")
        settings = {"a": {"release_ms": 3000, "gate": str(gate), "gated": "release"}, "b": {}}
        for rid, key in ((2, "a"), (3, "b")):
            loaded = ask(
                {
                    "id": rid,
                    "op": "load",
                    "key": key,
                    "engine": fake_engine.said(),
                    "name": key,
                    "model": key,
                    "table": settings[key],
                }
            )
            pids.append(int(loaded["pid"]))
        ask({"id": 4, "op": "release", "key": "b"})
        assert all(_alive(pid) for pid in pids)
        closed = time.monotonic()
        host.stdin.close()
        assert host.wait(30) == 0
        took = time.monotonic() - closed
        assert [pid for pid in pids if _alive(pid)] == []
        # a released its model at the end of its stdin, and the host waited.
        assert (gate / "release.reached").read_text().split() == [str(pids[0])]
        assert took >= 3.0
    finally:
        if host.poll() is None:
            host.kill()
            host.wait(30)
        host.stdout.close()
        for pid in pids:
            if _alive(pid):
                with contextlib.suppress(ProcessLookupError):
                    os.kill(pid, signal.SIGKILL)
