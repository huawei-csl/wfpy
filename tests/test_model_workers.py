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
        "engine": "fake",
        "name": key,
        "model": key,
        "settings": settings,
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
            f"model 'a': its process (pid {a['pid']}) ended with status 71 during its generation"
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
    generation as cancelled within the grace, so that wfpy keeps it."""
    with _host("stubborn", cancel_grace_s=2.0) as host:
        a = host.request(_load("a", step_ms=60_000, ignore_cancel=True), timeout=30)
        b = host.request(_load("b"), timeout=30)
        rid = host.submit(_generate(tmp_path, "a", "a1"))
        assert host.wait_started(rid, 30)
        began = time.monotonic()
        host.cancel(rid)
        with pytest.raises(ModelHostError) as err:
            host.wait(rid, 30)
        assert err.value.code == "cancelled"
        assert time.monotonic() - began < 2.0
        assert host.running() and _alive(b["pid"])
        assert _until(lambda: not _alive(a["pid"]))
        again = host.request(_load("a"), timeout=30)
        assert again["pid"] != a["pid"]
        assert again["reload"]["why"] == "after it did not stop once cancelled"


def test_a_load_cancelled_in_the_library_ends_its_models_process_only(tmp_path: Path) -> None:
    """A load in the library offers no point at which to stop: its process
    is killed, and the host answers the load as cancelled. Another model's
    generation, in flight the whole time, finishes."""
    with _host("load-cancelled", cancel_grace_s=4.0) as host:
        b = host.request(_load("b", step_ms=1000), timeout=30)
        generating = host.submit(_generate(tmp_path, "b", "b1"))
        assert host.wait_started(generating, 30)
        before = _workers(host)
        rid = host.submit(_load("a", load_ms=60_000))
        assert _until(lambda: len(_workers(host)) == len(before) + 1)
        (loading,) = _workers(host) - before
        # b's load said it too.
        assert host.wait_for_event("loading", 2, timeout=30)
        began = time.monotonic()
        host.cancel(rid)
        with pytest.raises(ModelHostError) as err:
            host.wait(rid, 30)
        assert err.value.code == "cancelled"
        assert time.monotonic() - began < 2.0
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
                        {**load, "settings": {}},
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
        assert f"its process (pid {a['pid']}) ended by signal 9 (SIGKILL)" in str(err.value)
        waiter.join(60)
        assert second and not isinstance(second[0], BaseException), second
        loaded, reply = second[0]
        assert loaded["pid"] != a["pid"] and reply["outputs"]
        assert host.running()


def test_an_interrupted_run_ends_a_load_in_the_library_with_its_process_only(
    tmp_path: Path,
) -> None:
    """A run's Ctrl-C while its model loads in the library: the run stops at
    once, the host kills that model's process, answers, and is kept."""
    with _host("interrupted-load", cancel_grace_s=4.0) as host:
        b = host.request(_load("b"), timeout=30)
        before = _workers(host)
        generations = client.Generations()
        outcome: list[BaseException] = []

        def fire() -> None:
            try:
                client.generate(
                    host,
                    _load("a", load_ms=60_000),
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
        assert host.wait_for_event("loading", 2, timeout=30)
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
