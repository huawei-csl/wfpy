"""What a model host does with its memory when a run uses more than one
local model (docs/proposals/generation-agents.md, The pool in the host).

The run tells each host the models it can ask for, before the host's first
load, and prints what they take and whether they fit together
(``estimate``). A model's ``residency`` says what the host does with it
between firings: ``auto`` keeps the models that fit together, and releases
an idle one, the least recently used first, when a load needs its room;
``firing`` releases a model once its generation ends; ``run`` keeps it, and a
load that does not fit is refused.

Every test runs a model host by its path on the interpreter that runs the
tests, with the fake engine, whose table gives its figures (``weights_mb``,
``call_mb``) and the host's ``memory_mb`` its room. What a test waits for is
the protocol's own events, or a state polled under a deadline. No model host
may outlive the tests.
"""

from __future__ import annotations

import contextlib
import re
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Iterator

import pytest

import fake_engine
from wfpy import File, Port, action, agent, connect, connectors, guard, loop, run, task, workflow
from wfpy import _generation_runtime as gen
from wfpy import _model_host as host_program
from wfpy import _model_host_client as client
from wfpy._model_host_client import REGISTRY, HostSpec, ModelHost, ModelHostError

_STARTED: list[Any] = []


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


@pytest.fixture(autouse=True)
def _no_host_interpreter_from_the_tester(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("WFPY_MODEL_PYTHON", raising=False)


# ── The host's requests ─────────────────────────────────────────────────


@contextlib.contextmanager
def _host(name: str, **spec: Any) -> Iterator[ModelHost]:
    """A host of the registry for one test, ended at its end."""
    REGISTRY.run_started()
    try:
        host, _ = REGISTRY.host_for(HostSpec(name=name, python=sys.executable, **spec))
        yield host
    finally:
        REGISTRY.run_finished()


def _load(key: str, residency: str = "auto", firing: str = "", **settings: Any) -> dict[str, Any]:
    """A fake model of 600 MB of weights whose generation adds 100 MB."""
    figures = {"weights_mb": 600, "call_mb": 100, **settings}
    request = {
        "op": "load",
        "key": key,
        "engine": fake_engine.said(),
        "name": key,
        "model": key,
        "table": figures,
        "residency": residency,
    }
    if firing:
        request["firing"] = firing
    return request


def _generate(tmp_path: Path, key: str, label: str, firing: str = "") -> dict[str, Any]:
    request = {
        "op": "generate",
        "key": key,
        "label": label,
        "prompt": "p",
        "options": {"steps": 4},
        "outputs": [
            {"port": "Image", "ext": ".png", "seed": 1, "path": str(tmp_path / f"{label}.png")}
        ],
    }
    if firing:
        request["firing"] = firing
    return request


def _until(ready: Callable[[], bool], seconds: float = 30.0) -> bool:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if ready():
            return True
        time.sleep(0.02)
    return ready()


class _Gate:
    """The points a fake model stops at (its ``gate`` and ``gated`` keys)
    until the test opens them: a test waits for what it must see, never for
    a generation's length to be long enough."""

    def __init__(self, tmp_path: Path, name: str = "gate") -> None:
        self.folder = tmp_path / name
        self.folder.mkdir()

    def at(self, *points: str) -> dict[str, str]:
        return {"gate": str(self.folder), "gated": ",".join(points)}

    def reached(self, point: str) -> bool:
        return _until(lambda: (self.folder / f"{point}.reached").exists())

    def open(self, point: str) -> None:
        (self.folder / f"{point}.open").touch()


def _event(events: list[dict[str, Any]], name: str) -> dict[str, Any]:
    """The first ``name`` event of ``events``, waited for under a deadline."""
    assert _until(lambda: any(e.get("event") == name for e in events)), events
    return next(e for e in events if e.get("event") == name)


# ── The estimate ────────────────────────────────────────────────────────


def test_the_estimate_gives_each_models_figures_and_whether_they_fit(tmp_path: Path) -> None:
    """Nothing is loaded by the estimate; once a model has loaded and
    generated, its figures are the measured ones, and they stay when it is
    released."""
    with _host("estimate", memory_mb=1000) as host:
        loads = [_load("a"), _load("b")]
        reply = host.request({"op": "estimate", "models": loads}, timeout=30)
        assert [(m["name"], m["weightsMb"], m["callMb"], m["loaded"]) for m in reply["models"]] == [
            ("a", 600, None, False),
            ("b", 600, None, False),
        ]
        assert (reply["capacityMb"], reply["needMb"], reply["fits"]) == (1000, 1200, False)
        # The estimate loaded nothing.
        assert host.request({"op": "release", "key": "a"}, timeout=30)["released"] is False
        host.request(_load("a", load_ms=50), timeout=30)
        host.request(_generate(tmp_path, "a", "one"), timeout=30)
        host.request({"op": "release", "key": "a"}, timeout=30)
        again = host.request({"op": "estimate", "models": [_load("a")]}, timeout=30)
    [a] = again["models"]
    # Measured, and kept across the release: its largest generation and its
    # load's time.
    assert (a["weightsMb"], a["callMb"], a["loaded"]) == (600, 100, False)
    assert a["loadMs"] >= 50
    assert (again["needMb"], again["fits"]) == (700, True)


def test_a_device_without_figures_says_nothing_is_known(tmp_path: Path) -> None:
    """With no memory_mb the fake engine's device has no figures, as a CPU
    has none: the estimate does not pretend to a verdict, and a load is not
    checked."""
    with _host("no-figures") as host:
        reply = host.request({"op": "estimate", "models": [_load("a"), _load("b")]}, timeout=30)
        assert (reply["capacityMb"], reply["fits"]) == (None, None)
        # Two models far past any memory: loaded, as on a CPU.
        assert host.request(_load("a", weights_mb=10**9), timeout=30)["loadMs"] > 0
        reply = host.request(_load("b", weights_mb=10**9), timeout=30)
    assert reply["loadMs"] > 0 and "madeRoom" not in reply


# ── automatic ───────────────────────────────────────────────────────────


def test_the_least_recently_used_idle_model_is_released_for_a_load(tmp_path: Path) -> None:
    with _host("lru", memory_mb=1400) as host:
        host.request(_load("a"), timeout=30)
        host.request(_load("b"), timeout=30)
        # a's generation, then b's: a is the least recently used.
        host.request(_generate(tmp_path, "a", "a1"), timeout=30)
        host.request(_generate(tmp_path, "b", "b1"), timeout=30)
        reply = host.request(_load("c"), timeout=30)
        assert [made["name"] for made in reply["madeRoom"]] == ["a"]
        assert reply["madeRoom"][0]["weightsMb"] == 600
        assert reply["madeRoom"][0]["callMb"] == 100
        # b stayed: its generation runs with no load.
        assert host.request(_load("b"), timeout=30)["loadMs"] == 0
        with pytest.raises(ModelHostError) as err:
            host.request(_generate(tmp_path, "a", "a2"), timeout=30)
        assert err.value.code == "released"
        assert "was released to make room for 'c'" in str(err.value)
        # Loaded again on demand: its reply says why it had been released,
        # and it makes room in turn, from b, now the least recently used.
        again = host.request(_load("a"), timeout=30)
    assert again["reload"]["why"] == "to make room for 'c'"
    assert [made["name"] for made in again["madeRoom"]] == ["b"]


def test_a_model_in_use_is_waited_for_and_never_released(tmp_path: Path) -> None:
    """A load that needs the room a generating model holds waits for the
    generation to end, under a waiting event, and the generation ends as it
    would have."""
    gate = _Gate(tmp_path)
    with _host("busy", memory_mb=1000) as host:
        host.request(_load("a", **gate.at("generate")), timeout=30)
        generating = host.submit(_generate(tmp_path, "a", "a1"))
        assert gate.reached("generate")
        events: list[dict[str, Any]] = []
        loading = host.submit(_load("b", load_ms=50), events.append)
        waiting = _event(events, "waiting")
        assert waiting["for"] == "room"
        assert waiting["holders"] == [{"name": "a", "holds": "in-use"}]
        # A wait of at least half a second, which the load's time leaves out.
        time.sleep(0.5)
        gate.open("generate")
        # a's generation is not cut by the load: it ends with its file.
        assert host.wait(generating, 30)["outputs"]
        reply = host.wait(loading, 30)
        host.forget(generating)
        host.forget(loading)
    assert [made["name"] for made in reply["madeRoom"]] == ["a"]
    # The wait is said, and the load's time is its own, not the wait's.
    assert reply["roomWaitMs"] >= 500
    assert 50 <= reply["loadMs"] < 450
    # Its load starts, waits for room, and goes on.
    assert [e["event"] for e in events] == [
        "loading", "starting", "starting", "building", "waiting", "loading"
    ]  # fmt: skip


def test_a_load_that_cannot_fit_is_refused_saying_what_was_released_and_what_not(
    tmp_path: Path,
) -> None:
    with _host("refused", memory_mb=1500) as host:
        host.request(_load("kept", residency="run"), timeout=30)
        host.request(_load("idle"), timeout=30)
        with pytest.raises(ModelHostError) as err:
            host.request(_load("big", weights_mb=1000), timeout=30)
        assert err.value.code == "no-memory"
        message = str(err.value)
        assert "loading 'big' needs about 1,000 MB of weights" in message
        assert 'Kept for the run (residency = "run", which no load releases): kept.' in message
        # Refused at once: idle was not released for a load that could not
        # fit anyway.
        assert host.request(_load("idle"), timeout=30)["loadMs"] == 0
        with pytest.raises(ModelHostError) as alone:
            host.request(_load("huge", weights_mb=2000), timeout=30)
    assert "Kept for the run" in str(alone.value)


def test_a_reload_counts_the_figures_it_had_and_is_never_refused_by_its_own(
    tmp_path: Path,
) -> None:
    """A model's largest generation outlives its release: a load of it again
    releases an idle model to make room for it. It never refuses the load by
    itself: a model loaded before under the same budget loads again into a
    host that holds nothing else, as it did the first time (its generation
    then runs as it ran then)."""
    with _host("figures", memory_mb=1250) as host:
        host.request(_load("a"), timeout=30)
        host.request(_generate(tmp_path, "a", "a1"), timeout=30)
        host.request({"op": "release", "key": "a"}, timeout=30)
        # 1,200 MB of weights fit in 1,250; with a's 100 MB of generation, not.
        host.request(_load("fresh"), timeout=30)
        again = host.request(_load("a"), timeout=30)
        assert [made["name"] for made in again["madeRoom"]] == ["fresh"]
    with _host("own-figure", memory_mb=650) as host:
        host.request(_load("a"), timeout=30)
        host.request(_generate(tmp_path, "a", "a1"), timeout=30)
        host.request({"op": "release", "key": "a"}, timeout=30)
        # 600 MB and its 100 MB do not fit in 650: loaded again all the same.
        assert host.request(_load("a"), timeout=30)["loadMs"] > 0
        assert host.request(_generate(tmp_path, "a", "a2"), timeout=30)["outputs"]


def test_a_load_kept_for_its_firing_is_not_released_before_its_generation(
    tmp_path: Path,
) -> None:
    """Between a firing's load and its generation the model is kept: another
    load that needs its room waits for that generation."""
    with _host("kept", memory_mb=1000) as host:
        host.request(_load("a", firing="f1"), timeout=30)
        events: list[dict[str, Any]] = []
        loading = host.submit(_load("b", firing="f2"), events.append)
        assert _until(lambda: any(e.get("event") == "waiting" for e in events))
        # The generation the load of a answered for: not released under it.
        assert host.request(_generate(tmp_path, "a", "a1", firing="f1"), timeout=30)["outputs"]
        reply = host.wait(loading, 30)
        host.forget(loading)
    assert [made["name"] for made in reply["madeRoom"]] == ["a"]


def test_a_firing_after_a_waiting_load_takes_its_turn_after_it(tmp_path: Path) -> None:
    """Two models that do not fit together: a load of the one in use, sent
    while a load of the other waits for its room, waits behind that load, so
    that the one in use does not keep the room by firing again and again."""
    gate = _Gate(tmp_path)
    with _host("turns", memory_mb=1000) as host:
        host.request(_load("a", firing="f1", **gate.at("generate")), timeout=30)
        generating = host.submit(_generate(tmp_path, "a", "a1", firing="f1"))
        assert gate.reached("generate")
        b_events: list[dict[str, Any]] = []
        b_load = host.submit(_load("b", firing="f2"), b_events.append)
        _event(b_events, "waiting")
        a_events: list[dict[str, Any]] = []
        a_again = host.submit(_load("a", firing="f3", **gate.at("generate")), a_events.append)
        _event(a_events, "waiting")
        assert a_events[0]["holders"] == [{"name": "b", "holds": "turn"}]
        gate.open("generate")
        host.wait(generating, 30)
        # b gets the room first, and its firing its generation.
        assert [m["name"] for m in host.wait(b_load, 30)["madeRoom"]] == ["a"]
        b_generating = host.submit(_generate(tmp_path, "b", "b1", firing="f2"))
        host.wait(b_generating, 30)
        # Then a, loaded again in b's room.
        again = host.wait(a_again, 30)
        for rid in (generating, b_load, b_generating, a_again):
            host.forget(rid)
    assert [m["name"] for m in again["madeRoom"]] == ["b"]
    assert again["reload"]["why"] == "to make room for 'b'"


# ── after each firing, and for the run ──────────────────────────────────


def test_after_each_firing_the_model_is_released_once_no_generation_needs_it(
    tmp_path: Path,
) -> None:
    gate = _Gate(tmp_path)
    with _host("firing") as host:
        host.request(_load("a", residency="firing", **gate.at("generate")), timeout=30)
        first = host.submit(_generate(tmp_path, "a", "a1"))
        assert gate.reached("generate")
        events: list[dict[str, Any]] = []
        second = host.submit(_generate(tmp_path, "a", "a2"), events.append)
        assert _event(events, "waiting")["for"] == "model"
        gate.open("generate")
        one = host.wait(first, 30)
        two = host.wait(second, 30)
        host.forget(first)
        host.forget(second)
        # The first ended while the second waited for the model: kept.
        assert "releasedAfter" not in one
        assert two["releasedAfter"]["name"] == "a"
        again = host.request(_load("a", residency="firing"), timeout=30)
    assert again["loadMs"] > 0
    assert again["reload"]["why"] == 'after its firing (residency = "firing")'


def test_for_the_run_no_model_is_released_and_a_load_that_does_not_fit_is_refused(
    tmp_path: Path,
) -> None:
    with _host("for-the-run", memory_mb=1000) as host:
        host.request(_load("a", residency="run"), timeout=30)
        host.request(_generate(tmp_path, "a", "a1"), timeout=30)
        with pytest.raises(ModelHostError) as err:
            host.request(_load("b", residency="run"), timeout=30)
        assert err.value.code == "no-memory"
        assert host.request(_load("a", residency="run"), timeout=30)["loadMs"] == 0
        # A load that asks for auto does not release a model kept for the run.
        with pytest.raises(ModelHostError):
            host.request(_load("b"), timeout=30)
        # Nor does a load of the model itself that asks for auto: once said,
        # "run" stays.
        assert host.request(_load("a"), timeout=30)["loadMs"] == 0
        with pytest.raises(ModelHostError) as again:
            host.request(_load("b"), timeout=30)
    assert 'Kept for the run (residency = "run", which no load releases): a.' in str(again.value)


# ── The tables ──────────────────────────────────────────────────────────


def _project(tmp_path: Path, toml: str) -> str:
    root = tmp_path / "project"
    (root / ".wfpy").mkdir(parents=True, exist_ok=True)
    (root / "pyproject.toml").write_text("[project]\nname = 'p'\n")
    (root / ".wfpy" / "connectors.toml").write_text(toml)
    source = root / "flow.py"
    source.write_text("# the run's source\n")
    return str(source)


def test_residency_is_read_from_the_model_table_over_the_host_table(tmp_path: Path) -> None:
    source = _project(
        tmp_path,
        '[hosts.gpu]\nresidency = "firing"\n'
        '[models.a]\nengine = "fake"\nhost = "gpu"\n'
        '[models.b]\nengine = "fake"\nhost = "gpu"\nresidency = "run"\n'
        '[models.c]\nengine = "fake"\n',
    )
    spec = type("S", (), {"model": "a", "options": {}})
    a = gen.resolve(spec, {"source_path": source})
    spec.model = "b"
    b = gen.resolve(spec, {"source_path": source})
    spec.model = "c"
    c = gen.resolve(spec, {"source_path": source})
    assert (a.residency, b.residency, c.residency) == ("firing", "run", "auto")
    assert a.residency_said().endswith("connectors.toml: [hosts.gpu]")
    assert b.residency_said().endswith("connectors.toml: [models.b]")
    assert c.residency_said() == 'residency = "auto", wfpy\'s default'


@pytest.mark.parametrize("table", ["hosts.h", "models.m"])
def test_a_residency_of_no_value_is_refused_naming_the_file(tmp_path: Path, table: str) -> None:
    engine = 'engine = "fake"\n' if table.startswith("models") else ""
    source = _project(tmp_path, f'[{table}]\n{engine}residency = "never"\n')
    with pytest.raises(ValueError) as err:
        if table.startswith("hosts"):
            connectors.load_hosts(source)
        else:
            connectors.load_models(source)
    assert "connectors.toml: [" in str(err.value)
    assert "residency must be one of auto, firing, run, not 'never'" in str(err.value)


# ── Through a run ───────────────────────────────────────────────────────


def _subjects(count: int) -> Any:
    @task
    class Subjects:
        _i: int = 0

        class Ports:
            Out = Port[str](direction="out")

        @action(consumes={}, produces={"Out": 1})
        @guard(lambda self: self._i < count)
        def emit(self) -> str:
            self._i += 1
            return f"subject {self._i}"

    return Subjects


def _painter(model: str) -> Any:
    @agent(prompt="{in.Subject}", transport="local", model=model)
    class Paint:
        class Ports:
            Subject = Port[str](direction="in")
            Image = Port[File](direction="out", ext=".png")

    return Paint


def _two_models(count: int) -> Any:
    """Two agents on two models, fed the same subjects: their firings run in
    parallel."""
    Subjects, A, B = _subjects(count), _painter("a"), _painter("b")

    @workflow(outputs={"A": File, "B": File})
    def flow() -> None:
        s, a, b = Subjects(), A(), B()
        connect(s.Out, a.Subject)
        connect(s.Out, b.Subject)
        connect(a.Image, "A")
        connect(b.Image, "B")

    return flow


def _tables(memory_mb: int, residency: str, **fake: int) -> str:
    settings = {"weights_mb": 600, "call_mb": 100, "load_ms": 100, "step_ms": 20, **fake}
    body = "".join(f"{k} = {v}\n" for k, v in settings.items())
    return (
        f'[hosts.default]\nmemory_mb = {memory_mb}\nresidency = "{residency}"\n'
        f'[models.a]\nengine = "fake"\n{body}[models.b]\nengine = "fake"\n{body}'
    )


@pytest.mark.parametrize(
    ("memory_mb", "residency", "verdict"),
    [
        (
            2000,
            "auto",
            "their weights fit together (1,200 MB in 2,000), but a generation not seen yet is "
            "not counted: if the generations do not fit beside them, an idle model is released "
            'when another needs its room; residency = "auto", set in',
        ),
        (
            1000,
            "auto",
            "they do not fit together (1,200 MB in 1,000): an idle model is released when "
            "another needs its room, and loaded again at its next firing (the time of a load "
            'is known once the model has loaded); residency = "auto", set in',
        ),
        (
            1000,
            "firing",
            "each model is released once its firing ends, so they need not fit together, and "
            "each firing loads its model (the time of a load is known once the model has "
            'loaded); residency = "firing", set in',
        ),
        (
            1000,
            "run",
            "they do not fit together (1,200 MB in 1,000), and a load that does not fit is "
            'refused, since no model is released before the run ends; residency = "auto" '
            'releases an idle model for it; residency = "run", set in',
        ),
    ],
)
def test_a_run_says_once_per_host_what_its_models_take_and_the_verdict(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    memory_mb: int,
    residency: str,
    verdict: str,
) -> None:
    source = _project(tmp_path, _tables(memory_mb, residency))
    try:
        run(_two_models(2), out_dir=str(tmp_path / "out"), run_id="r", source_path=source)
    except ModelHostError:
        assert residency == "run"
    lines = capsys.readouterr().out.splitlines()
    heads = [line for line in lines if "the run's local models:" in line]
    assert len(heads) == 1
    assert heads[0].startswith(
        "[wfpy][agent] model host 'default', the run's local models: a (600 MB of weights, "
        "no generation seen yet); b (600 MB of weights, no generation "
        f"seen yet); room {memory_mb:,} MB (memory_mb, set in "
    ), heads[0]
    said = [line for line in lines if line.startswith("[wfpy][agent] model host 'default': ")]
    assert verdict in said[0], said
    # The second line, if any, is the run's last: what loading again cost.
    assert len(said) == 1 or (residency != "run" and memory_mb == 1000 and len(said) == 2)
    if memory_mb == 2000:
        assert len(said) == 1


def test_two_models_that_do_not_fit_take_turns_through_a_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Fired in parallel, three times each: every firing ends with its file,
    no generation finds its model released under it, and each load of a
    model is said, with the release that made its room."""
    source = _project(tmp_path, _tables(1000, "auto"))
    started = time.monotonic()
    out = run(_two_models(3), out_dir=str(tmp_path / "out"), run_id="r", source_path=source)
    took = time.monotonic() - started
    assert {k: len(v) for k, v in out.items()} == {"A": 3, "B": 3}
    text = capsys.readouterr().out
    assert "loading it again" not in text  # no generation lost its model
    loads = re.findall(r"\] (a|b): loaded (a|b)( again)? in", text)
    released = re.findall(r"released (a|b) to make room for (a|b)", text)
    # Each load after the first is made room for by a release of the other.
    assert len(loads) == len(released) + 1
    assert all(x != y for x, y in released)
    assert re.search(r"loaded (a|b) again in [\d.]+ s[^;]*; it had been released to make room", text)
    # At the run's end, what the alternation cost and what to set instead.
    again = len(re.findall(r"loaded (a|b) again in", text))
    summary = re.findall(r"\[wfpy\]\[agent\] model host 'default': (.* in this run, .*)", text)
    assert len(summary) == 1, summary
    assert summary[0].startswith(
        f"models were loaded again {again} times in this run, "
        if again > 1
        else "a model was loaded again once in this run, "
    )
    assert summary[0].endswith(
        "of loading in all; to keep them loaded, give the host more room (memory_mb in "
        '[hosts.default]), set residency = "run" in a model\'s table, or order the firings so '
        "that each model's come together"
    )
    assert text.rstrip().splitlines()[-1].startswith("[wfpy][agent] model host 'default': ")
    # Six generations of 4 steps of 20 ms and at most six loads of 100 ms:
    # seconds, not the wait_timeout_s of a starved firing.
    assert took < 60


def test_two_models_that_do_not_fit_take_turns_in_a_loop_body(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    A, B = _painter("a"), _painter("b")

    @task
    class Say:
        class Ports:
            In = Port[int](direction="in")
            Out = Port[str](direction="out")

        @action(consumes={"In": 1}, produces={"Out": 1})
        def go(self, n: int) -> str:
            return f"subject {n}"

    @workflow(outputs={"A": File, "B": File})
    def flow() -> None:
        lp = loop([1, 2, 3])
        with lp:
            s, a, b = Say(), A(), B()
            connect(lp.item, s.In)
            connect(s.Out, a.Subject)
            connect(s.Out, b.Subject)
            connect(a.Image, "A")
            connect(b.Image, "B")

    source = _project(tmp_path, _tables(1000, "auto"))
    out = run(flow, out_dir=str(tmp_path / "out"), run_id="r", source_path=source)
    assert {k: len(v) for k, v in out.items()} == {"A": 3, "B": 3}
    text = capsys.readouterr().out
    assert "loading it again" not in text
    assert len(re.findall(r"the run's local models:", text)) == 1


def test_after_each_firing_through_a_run_says_the_release(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    source = _project(tmp_path, _tables(10000, "firing"))
    run(_two_models(2), out_dir=str(tmp_path / "out"), run_id="r", source_path=source)
    text = capsys.readouterr().out
    assert len(re.findall(r": released (a|b) after its firing \(residency = \"firing\"", text)) == 4
    assert len(re.findall(r"loaded (a|b) again in", text)) == 2


def test_a_run_interrupted_while_a_load_waits_for_room_ends_the_wait(tmp_path: Path) -> None:
    """The run's interrupt cancels a load that waits for room, as any load:
    the host's queue is left as it was, and a later load gets the room."""
    gate = _Gate(tmp_path)
    with _host("interrupted", memory_mb=1000) as host:
        host.request(_load("a", **gate.at("generate")), timeout=30)
        generating = host.submit(_generate(tmp_path, "a", "a1"))
        assert gate.reached("generate")
        generations = client.Generations()
        waiting: list[bool] = []

        def on_event(event: dict[str, Any]) -> None:
            if event.get("event") == "waiting":
                waiting.append(True)
                generations.interrupt()

        with pytest.raises(client.ModelHostInterrupted) as err:
            client.generate(
                host,
                _load("b"),
                _generate(tmp_path, "b", "b1"),
                timeout_s=30,
                on_load_event=on_event,
                generations=generations,
            )
        assert waiting
        assert "interrupted while the model was loading" in str(err.value)
        gate.open("generate")
        host.wait(generating, 30)
        host.forget(generating)
        # The cancelled load left the queue: this one is not behind it.
        reply = host.request(_load("c"), timeout=30)
    assert [m["name"] for m in reply["madeRoom"]] == ["a"]


class _Said:
    """A resolved model as ``estimate_lines`` reads it."""

    def __init__(self, name: str, residency: str = "auto") -> None:
        self.model = type("Model", (), {"name": name})
        self.residency = residency

    def residency_said(self) -> str:
        return f'residency = "{self.residency}", wfpy\'s default'


def _model(name: str, weights: int | None, call: int | None = None, **more: Any) -> dict[str, Any]:
    return {"name": name, "weightsMb": weights, "callMb": call, "offload": "none", **more}


@pytest.mark.parametrize(
    ("models", "reply", "memory_mb", "head", "verdict"),
    [
        (
            [_model("vega", 3141, 1898, loadMs=3200), _model("cog", 12725, 2869, loadMs=9000)],
            {"capacityMb": 29829, "needMb": 18735, "fits": True, "capacity": "the room"},
            None,
            "vega (3,141 MB of weights, 1,898 MB more at its largest generation, loaded in "
            "3.2 s); cog (12,725 MB of weights, 2,869 MB more at its largest generation, "
            "loaded in 9.0 s); room 29,829 MB (the room)",
            'they fit together (18,735 MB in 29,829), and stay loaded together; residency = "auto"',
        ),
        (
            [_model("vega", 3141, 1898, loadMs=3200), _model("cog", 12725, 2869, loadMs=9000)],
            {"capacityMb": 16000, "needMb": 18735, "fits": False},
            16000,
            "room 16,000 MB (memory_mb, set in /w/.wfpy/connectors.toml)",
            "they do not fit together (18,735 MB in 16,000): an idle model is released when "
            "another needs its room, and loaded again at its next firing (vega's load took "
            "3.2 s; cog's load took 9.0 s)",
        ),
        (
            [
                _model("vega", 3141),
                _model("hub", None, why="not in the host's Hugging Face cache"),
                _model("big", 0, offload="model"),
            ],
            {"capacityMb": 29829, "needMb": 3141, "fits": None, "capacity": "the room"},
            None,
            'hub (not in the host\'s Hugging Face cache); big (offload = "model": its weights '
            "stay in the CPU's memory, not counted, its generation not measured)",
            "whether they fit together is not known: the weights of hub are not known",
        ),
        (
            [_model("vega", 3141), _model("cog", 12725)],
            {"capacityMb": None, "needMb": 15866, "fits": None, "device": "mps"},
            None,
            "model host 'gpu' (mps), the run's local models: vega (3,141 MB of weights, no "
            "generation seen yet); cog (12,725 MB of weights, no generation seen yet); the "
            "device (mps) gives no memory figures, and memory_mb is not set: nothing is checked "
            "before a load",
            "whether they fit together is not known: the device gives no figures, and memory_mb "
            "is not set",
        ),
    ],
    ids=["fit-known", "do-not-fit", "not-known", "no-figures"],
)
def test_the_estimates_two_lines(
    models: list[dict[str, Any]],
    reply: dict[str, Any],
    memory_mb: int | None,
    head: str,
    verdict: str,
) -> None:
    spec = HostSpec(
        name="gpu",
        python=sys.executable,
        device="cuda",
        memory_mb=memory_mb,
        limits_where=(("memory_mb", "/w/.wfpy/connectors.toml"),) if memory_mb else (),
    )
    resolved = {str(m["name"]): _Said(str(m["name"])) for m in models}
    lines = gen.estimate_lines({"models": models, **reply}, spec, resolved)  # type: ignore[arg-type]
    assert len(lines) == 2
    assert head in lines[0]
    assert lines[1].startswith("model host 'gpu': ")
    assert verdict in lines[1]


def test_the_host_file_names_the_three_residencies_as_the_tables_do() -> None:
    assert host_program.RESIDENCIES == connectors.RESIDENCIES


# ── What the review of the residency found ──────────────────────────────


def test_a_generation_measured_beside_a_load_gives_its_own_figure(tmp_path: Path) -> None:
    """A generation's figure is its own process's peak: a load of another
    model beside it is in another process, and the figure is kept at once."""
    gate = _Gate(tmp_path)
    with _host("overlap", memory_mb=2000) as host:
        host.request(_load("a", **gate.at("generate")), timeout=30)
        generating = host.submit(_generate(tmp_path, "a", "a1"))
        assert gate.reached("generate")
        loading = host.submit(_load("b", call_mb=50, **gate.at("load")))
        assert gate.reached("load")
        gate.open("generate")
        reply = host.wait(generating, 30)
        assert "overlapped" not in reply
        gate.open("load")
        host.wait(loading, 30)
        for rid in (generating, loading):
            host.forget(rid)
        [a] = host.request({"op": "estimate", "models": [_load("a")]}, timeout=30)["models"]
    assert (a["callMb"], a.get("overlapped")) == (100, None)


def test_a_second_load_of_a_model_that_waits_for_room_waits_for_room_too(
    tmp_path: Path,
) -> None:
    """Two firings of one model that does not fit beside a model in use: the
    second load waits on the first, which waits for room. It says so
    (``waiting``, for room), not ``loading``, whose limit is the load's own,
    and says ``loading`` once the first load starts."""
    gate = _Gate(tmp_path)
    with _host("same-model", memory_mb=1000) as host:
        host.request(_load("a", **gate.at("generate")), timeout=30)
        generating = host.submit(_generate(tmp_path, "a", "a1"))
        assert gate.reached("generate")
        first_events: list[dict[str, Any]] = []
        first = host.submit(_load("b", firing="f1"), first_events.append)
        _event(first_events, "waiting")
        second_events: list[dict[str, Any]] = []
        second = host.submit(_load("b", firing="f2"), second_events.append)
        waiting = _event(second_events, "waiting")
        assert waiting["holders"] == [{"name": "b", "holds": "same-model-load"}]
        assert [e["event"] for e in second_events] == ["waiting"]
        gate.open("generate")
        host.wait(generating, 30)
        host.wait(first, 30)
        assert host.wait(second, 30)["loadMs"] == 0
        for rid in (generating, first, second):
            host.forget(rid)
    assert [e["event"] for e in second_events] == ["waiting", "loading"]


def test_a_load_waiting_for_room_is_bound_by_wait_timeout_s_not_load_timeout_s(
    tmp_path: Path,
) -> None:
    """Through the client, as a firing loads: two firings of a model that
    waits for room, each waiting past ``load_timeout_s``, load once the room
    is made, and the host is not stopped."""
    gate = _Gate(tmp_path)
    with _host("bounds", memory_mb=1000, load_timeout_s=1.0, wait_timeout_s=60.0) as host:
        pid = host.pid
        host.request(_load("a", **gate.at("generate")), timeout=30)
        generating = host.submit(_generate(tmp_path, "a", "a1"))
        assert gate.reached("generate")
        results: list[Any] = []
        events: list[dict[str, Any]] = []

        def fire(label: str) -> None:
            try:
                results.append(
                    client.generate(
                        host,
                        _load("b"),
                        _generate(tmp_path, "b", label),
                        timeout_s=30,
                        on_load_event=events.append,
                    )
                )
            except Exception as exc:  # noqa: BLE001 - the test reads it
                results.append(exc)

        import threading

        threads = [threading.Thread(target=fire, args=(label,)) for label in ("b1", "b2")]
        for thread in threads:
            thread.start()
        assert _until(lambda: sum(e.get("event") == "waiting" for e in events) == 2)
        # Past load_timeout_s, waiting for room: a limit not spent here.
        time.sleep(2.0)
        gate.open("generate")
        for thread in threads:
            thread.join(60)
        host.wait(generating, 30)
        host.forget(generating)
        assert host.pid == pid and host.running()
    assert all(not isinstance(r, Exception) for r in results), results


def test_a_load_during_a_release_after_a_firing_waits_for_its_room(tmp_path: Path) -> None:
    """A model being released is room that is coming: a load that needs it
    waits for the release to end, rather than being refused."""
    gate = _Gate(tmp_path)
    with _host("releasing", memory_mb=1000) as host:
        host.request(_load("a", residency="firing", **gate.at("release")), timeout=30)
        generating = host.submit(_generate(tmp_path, "a", "a1"))
        assert gate.reached("release")
        events: list[dict[str, Any]] = []
        loading = host.submit(_load("b"), events.append)
        waiting = _event(events, "waiting")
        assert waiting["holders"] == [{"name": "a", "holds": "releasing"}]
        gate.open("release")
        assert host.wait(generating, 30)["releasedAfter"]["name"] == "a"
        reply = host.wait(loading, 30)
        for rid in (generating, loading):
            host.forget(rid)
    assert reply["loadMs"] > 0 and "madeRoom" not in reply


def test_a_hold_that_lapses_unused_gives_the_model_up(tmp_path: Path) -> None:
    """A load keeps its model for its firing's generation, for a bound
    (``RESERVED_S``, shortened here by the host's variable). Past it, the
    model is released for a load that needs its room, and one of residency
    ``firing`` is released as its firing's end would have."""
    lapse = (("WFPY_MODEL_HOST_RESERVED_S", "0.5"),)
    with _host("lapses", memory_mb=1000, env=lapse) as host:
        host.request(_load("a", firing="f1"), timeout=30)
        reply = host.request(_load("b", firing="f2"), timeout=30)
        assert [made["name"] for made in reply["madeRoom"]] == ["a"]
        host.request({"op": "release", "key": "b"}, timeout=30)
        host.request(_load("c", residency="firing", firing="f3"), timeout=30)

        def loaded(key: str) -> bool:
            [m] = host.request({"op": "estimate", "models": [_load(key)]}, timeout=30)["models"]
            return bool(m["loaded"])

        assert loaded("c")
        assert _until(lambda: not loaded("c"), 10)


def test_a_generation_waits_behind_a_load_that_needs_its_model(tmp_path: Path) -> None:
    """A firing of a model that a load waits for gets no generation before
    that load: the model is released for the load, and the generation is
    told so (``released``), which wfpy answers by loading it again."""
    gate = _Gate(tmp_path)
    with _host("behind", memory_mb=1000) as host:
        host.request(_load("a", **gate.at("generate")), timeout=30)
        generating = host.submit(_generate(tmp_path, "a", "a1"))
        assert gate.reached("generate")
        load_events: list[dict[str, Any]] = []
        loading = host.submit(_load("b"), load_events.append)
        _event(load_events, "waiting")
        events: list[dict[str, Any]] = []
        again = host.submit(_generate(tmp_path, "a", "a2"), events.append)
        assert _event(events, "waiting")["holders"] == [{"name": "b", "holds": "turn"}]
        gate.open("generate")
        host.wait(generating, 30)
        host.wait(loading, 30)
        with pytest.raises(ModelHostError) as err:
            host.wait(again, 30)
        for rid in (generating, loading, again):
            host.forget(rid)
    assert err.value.code == "released"


def test_the_estimate_counts_other_runs_models_as_taken(tmp_path: Path) -> None:
    with _host("others", memory_mb=2000) as host:
        host.request(_load("other"), timeout=30)
        reply = host.request({"op": "estimate", "models": [_load("a"), _load("b")]}, timeout=30)
    assert (reply["capacityMb"], reply["needMb"], reply["fits"]) == (1400, 1200, True)
    assert "less the 600 MB of weights of models the run does not name" in reply["capacity"]


def test_an_agent_is_told_that_residency_is_a_tables_setting() -> None:
    with pytest.raises(TypeError) as err:

        @agent(transport="local", model="m", options={"residency": "run"})
        class Paint:
            class Ports:
                Subject = Port[str](direction="in")
                Image = Port[File](direction="out", ext=".png")

    assert "residency is not an option of the agent" in str(err.value)
    assert "[models.<name>]" in str(err.value)


def test_a_nested_workflows_models_are_in_the_estimate(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    A, B = _painter("a"), _painter("b")

    @workflow(inputs={"Subject": str}, outputs={"Image": File})
    def inner() -> None:
        b = B()
        connect("Subject", b.Subject)
        connect(b.Image, "Image")

    Subjects = _subjects(1)

    @workflow(outputs={"A": File, "B": File})
    def flow() -> None:
        s, a, n = Subjects(), A(), inner()
        connect(s.Out, a.Subject)
        connect(s.Out, n.Subject)
        connect(a.Image, "A")
        connect(n.Image, "B")

    source = _project(tmp_path, _tables(2000, "auto"))
    run(flow, out_dir=str(tmp_path / "out"), run_id="r", source_path=source)
    lines = capsys.readouterr().out.splitlines()
    [head] = [line for line in lines if "the run's local models:" in line]
    assert "a (600 MB of weights" in head and "b (600 MB of weights" in head
    assert not [line for line in lines if "not in the estimate" in line]


def test_one_local_model_on_a_host_is_not_estimated_nor_said(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """With one model on a host nothing is released for room, and nothing
    changes from a run of one model before residency: no estimate is asked,
    and no line said."""
    Subjects, A = _subjects(2), _painter("a")

    @workflow(outputs={"A": File})
    def flow() -> None:
        s, a = Subjects(), A()
        connect(s.Out, a.Subject)
        connect(a.Image, "A")

    source = _project(tmp_path, _tables(1000, "auto"))
    asked: list[Any] = []
    real = client.estimate

    def estimate(*args: Any, **kwargs: Any) -> Any:
        asked.append(args)
        return real(*args, **kwargs)

    client.estimate = estimate  # type: ignore[assignment]
    try:
        out = run(flow, out_dir=str(tmp_path / "out"), run_id="r", source_path=source)
    finally:
        client.estimate = real  # type: ignore[assignment]
    assert len(out["A"]) == 2
    text = capsys.readouterr().out
    assert asked == []
    assert "the run's local models" not in text and "loaded again" not in text


def test_firings_that_reach_a_host_while_its_estimate_is_asked_wait_for_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Parallel first firings: the one that asks the host for the estimate
    says it, and the others' loads come after it, as the run says they do."""

    local = gen.LocalModels()
    spec = HostSpec(name="h", python=sys.executable, cancel_grace_s=1.0)
    resolved = type("R", (), {"residency": "auto", "residency_said": lambda self: "auto"})()
    local.by_host[spec] = {"a": ({"key": "a"}, resolved), "b": ({"key": "b"}, resolved)}
    host = type("H", (), {"spec": spec})()
    asked = threading.Event()
    answer = threading.Event()
    order: list[str] = []

    def estimate(*args: Any, **kwargs: Any) -> dict[str, Any]:
        asked.set()
        assert answer.wait(30)
        order.append("estimate")
        return {"models": [], "fits": None}

    monkeypatch.setattr(client, "estimate", estimate)
    monkeypatch.setattr(gen, "estimate_lines", lambda *args: [])

    def fire(name: str) -> None:
        # A limit far above what the test waits: a firing that waited it out
        # instead of waking at the estimate's end fails the test.
        local.say_once(host, None, "[test]", 120.0)
        order.append(name)

    first = threading.Thread(target=fire, args=("first",))
    first.start()
    assert asked.wait(30)
    second = threading.Thread(target=fire, args=("second",))
    second.start()
    second.join(0.3)
    assert second.is_alive() and order == []
    answer.set()
    first.join(30)
    second.join(10)
    assert not second.is_alive(), "the other firing did not wake at the estimate's end"
    assert order[0] == "estimate" and sorted(order[1:]) == ["first", "second"]


# ── What the device's count and a release hold ─────────────────────────


def _alone_after(host: ModelHost, tmp_path: Path) -> dict[str, Any]:
    """A generation of a model alone on the host once every use before it
    has ended, and the figure the host keeps of it."""
    host.request(_load("z", weights_mb=100, call_mb=50), timeout=30)
    reply = host.request(_generate(tmp_path, "z", "z1"), timeout=30)
    [z] = host.request({"op": "estimate", "models": [_load("z")]}, timeout=30)["models"]
    return {**reply, "kept": z["callMb"]}


@pytest.mark.parametrize(
    "path",
    [
        "failed-generation",
        "failed-load",
        "cancelled-generation",
        "release-request",
        "two-releases-of-one-model",
    ],
)
def test_every_use_of_the_device_leaves_a_later_generation_its_figure(
    tmp_path: Path, path: str
) -> None:
    """Whatever path a load, a release or a generation ended by, a
    generation afterwards gives its figure and the host keeps it. Two
    releases of one model at once (it was loaded again while its first
    release ran) each end their own."""
    gate = _Gate(tmp_path)
    with _host(f"count-{path}", memory_mb=10000) as host:
        if path == "failed-generation":
            host.request(_load("x", fail="boom", fail_at="generate"), timeout=30)
            with pytest.raises(ModelHostError):
                host.request(_generate(tmp_path, "x", "x1"), timeout=30)
        elif path == "failed-load":
            with pytest.raises(ModelHostError):
                host.request(_load("x", fail="boom", fail_at="load"), timeout=30)
        elif path == "cancelled-generation":
            host.request(_load("x", **gate.at("generate")), timeout=30)
            rid = host.submit(_generate(tmp_path, "x", "x1"))
            assert gate.reached("generate")
            host.cancel(rid)
            with pytest.raises(ModelHostError):
                host.wait(rid, 30)
        elif path == "release-request":
            host.request(_load("x"), timeout=30)
            host.request(_generate(tmp_path, "x", "x1"), timeout=30)
            assert host.request({"op": "release", "key": "x"}, timeout=30)["released"]
        else:
            host.request(
                _load("k", residency="firing", firing="f1", **gate.at("release")), timeout=30
            )
            first = host.submit(_generate(tmp_path, "k", "k1", firing="f1"))
            assert gate.reached("release")
            host.request(
                _load("k", residency="firing", firing="f2", **gate.at("release")), timeout=30
            )
            second = host.submit(_generate(tmp_path, "k", "k2", firing="f2"))
            reached = gate.folder / "release.reached"
            assert _until(lambda: len(reached.read_text().splitlines()) >= 2)
            gate.open("release")
            assert host.wait(first, 30)["releasedAfter"]["name"] == "k"
            assert host.wait(second, 30)["releasedAfter"]["name"] == "k"
        alone = _alone_after(host, tmp_path)
    assert alone["kept"] == 50, alone


def test_a_reload_during_the_models_own_release_waits_for_its_room(tmp_path: Path) -> None:
    """A model taken out of the pool keeps its weights on the device until
    its release ends, beside a load of the same model: one instance fits
    in the budget and two do not, so the reload waits for the release (a
    release is room that is coming), where it was accepted at once."""
    gate = _Gate(tmp_path)
    with _host("own-release", memory_mb=1000) as host:
        host.request(_load("k", residency="firing", firing="f1", **gate.at("release")), timeout=30)
        first = host.submit(_generate(tmp_path, "k", "k1", firing="f1"))
        assert gate.reached("release")
        events: list[dict[str, Any]] = []
        reload = host.submit(_load("k", residency="firing", firing="f2"), events.append)
        # It waits, or it is answered at once: what comes first says which.
        done: list[dict[str, Any]] = []
        threading.Thread(target=lambda: done.append(host.wait(reload, 30)), daemon=True).start()
        assert _until(lambda: bool(done) or any(e.get("event") == "waiting" for e in events))
        assert not done, f"loaded beside its own release: {done}"
        waiting = _event(events, "waiting")
        assert waiting["holders"] == [{"name": "k", "holds": "releasing"}]
        gate.open("release")
        host.wait(first, 30)
        assert _until(lambda: bool(done))
    assert done[0]["roomWaitMs"] > 0
    assert [e.get("event") for e in events] == ["loading", "building", "waiting", "loading"]


def test_beside_a_model_kept_for_the_run_a_models_own_generation_is_counted(
    tmp_path: Path,
) -> None:
    """A model's own largest generation is left out of its load's check
    only where the host holds nothing else: beside a model that stays
    (``run``) it is counted, and a load that does not fit with it is
    refused, saying so. Alone, the same load is accepted, as the first
    time it loaded there."""
    with _host("own-beside-run", memory_mb=1000) as host:
        host.request(_load("a", weights_mb=400, call_mb=500), timeout=30)
        host.request(_generate(tmp_path, "a", "a1"), timeout=30)
        host.request({"op": "release", "key": "a"}, timeout=30)
        host.request(_load("r", residency="run", weights_mb=400, call_mb=100), timeout=30)
        host.request(_generate(tmp_path, "r", "r1"), timeout=30)
        with pytest.raises(ModelHostError) as err:
            host.request(_load("a", weights_mb=400, call_mb=500), timeout=30)
        assert err.value.code == "no-memory"
        assert (
            "100 MB are left of memory_mb = 1,000 once the 400 MB of weights loaded and the "
            "500 MB of the largest generation of 'a' itself (measured before) are counted"
        ) in str(err.value)
        assert 'Kept for the run (residency = "run", which no load releases): r.' in str(err.value)
        host.request({"op": "release", "key": "r"}, timeout=30)
        host.request(_load("a", weights_mb=700, call_mb=500), timeout=30)
        reply = host.request(_generate(tmp_path, "a", "a2"), timeout=30)
    assert reply["outputs"]


def test_a_model_in_use_or_held_is_not_released_when_another_hold_lapses(
    tmp_path: Path,
) -> None:
    """A hold that lapses releases a model of residency ``firing`` only when
    nothing needs it: a model whose generation is in flight, or held for
    another firing's generation, stays. The waits here are for the host's
    timer to have fired: a slow host makes them pass, never fail."""
    gate = _Gate(tmp_path)
    lapse = (("WFPY_MODEL_HOST_RESERVED_S", "0.5"),)
    with _host("lapse-busy", memory_mb=10000, env=lapse) as host:

        def loaded(key: str) -> bool:
            [m] = host.request({"op": "estimate", "models": [_load(key)]}, timeout=30)["models"]
            return bool(m["loaded"])

        host.request(_load("c", residency="firing", firing="f1", **gate.at("generate")), timeout=30)
        host.request(_load("c", residency="firing", firing="f2", **gate.at("generate")), timeout=30)
        generating = host.submit(_generate(tmp_path, "c", "c1", firing="f1"))
        assert gate.reached("generate")
        time.sleep(1.5)  # f2's hold lapsed and its timer fired, three times over
        assert loaded("c"), "released while its generation was in flight"
        gate.open("generate")
        host.wait(generating, 30)
    held = (("WFPY_MODEL_HOST_RESERVED_S", "2.0"),)
    with _host("lapse-held", memory_mb=10000, env=held) as host:

        def loaded_too(key: str) -> bool:
            [m] = host.request({"op": "estimate", "models": [_load(key)]}, timeout=30)["models"]
            return bool(m["loaded"])

        started = time.monotonic()
        host.request(_load("d", residency="firing", firing="f1"), timeout=30)
        time.sleep(1.0)
        host.request(_load("d", residency="firing", firing="f2"), timeout=30)
        # f1's hold lapsed and its timer fired; f2's holds until 3.0 s.
        time.sleep(max(0.0, started + 2.4 - time.monotonic()))
        assert loaded_too("d"), "released while another firing held it"
        reply = host.request(_generate(tmp_path, "d", "d1", firing="f2"), timeout=30)
    assert reply["outputs"]


def _measured_past_the_room(host: ModelHost, tmp_path: Path) -> None:
    """Model ``k``: 400 MB of weights and a generation of 700, measured
    alone on the host and kept across its release: 1,100 in all, past a
    budget of 1,000, which an empty host loads all the same."""
    host.request(_load("k", weights_mb=400, call_mb=700), timeout=30)
    host.request(_generate(tmp_path, "k", "k1"), timeout=30)
    host.request({"op": "release", "key": "k"}, timeout=30)


@pytest.mark.parametrize("beside", ["idle", "in-use", "kept-for-the-run"])
def test_a_model_that_takes_no_room_leaves_a_reload_alone(tmp_path: Path, beside: str) -> None:
    """A model with no weights on the device and no generation counted (an
    offloaded one) takes no room: beside it, a model loads again as into
    an empty host, its own generation left out, and nothing is released or
    waited for. The first version refused it beside an idle such model,
    which it could not release for room either, where wfpy before residency
    loaded it."""
    gate = _Gate(tmp_path)
    with _host(f"no-room-{beside}", memory_mb=1000) as host:
        _measured_past_the_room(host, tmp_path)
        residency = "run" if beside == "kept-for-the-run" else "auto"
        gated = gate.at("generate") if beside == "in-use" else {}
        host.request(_load("o", residency, weights_mb=0, call_mb=0, **gated), timeout=30)
        generating = host.submit(_generate(tmp_path, "o", "o1"))
        if beside == "in-use":
            assert gate.reached("generate")
        else:
            host.wait(generating, 30)
        events: list[dict[str, Any]] = []
        reply = host.wait(host.submit(_load("k", weights_mb=400, call_mb=700), events.append), 30)
        if beside == "in-use":
            gate.open("generate")
            host.wait(generating, 30)
        models = host.request({"op": "estimate", "models": [_load("k"), _load("o")]}, timeout=30)[
            "models"
        ]
    assert "madeRoom" not in reply
    assert [e.get("event") for e in events] == [
        "loading", "building"
    ]  # it waited for nothing  # fmt: skip
    assert [m["loaded"] for m in models] == [True, True]


def test_beside_a_model_that_takes_room_and_stays_the_reload_counts_its_generation(
    tmp_path: Path,
) -> None:
    """A model whose weights are on the device takes room, its generation
    measured or not: kept for the run, it stays, and the reload of a model
    whose own generation does not fit beside it is refused, the message
    naming that generation as the model's own and the weights of a model
    being released as such."""
    gate = _Gate(tmp_path)
    with _host("takes-room", memory_mb=1000) as host:
        _measured_past_the_room(host, tmp_path)
        host.request(_load("u", "run", weights_mb=200), timeout=30)
        host.request(
            _load("m", "firing", firing="f1", weights_mb=100, **gate.at("release")), timeout=30
        )
        releasing = host.submit(_generate(tmp_path, "m", "m1", firing="f1"))
        assert gate.reached("release")
        with pytest.raises(ModelHostError) as err:
            host.request(_load("k", weights_mb=400, call_mb=700), timeout=30)
        gate.open("release")
        host.wait(releasing, 30)
    assert err.value.code == "no-memory"
    assert (
        "host 'takes-room': loading 'k' needs about 400 MB of weights, and 0 MB are left of "
        "memory_mb = 1,000 once the 200 MB of weights loaded, the 100 MB of weights of a model "
        "being released and the 700 MB of the largest generation of 'k' itself (measured "
        "before) are counted."
    ) in str(err.value)
    assert 'Kept for the run (residency = "run", which no load releases): u.' in str(err.value)


def test_a_reload_alone_past_its_weights_is_refused_by_its_weights(tmp_path: Path) -> None:
    """Alone on the host, a model is refused only by what its weights need,
    and the message says so, with no generation of its own counted."""
    with _host("by-weights", memory_mb=1000) as host:
        host.request(_load("k", weights_mb=400, call_mb=700), timeout=30)
        host.request(_generate(tmp_path, "k", "k1"), timeout=30)
        host.request({"op": "release", "key": "k"}, timeout=30)
        host.request(_load("o", weights_mb=0, call_mb=0), timeout=30)
        with pytest.raises(ModelHostError) as err:
            host.request(_load("k", weights_mb=1200, call_mb=700), timeout=30)
    assert (
        "loading 'k' needs about 1,200 MB of weights, and 1,000 MB are left of memory_mb = "
        "1,000, with no weights of another model on the device."
    ) in str(err.value)
    assert "largest generation" not in str(err.value)


_REFUSED_FLOW = """
from wfpy import File, Port, action, agent, connect, task, workflow


@agent(prompt="{in.Subject}", transport="local", model="a")
class A:
    class Ports:
        Subject = Port[str](direction="in")
        Image = Port[File](direction="out", ext=".png")


@agent(prompt="{in.Subject}", transport="local", model="b")
class B:
    class Ports:
        Subject = Port[str](direction="in")
        Image = Port[File](direction="out", ext=".png")


@workflow(inputs={"Subject": str}, outputs={"A": File, "B": File})
def refused():
    a, b = A(), B()
    connect("Subject", a.Subject)
    connect("Subject", b.Subject)
    connect(a.Image, "A")
    connect(b.Image, "B")


@task
class Raises:
    class Ports:
        In = Port[str](direction="in")
        Out = Port[str](direction="out")

    @action(consumes={"In": 1}, produces={"Out": 1})
    def go(self, text: str) -> str:
        raise ValueError("a fault of the task's own code")


@workflow(inputs={"Subject": str}, outputs={"Out": str})
def raises():
    r = Raises()
    connect("Subject", r.In)
    connect(r.Out, "Out")
"""


@pytest.mark.parametrize("verbose", [False, True])
def test_wfpy_run_ends_a_refused_load_with_its_message_and_no_traceback(
    tmp_path: Path, verbose: bool
) -> None:
    """A load the host refuses (residency = "run", memory_mb too small for
    the two models) fails its firing with wfpy's own message: `wfpy run`
    says it and exits 1, its traceback only with --verbose. A task that
    raises keeps its traceback: the fault is in its code."""
    import os
    import subprocess

    source = Path(_project(tmp_path, _tables(1000, "run")))
    source.write_text(_REFUSED_FLOW)

    def wfpy(workflow: str, *more: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [
                sys.executable,
                "-c",
                "from wfpy.cli import main; main()",
                "run",
                str(source),
                "-w",
                workflow,
                "-i",
                "Subject=a fox",
                "--out-dir",
                str(tmp_path / "out"),
                *more,
            ],
            capture_output=True,
            text=True,
            cwd=tmp_path,
            env={**os.environ, "XDG_CONFIG_HOME": str(tmp_path / "config")},
            timeout=120,
        )

    done = wfpy("refused", *(["--verbose"] if verbose else []))
    assert done.returncode == 1, done.stderr
    (failed,) = [line for line in done.stdout.splitlines() if " FAILED on fire " in line]
    message = failed.split(" API request(s): ", 1)[1]
    assert 'Kept for the run (residency = "run", which no load releases)' in message
    said = [line for line in done.stderr.splitlines() if not line.startswith("wfpy.")]
    if verbose:
        assert "Traceback (most recent call last):" in done.stderr
        assert said[-1] == f"Error: {message}"
    else:
        assert said == [f"Error: {message}"], done.stderr

    bug = wfpy("raises")
    assert bug.returncode == 1
    assert "Traceback (most recent call last):" in bug.stderr
    assert bug.stderr.rstrip().endswith("ValueError: a fault of the task's own code")
