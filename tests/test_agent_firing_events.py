"""Every agent firing says its start and its outcome once in the run's events.

A viewer of a run (an IDE's strip of running agents) learns an agent's end
from ``agent.message.end`` and its ``stopReason``. That event came from the
transports: an ACP turn's (``error`` when the turn failed), none from a
generation, ``mock``, ``http-media`` or a CLI agent that does not stream,
and nothing said a firing that failed after its turn ended well (a reply a
validator refused): such an agent was shown done in a run that failed. Now
the runner publishes one ``agent.message.start`` and one ``agent.message.end``
for each firing, with ``outcome`` (``ended``, ``failed``, ``stopped``),
``error`` (the first line of the error) and ``fire``, and ``run.finished``
says ``status`` (``done``, ``failed``, ``stopped``).

The rows record what the run's stream is given (`RunEventStream.publish`);
`test_the_stream_carries_them` reads the stream itself, over its socket.
"""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any

import pytest

import wfpy
from wfpy import File, Port, agent, connect, run, workflow
from wfpy._run_event_stream import RunEventStream

HERE = Path(__file__).resolve().parent
FAKE_ACP = HERE / "fake_acp_agent.py"
SRC = Path(wfpy.__file__).resolve().parents[1]


@pytest.fixture
def events(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    seen: list[dict[str, Any]] = []
    publish = RunEventStream.publish

    def recorded(self: RunEventStream, event: dict[str, Any]) -> None:
        seen.append(dict(event))
        publish(self, event)

    monkeypatch.setattr(RunEventStream, "publish", recorded)
    return seen


def _ends(seen: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [e for e in seen if e.get("type") in ("agent.message.start", "agent.message.end")]


def _finished(seen: list[dict[str, Any]]) -> dict[str, Any]:
    (event,) = [e for e in seen if e.get("type") == "run.finished"]
    return event


def _one_firing(seen: list[dict[str, Any]], instance: str = "a") -> dict[str, Any]:
    """The firing's start and end, one each, in order; its end."""
    pair = [e for e in _ends(seen) if e.get("instance") == instance]
    assert [e["type"] for e in pair] == ["agent.message.start", "agent.message.end"], pair
    assert pair[0]["fire"] == 0
    return pair[1]


def _flow(make: Any, out_type: Any = str) -> Any:
    @workflow(inputs={"In": str}, outputs={"Out": out_type})
    def wf() -> None:
        a = make()
        connect("In", a.In)
        connect(a.Out, "Out")

    return wf


def _said_by_the_record(tmp_path: Path) -> list[dict[str, Any]]:
    """The firings the run's record says failed or were stopped."""
    record = json.loads((tmp_path / "out" / "r" / "run.wf-run.json").read_text())
    said: list[dict[str, Any]] = record["error"]["firingsFailedOrStopped"]
    return said


def _as_the_event_says(end: dict[str, Any]) -> dict[str, Any]:
    """The record's entry of the firing the event ends: its line, and what a
    failed generation says in fields (`_failure_fields`), the same in both."""
    path = end["instance"].split("/")
    of_the_event = ("type", "stopReason", "session")
    return {
        **{name: value for name, value in end.items() if name not in of_the_event},
        "entityInstanceName": path[-1],
        "entityInstancePath": path,
    }


def _ran(flow: Any, tmp_path: Path, **kwargs: Any) -> BaseException | None:
    try:
        run(flow, {"In": "x"}, out_dir=str(tmp_path / "out"), run_id="r", **kwargs)
    except BaseException as exc:  # noqa: BLE001 - the row says what ended it
        return exc
    return None


# --- conversing agents --------------------------------------------------------


def test_a_mock_firing_that_ends_well(tmp_path: Path, events: list[dict[str, Any]]) -> None:
    @agent(prompt="x", transport="mock")
    class A:
        class Ports:
            In = Port[str](direction="in")
            Out = Port[str](direction="out")

    assert _ran(_flow(A), tmp_path) is None
    end = _one_firing(events)
    assert end == {
        "instance": "a",
        "type": "agent.message.end",
        "stopReason": "end_turn",
        "outcome": "ended",
        "fire": 0,
    }
    assert _finished(events) == {"type": "run.finished", "status": "done"}


def test_a_firing_that_fails_after_its_turn_ended_well(
    tmp_path: Path, events: list[dict[str, Any]]
) -> None:
    """The reply refused by the port's validator, the repairs exhausted."""

    @agent(prompt="x", transport="mock", mock_outputs={"Out": "<a>"})
    class A:
        class Ports:
            In = Port[str](direction="in")
            Out = Port[File](direction="out", ext=".xml", validate=["xml.wellFormed"])

    failure = _ran(_flow(A, File), tmp_path)
    assert isinstance(failure, RuntimeError)
    end = _one_firing(events)
    assert end["outcome"] == "failed" and end["stopReason"] == "error"
    assert end["error"] == str(failure).splitlines()[0]
    assert _finished(events)["status"] == "failed"


def test_a_cli_agent_that_fails_in_its_turn(tmp_path: Path, events: list[dict[str, Any]]) -> None:
    stand_in = tmp_path / "claude.py"
    stand_in.write_text("import sys\nprint('the model is gone', file=sys.stderr)\nsys.exit(3)\n")

    @agent(prompt="x", transport="claude-cli")
    class A:
        class Ports:
            In = Port[str](direction="in")
            Out = Port[str](direction="out")

    failure = _ran(
        _flow(A), tmp_path, agent_cli_claude_command=shlex.join([sys.executable, str(stand_in)])
    )
    assert failure is not None
    end = _one_firing(events)
    assert end["outcome"] == "failed" and end["stopReason"] == "error"
    assert end["error"] == str(failure).strip().splitlines()[0]


@pytest.mark.parametrize(
    ("flags", "outcome"),
    [([], "ended"), (["--unreachable"], "failed"), (["--cancel"], "failed")],
    ids=["ok", "failed in the turn", "cancelled by the agent"],
)
def test_an_acp_firing_says_one_end(
    tmp_path: Path, events: list[dict[str, Any]], flags: list[str], outcome: str
) -> None:
    pytest.importorskip("acp")

    @agent(prompt="Answer.", transport="acp")
    class A:
        class Ports:
            In = Port[str](direction="in")
            Out = Port[str](direction="out")

    command = shlex.join([sys.executable, str(FAKE_ACP), str(tmp_path / "log.jsonl"), *flags])
    failure = _ran(_flow(A), tmp_path, agent_cli_acp_command=command)
    assert (failure is None) is (outcome == "ended"), failure
    end = _one_firing(events)
    assert end["outcome"] == outcome
    if outcome == "ended":
        # The turn's own fields are kept: its stop reason and its session.
        assert end["stopReason"] == "end_turn"
        assert end["session"]["id"].startswith("fake-")
        assert "error" not in end
    else:
        assert end["stopReason"] == "error"
        assert end["error"] == str(failure).strip().splitlines()[0]


# --- generation agents ----------------------------------------------------------


def _project(tmp_path: Path, toml: str) -> str:
    root = tmp_path / "project"
    (root / ".wfpy").mkdir(parents=True, exist_ok=True)
    (root / "pyproject.toml").write_text("[project]\nname = 'p'\n")
    (root / ".wfpy" / "connectors.toml").write_text(toml)
    source = root / "flow.py"
    source.write_text("# the run's source: its workspace holds the model tables\n")
    return str(source)


def _drawer(model: str, **settings: Any) -> Any:
    @agent(prompt="{in.In}, watercolor", transport="local", model=model, **settings)
    class A:
        class Ports:
            In = Port[str](direction="in")
            Out = Port[File](direction="out", ext=".png")

    return A


@pytest.mark.parametrize(
    ("table", "outcome"),
    [
        ('[models.m]\nengine = "fake"\n', "ended"),
        ('[models.m]\nengine = "fake"\nfail = "out-of-memory"\n', "failed"),
        # The model's own process (its worker) dies; the host lives on.
        ('[models.m]\nengine = "fake"\nexit_at_step = 2\n', "failed"),
    ],
    ids=["ok", "failed", "its-process-died"],
)
def test_a_generation_firing(
    tmp_path: Path, events: list[dict[str, Any]], table: str, outcome: str
) -> None:
    source = _project(tmp_path, table)
    failure = _ran(_flow(_drawer("m"), File), tmp_path, source_path=source)
    assert (failure is None) is (outcome == "ended"), failure
    end = _one_firing(events)
    assert end["outcome"] == outcome
    assert end["stopReason"] == ("end_turn" if outcome == "ended" else "error")
    record = json.loads((tmp_path / "out" / "r" / "run.wf-run.json").read_text())
    if outcome != "ended":
        # The run's record says the firing as its event does.
        assert _said_by_the_record(tmp_path) == [_as_the_event_says(end)]
        assert "generated" not in end and "generated" not in record
        assert end.get("code") == ("out-of-memory" if "fail" in table else "failed")
        assert end["model"] == {"name": "m", "id": "m", "revision": None}
        assert end["host"] == "default" and end["reason"] in end["error"]
    else:
        # What it made, a picture's size in it, in the event and the record.
        (made,) = end["generated"]
        assert made["port"] == "Out" and made["width"] > 0 and made["height"] > 0
        assert record["generated"] == [{"instance": "a", "fire": 0, "outputs": [made]}]
    # Its progress passes as it came.
    assert any(e.get("type", "").startswith("agent.generation.") for e in events)


def test_a_nested_generation_is_in_the_record_by_its_path(tmp_path: Path) -> None:
    drawer = _drawer("m")

    @workflow(inputs={"In": str}, outputs={"Out": File})
    def child() -> None:
        a = drawer()
        connect("In", a.In)
        connect(a.Out, "Out")

    @workflow(inputs={"In": str}, outputs={"Out": File})
    def parent() -> None:
        c = child()
        connect("In", c.In)
        connect(c.Out, "Out")

    source = _project(tmp_path, '[models.m]\nengine = "fake"\n')
    assert _ran(parent, tmp_path, source_path=source) is None
    record = json.loads((tmp_path / "out" / "r" / "run.wf-run.json").read_text())
    (made,) = record["generated"]
    assert (made["instance"], made["fire"], made["outputs"][0]["port"]) == ("c/a", 0, "Out")


def test_a_generation_that_waited_for_room_ends_as_one_firing(
    tmp_path: Path, events: list[dict[str, Any]]
) -> None:
    """Two agents of two models that do not fit beside each other: the
    second one's load waits for the first one (``waiting``,
    passed as ``agent.generation.waiting``), and each firing ends once,
    ``ended``."""
    gate = tmp_path / "gate"
    gate.mkdir()
    source = _project(
        tmp_path,
        "[hosts.default]\nmemory_mb = 1000\n"
        f'[models.a]\nengine = "fake"\nweights_mb = 600\ngate = "{gate}"\ngated = "generate"\n'
        f'[models.b]\nengine = "fake"\nweights_mb = 600\ngate = "{gate}"\ngated = "generate"\n',
    )
    First, Second = _drawer("a"), _drawer("b")

    @workflow(inputs={"In": str}, outputs={"Out": File, "Other": File})
    def wf() -> None:
        a, b = First(), Second()
        connect("In", a.In)
        connect("In", b.In)
        connect(a.Out, "Out")
        connect(b.Out, "Other")

    def open_when_b_waits() -> None:
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            if any(e.get("type") == "agent.generation.waiting" for e in list(events)):
                break
            time.sleep(0.05)
        (gate / "generate.open").touch()

    opener = threading.Thread(target=open_when_b_waits, daemon=True)
    opener.start()
    failure = _ran(wf, tmp_path, source_path=source, max_workers=2)
    opener.join(timeout=60)
    assert failure is None, failure
    # Either load may come first: the other waits for its room.
    waited = [e for e in events if e.get("type") == "agent.generation.waiting"]
    assert waited and waited[0].get("instance") in ("a", "b"), waited
    other = "b" if waited[0]["instance"] == "a" else "a"
    assert [h["name"] for h in waited[0]["holders"]] == [other], waited
    assert _one_firing(events, "a")["outcome"] == "ended"
    assert _one_firing(events, "b")["outcome"] == "ended"


def test_a_generation_the_run_s_stop_cancelled_is_stopped_not_failed(
    tmp_path: Path, events: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    from wfpy import _stop_runtime

    gate = tmp_path / "gate"
    gate.mkdir()
    source = _project(
        tmp_path, f'[models.m]\nengine = "fake"\ngate = "{gate}"\ngated = "generate"\n'
    )
    made: list[Any] = []
    first_init = _stop_runtime.StopRequest.__init__

    def recorded(self: Any) -> None:
        first_init(self)
        made.append(self)

    monkeypatch.setattr(_stop_runtime.StopRequest, "__init__", recorded)

    def stop_when_it_generates() -> None:
        deadline = time.monotonic() + 60
        while not (gate / "generate.reached").exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        made[-1].request()  # what the Ctrl-C's handler does

    threading.Thread(target=stop_when_it_generates, daemon=True).start()
    failure = _ran(_flow(_drawer("m"), File), tmp_path, source_path=source)
    assert isinstance(failure, wfpy.RunStopped), repr(failure)
    end = _one_firing(events)
    assert end["outcome"] == "stopped" and end["stopReason"] == "cancelled"
    assert end["error"]
    assert _finished(events)["status"] == "stopped"
    assert _said_by_the_record(tmp_path) == [_as_the_event_says(end)]


# --- a stop at once -------------------------------------------------------------


def test_a_firing_a_stop_at_once_leaves_running_is_ended_once(
    tmp_path: Path, events: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    from wfpy import _stop_runtime

    held = tmp_path / "held"
    held.mkdir()
    stand_in = tmp_path / "claude.py"
    stand_in.write_text(
        "import json, sys, time\nfrom pathlib import Path\n"
        f"held = Path({str(held)!r})\n(held / 'started').write_text('1')\n"
        "while not (held / 'go').exists():\n    time.sleep(0.05)\n"
        "print(json.dumps({'content': json.dumps({'outputs': {'Out': 'late'}})}))\n"
    )
    made: list[Any] = []
    first_init = _stop_runtime.StopRequest.__init__

    def recorded(self: Any) -> None:
        first_init(self)
        made.append(self)

    monkeypatch.setattr(_stop_runtime.StopRequest, "__init__", recorded)

    def stop_twice() -> None:
        deadline = time.monotonic() + 60
        while not (held / "started").exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        made[-1].request()
        time.sleep(0.3)
        made[-1].request()

    @agent(prompt="x", transport="claude-cli")
    class A:
        class Ports:
            In = Port[str](direction="in")
            Out = Port[str](direction="out")

    threading.Thread(target=stop_twice, daemon=True).start()
    try:
        failure = _ran(
            _flow(A), tmp_path, agent_cli_claude_command=shlex.join([sys.executable, str(stand_in)])
        )
        assert isinstance(failure, wfpy.RunStopped) and failure.at_once, repr(failure)
        end = _one_firing(events)
        assert end["outcome"] == "stopped" and end["stopReason"] == "cancelled"
        assert _finished(events)["status"] == "stopped"
    finally:
        (held / "go").write_text("1")
    # The firing's own end, when its thread gets there, is not said again.
    time.sleep(1.0)
    assert len([e for e in events if e.get("type") == "agent.message.end"]) == 1


@pytest.mark.parametrize(
    "hold", ["before-its-end-is-settled", "at-its-events-end", "at-its-journal", "at-its-publish"]
)
def test_a_firing_at_a_stop_at_once_says_in_the_events_what_the_record_says(
    tmp_path: Path,
    events: list[dict[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
    hold: str,
) -> None:
    """An agent firing at a stop at once's look ends once in the events, as
    the record says it ended: its body returned and its end not yet settled
    (the look cuts it: ``stopped``), and its end settled and its own end
    still to come (``ended``, still closing in the record), held before its
    events' end, its journal line or its output's queueing. The events said
    ``ended`` before the end was settled, so a firing the look then cut was
    ``ended`` in the events and ``stopped`` in the record; and the stream's
    end said ``stopped`` of every firing whose own end had not come, a
    closing one included."""
    from wfpy import _journal_runtime, _stop_runtime, runner

    made: list[Any] = []
    first_init = _stop_runtime.StopRequest.__init__

    def recorded(self: Any) -> None:
        first_init(self)
        made.append(self)

    monkeypatch.setattr(_stop_runtime.StopRequest, "__init__", recorded)
    holding = threading.Event()
    release = threading.Event()

    def held() -> None:
        holding.set()
        release.wait(60)

    if hold == "before-its-end-is-settled":
        dispatch = runner._dispatch_step

        def returned_then_held(actor: Any, *args: Any) -> bool:
            fired: bool = dispatch(actor, *args)
            held()
            return fired

        monkeypatch.setattr(runner, "_dispatch_step", returned_then_held)
    elif hold == "at-its-events-end":
        end_events = runner._end_agent_events

        def held_before_the_end(actor: Any, said: Any) -> None:
            held()
            end_events(actor, said)

        monkeypatch.setattr(runner, "_end_agent_events", held_before_the_end)
    elif hold == "at-its-journal":
        record = _journal_runtime.Journal.record

        def journal_held(self: Any, plan: Any, actor: Any, *args: Any, **kwargs: Any) -> Any:
            held()
            return record(self, plan, actor, *args, **kwargs)

        monkeypatch.setattr(_journal_runtime.Journal, "record", journal_held)
    else:
        publish = runner.Queue.publish

        def publish_held(self: Any, value: Any) -> Any:
            if self.from_actor == "a":
                held()
            return publish(self, value)

        monkeypatch.setattr(runner.Queue, "publish", publish_held)

    def stop_twice() -> None:
        if holding.wait(60):
            made[-1].request()
            time.sleep(0.3)
            made[-1].request()

    @agent(prompt="x", transport="mock", mock_outputs={"Out": "said"})
    class A:
        class Ports:
            In = Port[str](direction="in")
            Out = Port[str](direction="out")

    threading.Thread(target=stop_twice, daemon=True).start()
    try:
        failure = _ran(_flow(A), tmp_path)
        assert isinstance(failure, wfpy.RunStopped) and failure.at_once, repr(failure)
        error = json.loads((tmp_path / "out" / "r" / "run.wf-run.json").read_text())["error"]
        if hold == "before-its-end-is-settled":
            (said,) = error["firingsLeftRunning"]
            assert said["outcome"] == "stopped", said
        else:
            assert error["firingsLeftRunning"] == [], error
            (said,) = error["firingsStillClosing"]
            assert said["outcome"] == "ended", said
        end = _one_firing(events)
        assert end["outcome"] == said["outcome"], (end, said)
        assert end.get("error") == said.get("error"), (end, said)
        assert _finished(events)["status"] == "stopped"
    finally:
        release.set()
    # The firing's own end, when its thread gets there, is not said again.
    time.sleep(1.0)
    assert len([e for e in events if e.get("type") == "agent.message.end"]) == 1


# --- the stream itself ------------------------------------------------------------


def test_the_stream_carries_them(tmp_path: Path) -> None:
    """`wfpy run`, its stream read over its socket as an IDE reads it."""
    held = tmp_path / "held"
    held.mkdir()
    stand_in = tmp_path / "claude.py"
    stand_in.write_text(
        "import json, time\nfrom pathlib import Path\n"
        f"held = Path({str(held)!r})\n"
        "while not (held / 'go').exists():\n    time.sleep(0.05)\n"
        "print(json.dumps({'content': json.dumps({'outputs': {'Out': 'said'}})}))\n"
    )
    flow = tmp_path / "flow.py"
    flow.write_text(
        "from wfpy import Port, agent, connect, workflow\n\n\n"
        '@agent(prompt="x", transport="claude-cli")\n'
        "class A:\n    class Ports:\n"
        '        In = Port[str](direction="in")\n'
        '        Out = Port[str](direction="out")\n\n\n'
        '@workflow(inputs={"In": str}, outputs={"Out": str})\n'
        "def flow():\n    a = A()\n"
        '    connect("In", a.In)\n    connect(a.Out, "Out")\n'
    )
    out = tmp_path / "out"
    env = {**os.environ, "PYTHONPATH": str(SRC)}
    proc = subprocess.Popen(
        [sys.executable, "-c", "from wfpy.cli import main; main()", "run", str(flow),
         "-i", "In=x", "--out-dir", str(out),
         "--agent-cli-claude-command", shlex.join([sys.executable, str(stand_in)])],
        cwd=tmp_path, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, text=True,
    )  # fmt: skip
    seen: list[dict[str, Any]] = []
    try:
        live = out / "run.wf-stream.live.json"
        deadline = time.monotonic() + 60
        while not live.exists():
            assert time.monotonic() < deadline and proc.poll() is None
            time.sleep(0.05)
        about = json.loads(live.read_text())
        with urllib.request.urlopen(
            f"{about['eventsUrl']}?token={about['token']}", timeout=30
        ) as body:
            (held / "go").write_text("1")
            for raw in body:
                line = raw.decode().strip()
                if line.startswith("data: "):
                    seen.append(json.loads(line[len("data: ") :]))
                    if seen[-1].get("type") == "run.finished":
                        break
        proc.communicate(timeout=60)
    finally:
        (held / "go").write_text("1")
        if proc.poll() is None:
            proc.kill()
            proc.wait()
    assert proc.returncode == 0
    end = _one_firing(seen)
    assert end["outcome"] == "ended" and end["stopReason"] == "end_turn"
    assert _finished(seen)["status"] == "done"


def test_an_acp_firing_of_several_turns_says_each_turn_s_start_and_one_end(
    tmp_path: Path, events: list[dict[str, Any]]
) -> None:
    """A reply the port's validator refuses is asked again in the same
    firing: each new turn's start is said (with ``turn``), so that a viewer
    shows its text from its start, and the firing's end once."""
    pytest.importorskip("acp")

    @agent(prompt="Answer.", transport="acp")
    class A:
        class Ports:
            In = Port[str](direction="in")
            Out = Port[File](direction="out", ext=".json", validate=["json.parse"])

    command = shlex.join([sys.executable, str(FAKE_ACP), str(tmp_path / "log.jsonl")])
    failure = _ran(_flow(A, File), tmp_path, agent_cli_acp_command=command)
    assert failure is not None
    said = [e for e in _ends(events) if e.get("instance") == "a"]
    prompts = [
        line for line in (tmp_path / "log.jsonl").read_text().splitlines() if '"prompt"' in line
    ]
    assert len(prompts) > 1, prompts
    assert [e["type"] for e in said] == ["agent.message.start"] * len(prompts) + [
        "agent.message.end"
    ], said
    assert [e.get("turn") for e in said[:-1]] == [None, *range(2, len(prompts) + 1)]
    assert said[-1]["outcome"] == "failed" and said[-1]["stopReason"] == "error"


def test_an_agent_of_a_nested_workflow_is_said_by_its_path(
    tmp_path: Path, events: list[dict[str, Any]]
) -> None:
    """A nested workflow's agents published nothing: their firings are said
    too, the instance their path (``i/a``)."""

    @agent(prompt="x", transport="mock")
    class A:
        class Ports:
            In = Port[str](direction="in")
            Out = Port[str](direction="out")

    inner = _flow(A)

    @workflow(inputs={"In": str}, outputs={"Out": str})
    def outer() -> None:
        i = inner()
        connect("In", i.In)
        connect(i.Out, "Out")

    assert _ran(outer, tmp_path) is None
    assert _one_firing(events, "i/a")["outcome"] == "ended"
    assert _finished(events)["status"] == "done"


@pytest.mark.parametrize("drain", [False, True])
def test_the_stream_sends_what_was_published_before_it_closed(drain: bool) -> None:
    """`run.finished` is published just before the stream is closed: an
    observer whose thread is still writing earlier events when it closes is
    sent every one, `run.finished` last (it read the flag and dropped the
    rest before). Forced: the observer reads nothing until the stream is
    closed, so its thread is blocked in a write the socket cannot take."""
    import socket

    stream = RunEventStream("r")
    port = stream.start()
    sock = socket.create_connection(("127.0.0.1", port), timeout=30)
    sock.sendall(f"GET /events?token={stream.token} HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n".encode())
    first = b""
    while b": connected" not in first:
        first += sock.recv(4096)
    many, filler = 1500, "x" * 8192
    for n in range(many):
        stream.publish({"type": "filler", "n": n, "text": filler})
    stream.publish({"type": "run.finished", "status": "done"})
    closed: list[float] = []

    def close() -> None:
        stream.stop(drain=drain)
        closed.append(time.monotonic())

    closer = threading.Thread(target=close)
    closer.start()
    if not drain:
        closer.join(30)
        assert closed, "stop() without drain waits for no observer"
    body = bytearray(first)
    while True:
        part = sock.recv(1 << 16)
        if not part:
            break
        body += part
        if b'"run.finished"' in body[-200_000:] and body.endswith(b"\n\n"):
            break
    closer.join(30)
    sock.close()
    events = [
        json.loads(line[len("data: ") :])
        for line in body.decode().split("\n")
        if line.startswith("data: ")
    ]
    assert [e["n"] for e in events[:-1]] == list(range(many))
    assert events[-1]["type"] == "run.finished"


_DRAINED_CHILD = """
import os, sys
from wfpy import _run_event_stream
from wfpy._run_event_stream import RunEventStream

_run_event_stream.DRAIN_S = 30.0  # the bound is not what is held here

stream = RunEventStream("r")
port = stream.start()
print(port, stream.token, flush=True)
sys.stdin.readline()  # the observer is connected
for n in range({many}):
    stream.publish({{"type": "filler", "n": n, "text": "x" * 8192}})
stream.publish({{"type": "run.finished", "status": "done"}})
stream.stop(drain=True)
os._exit(0)  # the process ends next, as `wfpy run` does: no thread of it runs on
"""


def test_an_observer_gets_run_finished_from_a_process_that_ends_next(tmp_path: Path) -> None:
    """`run.finished` is published, the stream stopped with ``drain`` and the
    process ends (`wfpy run`): what an observer's thread had not yet written
    died with the process, `run.finished` with it. More is published than
    the sockets' buffers hold, and the observer starts reading after the
    stop, so only a stop that waited for the observer to have been sent
    every event lets it read them all."""
    import socket

    many = 1500
    child = subprocess.Popen(
        [sys.executable, "-c", _DRAINED_CHILD.format(many=many)],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(SRC)},
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert child.stdout is not None and child.stdin is not None
        port, token = child.stdout.readline().split()
        sock = socket.create_connection(("127.0.0.1", int(port)), timeout=30)
        sock.sendall(f"GET /events?token={token} HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n".encode())
        body = bytearray()
        while b": connected" not in body:
            body += sock.recv(4096)
        child.stdin.write("go\n")
        child.stdin.flush()
        # The observer reads late: the child has published everything and
        # stopped the stream by then, its thread blocked in a write.
        time.sleep(1.0)
        while part := sock.recv(1 << 16):
            body += part
        sock.close()
        assert child.wait(30) == 0
    finally:
        if child.poll() is None:
            child.kill()
            child.wait()
    events = [
        json.loads(line[len("data: ") :])
        for line in body.decode().split("\n")
        if line.startswith("data: ")
    ]
    assert [e["n"] for e in events[:-1]] == list(range(many))
    assert events[-1]["type"] == "run.finished"


@pytest.mark.parametrize("end", ["stop-at-once", "not-started"])
def test_a_stop_waits_for_no_observer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, end: str
) -> None:
    """The run's end drains its stream (`stop(drain=True)`), but a stop at
    once has its deadline, and an interrupt before the run began is handled
    on the main thread, where nothing of a run waits: both stop the stream
    without waiting for an observer. Here one is connected that never reads
    (its queue is never taken from, as an observer's thread blocked in a
    write), and the drain's bound is made long."""
    from wfpy import _run_event_stream, _stop_runtime, runner

    monkeypatch.setattr(_run_event_stream, "DRAIN_S", 10.0)
    start, stop = RunEventStream.start, RunEventStream.stop
    unread: list[Any] = []
    took: list[float] = []

    def started(self: RunEventStream) -> int:
        port = start(self)
        unread.append(self._subscribe())
        return port

    def stopped(self: RunEventStream, drain: bool = False) -> None:
        began = time.monotonic()
        stop(self, drain)
        took.append(time.monotonic() - began)

    monkeypatch.setattr(RunEventStream, "start", started)
    monkeypatch.setattr(RunEventStream, "stop", stopped)

    @agent(prompt="x", transport="mock", mock_outputs={"Out": "said"})
    class A:
        class Ports:
            In = Port[str](direction="in")
            Out = Port[str](direction="out")

    if end == "not-started":

        def interrupted(*_args: Any) -> Any:
            raise KeyboardInterrupt

        monkeypatch.setattr(_stop_runtime, "run_off_the_main_thread", interrupted)
        assert isinstance(_ran(_flow(A), tmp_path), KeyboardInterrupt)
    else:
        made: list[Any] = []
        first_init = _stop_runtime.StopRequest.__init__

        def recorded(self: Any) -> None:
            first_init(self)
            made.append(self)

        monkeypatch.setattr(_stop_runtime.StopRequest, "__init__", recorded)
        holding, release = threading.Event(), threading.Event()
        dispatch = runner._dispatch_step

        def held(actor: Any, *args: Any) -> bool:
            fired: bool = dispatch(actor, *args)
            holding.set()
            release.wait(60)
            return fired

        monkeypatch.setattr(runner, "_dispatch_step", held)

        def stop_twice() -> None:
            if holding.wait(60):
                made[-1].request()
                time.sleep(0.3)
                made[-1].request()

        threading.Thread(target=stop_twice, daemon=True).start()
        try:
            failure = _ran(_flow(A), tmp_path)
            assert isinstance(failure, wfpy.RunStopped) and failure.at_once, repr(failure)
        finally:
            release.set()
    assert unread, "the stream was started"
    deadline = time.monotonic() + 15
    while not took and time.monotonic() < deadline:
        time.sleep(0.05)
    assert took and took[0] < 3.0, took
