"""Two runs at once in one process share nothing: each firing finds its own
run's folder (``wfpy.run_out_dir()``, a tool's own ``WF_RUN_OUT_DIR``,
wfpy's own staging of an agent's files), and two workflows built at once
each keep their own connections."""

from __future__ import annotations

import os
import sys
import threading
from pathlib import Path
from typing import Any

import pytest

from wfpy import File, Port, action, connect, run, task, tool, workflow

_BOUND_S = 30


def _in_thread(target: Any, *args: Any, **kwargs: Any) -> tuple[threading.Thread, dict[str, Any]]:
    """``target(*args, **kwargs)`` on a thread of its own; what it returned
    or raised in the dict."""
    result: dict[str, Any] = {}

    def body() -> None:
        try:
            result["value"] = target(*args, **kwargs)
        except BaseException as exc:  # noqa: BLE001 - the test reads it
            result["error"] = exc

    thread = threading.Thread(target=body, daemon=True)
    thread.start()
    return thread, result


def test_each_runs_task_finds_its_own_folder(tmp_path: Path) -> None:
    from wfpy import run_out_dir

    a_firing, b_seen = threading.Event(), threading.Event()
    seen: dict[str, Path] = {}

    @task
    class Where:
        class Ports:
            In = Port[str](direction="in")
            Out = Port[str](direction="out")

        @action(consumes={"In": 1}, produces={"Out": 1})
        def go(self, who: str) -> str:
            if who == "a":
                a_firing.set()
                assert b_seen.wait(_BOUND_S)
            seen[who] = run_out_dir()
            if who == "b":
                b_seen.set()
            return who

    @workflow(inputs={"In": str}, outputs={"Out": str})
    def wf() -> None:
        where = Where()
        connect("In", where.In)
        connect(where.Out, "Out")

    out = tmp_path / "out"
    first, result = _in_thread(run, wf, {"In": "a"}, out_dir=out, run_id="a")
    assert a_firing.wait(_BOUND_S)
    run(wf, {"In": "b"}, out_dir=out, run_id="b")
    first.join(_BOUND_S)
    assert "error" not in result, result
    assert seen == {"a": out / "a", "b": out / "b"}


def test_a_nested_workflows_task_and_a_resumed_runs_find_their_runs_folder(
    tmp_path: Path,
) -> None:
    from wfpy import run_out_dir

    broken = {"on": True}
    seen: list[Path] = []

    @task
    class Where:
        class Ports:
            In = Port[str](direction="in")
            Out = Port[str](direction="out")

        @action(consumes={"In": 1}, produces={"Out": 1})
        def go(self, value: str) -> str:
            seen.append(run_out_dir())
            if broken["on"]:
                raise RuntimeError("broken")
            return value

    @workflow(inputs={"In": str}, outputs={"Out": str})
    def inner() -> None:
        where = Where()
        connect("In", where.In)
        connect(where.Out, "Out")

    @workflow(inputs={"In": str}, outputs={"Out": str})
    def outer() -> None:
        child = inner()
        connect("In", child.In)
        connect(child.Out, "Out")

    out = tmp_path / "out"
    with pytest.raises(RuntimeError, match="broken"):
        run(outer, {"In": "x"}, out_dir=out, run_id="first")
    broken["on"] = False
    assert run(outer, out_dir=out, run_id="again", resume_from=out / "first") == {"Out": ["x"]}
    assert seen == [out / "first", out / "again"]


def test_outside_a_firing_run_out_dir_is_refused() -> None:
    from wfpy import run_out_dir

    with pytest.raises(RuntimeError, match="a firing of a run"):
        run_out_dir()


_WRITES_ITS_VARIABLE = (
    "import os, sys; open(sys.argv[1], 'w').write(os.environ.get('WF_RUN_OUT_DIR', ''))"
)


def test_a_tools_process_gets_its_own_runs_folder(tmp_path: Path) -> None:
    """Run a's tool starts while run b, started later, is in flight: the
    process's variable names b's folder, the tool's own environment a's."""
    a_gated, b_started, a_done = threading.Event(), threading.Event(), threading.Event()

    @task
    class Gate:
        class Ports:
            In = Port[str](direction="in")
            Out = Port[str](direction="out")

        @action(consumes={"In": 1}, produces={"Out": 1})
        def go(self, who: str) -> str:
            if who == "a":
                a_gated.set()
                assert b_started.wait(_BOUND_S)
            else:
                b_started.set()
                assert a_done.wait(_BOUND_S)
            return who

    @tool(cmd=sys.executable, args=["-c", _WRITES_ITS_VARIABLE, "{out.Out}"])
    class Says:
        class Ports:
            In = Port[str](direction="in")
            Out = Port[File](direction="out", ext=".txt")

    @workflow(inputs={"In": str}, outputs={"Out": File(ext=".txt")})
    def wf() -> None:
        gate, says = Gate(), Says()
        connect("In", gate.In)
        connect(gate.Out, says.In)
        connect(says.Out, "Out")

    out = tmp_path / "out"
    first, a = _in_thread(run, wf, {"In": "a"}, out_dir=out, run_id="a")
    assert a_gated.wait(_BOUND_S)
    second, b = _in_thread(run, wf, {"In": "b"}, out_dir=out, run_id="b")
    first.join(_BOUND_S)
    a_done.set()
    second.join(_BOUND_S)
    assert "error" not in a and "error" not in b, (a, b)
    said = {who: Path(r["value"]["Out"][0]).read_text() for who, r in (("a", a), ("b", b))}
    assert said == {"a": str(out / "a"), "b": str(out / "b")}


def test_the_processs_variable_names_the_last_run_in_flight_and_none_after(
    tmp_path: Path, monkeypatch
) -> None:
    """The process's ``WF_RUN_OUT_DIR``, for the code that reads it: the run
    in flight started last; once the runs end, what it named before them.
    Run a ends first, b after."""
    monkeypatch.delenv("WF_RUN_OUT_DIR", raising=False)
    a_firing, b_firing, a_ended = threading.Event(), threading.Event(), threading.Event()
    seen: dict[str, str] = {}

    @task
    class Where:
        class Ports:
            In = Port[str](direction="in")
            Out = Port[str](direction="out")

        @action(consumes={"In": 1}, produces={"Out": 1})
        def go(self, who: str) -> str:
            if who == "a":
                a_firing.set()
                assert b_firing.wait(_BOUND_S)
                seen["a"] = os.environ["WF_RUN_OUT_DIR"]
            else:
                b_firing.set()
                assert a_ended.wait(_BOUND_S)
                seen["b"] = os.environ["WF_RUN_OUT_DIR"]
            return who

    @workflow(inputs={"In": str}, outputs={"Out": str})
    def wf() -> None:
        where = Where()
        connect("In", where.In)
        connect(where.Out, "Out")

    out = tmp_path / "out"
    first, a = _in_thread(run, wf, {"In": "a"}, out_dir=out, run_id="a")
    assert a_firing.wait(_BOUND_S)
    second, b = _in_thread(run, wf, {"In": "b"}, out_dir=out, run_id="b")
    first.join(_BOUND_S)
    a_ended.set()
    second.join(_BOUND_S)
    assert "error" not in a and "error" not in b, (a, b)
    assert seen == {"a": str(out / "b"), "b": str(out / "b")}
    assert "WF_RUN_OUT_DIR" not in os.environ


def test_wfpy_stages_an_agents_files_in_the_firings_run(tmp_path: Path, monkeypatch) -> None:
    from wfpy import _run_folder
    from wfpy._agent_cli_runtime import _resolve_opencode_prompt_stage_dir
    from wfpy._agent_staging_runtime import _resolve_cli_staged_dir

    monkeypatch.setenv("WF_RUN_OUT_DIR", str(tmp_path / "the-other-run"))
    with _run_folder.firing(str(tmp_path / "this-run")):
        staged = _resolve_cli_staged_dir("codex-cli", "writer", tmp_path / "work")
        prompts = _resolve_opencode_prompt_stage_dir({})
        env = _run_folder.environ()
    assert staged == tmp_path / "this-run" / "work" / staged.parent.name / "writer"
    assert prompts == str(tmp_path / "this-run" / "work" / "_opencode_prompts")
    assert env["WF_RUN_OUT_DIR"] == str(tmp_path / "this-run")
    assert os.environ["WF_RUN_OUT_DIR"] == str(tmp_path / "the-other-run")


def test_two_workflows_built_at_once_keep_their_connections(tmp_path: Path) -> None:
    """A workflow's builder runs in ``run()``, on the caller's thread: two
    built at once on two threads each connect into their own graph."""
    a_building, b_building, a_connected = threading.Event(), threading.Event(), threading.Event()

    @task
    class Echo:
        class Ports:
            In = Port[str](direction="in")
            Out = Port[str](direction="out")

        @action(consumes={"In": 1}, produces={"Out": 1})
        def go(self, value: str) -> str:
            return value

    @workflow(inputs={"In": str}, outputs={"Out": str})
    def first() -> None:
        echo = Echo()
        a_building.set()
        assert b_building.wait(_BOUND_S)  # the other builder is in its graph
        connect("In", echo.In)
        connect(echo.Out, "Out")
        a_connected.set()

    @workflow(inputs={"In": str}, outputs={"Out": str})
    def second() -> None:
        echo = Echo()
        b_building.set()
        assert a_connected.wait(_BOUND_S)
        connect("In", echo.In)
        connect(echo.Out, "Out")

    out = tmp_path / "out"
    one, a = _in_thread(run, first, {"In": "a"}, out_dir=out, run_id="a")
    assert a_building.wait(_BOUND_S)
    two, b = _in_thread(run, second, {"In": "b"}, out_dir=out, run_id="b")
    one.join(_BOUND_S)
    two.join(_BOUND_S)
    assert a == {"value": {"Out": ["a"]}} and b == {"value": {"Out": ["b"]}}, (a, b)
