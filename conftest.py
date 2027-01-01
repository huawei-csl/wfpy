"""Shared pytest fixtures for wfpy's tests and those of its diffusers engine.

Factory fixtures that reduce boilerplate when constructing runtime objects
like RuntimeActor, FifoPlan, TaskMeta, AgentSpec, and PortDescriptor.
"""

from __future__ import annotations

import os
import shutil
import tempfile
from collections import Counter
from concurrent.futures import Future
from pathlib import Path
from typing import Any, Iterator

import pytest

import engine_package
import slow_tests
from wfpy.core import AgentSpec, TaskMeta
from wfpy.runner import FifoPlan, RuntimeActor
from wfpy.types import PortDescriptor


def pytest_configure(config: pytest.Config) -> None:
    """The diffusers engine is a package of its own: this tree's is on the
    path, before any that is installed."""
    folder = tempfile.mkdtemp(prefix="wfpy-tests-")
    config.add_cleanup(lambda: shutil.rmtree(folder, ignore_errors=True))
    engine_package.put_on_the_path(Path(folder))


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--part",
        default="1/1",
        metavar="N/ALL",
        help="of the tests asked for, every ALL-th from the Nth: the slow tests in ALL jobs",
    )


def pytest_collectstart(collector: pytest.Collector) -> None:
    """The tests of a file that `slow_tests.SLOW` names are ``slow``."""
    if isinstance(collector, pytest.Module) and collector.path in slow_tests.FILES:
        collector.add_marker("slow")


@pytest.hookimpl(trylast=True)  # after ``-m`` and ``-k`` have left theirs out
def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    part, parts = map(int, config.getoption("part").split("/"))
    if not 1 <= part <= parts:
        raise pytest.UsageError(f"--part {part}/{parts}: there is no such part")
    if parts > 1:
        of_others = [item for at, item in enumerate(items) if at % parts != part - 1]
        config.hook.pytest_deselected(items=of_others)
        items[:] = items[part - 1 :: parts]


def pytest_terminal_summary(terminalreporter: Any, config: pytest.Config) -> None:
    """With ``--durations N``, the N files that took longest as well: of a
    quick job that is over its time, the new one goes into `slow_tests.SLOW`."""
    if not (most := config.getoption("durations")):
        return
    took: Counter[str] = Counter()
    for reports in terminalreporter.stats.values():
        for report in reports:
            if isinstance(report, pytest.TestReport):
                took[report.nodeid.split("::")[0]] += report.duration
    terminalreporter.section(f"slowest {most} files")
    for file, seconds in took.most_common(most):
        terminalreporter.write_line(f"{seconds:7.1f}s {file}")


# ── PortDescriptor factory ──────────────────────────────────────────────


@pytest.fixture
def make_port() -> ...:
    """Factory for PortDescriptor with sensible defaults.

    Usage::

        pd = make_port("Out", str, direction="out")
    """

    def _factory(
        name: str,
        port_type: Any = str,
        direction: str = "out",
        ext: str = "",
        validate: list[str] | None = None,
    ) -> PortDescriptor:
        return PortDescriptor(
            name=name,
            port_type=port_type,
            direction=direction,
            ext=ext,
            validate=validate or [],
        )

    return _factory


# ── AgentSpec factory ───────────────────────────────────────────────────


@pytest.fixture
def make_agent_spec() -> ...:
    """Factory for AgentSpec with test-friendly defaults.

    Defaults ``use_skill=False`` so tests don't need a skill directory.

    Usage::

        spec = make_agent_spec(prompt="do stuff", model="gpt-4")
        spec = make_agent_spec()  # prompt="test", model="test-model"
    """

    def _factory(
        prompt: str = "test",
        model: str = "test-model",
        use_skill: bool = False,
        **kwargs: Any,
    ) -> AgentSpec:
        return AgentSpec(prompt=prompt, model=model, use_skill=use_skill, **kwargs)

    return _factory


# ── TaskMeta factory ───────────────────────────────────────────────────


@pytest.fixture
def make_task_meta() -> ...:
    """Factory for TaskMeta with empty defaults.

    Usage::

        meta = make_task_meta(name="MyTask", kind="internal")
        meta = make_task_meta(
            output_ports={"out": make_port("out", str, "out")},
            agent_spec=spec,
        )
    """

    def _factory(
        name: str = "Task",
        kind: str = "internal",
        cls: type = object,
        ports: dict[str, PortDescriptor] | None = None,
        input_ports: dict[str, PortDescriptor] | None = None,
        output_ports: dict[str, PortDescriptor] | None = None,
        actions: list[Any] | None = None,
        parameters: dict[str, Any] | None = None,
        state_fields: dict[str, Any] | None = None,
        agent_spec: AgentSpec | None = None,
        tool_spec: Any | None = None,
        **kwargs: Any,
    ) -> TaskMeta:
        meta = TaskMeta(
            cls=cls,
            name=name,
            kind=kind,
            ports=ports or {},
            input_ports=input_ports or {},
            output_ports=output_ports or {},
            actions=actions or [],
            parameters=parameters or {},
            state_fields=state_fields or {},
        )
        if agent_spec is not None:
            meta.agent_spec = agent_spec
        if tool_spec is not None:
            meta.tool_spec = tool_spec
        return meta

    return _factory


# ── RuntimeActor factory ───────────────────────────────────────────────


@pytest.fixture
def make_actor(make_task_meta: Any) -> ...:
    """Factory for RuntimeActor with minimal TaskMeta.

    Usage::

        actor = make_actor("myactor", kind="internal")
        actor = make_actor("agent1", kind="agent", meta=custom_meta)
    """

    def _factory(
        name: str = "actor",
        kind: str = "internal",
        instance: Any | None = None,
        meta: TaskMeta | None = None,
        **meta_kwargs: Any,
    ) -> RuntimeActor:
        if meta is None:
            meta = make_task_meta(name=name, kind=kind, **meta_kwargs)
        if instance is None:
            instance = object()
        return RuntimeActor(name=name, kind=kind, instance=instance, meta=meta)

    return _factory


@pytest.fixture
def running_firing() -> ...:
    """A firing of an actor put in flight in a plan, as its scheduler does.

    Usage::

        firing = running_firing(plan, make_actor("a"))
        firing.set_result(True)  # it ended
    """

    def _start(plan: Any, actor: RuntimeActor) -> Future[Any]:
        firing: Future[Any] = Future()
        plan.in_flight[firing] = (actor, actor.fire_count)
        assert firing.set_running_or_notify_cancel()
        return firing

    return _start


# ── Agent actor factory (convenience) ──────────────────────────────────


@pytest.fixture
def make_agent_actor(make_task_meta: Any, make_agent_spec: Any) -> ...:
    """Factory for agent RuntimeActors with AgentSpec.

    Usage::

        actor = make_agent_actor("agent1")
        actor = make_agent_actor("agent1", stateful=True, chat_history=[...])
    """

    def _factory(
        name: str = "agent1",
        prompt: str = "test",
        model: str = "gpt-4",
        stateful: bool = False,
        context_budget: int = 50,
        chat_history: list[dict[str, str]] | None = None,
        agent_spec: AgentSpec | None = None,
        output_ports: dict[str, PortDescriptor] | None = None,
        input_ports: dict[str, PortDescriptor] | None = None,
        parameters: dict[str, Any] | None = None,
        **spec_kwargs: Any,
    ) -> RuntimeActor:
        if agent_spec is None:
            agent_spec = make_agent_spec(
                prompt=prompt,
                model=model,
                stateful=stateful,
                context_budget=context_budget,
                **spec_kwargs,
            )
        meta = make_task_meta(
            name=name,
            kind="agent",
            agent_spec=agent_spec,
            output_ports=output_ports or {},
            input_ports=input_ports or {},
            parameters=parameters or {},
        )
        actor = RuntimeActor(
            name=name,
            kind="agent",
            instance=object(),
            meta=meta,
        )
        if chat_history is not None:
            actor.chat_history = chat_history
        return actor

    return _factory


# ── FifoPlan factory ───────────────────────────────────────────────────


@pytest.fixture
def make_plan() -> ...:
    """Factory for FifoPlan with optional field overrides.

    Usage::

        plan = make_plan(name="wf")
        plan = make_plan(source_path="/tmp/wf.py", options={"debug": True})
    """

    def _factory(
        name: str = "test",
        source_path: str = "",
        work_dir: str = "",
        options: dict[str, Any] | None = None,
        env: dict[str, str] | None = None,
        search_paths: list[str] | None = None,
        **kwargs: Any,
    ) -> FifoPlan:
        plan = FifoPlan(name=name)
        if source_path:
            plan.source_path = source_path
        if work_dir:
            plan.work_dir = work_dir
        if options is not None:
            plan.options = options
        if env is not None:
            plan.env = env
        if search_paths is not None:
            plan.search_paths = search_paths
        for key, value in kwargs.items():
            setattr(plan, key, value)
        return plan

    return _factory


# ── Environment cleanup fixtures ────────────────────────────────────────


_AGENT_ENV_VARS = [
    "WF_AGENT_DEBUG",
    "WF_AGENT_PROVIDER",
    "WF_AGENT_TOKEN",
    "WF_AGENT_ENDPOINT",
    "WF_AGENT_MODEL",
    "WF_SKILLS_ROOT",
    "WF_CLAUDE_AGENTS_ROOT",
    "OPENAI_API_KEY",
    "AGENT_API_KEY",
    "ANTHROPIC_API_KEY",
]

_VALIDATOR_ENV_VARS = [
    "WF_PORT_VALIDATION_MODE",
    "WF_VALIDATOR_REGISTRY_PATH",
    "WF_VALIDATOR_MCP_BRIDGE_CMD",
    "WF_VALIDATOR_MCP_BRIDGE_ARGS",
    "WF_VALIDATOR_MCP_ALLOWLIST",
]


@pytest.fixture(autouse=True)
def clean_agent_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Clear all agent-related environment variables."""
    for var in _AGENT_ENV_VARS:
        monkeypatch.delenv(var, raising=False)


@pytest.fixture(autouse=True)
def no_turn_left_on_the_terminal() -> Iterator[None]:
    """The writers of the terminal's one line are the process's: one that a
    test leaves in its middle holds no turn of the next test's, by whichever
    clock it was, and no line it left open is the next test's."""
    yield
    from wfpy import _stdio_runtime

    _stdio_runtime._saying.clear()
    _stdio_runtime._status_owner = _stdio_runtime._status_on = None
    _stdio_runtime._line_open = False


@pytest.fixture(autouse=True)
def every_field_of_a_failure_is_in_its_line(monkeypatch: pytest.MonkeyPatch) -> None:
    """What a failed generation says in fields, its line says in the same
    words, a masked secret included (`wfpy._failure_fields`): held here for
    each failure that any test drives in this process."""
    from wfpy._agent_text import visible
    from wfpy._failure_fields import FailedGeneration

    real = FailedGeneration.fields

    def fields(self: Any) -> dict[str, Any]:
        said = real(self)
        line = " ".join(visible(self.line()).split())
        for name in ("reason", "fix", "detail"):
            for each in str(said.get(name) or "").splitlines():
                # A text that was cut has its cut at another place in the line.
                assert "[cut]" in each or " ".join(each.split()) in line, (name, each, line)
        return said

    monkeypatch.setattr(FailedGeneration, "fields", fields)


#: What says where a home, its caches and its settings are, for wfpy and for the
#: libraries of a model host, as whoever runs the tests has it.
_PERSONS = {
    name: os.environ.get(name)
    for name in (
        *("HOME", "XDG_CACHE_HOME", "XDG_CONFIG_HOME"),
        *("HF_HOME", "HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "WFPY_MODEL_CACHE"),
    )
}


@pytest.fixture(scope="session", autouse=True)
def nothing_in_the_persons_home(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]:
    """The home of whoever runs the tests is theirs: wfpy keeps what it fetched
    in its ``.cache``, a host's hub the models it downloaded, and an agent that
    names no connector takes the `[connectors.opencode]` of its ``.config``. A
    session's tests, and the processes they start, have a home of their own, for
    a fixture of a whole module too, and no cache the tester's variables name; a
    test that sets one of these has the folder it says. A test does not have to
    say it, since one that goes wrong writes where it never meant to: a model
    was downloaded into a tester's cache by a test of a download that is
    refused, with a wfpy that did not refuse it. Held by
    ``tests/test_the_persons_home.py``."""
    home = tmp_path_factory.mktemp("home")
    own = {"HOME": home, "XDG_CACHE_HOME": home / ".cache", "XDG_CONFIG_HOME": home / ".config"}
    with pytest.MonkeyPatch.context() as session:
        for name in _PERSONS:
            if name in own:
                session.setenv(name, str(own[name]))
            else:
                session.delenv(name, raising=False)
        yield home


@pytest.fixture(scope="module")
def in_the_persons_home(nothing_in_the_persons_home: Path) -> Iterator[None]:
    """For tests that drive a real agent, which is logged in in the home of
    whoever runs them (`tests/test_acp_simple.py`). wfpy's own connectors file
    of that home is still not read."""
    from wfpy import connectors

    file = nothing_in_the_persons_home / ".config" / "wfpy" / "connectors.toml"
    with pytest.MonkeyPatch.context() as module:
        for name, value in _PERSONS.items():
            if value is None:
                module.delenv(name, raising=False)
            else:
                module.setenv(name, value)
        module.setattr(connectors, "user_file", lambda: file)
        yield


@pytest.fixture
def clean_validator_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Clear all validator-related environment variables."""
    for var in _VALIDATOR_ENV_VARS:
        monkeypatch.delenv(var, raising=False)


# ── Mock agent invocation ──────────────────────────────────────────────


@pytest.fixture
def mock_invoke_agent(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Patch ``_invoke_agent`` with a fake that captures the payload.

    Returns a dict with a ``"payload"`` key that is populated when the
    mock is called.  The mock returns a successful 4-tuple by default.

    Usage::

        captured = mock_invoke_agent
        _step_agent(actor, tmp_path, plan, verbose=False)
        assert captured["payload"]["instance"] == "agent1"
    """
    captured: dict[str, Any] = {"payload": None, "calls": 0, "request": None}

    def fake_invoke(
        agent_spec: Any, payload_text: str, verbose: bool, **kwargs: Any
    ) -> tuple[str, list[dict[str, str]], None, dict[str, Any]]:
        import json

        captured["payload"] = json.loads(payload_text)
        captured["request"] = kwargs
        captured["calls"] += 1
        return "ok", [{"role": "assistant", "content": "ok"}], None, {}

    monkeypatch.setattr("wfpy.runner._invoke_agent", fake_invoke)
    return captured
