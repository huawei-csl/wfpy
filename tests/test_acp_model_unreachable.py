"""An ACP agent whose model cannot be reached, and the environment an ACP
agent runs in.

Measured with OpenCode 2.4: a template with `transport="acp"` and no model
ran on the default model of the user's opencode.json, whose server was not
running. OpenCode retried for a minute and failed the prompt with
`ECONNREFUSED`. The log said "Error during stuck detection", the CLI
fallback called the same model, and the firing said only "OpenCode CLI
invocation failed: exit code 1": no model, no reason."""

from __future__ import annotations

import json
import logging
import shlex
import sys
import types
from pathlib import Path

import pytest

pytest.importorskip("acp")

from wfpy import _agent_cli_runtime as rt

FAKE_AGENT = Path(__file__).resolve().parent / "fake_acp_agent.py"
PORTS = {"Out": types.SimpleNamespace(port_type=str, ext="")}
UNREACHABLE = ("--model", "local/down", "--unreachable")


def _spec(model=None):
    return types.SimpleNamespace(
        prompt="Answer.", transport="opencode-acp", model=model, stateful=False,
        ask_user=False, cli_tools_mode="wfpy-none", provider=None, endpoint=None,
        timeout_ms=10000, claude_agent=None, skill=None, connector="", mode="", variant="",
    )


def _invoke(spec, plan_options):
    return rt._invoke_agent_opencode_acp(spec, "payload", False, effective_prompt="Answer.",
                                         plan_options=plan_options, output_ports=PORTS)


def _fire(tmp_path, *agent_args, model=None, options=None):
    """One firing over the fake connector, which counts as OpenCode (the one
    agent with a CLI to fall back on): its text, messages, error and meta."""
    log = tmp_path / "connector.jsonl"
    command = shlex.join([sys.executable, str(FAKE_AGENT), str(log), *agent_args])
    return _invoke(_spec(model), {"agent_cli_acp_command": command,
                                  "agent_cli_opencode_command": sys.executable,
                                  **(options or {})})


@pytest.fixture(autouse=True)
def no_opencode_config(monkeypatch):
    """A model in the OPENCODE_CONFIG_CONTENT of whoever runs the tests is
    not the agent's default."""
    monkeypatch.delenv("OPENCODE_CONFIG_CONTENT", raising=False)


@pytest.fixture
def cli_calls(monkeypatch):
    calls: list[object] = []

    def fake_cli(spec, *args, **kwargs):
        calls.append(spec.model)
        error = RuntimeError("OpenCode CLI invocation failed: exit code 1")
        return "", [], error, {"transport": "opencode-cli"}

    monkeypatch.setattr(rt, "_invoke_agent_opencode_cli", fake_cli)
    return calls


class TestAModelThatCannotBeReached:
    def test_the_firing_names_the_model_and_the_reason(self, tmp_path, cli_calls):
        _, _, error, meta = _fire(tmp_path, *UNREACHABLE)
        assert "got no answer from its model local/down" in str(error)
        assert "ECONNREFUSED: Unable to connect" in str(error)
        assert meta["acpSessionModel"] == "local/down"

    def test_without_a_model_named_it_says_the_default_ran(self, tmp_path, cli_calls):
        _, _, error, _ = _fire(tmp_path, *UNREACHABLE)
        assert "names no model, so it ran on the default model" in str(error)
        # No connector is named: one with a model has to be (`wfpy run`
        # applies a connector's `model` only to a connector named).
        assert "run it on a connector that names one" in str(error)

    def test_a_connector_named_is_where_its_model_goes(self, tmp_path, cli_calls, monkeypatch):
        from wfpy import connectors as C

        monkeypatch.setattr(C, "user_file", lambda: tmp_path / "none.toml")
        monkeypatch.setattr(C, "workspace_file", lambda root: tmp_path / "none.toml")
        _, _, error, _ = _fire(tmp_path, *UNREACHABLE, options={"acp_connector": "opencode"})
        assert "on its connector 'opencode' (`model` in connectors.toml)" in str(error)

    def test_a_model_named_is_not_called_a_default(self, tmp_path, cli_calls):
        _, _, error, _ = _fire(tmp_path, *UNREACHABLE, model="local/down")
        assert "local/down" in str(error) and "default" not in str(error)

    def test_a_model_from_opencode_config_content_is_named_as_such(
        self, tmp_path, cli_calls, monkeypatch
    ):
        monkeypatch.setenv("OPENCODE_CONFIG_CONTENT", '{"model": "local/down"}')
        _, _, error, _ = _fire(tmp_path, *UNREACHABLE)
        assert "the OPENCODE_CONFIG_CONTENT of its environment names local/down" in str(error)
        assert "default model" not in str(error)

    def test_the_cli_is_not_tried_on_the_same_model(self, tmp_path, cli_calls):
        _fire(tmp_path, *UNREACHABLE)
        assert cli_calls == []

    def test_observers_see_the_turn_end(self, tmp_path, cli_calls):
        events: list[dict] = []
        _fire(tmp_path, *UNREACHABLE, options={"_wf_event_publish": events.append})
        turn = [(e["type"], e.get("stopReason")) for e in events
                if e["type"] in ("agent.message.start", "agent.message.end")]
        assert turn == [("agent.message.start", None), ("agent.message.end", "error")]

    def test_the_retries_are_logged_as_they_happen(self, tmp_path, cli_calls, caplog):
        with caplog.at_level(logging.INFO, logger="wfpy.acp_client"):
            _fire(tmp_path, *UNREACHABLE)
        retries = [r for r in caplog.records if "retries its model request" in r.getMessage()]
        assert [r.levelno for r in retries] == [logging.WARNING]
        assert "(attempt 2): ECONNREFUSED" in retries[0].getMessage()
        assert "The ACP turn failed" in caplog.text
        assert "Error during stuck detection" not in caplog.text
        assert "Prompt completed successfully" not in caplog.text


class TestAnotherAcpFailure:
    def test_a_failed_fallback_still_says_what_acp_failed_with(
        self, monkeypatch, tmp_path, cli_calls
    ):
        import wfpy.acp_client as acp_client

        async def failing_invoke(**kwargs):
            raise RuntimeError("Invalid params: boom")

        monkeypatch.setattr(acp_client, "invoke_opencode_acp", failing_invoke)
        _, _, error, meta = _invoke(_spec(), {})
        assert cli_calls == [None]
        assert "Invalid params: boom" in str(error) and "exit code 1" in str(error)
        assert meta["acpError"] == "Invalid params: boom" and meta["acpFallbackToCli"] is True


class TestTheFallbackKeepsTheAcpRecord:
    def test_the_model_and_the_cli_error_are_kept(self, monkeypatch, tmp_path, cli_calls):
        import wfpy.acp_client as acp_client

        async def failing_invoke(**kwargs):
            raise acp_client.ACPTurnError("Invalid params: boom", model="m/x")

        monkeypatch.setattr(acp_client, "invoke_opencode_acp", failing_invoke)
        _, _, error, meta = _invoke(_spec(), {})
        assert meta["acpSessionModel"] == "m/x" and meta["transport"] == "opencode-cli"
        assert "exit code 1" in str(error.__cause__)


class TestTheRetryLog:
    def _logged(self, caplog, *metas):
        from wfpy.acp_client import SimpleClient

        client = SimpleClient()
        with caplog.at_level(logging.INFO, logger="wfpy.acp_client"):
            for meta in metas:
                client._log_retry(types.SimpleNamespace(field_meta=meta))
        return [r.levelno for r in caplog.records if "retries its model" in r.getMessage()]

    def test_a_retry_without_an_error_is_not_logged(self, caplog):
        quiet = [{"opencode/retry": {"attempt": 2, "error": None}}, {"opencode/retry": None}, None]
        assert self._logged(caplog, *quiet) == []

    def test_the_same_error_again_is_info(self, caplog):
        first = {"opencode/retry": {"attempt": 2, "error": {"message": "boom"}}}
        again = {"opencode/retry": {"attempt": 3, "error": {"message": "boom"}}}
        assert self._logged(caplog, first, again) == [logging.WARNING, logging.INFO]


class TestTheEnvironmentOfAnAcpAgent:
    """The ACP SDK keeps six variables of a process's environment when it is
    handed only the extra ones: a provider's key in the environment never
    reached the agent, nor XDG_CONFIG_HOME, the folder of its configuration."""

    def _out(self, tmp_path, **kw):
        text, _, error, _ = _fire(tmp_path, "--echo-env", "WFPY_TEST_ACP_VAR", **kw)
        assert error is None
        return json.loads(text)["outputs"]["Out"]

    def test_the_agent_sees_the_run_s_environment(self, monkeypatch, tmp_path):
        monkeypatch.setenv("WFPY_TEST_ACP_VAR", "from the run")
        assert self._out(tmp_path) == "from the run"

    def test_the_workflow_s_config_env_comes_on_top(self, monkeypatch, tmp_path):
        monkeypatch.setenv("WFPY_TEST_ACP_VAR", "from the run")
        wf_env = {"WFPY_TEST_ACP_VAR": "from the workflow"}
        assert self._out(tmp_path, options={"_wf_env": wf_env}) == "from the workflow"
