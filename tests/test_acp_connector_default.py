"""An ACP agent that names no connector, in a run that names none.

A connector's settings, its `model` above all, applied only to a connector
named: on the agent (`connector=`) or on the run (`--acp-connector`). The IDE
names `opencode` by default and plain `wfpy run` named none, so an agent with
no model ran on the `model` of `[connectors.opencode]` from the IDE and on the
default model of OpenCode's own configuration from a terminal.

Now a run that names none applies `[connectors.opencode]` when a connectors
file declares it, through the resolution a run that names `opencode` goes
through. With no file, or no such table in it, nothing changes.
"""

from __future__ import annotations

import os
import re
import shlex
import subprocess
import sys
import textwrap
import types
from pathlib import Path

import pytest

from wfpy import _agent_cli_runtime as rt
from wfpy import connectors as C

TESTS = Path(__file__).resolve().parent
FAKE_AGENT = TESTS / "fake_acp_agent.py"
SRC = TESTS.parent / "src"


def spec(**kw):
    base = dict(prompt="p", transport="acp", model=None, stateful=False, ask_user=False,
                cli_tools_mode="wfpy-none", connector="", mode="", provider=None,
                endpoint=None, timeout_ms=10000, claude_agent=None, skill=None, variant="")
    base.update(kw)
    return types.SimpleNamespace(**base)


@pytest.fixture
def files(monkeypatch, tmp_path):
    """The two connectors files, both missing until a test writes them."""
    user = tmp_path / "user.toml"
    workspace = tmp_path / "workspace.toml"
    monkeypatch.setattr(C.shutil, "which", lambda cmd: f"/bin/{cmd}")
    monkeypatch.setattr(C, "user_file", lambda: user)
    monkeypatch.setattr(C, "workspace_file", lambda root: workspace if root else None)
    return types.SimpleNamespace(user=user, workspace=workspace)


SECTION = '[connectors.opencode]\ncommand = "oc-x acp"\nmodel = "m/x"\n'


class TestTheDefault:
    def test_no_file_names_none(self, files):
        assert C.run_default(None) is None

    def test_a_file_without_the_table_names_none(self, files):
        files.user.write_text('[connectors.claude]\nmodel = "sonnet"\n')
        assert C.run_default(None) is None

    def test_the_table_in_the_user_file_names_opencode(self, files):
        files.user.write_text(SECTION)
        assert C.run_default(None) == "opencode"

    def test_the_table_in_the_workspace_file_names_opencode(self, files, tmp_path):
        files.workspace.write_text(SECTION)
        (tmp_path / "pyproject.toml").write_text("")
        assert C.run_default(tmp_path / "flow.py") == "opencode"
        # The workspace file is read for a run in the project, not for one outside it.
        assert C.run_default(None) is None


class TestWhichConnectorTheAgentSpawns:
    def test_no_file_spawns_opencode_with_its_own_configuration(self, files):
        assert rt._acp_connector(spec(), {}) is None
        assert rt._acp_agent_argv({}, spec()) == ["opencode", "acp"]

    def test_a_file_without_the_table_changes_nothing(self, files):
        files.user.write_text('[connectors.claude]\nmodel = "sonnet"\n')
        assert rt._acp_connector(spec(), {}) is None
        assert rt._acp_agent_argv({}, spec()) == ["opencode", "acp"]

    def test_the_table_applies_as_when_the_run_names_opencode(self, files):
        files.user.write_text(SECTION)
        implicit = rt._acp_connector(spec(), {})
        assert implicit is not None and implicit.model == "m/x"
        assert implicit == rt._acp_connector(spec(), {"acp_connector": "opencode"})
        assert rt._acp_agent_argv({}, spec()) == ["oc-x", "acp"]

    def test_the_workspace_table_overrides_the_users(self, files, tmp_path):
        files.user.write_text(SECTION)
        files.workspace.write_text('[connectors.opencode]\nmodel = "m/ws"\n')
        (tmp_path / "pyproject.toml").write_text("")
        connector = rt._acp_connector(spec(), {"source_path": str(tmp_path / "flow.py")})
        assert connector.model == "m/ws" and connector.argv == ["oc-x", "acp"]

    def test_the_run_s_connector_wins(self, files):
        files.user.write_text(SECTION)
        assert rt._acp_connector(spec(), {"acp_connector": "claude"}).name == "claude"

    def test_the_agent_s_connector_wins(self, files):
        files.user.write_text(SECTION)
        assert rt._acp_connector(spec(connector="claude"), {}).name == "claude"

    @pytest.mark.parametrize("option", ["agent_cli_acp_command", "agent_cli_opencode_command"])
    def test_a_command_line_of_the_run_s_own_takes_no_table(self, files, option):
        files.user.write_text(SECTION)
        assert rt._acp_connector(spec(), {option: "my-agent"}) is None

    def test_the_start_line_names_the_connector_and_its_model(self, files):
        files.user.write_text(SECTION)
        assert rt._agent_start_summary(spec(), {}) == "transport=acp, connector=opencode, model=m/x"

    def test_a_file_that_does_not_parse_is_named(self, files):
        # As in a run from the IDE: the file is read, and its fault is the firing's.
        files.user.write_text("[connectors.opencode\nmodel = 1\n")
        with pytest.raises(ValueError, match="^" + re.escape(f"{files.user}: ")):
            rt._acp_connector(spec(), {})


class TestTheCliItFallsBackTo:
    """An ACP failure that is not the model's falls back to the OpenCode CLI:
    the connector's OpenCode, in the connector's environment."""

    def connector(self, files, table):
        files.user.write_text(table)
        connector = rt._acp_connector(spec(), {})
        return connector, rt._acp_agent_argv({}, spec(), connector=connector)

    def test_the_connector_s_opencode_and_env(self, files):
        connector, argv = self.connector(
            files, '[connectors.opencode]\ncommand = "/opt/oc/opencode acp"\nenv = { K = "v" }\n')
        options = rt._cli_fallback_options({"_wf_env": {"W": "1"}}, argv, connector)
        assert options["agent_cli_opencode_command"] == "/opt/oc/opencode"
        assert options["_wf_env"] == {"W": "1", "K": "v"}

    def test_an_opencode_command_of_the_run_s_own_stays(self, files):
        connector, argv = self.connector(files, '[connectors.opencode]\ncommand = "/opt/oc acp"\n')
        options = {"agent_cli_opencode_command": "/usr/bin/oc"}
        assert rt._cli_fallback_options(options, argv, connector) == options

    def test_without_a_connector_the_run_s_options(self, files):
        options = {"agent_cli_opencode_command": ""}
        assert rt._cli_fallback_options(options, ["opencode", "acp"], None) is options

    def test_a_failed_turn_falls_back_to_it(self, files, monkeypatch):
        pytest.importorskip("acp")
        import wfpy.acp_client as acp_client

        files.user.write_text('[connectors.opencode]\ncommand = "/opt/oc/opencode acp"\n'
                              'model = "m/x"\nenv = { K = "v" }\n')

        async def failing_invoke(**kwargs):
            raise RuntimeError("Invalid params: boom")

        seen = {}

        def fake_cli(spec, *args, plan_options=None, **kwargs):
            seen.update(model=spec.model, options=plan_options)
            return "ok", [], None, {"transport": "opencode-cli"}

        monkeypatch.setattr(acp_client, "invoke_opencode_acp", failing_invoke)
        monkeypatch.setattr(rt, "_invoke_agent_opencode_cli", fake_cli)
        _, _, error, _ = rt._invoke_agent_opencode_acp(
            spec(), "payload", False, effective_prompt="p", plan_options={})
        assert error is None and seen["model"] == "m/x"
        assert seen["options"]["agent_cli_opencode_command"] == "/opt/oc/opencode"
        assert seen["options"]["_wf_env"] == {"K": "v"}


def _unreachable():
    return types.SimpleNamespace(model="local/down", reason="ECONNREFUSED.")


class TestTheMessageOfAnUnreachableModel:
    """The #114 message: the model that ran, and where a model is named."""

    def test_with_no_connector_it_names_the_table_and_the_user_file(self, files):
        text = rt._acp_model_failed_message(["opencode", "acp"], _unreachable(), None, False, None)
        assert "ran on the default model of the ACP agent's own configuration" in text
        assert (f"or as the `model` of a [connectors.opencode] table in a connectors file "
                f"({files.user} or the workspace's .wfpy/connectors.toml)") in text

    def test_with_a_command_line_it_asks_for_a_connector(self, files):
        text = rt._acp_model_failed_message(["my-agent"], _unreachable(), None, False, None,
                                            command_given=True)
        assert "run it on a connector that names one (`connector=`, `--acp-connector`)" in text
        assert "[connectors.opencode]" not in text

    def test_with_the_table_and_no_model_it_names_the_connector(self, files):
        text = rt._acp_model_failed_message(["oc-x", "acp"], _unreachable(), None, False,
                                            "opencode")
        assert "on its connector 'opencode' (`model` in connectors.toml)" in text


# ── A plain `wfpy run`, end to end ─────────────────────────────────────────

WORKFLOW = textwrap.dedent('''
    from wfpy import Port, agent, connect, workflow


    @agent(prompt="Answer.", transport="acp", use_skill=False, stateful=False)
    class Answer:
        class Ports:
            In = Port[str](direction="in")
            Out = Port[str](direction="out")


    @workflow(inputs={"In": str}, outputs={"Out": str})
    def flow():
        a = Answer()
        connect("In", a.In)
        connect(a.Out, "Out")
''')


@pytest.fixture
def project(tmp_path):
    """A project with the workflow, an `opencode` on the PATH that is the fake
    agent (it echoes the OPENCODE_CONFIG_CONTENT it was started with), and a
    config folder with no connectors file in it yet."""
    pytest.importorskip("acp")
    root = tmp_path / "proj"
    root.mkdir()
    (root / "pyproject.toml").write_text("")
    (root / "flow.py").write_text(WORKFLOW)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    opencode = bin_dir / "opencode"
    agent = shlex.join([sys.executable, str(FAKE_AGENT), str(tmp_path / "agent.jsonl"),
                        "--echo-env", "OPENCODE_CONFIG_CONTENT"])
    # `opencode acp`: the subcommand is the fake agent's to drop.
    opencode.write_text(f"#!/bin/sh\nshift\nexec {agent} \"$@\"\n")
    opencode.chmod(0o755)
    config = tmp_path / "config"
    (config / "wfpy").mkdir(parents=True)
    env = {k: v for k, v in os.environ.items() if k != "OPENCODE_CONFIG_CONTENT"}
    env.update(PATH=f"{bin_dir}{os.pathsep}{env.get('PATH', '')}", XDG_CONFIG_HOME=str(config),
               PYTHONPATH=str(SRC))

    def wfpy_run(*args: str) -> str:
        out = subprocess.run(
            [sys.executable, "-m", "wfpy.cli", "run", str(root / "flow.py"),
             "--out-dir", str(tmp_path / "out"), "--input", "In=hello", *args],
            capture_output=True, text=True, env=env, cwd=root, timeout=120,
        )
        assert out.returncode == 0, out.stdout + out.stderr
        return out.stdout.split("=== Workflow outputs ===", 1)[1]

    return types.SimpleNamespace(root=root, user_file=config / "wfpy" / "connectors.toml",
                                 run=wfpy_run)


@pytest.mark.skipif(sys.platform == "win32", reason="the fake opencode is a shell script")
class TestAPlainRun:
    def test_with_no_file_opencode_keeps_its_own_model(self, project):
        assert "Out: <unset>" in project.run()

    def test_a_file_without_the_table_changes_nothing(self, project):
        project.user_file.write_text('[connectors.claude]\nmodel = "sonnet"\n')
        assert "Out: <unset>" in project.run()

    def test_the_user_table_gives_the_model(self, project):
        project.user_file.write_text('[connectors.opencode]\nmodel = "local/m"\n')
        assert 'Out: {"model": "local/m"}' in project.run()

    def test_the_workspace_table_gives_the_model(self, project):
        (project.root / ".wfpy").mkdir()
        (project.root / ".wfpy" / "connectors.toml").write_text(
            '[connectors.opencode]\nmodel = "local/ws"\n')
        assert 'Out: {"model": "local/ws"}' in project.run()

    def test_a_connector_the_run_names_still_wins(self, project):
        project.user_file.write_text(
            '[connectors.opencode]\nmodel = "local/m"\n'
            '[connectors.other]\ncommand = "opencode acp"\nhttp_api = true\n'
            'model = "local/other"\n')
        assert 'Out: {"model": "local/other"}' in project.run("--acp-connector", "other")
