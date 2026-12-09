"""Tests for wfpy CLI argument plumbing."""

from __future__ import annotations

import argparse
import os
import sys
import types

import pytest

from wfpy import workflow
from wfpy.cli import (
    _discover_project_root,
    _load_module,        # <-- imported from wfpy.cli
    _module_search_paths,
    cmd_run,
)


class TestCliRun:
    def test_cmd_run_passes_agent_cli_backend_options(self, monkeypatch, tmp_path):
        @workflow(inputs={"Input": str}, outputs={"Output": str})
        def wf():
            return None

        module = types.SimpleNamespace(wf=wf)
        monkeypatch.setattr("wfpy.cli._load_module", lambda _path: module)
        monkeypatch.setattr("wfpy.cli._find_workflows", lambda _module: {"wf": wf})

        captured: dict[str, object] = {}

        def _fake_run(target, **kwargs):
            captured["target"] = target
            captured["kwargs"] = kwargs
            return {"Output": ["ok"]}

        monkeypatch.setattr("wfpy.runner.run", _fake_run)

        args = argparse.Namespace(
            file=str(tmp_path / "workflow.py"),
            workflow="wf",
            input=["Input=hello"],
            out_dir=str(tmp_path / "wf-out"),
            run_id=None,
            work_dir=None,
            keep_work_dir=False,
            verbose=False,
            agent_tool_auth=None,
            agent_tools=False,
            agent_tool_registry=None,
            agent_tool_policy=None,
            agent_tool_timeout_ms=30_000,
            agent_stream=False,
            resume_chat_from=None,
            validate=None,
            queue_trace=True,
            keep_intermediates=False,
            agent_debug=False,
            agent_cli_tools_mode="native",
            agent_cli_opencode_command="opencode-custom",
            agent_cli_opencode_args="--safe-mode",
            agent_cli_opencode_agent="wf-opencode",
            agent_cli_opencode_native_args="--dangerously-skip-permissions",
            agent_cli_claude_command="claude-custom",
            agent_cli_claude_args="--permission-mode plan",
            agent_cli_claude_agent="wf-claude",
            agent_cli_claude_native_args="--allowedTools bash,read",
            agent_cli_codex_command="codex-custom",
            agent_cli_codex_args="--json",
            agent_cli_codex_subcommand="run",
            agent_cli_codex_native_args="--allow-tools",
            skill_hook_auth=None,
            skill_hook_policy=None,
            context_mode=None,
            context_budget=None,
            context_summarize=None,
            resume_context_from=None,
        )

        cmd_run(args)

        kwargs = captured["kwargs"]
        assert isinstance(kwargs, dict)
        assert kwargs["inputs"] == {"Input": "hello"}
        assert kwargs["agent_cli_tools_mode"] == "native"
        assert kwargs["agent_cli_opencode_command"] == "opencode-custom"
        assert kwargs["agent_cli_opencode_args"] == "--safe-mode"
        assert kwargs["agent_cli_opencode_agent"] == "wf-opencode"
        assert kwargs["agent_cli_opencode_native_args"] == "--dangerously-skip-permissions"
        assert kwargs["agent_cli_claude_command"] == "claude-custom"
        assert kwargs["agent_cli_claude_args"] == "--permission-mode plan"
        assert kwargs["agent_cli_claude_agent"] == "wf-claude"
        assert kwargs["agent_cli_claude_native_args"] == "--allowedTools bash,read"
        assert kwargs["agent_cli_codex_command"] == "codex-custom"
        assert kwargs["agent_cli_codex_args"] == "--json"
        assert kwargs["agent_cli_codex_subcommand"] == "run"
        assert kwargs["agent_cli_codex_native_args"] == "--allow-tools"


class TestCliModuleSearchPaths:
    def test_load_module_rejects_dynamic_workflow_name_mutation(self, tmp_path, capsys):
        workflow_file = tmp_path / "dynamic_workflow.py"
        workflow_file.write_text(
            '''
from wfpy import workflow


def make_workflow():
    @workflow
    def _inner_workflow():
        pass

    _inner_workflow.__name__ = "inner_workflow"
    return _inner_workflow


inner_workflow = make_workflow()
''',
            encoding="utf-8",
        )

        with pytest.raises(SystemExit) as exc_info:
            _load_module(str(workflow_file))

        assert exc_info.value.code == 1
        captured = capsys.readouterr()
        assert "Unsupported dynamic workflow naming" in captured.err
        assert "_inner_workflow" in captured.err

    def test_module_search_paths_include_package_parent_and_project_root(self, tmp_path):
        repo = tmp_path / "repo"
        repo.mkdir()
        (repo / "pyproject.toml").write_text("[project]\nname='wfpy-test'\n")

        examples_pkg = repo / "examples"
        streamblocks_pkg = examples_pkg / "streamblocks"
        streamblocks_pkg.mkdir(parents=True)
        (examples_pkg / "__init__.py").write_text("")
        (streamblocks_pkg / "__init__.py").write_text("")

        module_file = streamblocks_pkg / "test_passes_linux.py"
        module_file.write_text("x = 1\n")

        paths = _module_search_paths(module_file)
        assert paths[0] == streamblocks_pkg
        assert paths[1] == examples_pkg
        assert repo in paths

    def test_discover_project_root_prefers_nearest_parent(self, tmp_path):
        outer = tmp_path / "outer"
        outer.mkdir()
        (outer / "pyproject.toml").write_text("[project]\nname='outer'\n")

        inner = outer / "inner"
        inner.mkdir()
        (inner / "pyproject.toml").write_text("[project]\nname='inner'\n")

        nested = inner / "a" / "b"
        nested.mkdir(parents=True)

        assert _discover_project_root(nested) == inner

    @pytest.mark.skipif(
        hasattr(os, "geteuid") and os.geteuid() == 0, reason="root may look into any folder"
    )
    def test_a_folder_the_user_cannot_search_stops_no_workflow_from_loading(
        self, tmp_path, monkeypatch
    ):
        """The measured case: a project root with a folder closed to the user
        beside the workflow. `/tmp` was that root (an empty `/tmp/.git` left
        by a tool), the folder one of systemd's `/tmp/systemd-private-*`, and
        every workflow file under `/tmp` failed to load with PermissionError.

        Before Python 3.14 `Path.is_file()` raises under such a folder; from
        3.14 on it answers False, so it is the older runs this test guards."""
        (tmp_path / ".git").mkdir()
        closed = tmp_path / "closed_to_me"
        closed.mkdir()
        flows = tmp_path / "flows"
        flows.mkdir()
        module_file = flows / "flow_beside_a_closed_folder.py"
        module_file.write_text("VALUE = 42\n")
        monkeypatch.setattr(sys, "path", list(sys.path))
        closed.chmod(0o000)
        try:
            assert _discover_project_root(flows) == tmp_path
            module = _load_module(str(module_file))
        finally:
            closed.chmod(0o755)
            sys.modules.pop("flow_beside_a_closed_folder", None)
        assert module.VALUE == 42

    @pytest.mark.skipif(
        hasattr(os, "geteuid") and os.geteuid() == 0, reason="root may look into any folder"
    )
    def test_a_closed_src_folder_of_an_ancestor_is_no_package(self, tmp_path):
        """The search for an ancestor's `src` package looks into every
        ancestor's `src`, whoever it belongs to."""
        closed = tmp_path / "src"
        closed.mkdir()
        nested = tmp_path / "examples" / "flows"
        nested.mkdir(parents=True)
        module_file = nested / "flow.py"
        module_file.write_text("VALUE = 1\n")
        closed.chmod(0o000)
        try:
            paths = _module_search_paths(module_file)
        finally:
            closed.chmod(0o755)
        assert nested.resolve() in paths
        assert tmp_path.resolve() not in paths

    def test_module_search_paths_include_ancestor_example_root_with_src(self, tmp_path):
        repo = tmp_path / "repo"
        repo.mkdir()
        (repo / "pyproject.toml").write_text("[project]\nname='wfpy-test'\n")

        example_root = repo / "examples" / "pto-kernels"
        workflow_dir = example_root / "tests" / "optimizer"
        src_pkg = example_root / "src"
        workflow_dir.mkdir(parents=True)
        src_pkg.mkdir(parents=True)
        (src_pkg / "__init__.py").write_text("")

        module_file = workflow_dir / "wf_test_optimizer.py"
        module_file.write_text("x = 1\n")

        paths = _module_search_paths(module_file)
        assert workflow_dir in paths
        assert example_root in paths
        assert repo in paths


class TestDefaultWorkflow:
    """A file that imports a workflow to use as a node still has one workflow of its own."""

    def _write(self, tmp_path):
        (tmp_path / "pipeline_mod.py").write_text(
            "from wfpy import workflow\n\n\n@workflow(outputs={'Out': int})\ndef pipeline():\n    pass\n"
        )
        site = tmp_path / "site_mod.py"
        site.write_text(
            "from wfpy import workflow\nfrom pipeline_mod import pipeline\n\n\n"
            "@workflow\ndef site():\n    pipeline()\n"
        )
        return site

    def test_the_file_s_own_workflow_is_the_default(self, tmp_path):
        from wfpy.cli import _default_workflow, _find_workflows

        module = _load_module(str(self._write(tmp_path)))
        workflows = _find_workflows(module)
        assert sorted(workflows) == ["pipeline", "site"]
        assert _default_workflow(module, workflows) is workflows["site"]

    def test_one_workflow_under_two_names_is_one(self, tmp_path):
        from wfpy.cli import _default_workflow, _find_workflows

        self._write(tmp_path)
        alias = tmp_path / "alias_mod.py"
        alias.write_text(
            "from wfpy import workflow\nfrom pipeline_mod import pipeline\n\n\n"
            "@workflow\ndef site():\n    pipeline()\n\n\nmain = site\n"
        )
        module = _load_module(str(alias))
        workflows = _find_workflows(module)
        assert _default_workflow(module, workflows) is workflows["site"]

    def test_a_workflow_a_factory_builds_is_the_file_s_own(self, tmp_path):
        from wfpy.cli import _default_workflow, _find_workflows

        self._write(tmp_path)
        (tmp_path / "factory_lib.py").write_text(
            "from wfpy import workflow\n\n\ndef make_site(n):\n"
            "    @workflow\n    def site():\n        pass\n\n    return site\n"
        )
        built = tmp_path / "built_mod.py"
        built.write_text(
            "from factory_lib import make_site\nfrom pipeline_mod import pipeline\n\nsite = make_site(3)\n"
        )
        module = _load_module(str(built))
        workflows = _find_workflows(module)
        assert sorted(workflows) == ["pipeline", "site"]
        assert _default_workflow(module, workflows) is workflows["site"]

    def test_of_two_of_its_own_the_one_calling_the_other_is_the_default(self, tmp_path):
        from wfpy.cli import _default_workflow, _find_workflows

        both = tmp_path / "entry_mod.py"
        # The helper first, and first by name: the entry is the one using it.
        both.write_text(
            "from wfpy import workflow\n\n\n@workflow\ndef a_helper():\n    pass\n\n\n"
            "@workflow\ndef support():\n    a_helper()\n"
        )
        module = _load_module(str(both))
        workflows = _find_workflows(module)
        assert _default_workflow(module, workflows) is workflows["support"]

    def test_two_entries_of_its_own_are_still_ambiguous(self, tmp_path):
        from wfpy.cli import _default_workflow, _find_workflows

        three = tmp_path / "three_mod.py"
        three.write_text(
            "from wfpy import workflow\n\n\n@workflow\ndef helper():\n    pass\n\n\n"
            "@workflow\ndef a():\n    helper()\n\n\n@workflow\ndef b():\n    helper()\n"
        )
        module = _load_module(str(three))
        assert _default_workflow(module, _find_workflows(module)) is None

    def test_a_helper_called_through_a_plain_function_is_a_helper(self, tmp_path):
        from wfpy.cli import _default_workflow, _find_workflows

        via = tmp_path / "via_mod.py"
        via.write_text(
            "from wfpy import workflow\n\n\n@workflow\ndef a_helper():\n    pass\n\n\n"
            "def _go():\n    return a_helper()\n\n\n"
            "@workflow\nasync def support():\n    _go()\n\n\n"
            "if __name__ == '__main__':\n    a_helper()\n"
        )
        module = _load_module(str(via))
        workflows = _find_workflows(module)
        assert _default_workflow(module, workflows) is workflows["support"]

    def test_a_name_the_caller_binds_is_no_call_to_the_workflow(self, tmp_path):
        from wfpy.cli import _default_workflow, _find_workflows

        shadow = tmp_path / "shadow_mod.py"
        shadow.write_text(
            "from wfpy import workflow\n\n\n@workflow\ndef alpha():\n    pass\n\n\n"
            "@workflow\ndef beta(alpha=None):\n    alpha()\n    [gamma() for gamma in []]\n\n\n"
            "@workflow\ndef gamma():\n    pass\n"
        )
        module = _load_module(str(shadow))
        assert _default_workflow(module, _find_workflows(module)) is None

    def test_entries_are_counted_per_workflow_not_per_name(self, tmp_path):
        from wfpy.cli import _default_workflow, _find_workflows

        alias = tmp_path / "alias_helper_mod.py"
        alias.write_text(
            "from wfpy import workflow\n\n\n@workflow\ndef helper():\n    pass\n\n\n"
            "@workflow\ndef main():\n    helper()\n\n\nshort = helper\n"
        )
        module = _load_module(str(alias))
        workflows = _find_workflows(module)
        assert _default_workflow(module, workflows) is workflows["main"]

    def test_two_workflows_of_its_own_are_still_ambiguous(self, tmp_path):
        from wfpy.cli import _default_workflow, _find_workflows

        both = tmp_path / "both_mod.py"
        both.write_text(
            "from wfpy import workflow\n\n\n@workflow\ndef a():\n    pass\n\n\n@workflow\ndef b():\n    pass\n"
        )
        module = _load_module(str(both))
        assert _default_workflow(module, _find_workflows(module)) is None


def test_plan_draws_the_first_entry_by_name_never_a_helper(tmp_path) -> None:
    """With several entries a run asks for `--workflow`; `wfpy plan` draws the
    first entry by name, as the drawing read from the source does."""
    from wfpy.cli import _default_workflow, _find_workflows, _workflow_to_draw

    path = tmp_path / "two_entries_mod.py"
    path.write_text(
        "from wfpy import workflow\n\n\n@workflow\ndef a_helper():\n    pass\n\n\n"
        "@workflow\ndef zeta():\n    a_helper()\n\n\n@workflow\ndef beta():\n    a_helper()\n"
    )
    module = _load_module(str(path))
    workflows = _find_workflows(module)
    assert _default_workflow(module, workflows) is None
    assert _workflow_to_draw(module, workflows) is workflows["beta"]
