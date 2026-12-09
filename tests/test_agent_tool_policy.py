"""The tool policy line of an agent run without native tools.

`cli_tools_mode="wfpy-none"` (the default) ends the prompt with "Do not use
external tools, shell commands, or MCP". On ACP, `ask_user=True` serves the
agent its `ask_user` tool over MCP, so the line forbade the one tool the
agent was given: it has to leave that tool to it.
"""

from __future__ import annotations

import types

import pytest

from wfpy._agent_cli_runtime import _build_cli_prompt_with_tools_mode

FORBIDS = "Do not use external tools, shell commands, or MCP"


def test_the_policy_forbids_every_tool_by_default() -> None:
    prompt = _build_cli_prompt_with_tools_mode("Ask.", "{}", "wfpy-none")
    assert prompt.endswith(f"Tool policy: wfpy-none. {FORBIDS}. Return only final strict JSON output.")
    assert "ask_user" not in prompt


def test_the_policy_leaves_the_ask_user_tool_to_an_agent_served_it() -> None:
    prompt = _build_cli_prompt_with_tools_mode("Ask.", "{}", "wfpy-none", ask_user=True)
    assert (
        f"{FORBIDS}, except the ask_user tool of the wfpy MCP server: "
        "use it to put a question to the user."
    ) in prompt
    assert prompt.endswith("Return only final strict JSON output.")


def test_native_tools_have_no_policy_line() -> None:
    for ask_user in (False, True):
        prompt = _build_cli_prompt_with_tools_mode("Ask.", "{}", "native", ask_user=ask_user)
        assert "Tool policy" not in prompt


def _acp_turn(monkeypatch: pytest.MonkeyPatch, *, ask_user: bool, elicit: object) -> dict:
    pytest.importorskip("acp")
    import wfpy.acp_client as acp_client
    from wfpy import _agent_cli_runtime as rt

    seen: dict = {}

    async def fake_invoke(**kwargs: object) -> dict:
        seen.update(kwargs)
        return {"stop_reason": "end_turn", "text": '{"outputs": {"Brief": "ok"}}', "session_id": "s-1"}

    monkeypatch.setattr(acp_client, "invoke_opencode_acp", fake_invoke)
    spec = types.SimpleNamespace(
        prompt="Ask the user.", transport="acp", model=None, stateful=False, ask_user=ask_user,
        cli_tools_mode="wfpy-none", provider=None, endpoint=None, timeout_ms=1000,
        claude_agent=None, skill=None, connector="", mode="", variant="", ask_permissions=False,
    )
    options = {"_wf_elicit": elicit} if elicit is not None else {}
    rt._invoke_agent_opencode_acp(
        spec, "{}", False, effective_prompt="Ask the user.", plan_options=options,
        output_ports={"Brief": types.SimpleNamespace(port_type=str, ext="")},
    )
    return seen


def test_on_acp_the_agent_is_told_it_may_use_the_tool_it_is_served(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen = _acp_turn(monkeypatch, ask_user=True, elicit=lambda *args, **kwargs: None)
    assert [server["name"] for server in seen["mcp_servers"]] == ["wfpy"]
    assert "except the ask_user tool" in seen["prompt"]


def test_on_acp_no_tool_is_left_where_none_is_served(monkeypatch: pytest.MonkeyPatch) -> None:
    # No way to reach the user (no elicitation seam): no tool, and no exception.
    seen = _acp_turn(monkeypatch, ask_user=True, elicit=None)
    assert not seen.get("mcp_servers")
    assert "except the ask_user tool" not in seen["prompt"]
    assert FORBIDS in seen["prompt"]
