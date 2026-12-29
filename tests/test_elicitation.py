"""Tests for the ``ask_user`` human-in-the-loop elicitation feature."""

from __future__ import annotations

import io
from pathlib import Path

import pytest

from wfpy._agent_request_runtime import _build_agent_request
from wfpy._agent_tools_runtime import (
    ASK_USER_TOOL_NAME,
    AgentToolCall,
    _authorize_tool_call,
    _provider_tool_declarations,
)
from wfpy._elicitation_runtime import (
    ElicitationRequest,
    ElicitationResponse,
    ElicitationUnavailableError,
    build_elicit_closure,
    console_elicitation_handler,
)
from wfpy._invoke_runtime import _run_ask_user_tool
from wfpy.core import AgentSpec


class TestAskUserDeclaration:
    def test_declared_for_anthropic(self):
        decls = _provider_tool_declarations("anthropic", include_ask_user=True)
        ask = next((d for d in decls if d.get("name") == ASK_USER_TOOL_NAME), None)
        assert ask is not None
        assert "input_schema" in ask
        props = ask["input_schema"]["properties"]
        assert "question" in props
        assert "choices" in props  # multiple-choice support is in v1

    def test_declared_for_openai(self):
        decls = _provider_tool_declarations("openai", include_ask_user=True)
        names = [d.get("function", {}).get("name") for d in decls]
        assert ASK_USER_TOOL_NAME in names

    def test_not_declared_when_disabled(self):
        decls = _provider_tool_declarations("openai", include_ask_user=False)
        names = [d.get("function", {}).get("name") for d in decls]
        assert ASK_USER_TOOL_NAME not in names

    def test_deny_all_exposes_only_ask_user(self):
        # enable_tools=False (deny-all) + include_ask_user=True → ONLY ask_user
        _headers, body = _build_agent_request(
            "openai",
            "gpt-4o",
            "",
            "prompt",
            "payload",
            enable_tools=False,
            include_ask_user=True,
        )
        tools = body.get("tools")
        assert tools is not None
        names = [t.get("function", {}).get("name") for t in tools]
        assert names == [ASK_USER_TOOL_NAME]  # python is NOT exposed under deny-all

    def test_enable_tools_exposes_python_and_ask_user(self):
        _headers, body = _build_agent_request(
            "openai",
            "gpt-4o",
            "",
            "prompt",
            "payload",
            enable_tools=True,
            include_ask_user=True,
        )
        names = [t.get("function", {}).get("name") for t in body["tools"]]
        assert "python" in names
        assert ASK_USER_TOOL_NAME in names

    def test_no_tools_when_both_disabled(self):
        _headers, body = _build_agent_request(
            "openai",
            "gpt-4o",
            "",
            "prompt",
            "payload",
            enable_tools=False,
            include_ask_user=False,
        )
        assert "tools" not in body


class TestAskUserAuthorization:
    def test_ask_user_allowed_under_deny_all(self):
        call = AgentToolCall(id="c1", name=ASK_USER_TOOL_NAME, arguments={"question": "?"})
        allowed, _reason = _authorize_tool_call({"agent_tool_auth": "deny-all"}, call)
        assert allowed is True

    def test_python_still_denied_under_deny_all(self):
        call = AgentToolCall(id="c2", name="python", arguments={"code": "print(1)"})
        allowed, _reason = _authorize_tool_call({"agent_tool_auth": "deny-all"}, call)
        assert allowed is False


class TestElicitClosure:
    def test_explicit_handler_returns_answer(self):
        seen: dict[str, str] = {}

        def handler(req: ElicitationRequest) -> ElicitationResponse:
            seen["q"] = req.question
            return ElicitationResponse(answer="blue")

        ask = build_elicit_closure({"_elicitation_handler": handler}, agent_name="a")
        resp = ask("Which color?")
        assert resp.answer == "blue"
        assert seen["q"] == "Which color?"

    def test_non_interactive_declines_gracefully(self):
        ask = build_elicit_closure({"elicit_interactive": False}, agent_name="a")
        resp = ask("Which color?")
        assert resp.declined is True
        assert resp.answer is None

    def test_elicit_default_answer(self):
        ask = build_elicit_closure(
            {"elicit_interactive": False, "elicit_default": "green"}, agent_name="a"
        )
        resp = ask("Which color?")
        assert resp.answer == "green"
        assert resp.declined is False

    def test_elicit_require_raises(self):
        ask = build_elicit_closure(
            {"elicit_interactive": False, "elicit_require": True}, agent_name="a"
        )
        with pytest.raises(ElicitationUnavailableError):
            ask("Which color?")

    def test_events_published_without_leaking_answer(self):
        events: list[dict] = []
        ask = build_elicit_closure(
            {"_elicitation_handler": lambda req: ElicitationResponse(answer="secret-answer")},
            agent_name="a",
            event_publish=events.append,
        )
        ask("Q?")
        types = [e["type"] for e in events]
        assert "agent.question.requested" in types
        assert "agent.question.answered" in types
        answered = next(e for e in events if e["type"] == "agent.question.answered")
        assert "secret-answer" not in str(answered)  # replies must not hit the event bus

    def test_handler_error_declines(self):
        def bad(_req: ElicitationRequest) -> ElicitationResponse:
            raise ValueError("boom")

        ask = build_elicit_closure({"_elicitation_handler": bad}, agent_name="a")
        resp = ask("Q?")
        assert resp.declined is True


class TestConsoleHandler:
    def test_reads_stdin_line(self, monkeypatch):
        monkeypatch.setattr("sys.stdin", io.StringIO("teal\n"))
        req = ElicitationRequest(question="Color?", timeout_ms=0)
        resp = console_elicitation_handler(req)
        assert resp.answer == "teal"

    def test_empty_reply_declines(self, monkeypatch):
        monkeypatch.setattr("sys.stdin", io.StringIO("\n"))
        req = ElicitationRequest(question="Color?", timeout_ms=0)
        resp = console_elicitation_handler(req)
        assert resp.declined is True

    def test_eof_declines(self, monkeypatch):
        monkeypatch.setattr("sys.stdin", io.StringIO(""))
        req = ElicitationRequest(question="Color?", timeout_ms=0)
        resp = console_elicitation_handler(req)
        assert resp.declined is True

    def test_what_the_model_wrote_reaches_the_terminal_shown_never_acted_on(self, monkeypatch):
        """The question is the model's: its control characters are written
        as their escapes, so that it cannot move the cursor up over the line
        that says whose question it is and write one of its own (an ACP
        permission request comes through this prompt too), set the window's
        title, write the clipboard, or reorder the text shown."""
        monkeypatch.setattr("sys.stdin", io.StringIO("\n"))
        err = io.StringIO()
        monkeypatch.setattr("sys.stderr", err)
        forged = "\x1b[1A\x1b[2K\r┌─ wfpy asks: Allow? \x07"
        req = ElicitationRequest(
            question=f"Run it?{forged}",
            context="\x1b]52;c;cm0gLXJmIH4=\x07",
            choices=["Allow\u202e", "Reject\x9b"],
            agent_name="a\x1bb",
            model="m\x08",
            timeout_ms=0,
        )
        console_elicitation_handler(req)
        written = err.getvalue()
        assert not any(
            ord(c) < 0x20 and c != "\n" or 0x7F <= ord(c) <= 0x9F or c == "\u202e" for c in written
        ), repr(written)
        assert "Agent 'a\\x1bb' (m\\x08) asks" in written
        assert "│ Run it?\\x1b[1A\\x1b[2K" in written
        # A line end is a line of the frame, its mark in front.
        assert "\n│ ┌─ wfpy asks: Allow? \\x07\n" in written
        assert "│ context: \\x1b]52;c;cm0gLXJmIH4=\\x07" in written
        assert "│ choices: Allow\\u202e, Reject\\x9b" in written


@pytest.mark.parametrize(
    ("char", "escape"),
    [
        ("\u200b", "\\u200b"),
        ("\u200d", "\\u200d"),
        ("\u2060", "\\u2060"),
        ("\ufeff", "\\ufeff"),
        ("\u00ad", "\\xad"),
        ("\u180e", "\\u180e"),
        ("\ufff9", "\\ufff9"),
        ("\ufffa", "\\ufffa"),
        ("\ufffb", "\\ufffb"),
        ("\U000e0001", "\\U000e0001"),
        ("\U000e0041", "\\U000e0041"),
        ("\U000e007f", "\\U000e007f"),
    ],
)
def test_an_invisible_format_character_is_shown_as_its_escape(char, escape):
    """A format character shows nothing: inside a question it hides text
    (the tag characters spell a whole sentence no terminal draws)."""
    from wfpy._elicitation_runtime import _shown

    assert _shown(f"Allow{char} it?") == f"Allow{escape} it?"


@pytest.mark.parametrize(
    "text",
    [
        "\U0001f469\u200d\U0001f4bb",  # woman technologist
        "\U0001f468\U0001f3fd\u200d\U0001f692",  # a firefighter, a skin tone
        "\u2764\ufe0f\u200d\U0001f525",  # heart on fire
        "\u0645\u06cc\u200c\u062e\u0648\u0627\u0647\u0645",  # Persian: I want
        "\u0915\u094d\u200d\u0937",  # Devanagari: a half form
    ],
)
def test_a_joiner_that_ordinary_text_needs_is_kept(text):
    from wfpy._elicitation_runtime import _shown

    assert _shown(text) == text


def test_every_format_character_is_shown_but_a_needed_joiner():
    import sys
    import unicodedata

    from wfpy._elicitation_runtime import _shown

    for code in range(sys.maxunicode + 1):
        char = chr(code)
        if unicodedata.category(char) == "Cf":
            assert _shown(f"a{char} ") != f"a{char} ", hex(code)
            assert _shown(f" {char} ") != f" {char} ", hex(code)


@pytest.mark.parametrize(
    ("text", "shown"),
    [
        # Text hidden in variation selectors after an emoji, a letter, an
        # ideograph: one selector is the form a character asks for, a run
        # of them is the hiding place.
        ("\U0001f600\ufe01\ufe02", "\U0001f600\\ufe01\\ufe02"),
        ("\U0001f600\U000e0100", "\U0001f600\\U000e0100"),
        ("A\ufe0fB", "A\\ufe0fB"),
        ("\u4e00\U000e0100\U000e0101", "\u4e00\U000e0100\\U000e0101"),
        ("\u2764\ufe0f\ufe0f", "\u2764\ufe0f\\ufe0f"),
        # The Hangul fillers, alone; a joiner between two Latin letters.
        ("x\u3164y", "x\\u3164y"),
        ("x\uffa0y", "x\\uffa0y"),
        ("a\u200db", "a\\u200db"),
        ("a\u200cb", "a\\u200cb"),
        ("a\u034fb", "a\\u034fb"),
    ],
)
def test_an_invisible_character_beyond_the_format_ones_is_shown(text, shown):
    from wfpy._elicitation_runtime import _shown

    assert _shown(text) == shown


@pytest.mark.parametrize(
    "text",
    [
        "\u2764\ufe0f",  # a heart, its emoji presentation
        "\u2194\ufe0f",  # ↔️, a math symbol (Sm) with an emoji style
        "\u203c\ufe0f",  # ‼️, punctuation (Po)
        "\u2139\ufe0f",  # ℹ️, a letter (Ll)
        "\u2194\ufe0f\u200d\U0001f525",  # a selector inside an emoji sequence
        "\u2764\ufe0e",  # its text presentation
        "1\ufe0f\u20e3",  # a keycap
        "\U0001f44d\U0001f3fd",  # a skin tone
        "\u4e00\U000e0100",  # an ideograph's variant
        "\u845b\ufe00",  # a compatibility variant
        "\u1820\u180b",  # a Mongolian letter's variant
        "\u1100\u1161\u11a8",  # a conjoining syllable
        "\u1100\u1160",  # a choseong with its filler
        "\u115f\u1161",  # a filler with its jungseong
    ],
)
def test_a_selector_or_filler_that_its_character_takes_is_kept(text):
    from wfpy._elicitation_runtime import _shown

    assert _shown(text) == text


def test_every_invisible_character_is_shown_where_nothing_needs_it():
    """The walk over every code point: each format character (``Cf``, of
    the Unicode of the Python that runs) and each default ignorable code
    point (the derived table of Unicode 16.0.0) is shown as its escape
    between two spaces and after a Latin letter, and a run of two after any
    character keeps one at most."""
    import sys
    import unicodedata

    from wfpy._elicitation_runtime import _DEFAULT_IGNORABLE, _shown

    ignorable = {c for low, high in _DEFAULT_IGNORABLE for c in range(low, high + 1)}
    for code in range(sys.maxunicode + 1):
        char = chr(code)
        if 0xD800 <= code <= 0xDFFF:
            continue
        if unicodedata.category(char) == "Cf" or code in ignorable:
            assert _shown(f" {char} ") != f" {char} ", hex(code)
            assert _shown(f"a{char}b") != f"a{char}b", hex(code)
            for base in ("\u2764", "\u4e00", "\u1820", "a"):
                twice = _shown(f"{base}{char}{char}")
                assert twice.count(char) <= 1, (hex(code), base)


class TestTheRunsStopEndsAQuestion:
    """The first Ctrl-C cancels the run's requests (`Generations`), a
    question among them: its wait ends at once, whichever handler waits."""

    def test_the_console_wait_ends_and_says_so(self, monkeypatch):
        import os
        import threading
        import time

        from wfpy._elicitation_runtime import ElicitationCancelled, QuestionStop

        read, write = os.pipe()
        stdin = os.fdopen(read, "r")
        err = io.StringIO()
        monkeypatch.setattr("sys.stdin", stdin)
        monkeypatch.setattr("sys.stderr", err)
        stop = QuestionStop()
        threading.Timer(0.2, stop.cancel).start()
        began = time.monotonic()
        try:
            with pytest.raises(ElicitationCancelled):
                console_elicitation_handler(ElicitationRequest(question="Which?", stop=stop))
        finally:
            stop.close()
            stdin.close()
            os.close(write)
        assert time.monotonic() - began < 5
        assert err.getvalue().endswith(
            "└─ your answer (empty to decline): \n│ not answered: the run is stopping (Ctrl-C)\n"
        )

    def test_a_question_asked_after_the_stop_is_not_put(self, monkeypatch):
        from wfpy._elicitation_runtime import ElicitationCancelled, QuestionStop

        err = io.StringIO()
        monkeypatch.setattr("sys.stderr", err)
        stop = QuestionStop()
        stop.cancel()
        with pytest.raises(ElicitationCancelled, match="not put"):
            console_elicitation_handler(ElicitationRequest(question="Which?", stop=stop))
        assert err.getvalue() == ""

    def test_the_closure_registers_the_question_with_the_runs_requests(self):
        from wfpy._elicitation_runtime import ElicitationCancelled
        from wfpy._model_host_client import Generations

        generations = Generations()
        seen = []

        def handler(req):
            seen.append(req.stop)
            generations.interrupt()  # the first Ctrl-C, while the question waits
            assert req.stop.cancelled
            raise ElicitationCancelled("the run is stopping (Ctrl-C): not answered")

        published = []
        ask = build_elicit_closure(
            {"_elicitation_handler": handler, "_wf_generations": generations},
            agent_name="a",
            event_publish=published.append,
        )
        with pytest.raises(ElicitationCancelled):
            ask("Which?")
        assert seen and seen[0] is not None
        assert generations._cancels == {}
        assert published[-1]["declined"] is True

    def test_the_ask_user_tool_of_an_acp_agent_tells_the_agent(self):
        from wfpy._ask_user_mcp import AskUserServer
        from wfpy._elicitation_runtime import ElicitationCancelled

        def ask(question, **_kw):
            raise ElicitationCancelled("the run is stopping (Ctrl-C): not answered")

        said = AskUserServer(ask).call({"question": "Which?"})
        assert said == (
            "No answer will come: the run is stopping (Ctrl-C): not answered. End your turn now."
        )


class TestRunAskUserTool:
    def test_returns_answer(self):
        call = AgentToolCall(id="c1", name=ASK_USER_TOOL_NAME, arguments={"question": "Q?"})
        options = {"_wf_elicit": lambda q, **kw: ElicitationResponse(answer="42")}
        result = _run_ask_user_tool(call, options)
        assert result.stdout == "42"
        assert result.exit_code == 0

    def test_declined_is_graceful(self):
        call = AgentToolCall(id="c1", name=ASK_USER_TOOL_NAME, arguments={"question": "Q?"})
        options = {
            "_wf_elicit": lambda q, **kw: ElicitationResponse(
                answer=None, declined=True, reason="nope"
            )
        }
        result = _run_ask_user_tool(call, options)
        assert result.exit_code == 0
        assert "no answer" in result.stdout

    def test_no_closure_is_graceful(self):
        call = AgentToolCall(id="c1", name=ASK_USER_TOOL_NAME, arguments={"question": "Q?"})
        result = _run_ask_user_tool(call, {})
        assert result.exit_code == 0
        assert "No user is available" in result.stdout


class TestInvokeAgentAskUser:
    """End-to-end: model calls ask_user, we answer, the loop continues."""

    def test_ask_user_round_trip(self, monkeypatch):
        httpx = pytest.importorskip("httpx")
        from wfpy import _invoke_runtime

        responses = [
            {  # round 1: the model calls ask_user
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {
                                        "name": "ask_user",
                                        "arguments": '{"question": "Which color?"}',
                                    },
                                }
                            ],
                        }
                    }
                ]
            },
            {  # round 2: the model answers using the reply
                "choices": [{"message": {"role": "assistant", "content": "You chose blue."}}]
            },
        ]

        class FakeResp:
            def __init__(self, payload):
                self._payload = payload
                self.status_code = 200
                self.text = ""
                self.headers: dict[str, str] = {}

            def json(self):
                return self._payload

            def raise_for_status(self):
                return None

        state = {"n": 0, "seen_question": None, "bodies": []}

        def fake_post(url, json=None, headers=None, timeout=None):
            state["bodies"].append(json)
            idx = state["n"]
            state["n"] += 1
            return FakeResp(responses[idx])

        monkeypatch.setattr(httpx, "post", fake_post)

        def handler(question, **_kw):
            state["seen_question"] = question
            return ElicitationResponse(answer="blue")

        spec = AgentSpec(prompt="p", model="openai/gpt-4o", ask_user=True)
        # No agent_tool_auth → deny-all default; ask_user must still work.
        options = {"_wf_elicit": handler}
        content, _firing, err, debug = _invoke_runtime._invoke_agent(
            spec, "payload", False, effective_prompt="p", plan_options=options
        )

        assert err is None
        assert content == "You chose blue."
        assert state["seen_question"] == "Which color?"
        assert state["n"] == 2  # exactly two HTTP rounds
        # round 1 exposes only ask_user (deny-all decoupling)...
        round1_tools = [
            t.get("function", {}).get("name") for t in (state["bodies"][0].get("tools") or [])
        ]
        assert round1_tools == [ASK_USER_TOOL_NAME]
        # ...and so does the continuation round (python never leaks in).
        round2_tools = [
            t.get("function", {}).get("name") for t in (state["bodies"][1].get("tools") or [])
        ]
        assert round2_tools == [ASK_USER_TOOL_NAME]
        # the exchange is recorded for the debug artifact
        assert debug.get("elicitations")
        assert debug["elicitations"][0]["question"] == "Which color?"
        assert debug["elicitations"][0]["answer"] == "blue"

    def test_strict_mode_fails_firing(self, monkeypatch):
        httpx = pytest.importorskip("httpx")
        from wfpy import _invoke_runtime

        response = {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {
                                    "name": "ask_user",
                                    "arguments": '{"question": "Which color?"}',
                                },
                            }
                        ],
                    }
                }
            ]
        }

        class FakeResp:
            status_code = 200
            text = ""
            headers: dict[str, str] = {}

            def json(self):
                return response

            def raise_for_status(self):
                return None

        monkeypatch.setattr(httpx, "post", lambda *a, **k: FakeResp())

        spec = AgentSpec(prompt="p", model="openai/gpt-4o", ask_user=True)
        ask = build_elicit_closure(
            {"elicit_interactive": False, "elicit_require": True}, agent_name="a"
        )
        _content, _firing, err, _debug = _invoke_runtime._invoke_agent(
            spec, "payload", False, effective_prompt="p", plan_options={"_wf_elicit": ask}
        )
        assert isinstance(err, ElicitationUnavailableError)


class TestRunnerAskUserWiring:
    """Full ``run()`` path: elicitation_handler → plan.options → _step_agent → agent."""

    def test_run_end_to_end_with_handler(self, tmp_path, monkeypatch):
        httpx = pytest.importorskip("httpx")
        from wfpy import Port, agent, connect, run, task, workflow

        @task
        class Src:
            class Ports:
                Out = Port[str](direction="out")

            _fired: bool = False

            def action(self) -> str | None:
                if self._fired:
                    return None
                self._fired = True
                return "go"

        @agent(
            prompt="Ask for the color, then answer.",
            model="openai/gpt-4o",
            provider="openai",
            use_skill=False,
            ask_user=True,
        )
        class AskAgent:
            class Ports:
                In = Port[str](direction="in")
                Out = Port[str](direction="out")

        @workflow(outputs={"Result": str})
        def wf():
            src = Src()
            ask = AskAgent()
            connect(src.Out, ask.In)
            connect(ask.Out, "Result")

        responses = [
            {  # the agent asks the user
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "c1",
                                    "type": "function",
                                    "function": {
                                        "name": "ask_user",
                                        "arguments": '{"question": "Favorite color?"}',
                                    },
                                }
                            ],
                        }
                    }
                ]
            },
            {  # ...then emits its output using the reply
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": '{"outputs": {"Out": "blue is the color"}}',
                        }
                    }
                ]
            },
        ]

        class FakeResp:
            def __init__(self, payload):
                self._payload = payload
                self.status_code = 200
                self.text = ""
                self.headers: dict[str, str] = {}

            def json(self):
                return self._payload

            def raise_for_status(self):
                return None

        state = {"n": 0, "seen": None}

        def fake_post(url, json=None, headers=None, timeout=None):
            idx = state["n"]
            state["n"] += 1
            return FakeResp(responses[idx])

        monkeypatch.setattr(httpx, "post", fake_post)

        def handler(req: ElicitationRequest) -> ElicitationResponse:
            state["seen"] = req.question
            return ElicitationResponse(answer="blue")

        outputs = run(
            wf,
            out_dir=str(tmp_path),
            elicitation_handler=handler,
            queue_trace=False,
        )

        assert state["seen"] == "Favorite color?"  # the handler was actually invoked
        # reply-informed output flowed through (workflow outputs collect as a list)
        result = outputs["Result"]
        if isinstance(result, list):
            result = result[-1]
        assert result == "blue is the color"


def test_a_cancel_never_writes_into_a_descriptor_the_close_gave_back(monkeypatch):
    """The cancel's byte is written under the guard that the close takes:
    a question closed, and its descriptors' numbers given to another pipe,
    while the cancel writes its line, leaves that pipe untouched."""
    import os

    from wfpy import _elicitation_runtime as rt

    stop = rt.QuestionStop()
    first_read = stop.wake_fd()
    first_write = stop._pipe[1]
    stop.say_when_cancelled("the run is stopping")
    other: list[tuple[int, int]] = []

    def say(text, end):
        stop.close()
        other.append(os.pipe())

    monkeypatch.setattr(rt, "say_at_a_stop", say)
    stop.cancel()
    read, write = other[0]
    try:
        if {read, write} != {first_read, first_write}:
            pytest.skip("the descriptors' numbers were not given again")
        os.set_blocking(read, False)
        with pytest.raises(BlockingIOError):
            os.read(read, 1)
    finally:
        os.close(read)
        os.close(write)


_VARIATIONS = Path("/usr/share/unicode/emoji/emoji-variation-sequences.txt")


def test_every_standardized_emoji_variation_sequence_keeps_its_selector():
    """Each base of Unicode's emoji variation sequences keeps one selector of
    either style after it, and shows a second; read from the table wfpy
    holds, and that table held to Unicode's file where the system has it."""
    from wfpy._elicitation_runtime import _EMOJI_VARIATION_BASES, _shown

    bases = [
        code for low, high in _EMOJI_VARIATION_BASES for code in range(low, high + 1)
    ]
    assert len(bases) == 371
    for code in bases:
        for selector in ("\ufe0e", "\ufe0f"):
            text = f"a {chr(code)}{selector} b"
            assert _shown(text) == text, hex(code)
            twice = f"{chr(code)}{selector}{selector}"
            assert _shown(twice) == f"{chr(code)}{selector}\\u{ord(selector):04x}", hex(code)
    if _VARIATIONS.is_file():
        listed = set()
        for line in _VARIATIONS.read_text(encoding="utf-8").splitlines():
            fields = line.split("#")[0].split(";")[0].split()
            if fields:
                listed.add(int(fields[0], 16))
        if "Emoji Version 16.0" in _VARIATIONS.read_text(encoding="utf-8"):
            assert listed == set(bases)
