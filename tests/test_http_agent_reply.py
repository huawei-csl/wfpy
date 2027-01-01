"""A conversing `http` agent's request and the end of its reply.

The request holds at most one system message, and that one first: the
agent's prompt and the runtime instruction joined by a blank line, as the
CLI transports join them. Some chat templates refuse any other system
message (Qwen's: "System message must be at the beginning.", which
`mlx_lm.server` answers with a 404). Each path that builds a request is run
against a stand-in that refuses as that server does: the first call, a
conversation's history, a validator's retry, a tool round, a resume, and a
history restored with two system messages in it.

A reply cut at the token limit, stopped by the provider, or with no text
is said: one printed line naming the agent, `replyEnd` in the firing's
debug meta and on its message in the run's records, and the reason in an
error the reply leads to. The firing gives what it gave before.
"""

from __future__ import annotations

import json
import sys
import threading
from collections.abc import Callable, Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("httpx")

from wfpy import File, Port, action, agent, connect, guard, run, task, workflow  # noqa: E402
from wfpy import _agent_io_runtime as io_runtime  # noqa: E402
from wfpy import _invoke_runtime as invoke  # noqa: E402
from wfpy._agent_request_runtime import (  # noqa: E402
    _build_agent_request,
    _one_system_message_first,
    _system_text,
)
from wfpy._agent_tools_runtime import _stream_finish_reason  # noqa: E402

STRICT = "System message must be at the beginning."


def _openai(text: Any, finish: str = "stop", tokens: int = 5, **message: Any) -> dict[str, Any]:
    return {
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": text, **message},
                "finish_reason": finish,
            }
        ],
        "usage": {"prompt_tokens": 10, "completion_tokens": tokens, "total_tokens": 10 + tokens},
    }


Answer = Callable[[int, dict[str, Any]], tuple[int, dict[str, Any]]]


class StandIn:
    """A chat server that records each request's body and answers from a
    script, then by `default`; by default it refuses, as `mlx_lm.server`
    does with a Qwen template, a system message that is not first."""

    def __init__(self) -> None:
        self.bodies: list[dict[str, Any]] = []
        self.script: list[Answer] = []
        self.default: Answer = lambda n, body: (200, _openai(f"reply {n}"))
        stand_in = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args: Any) -> None:
                pass

            def do_POST(self) -> None:  # noqa: N802 - http.server's name
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                stand_in.bodies.append(body)
                status, doc = stand_in._answer(len(stand_in.bodies), body)
                data = json.dumps(doc).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def _answer(self, n: int, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        for at, message in enumerate(body.get("messages") or []):
            if message.get("role") == "system" and at != 0:
                return 404, {"error": STRICT}
        answer = self.script.pop(0) if self.script else self.default
        return answer(n, body)

    @property
    def endpoint(self) -> str:
        return f"http://127.0.0.1:{self.server.server_address[1]}/v1/chat/completions"

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def stand_in(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[StandIn]:
    # No config file of the machine's, and a key that is none.
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("OPENAI_API_KEY", "sk-stand-in-not-a-key")
    monkeypatch.delenv("WF_AGENT_TOOL_AUTH", raising=False)
    server = StandIn()
    yield server
    server.close()


def _systems(body: dict[str, Any]) -> list[int]:
    return [at for at, m in enumerate(body["messages"]) if m.get("role") == "system"]


def _count(items: int) -> Any:
    @task
    class Count:
        _n: int = 0

        class Ports:
            Out = Port[int](direction="out")

        @action(consumes={}, produces={"Out": 1})
        @guard(lambda self: self._n < items)
        def emit(self) -> int:
            self._n += 1
            return self._n

    return Count


def _writer(
    endpoint: str, outputs: tuple[str, ...] = ("Out",), out: Any = str, **kwargs: Any
) -> Any:
    kwargs.setdefault("prompt", "Write one line about the number.")
    kwargs.setdefault("provider", "openai")
    ports: dict[str, Any] = {"In": Port[int](direction="in")}
    for name in outputs:
        ports[name] = Port[out](direction="out", **({"ext": ".txt"} if out is File else {}))
    klass = type("Writer", (), {"Ports": type("Ports", (), ports)})
    return agent(transport="http", model="m", endpoint=endpoint, use_skill=False, **kwargs)(klass)


def _flow(writer: Any, items: int = 1, outputs: tuple[str, ...] = ("Out",)) -> Any:
    count_class = _count(items)

    @workflow(outputs={name: Any for name in outputs})
    def wf() -> None:
        count = count_class()
        w = writer()
        connect(count.Out, w.In)
        for name in outputs:
            connect(getattr(w, name), name)

    return wf


def _run(flow: Any, tmp_path: Path, run_id: str = "r", **kwargs: Any) -> Any:
    return run(flow, out_dir=str(tmp_path / "out"), run_id=run_id, **kwargs)


# ── One system message, first ────────────────────────────────────────────


def test_the_prompt_and_the_instruction_go_in_one_system_message_first() -> None:
    _headers, body = _build_agent_request(
        "openai", "m", "", "The prompt.", "{}", output_ports={"Out": None}
    )
    (system, user) = body["messages"]
    assert system["role"] == "system" and user == {"role": "user", "content": "{}"}
    prompt, instruction = system["content"].split("\n\n", 1)
    assert prompt == "The prompt."
    assert instruction.startswith("You are executing a wfpy @agent task.")


@pytest.mark.parametrize("prompt", ["", "   \n"])
def test_an_agent_with_no_prompt_sends_the_instruction_alone(prompt: str) -> None:
    _headers, body = _build_agent_request(
        "openai", "m", "", prompt, "{}", output_ports={"Out": None}
    )
    assert [m["role"] for m in body["messages"]] == ["system", "user"]
    assert body["messages"][0]["content"].startswith("You are executing a wfpy @agent task.")
    assert _system_text(prompt, "") == ""


def test_anthropic_s_system_blocks_are_as_before() -> None:
    _headers, body = _build_agent_request(
        "anthropic", "claude-x", "", "The prompt.", "{}", output_ports={"Out": None}
    )
    assert [m["role"] for m in body["messages"]] == ["user"]
    assert body["system"][0]["text"] == "The prompt."
    assert body["system"][1]["text"].startswith("You are executing a wfpy @agent task.")


def test_a_list_with_its_system_message_first_or_none_is_left_as_it_is() -> None:
    for messages in (
        [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}],
        [{"role": "user", "content": "u"}, {"role": "assistant", "content": "a"}],
        [],
    ):
        assert _one_system_message_first(messages) is messages


def test_system_messages_after_the_first_are_joined_into_it_in_order() -> None:
    messages = [
        {"role": "system", "content": "The prompt. Answer in French."},
        {"role": "system", "content": "The instruction."},
        {"role": "user", "content": "u1"},
        {"role": "system", "content": "The prompt. Answer in French."},  # equal: left out
        {"role": "assistant", "content": "a1"},
        {"role": "system", "content": [{"type": "text", "text": "French"}]},  # not equal: kept
        {"role": "system", "content": "a"},
        {"role": "system", "content": ""},  # empty: left out
        {"role": "user", "content": "u2"},
    ]
    assert _one_system_message_first(messages) == [
        {
            "role": "system",
            "content": "The prompt. Answer in French.\n\nThe instruction.\n\nFrench\n\na",
        },
        {"role": "user", "content": "u1"},
        {"role": "assistant", "content": "a1"},
        {"role": "user", "content": "u2"},
    ]


def test_the_first_system_message_keeps_its_keys_and_its_parts() -> None:
    """Of the first system message, every key and every part is kept, and
    the later texts are added to it as text parts; of a later one, its text
    only."""
    cached = {"type": "text", "text": "The prompt.", "cache_control": {"type": "ephemeral"}}
    messages = [
        {"role": "user", "content": "u1"},
        {"role": "system", "name": "setup", "content": [cached]},
        {"role": "system", "name": "other", "content": "The instruction."},
    ]
    assert _one_system_message_first(messages) == [
        {
            "role": "system",
            "name": "setup",
            "content": [cached, {"type": "text", "text": "The instruction."}],
        },
        {"role": "user", "content": "u1"},
    ]
    assert messages[1] == {"role": "system", "name": "setup", "content": [cached]}


def test_each_request_of_a_firing_holds_one_system_message_first(
    stand_in: StandIn, tmp_path: Path
) -> None:
    """A conversation of three firings: the second and third send the
    history before them."""
    out = _run(_flow(_writer(stand_in.endpoint, stateful=True), items=3), tmp_path)
    assert out == {"Out": ["reply 1", "reply 2", "reply 3"]}
    assert [len(b["messages"]) for b in stand_in.bodies] == [2, 4, 6]
    assert all(_systems(b) == [0] for b in stand_in.bodies)


def test_a_validator_s_retry_holds_one_system_message_first(
    stand_in: StandIn, tmp_path: Path
) -> None:
    reject = "import sys\nsys.exit(1 if open(sys.argv[1]).read().strip() == 'bad' else 0)\n"
    stand_in.script = [lambda n, body: (200, _openai("bad"))]
    validators = [
        {"cmd": sys.executable, "args": ["-c", reject, "{file}"], "max_repair_attempts": 2}
    ]
    out = _run(_flow(_writer(stand_in.endpoint, out=File, output_validators=validators)), tmp_path)
    assert Path(out["Out"][0]).read_text() == "reply 2"
    assert len(stand_in.bodies) == 2
    assert all(_systems(b) == [0] for b in stand_in.bodies)


def test_a_tool_round_holds_one_system_message_first_and_a_tool_call_is_no_empty_reply(
    stand_in: StandIn, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    call = {
        "id": "call_1",
        "type": "function",
        "function": {"name": "python", "arguments": json.dumps({"code": "print(6 * 7)"})},
    }
    stand_in.script = [lambda n, body: (200, _openai(None, finish="tool_calls", tool_calls=[call]))]
    out = _run(_flow(_writer(stand_in.endpoint)), tmp_path, agent_tool_auth="allow-all")
    assert out == {"Out": ["reply 2"]}
    assert len(stand_in.bodies) == 2 and stand_in.bodies[1]["messages"][-1]["role"] == "tool"
    assert all(_systems(b) == [0] for b in stand_in.bodies)
    assert "warning" not in capsys.readouterr().out


def test_a_restored_history_with_two_system_messages_is_sent_with_one_first(
    stand_in: StandIn, tmp_path: Path
) -> None:
    """wfpy never records a system message in a conversation; a checkpoint
    whose history has two (written by something else) is resumed with
    their texts joined into the first. (A restore drops the messages that
    lead a history before its first user message, as it did before, so
    the two are put after it.)"""
    stand_in.default = lambda n, body: (
        (400, {"error": "refused"}) if n == 2 else (200, _openai(f"reply {n}"))
    )
    with pytest.raises(RuntimeError, match="refused"):
        _run(_flow(_writer(stand_in.endpoint, stateful=True), items=2), tmp_path, "first")
    path = tmp_path / "out" / "first" / "run.wf-checkpoint.json"
    saved = json.loads(path.read_text())
    history = saved["plan"]["actors"]["w"]["chatHistory"]
    assert [m["role"] for m in history] == ["user", "assistant"]
    history[1:1] = [{"role": "system", "content": "Old prompt."}]
    history.append({"role": "system", "content": "Old instruction."})
    path.write_text(json.dumps(saved))
    stand_in.default = lambda n, body: (200, _openai(f"reply {n}"))
    out = _run(
        _flow(_writer(stand_in.endpoint, stateful=True), items=2),
        tmp_path,
        "second",
        resume_from=str(tmp_path / "out" / "first"),
    )
    assert out == {"Out": ["reply 1", "reply 3"]}
    (system, *rest) = stand_in.bodies[-1]["messages"]
    assert _systems(stand_in.bodies[-1]) == [0]
    assert system["content"].startswith("Write one line about the number.\n\nYou are")
    assert system["content"].endswith("\n\nOld prompt.\n\nOld instruction.")
    assert [m["role"] for m in rest] == ["user", "assistant", "user"]


# ── The end of a reply ───────────────────────────────────────────────────


def _cut(n: int, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    """As a thinking model answers when its thinking used every token."""
    return 200, _openai(
        "", finish="length", tokens=4096, reasoning_content="Thinking about it. " * 50
    )


def test_a_reply_cut_with_its_text_only_in_its_reasoning_is_said_and_given_as_before(
    stand_in: StandIn, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    stand_in.default = _cut
    out = _run(_flow(_writer(stand_in.endpoint)), tmp_path, agent_debug=True)
    assert out == {"Out": [""]}
    printed = capsys.readouterr().out
    (line,) = [x for x in printed.splitlines() if "warning:" in x]
    assert line == (
        "[wfpy][agent] w (Writer) warning: the reply was cut at the token limit, its text "
        "only in its reasoning (finish reason length, 4096 completion tokens); the limit is "
        "the server's (wfpy's request sets none), and a model's thinking can use it all"
    )
    end = {
        "finishReason": "length",
        "cut": True,
        "empty": True,
        "completionTokens": 4096,
        "textOnlyInReasoning": True,
    }
    record = json.loads((tmp_path / "out" / "r" / "run.wf-run.json").read_text())
    (writer,) = [a for a in record["actors"] if a.get("chatHistory")]
    # Beside the history, paired with its message by index; not on it.
    assert writer["replyEnds"] == [{**end, "fireCount": 1, "message": 1}]
    assert writer["chatHistory"][1]["role"] == "assistant"
    assert all(
        set(m) <= {"role", "content", "thinking", "replyTimeMs"} for m in writer["chatHistory"]
    )
    debug = [
        json.loads(p.read_text())
        for p in (tmp_path / "out").rglob("*.json")
        if "replyEnd" in p.read_text() and p.name != "run.wf-run.json"
    ]
    assert debug, "replyEnd is in no debug file"


def test_a_reply_cut_with_text_is_said_and_its_text_given(
    stand_in: StandIn, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    stand_in.default = lambda n, body: (200, _openai("half a li", finish="length", tokens=64))
    assert _run(_flow(_writer(stand_in.endpoint)), tmp_path) == {"Out": ["half a li"]}
    assert (
        "warning: the reply was cut at the token limit (finish reason length, 64 completion tokens)"
    ) in capsys.readouterr().out


@pytest.mark.parametrize(
    ("reply", "said"),
    [
        (_openai("", finish="stop"), "the reply has no text (finish reason stop, 5 completion"),
        (
            _openai(None, finish="content_filter"),
            "the reply was stopped by the provider, with no text (finish reason content_filter",
        ),
    ],
)
def test_a_reply_with_no_text_or_stopped_is_said(
    stand_in: StandIn,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    reply: dict[str, Any],
    said: str,
) -> None:
    stand_in.default = lambda n, body: (200, reply)
    assert _run(_flow(_writer(stand_in.endpoint)), tmp_path) == {"Out": [""]}
    assert f"w (Writer) warning: {said}" in capsys.readouterr().out


def test_a_reply_end_is_kept_beside_the_history_and_sent_to_no_provider(
    stand_in: StandIn, tmp_path: Path
) -> None:
    """The first reply cut with text, the third firing refused: the
    checkpoint's and the journal's messages hold only the keys a wfpy that
    does not know ``replyEnd`` writes, and the reply end is beside them
    (``replyEnds``), paired with its message by index. A resume takes it
    back with its message, and no request carries it."""
    stand_in.default = lambda n, body: (
        (400, {"error": "refused"})
        if n == 3
        else (200, _openai("cut reply", finish="length", tokens=4096))
        if n == 1
        else (200, _openai(f"reply {n}"))
    )
    with pytest.raises(RuntimeError, match="refused"):
        _run(_flow(_writer(stand_in.endpoint, stateful=True), items=4), tmp_path, "first")
    first = tmp_path / "out" / "first"
    end = {
        "finishReason": "length",
        "cut": True,
        "empty": False,
        "completionTokens": 4096,
        "fireCount": 1,
        "message": 1,
    }
    saved = json.loads((first / "run.wf-checkpoint.json").read_text())["plan"]["actors"]["w"]
    assert saved["replyEnds"] == [end]
    journal = [
        json.loads(line) for line in (first / "run.wf-journal.jsonl").read_text().splitlines()
    ]
    stored = [saved["chatHistory"]] + [e["chatHistory"] for e in journal if "chatHistory" in e]
    assert len(stored) == 3, "the journal holds a history for each of the two firings"
    assert [e["replyEnds"] for e in journal if "replyEnds" in e] == [[end], [end]]
    for history in stored:
        for message in history:
            assert set(message) <= {"role", "content", "replyTimeMs", "thinking"}, message
    assert '"replyEnd"' not in (first / "run.wf-journal.jsonl").read_text()

    stand_in.default = lambda n, body: (200, _openai(f"reply {n}"))
    out = _run(
        _flow(_writer(stand_in.endpoint, stateful=True), items=4),
        tmp_path,
        "second",
        resume_from=str(first),
    )
    assert out["Out"][-1] == "reply 5"
    for body in stand_in.bodies[3:]:
        for message in body["messages"]:
            assert set(message) <= {"role", "content"}, message
    record = json.loads((tmp_path / "out" / "second" / "run.wf-run.json").read_text())
    (writer,) = [a for a in record["actors"] if a.get("chatHistory")]
    assert writer["replyEnds"] == [end]
    assert writer["chatHistory"][1]["content"] == "cut reply"


def test_the_parse_error_keeps_its_type_with_the_reason_added(
    stand_in: StandIn, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The error the parse raised, its type and its fields kept, its
    message saying why the reply ended."""
    import wfpy.runner as runner_module

    def parse(*args: Any, **kwargs: Any) -> Any:
        raise json.JSONDecodeError("Expecting value", "{not json", 1)

    stand_in.default = lambda n, body: (200, _openai("{not json", finish="length", tokens=64))
    with monkeypatch.context() as patched:
        patched.setattr(runner_module, "_parse_agent_outputs", parse)
        with pytest.raises(json.JSONDecodeError) as decode:
            _run(
                _flow(_writer(stand_in.endpoint, outputs=("A", "B")), outputs=("A", "B")),
                tmp_path,
                "r0",
            )
    assert type(decode.value) is json.JSONDecodeError and decode.value.pos == 1
    assert str(decode.value) == (
        "Expecting value: line 1 column 2 (char 1) (the reply was cut at the token limit "
        "(finish reason length, 64 completion tokens))"
    )
    # A reply that is no JSON object gives no port a value: the firing fails
    # as a node's rule, the reason said beside what is wrong.
    from wfpy._node_rules import NodeRuleBroken

    with pytest.raises(NodeRuleBroken) as cut:
        _run(_flow(_writer(stand_in.endpoint, outputs=("A", "B")), outputs=("A", "B")), tmp_path)
    stand_in.default = lambda n, body: (200, _openai("{not json"))
    with pytest.raises(NodeRuleBroken) as whole:
        _run(
            _flow(_writer(stand_in.endpoint, outputs=("A", "B")), outputs=("A", "B")),
            tmp_path,
            "r2",
        )
    lacks = "w.A and w.B have no value in the agent's reply"
    assert str(whole.value).startswith(lacks + ". ")
    assert str(cut.value) == str(whole.value).replace(
        lacks,
        f"{lacks} (the reply was cut at the token limit (finish reason length, 64 "
        "completion tokens))",
        1,
    )


def test_a_whole_reply_says_nothing(
    stand_in: StandIn, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _run(_flow(_writer(stand_in.endpoint)), tmp_path) == {"Out": ["reply 1"]}
    assert "warning" not in capsys.readouterr().out
    record = (tmp_path / "out" / "r" / "run.wf-run.json").read_text()
    assert "replyEnd" not in record


def test_the_reason_is_in_the_parse_failure_and_in_the_error_it_ends_in(
    stand_in: StandIn, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Two output ports need a JSON reply: an empty one fails the parse,
    each re-prompt says why, and so does the error at the end."""
    from wfpy._node_rules import NodeRuleBroken

    stand_in.default = _cut
    with pytest.raises(
        NodeRuleBroken,
        match=r"\(the reply was cut at the token limit, its text "
        r"only in its reasoning \(finish reason length, 4096 completion tokens\)\)",
    ):
        _run(_flow(_writer(stand_in.endpoint, outputs=("A", "B")), outputs=("A", "B")), tmp_path)
    printed = capsys.readouterr().out
    assert (
        "output parse failed (the reply was cut at the token limit, its text only in "
        "its reasoning (finish reason length, 4096 completion tokens)), re-prompting"
    ) in printed


def test_anthropic_s_stop_reason_is_read(
    stand_in: StandIn,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-stand-in-not-a-key")
    stand_in.default = lambda n, body: (
        200,
        {
            "content": [{"type": "text", "text": "half"}],
            "stop_reason": "max_tokens",
            "usage": {"input_tokens": 10, "output_tokens": 1024},
        },
    )
    flow = _flow(_writer(stand_in.endpoint, provider="anthropic"))
    assert _run(flow, tmp_path) == {"Out": ["half"]}
    assert (
        "warning: the reply was cut at the token limit (finish reason max_tokens, 1024 "
        "completion tokens); the limit is wfpy's own: its request sets max_tokens to 4096, "
        "and a model's thinking can use it all"
    ) in capsys.readouterr().out


def test_anthropic_s_paused_turn_is_said(
    stand_in: StandIn,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-stand-in-not-a-key")
    stand_in.default = lambda n, body: (
        200,
        {
            "content": [{"type": "text", "text": "So far"}],
            "stop_reason": "pause_turn",
            "usage": {"input_tokens": 10, "output_tokens": 30},
        },
    )
    flow = _flow(_writer(stand_in.endpoint, provider="anthropic"))
    assert _run(flow, tmp_path) == {"Out": ["So far"]}
    (line,) = [x for x in capsys.readouterr().out.splitlines() if "warning:" in x]
    assert line == (
        "[wfpy][agent] w (Writer) warning: the provider paused the turn, so the reply may be "
        "unfinished (finish reason pause_turn, 30 completion tokens)"
    )


def test_ollama_s_hint_names_the_thinking_wfpy_asks_for(
    stand_in: StandIn, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Ollama's endpoint for wfpy is its OpenAI-shaped one."""
    stand_in.default = lambda n, body: (
        200,
        _openai("", finish="length", tokens=128, reasoning="Hm. " * 40),
    )
    flow = _flow(_writer(stand_in.endpoint, provider="ollama"))
    assert _run(flow, tmp_path) == {"Out": [""]}
    assert stand_in.bodies[0]["think"] is True
    (line,) = [x for x in capsys.readouterr().out.splitlines() if "warning:" in x]
    assert line.endswith(
        "(finish reason length, 128 completion tokens); the limit is the server's (wfpy's "
        "request sets none), and the model's thinking, which wfpy's request asks for "
        '("think": true), can use it all'
    )


@pytest.mark.parametrize(
    ("provider", "stream", "reason"),
    [
        (
            "openai",
            'data: {"choices":[{"delta":{"content":"a"},"finish_reason":null}]}\n\n'
            'data: {"choices":[{"delta":{},"finish_reason":"length"}]}\n\ndata: [DONE]\n\n',
            "length",
        ),
        (
            "anthropic",
            'event: message_delta\ndata: {"type":"message_delta",'
            '"delta":{"stop_reason":"max_tokens"}}\n\n',
            "max_tokens",
        ),
        (
            "ollama",
            '{"message":{"content":"a"},"done":false}\n{"done":true,"done_reason":"length"}\n',
            "length",
        ),
        ("openai", 'data: {"choices":[{"delta":{"content":"a"}}]}\n\n', None),
    ],
)
def test_a_stream_s_last_chunk_says_why_it_ended(
    provider: str, stream: str, reason: str | None
) -> None:
    assert _stream_finish_reason(provider, stream) == reason


def test_an_acp_agent_s_stop_reason_is_said_and_its_empty_text_is_not() -> None:
    end = invoke.reply_end_of_firing("acp", "", {"acpStopReason": "max_tokens"})
    assert end == {"finishReason": "max_tokens", "cut": True, "empty": True}
    assert invoke.reply_end_hint(end, "acp") == "; the limit is the agent's own"
    turn = invoke.reply_end_of_firing("acp", "x", {"acpStopReason": "max_turn_requests"})
    assert turn == {
        "finishReason": "max_turn_requests",
        "cut": False,
        "empty": False,
        "turnLimit": True,
    }
    assert invoke.describe_reply_end(turn) == (
        "the agent's turn reached its limit on model requests (finish reason max_turn_requests)"
    )
    assert invoke.reply_end_hint(turn, "acp") == ""
    assert invoke.reply_end_of_firing("acp", "x", {"acpStopReason": "refusal"}) == {
        "finishReason": "refusal",
        "cut": False,
        "empty": False,
        "stopped": True,
    }
    # An ACP agent may write its outputs as files and say nothing.
    assert invoke.reply_end_of_firing("acp", "", {"acpStopReason": "end_turn"}) is None
    assert invoke.reply_end_of_firing("mock", "", {}) is None
    assert invoke.reply_end_of_firing("local", "", {}) is None


# ── The summary of a conversation ────────────────────────────────────────


class _Reply:
    def __init__(self, doc: dict[str, Any]) -> None:
        self.doc = doc

    def raise_for_status(self) -> None:
        pass

    def json(self) -> dict[str, Any]:
        return self.doc


def _history(n: int) -> list[dict[str, Any]]:
    return [{"role": "user" if i % 2 == 0 else "assistant", "content": f"m{i}"} for i in range(n)]


def test_a_summary_with_no_text_is_a_failed_summary_and_the_history_is_trimmed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import httpx

    monkeypatch.setattr(httpx, "post", lambda *a, **k: _Reply(_openai(None, finish="length")))
    history = _history(6)
    io_runtime.summarize_chat_history(history, 3, "openai", "m", "http://x", "")
    # The sliding trim's: the last three, less the assistant's that leads.
    assert [m["content"] for m in history] == ["m4", "m5"]


@pytest.mark.parametrize(
    ("summary", "said"),
    [
        (
            _openai(None, finish="length", tokens=1024),
            "the summary of the chat history has no text (finish reason length, wfpy's "
            "request sets max_tokens to 1024 for a summary); the history is trimmed to its "
            "newest messages instead",
        ),
        (
            _openai("A summary that was", finish="length", tokens=1024),
            "the summary of the chat history was cut at wfpy's limit of 1024 tokens for a "
            "summary (finish reason length); it is kept as it is",
        ),
    ],
    ids=["empty", "cut"],
)
def test_a_summary_s_warning_names_the_agent_once_in_a_run(
    stand_in: StandIn,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    summary: dict[str, Any],
    said: str,
) -> None:
    """Five firings of a budget of three: a summary after each of the last
    ones, each cut or empty; one line, naming the agent, without verbose."""
    stand_in.default = lambda n, body: (
        (200, summary) if body.get("max_tokens") == 1024 else (200, _openai(f"reply {n}"))
    )
    writer = _writer(
        stand_in.endpoint, stateful=True, context_budget=3, truncation_strategy="summarize"
    )
    _run(_flow(writer, items=5), tmp_path)
    assert sum(b.get("max_tokens") == 1024 for b in stand_in.bodies) > 1
    lines = [x for x in capsys.readouterr().out.splitlines() if "warning:" in x]
    assert lines == [f"[wfpy][agent] w (Writer) warning: {said}"]


def test_a_summary_cut_at_its_limit_is_kept_and_said(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    import httpx

    sent: list[dict[str, Any]] = []

    def post(url: str, json: dict[str, Any], **kwargs: Any) -> _Reply:
        sent.append(json)
        return _Reply(_openai("A summary that was", finish="length"))

    monkeypatch.setattr(httpx, "post", post)
    history = _history(6)
    io_runtime.summarize_chat_history(history, 3, "openai", "m", "http://x", "")
    assert history[0]["content"] == "[Summary of prior conversation]\nA summary that was"
    assert [m["content"] for m in history[1:]] == ["m4", "m5"]
    assert "the summary of the chat history was cut" in caplog.text
    assert _systems(sent[0]) == [0]
