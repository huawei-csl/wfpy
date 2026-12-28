"""Faults of wfpy's ACP client, the same on SDK 1.1 and 1.2.

- The agent's stderr was never read. asyncio buffers 20 MB of it (twice the
  reader's limit); past that the agent blocks on its next write, and its turn
  was silent until the stuck detector gave it up (300 s, five times, by
  default). It is read to its end, its last bytes kept for the error of a
  turn that fails and for `--agent-debug`.
- A `session/update` of a kind the SDK's schema does not know was logged as
  an unhandled error with its traceback, on every update of that kind.
- The terminal methods answered as if a terminal ran (a made-up id, an exit
  code of 0), and the answer to `terminal/output` did not validate; the file
  system's read and wrote any path for any caller; an extension request was
  answered `{}`. wfpy advertises no terminal and no file system, and offers
  no extension method: each is refused as a method not found.
- A quota the agent reports used up was said nowhere (SDK 1.1 has no route
  for `quota/status_update`, 1.2 drops it), and a prompt refused for quota
  failed as any other error, then went to the OpenCode CLI.
"""

from __future__ import annotations

import asyncio
import gc
import logging
import os
import shlex
import sys
import time
import types
from pathlib import Path

import pytest

pytest.importorskip("acp")

from wfpy import _agent_cli_runtime as rt
from wfpy import _agent_text, acp_client
from wfpy._agent_text import AgentText, secret_name, secret_values
from wfpy.acp_client import SimpleClient, _drop_unrouted_notifications

FAKE_AGENT = Path(__file__).resolve().parent / "fake_acp_agent.py"
PORTS = {"Out": types.SimpleNamespace(port_type=str, ext="")}


def _spec():
    return types.SimpleNamespace(
        prompt="Answer.", transport="opencode-acp", model=None, stateful=False,
        ask_user=False, cli_tools_mode="wfpy-none", provider=None, endpoint=None,
        timeout_ms=10000, claude_agent=None, skill=None, connector="", mode="", variant="",
    )


def _fire(log: Path, *agent_args: str, options: dict | None = None, opencode: bool = False):
    """One firing over the fake agent. It is not OpenCode unless `opencode`:
    its error is the firing's, with no CLI to fall back on. The stuck
    detector gives a blocked agent up after 20 s, not 25 minutes."""
    command = shlex.join([sys.executable, str(FAKE_AGENT), str(log), *agent_args])
    return rt._invoke_agent_opencode_acp(
        _spec(), "payload", False, effective_prompt="Answer.", output_ports=PORTS,
        plan_options={"agent_cli_acp_command": command,
                      "agent_cli_opencode_command": sys.executable if opencode else "opencode",
                      "acp_stuck_timeout_ms": 20000, "acp_stuck_retries": 1, **(options or {})},
    )


def _agents_running(log: Path) -> list[int]:
    """The fake agents of this test still running: those whose command line
    names its log."""
    found = []
    for pid in os.listdir("/proc"):
        if not pid.isdigit():
            continue
        try:
            cmdline = Path(f"/proc/{pid}/cmdline").read_bytes()
            state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
        except OSError:
            continue
        if str(log).encode() in cmdline and state != "Z":
            found.append(int(pid))
    return found


@pytest.fixture
def unraisable(monkeypatch):
    """What the interpreter could not raise (a transport closed after its
    loop: `Exception ignored in ... Event loop is closed`), collected."""
    seen: list[str] = []

    def hook(u):
        seen.append(f"{u.exc_type.__name__}: {u.exc_value} in {u.object!r}")

    monkeypatch.setattr(sys, "unraisablehook", hook)
    yield seen


def _nothing_left(log: Path, unraisable: list[str]) -> None:
    gc.collect()
    assert unraisable == []
    deadline = time.monotonic() + 5
    while _agents_running(log) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert _agents_running(log) == []


needs_proc = pytest.mark.skipif(not Path("/proc/self/cmdline").exists(),
                                reason="finds the agents by /proc")


@needs_proc
class TestTheAgentsStderr:
    def test_an_agent_that_writes_30_mb_to_stderr_answers_its_turn(self, tmp_path, unraisable):
        log = tmp_path / "agent.jsonl"
        text, _, error, meta = _fire(log, "--stderr-mb", "30")
        assert error is None
        assert '"reply 1"' in text
        said = meta["stderr"]
        # The last bytes, from the start of a line, and how many came before.
        assert said.endswith("stderr done")
        assert said.startswith("[") and " bytes before]\n" in said
        dropped = int(said[1:said.index(" bytes")])
        kept = said.split("\n", 1)[1]
        assert dropped + len(kept) + 1 == 30 * 1024 * 1024 + len("stderr done\n")
        assert len(kept) <= acp_client.STDERR_TAIL_BYTES
        _nothing_left(log, unraisable)

    def test_the_tail_is_in_the_error_of_an_agent_that_exits(self, tmp_path, unraisable):
        log = tmp_path / "agent.jsonl"
        _, _, error, meta = _fire(log, "--die", "loading the model: no such file")
        message = str(error)
        assert message.startswith("ACP agent '")
        assert message.endswith(
            "The agent's stderr ended with:\n"
            "loading the model: no such file\nfatal: the agent gives up"
        )
        assert meta["stderr"] == "loading the model: no such file\nfatal: the agent gives up"
        assert "The agent's stderr ended with:" in meta["acpError"]
        _nothing_left(log, unraisable)

    def test_a_secret_wfpy_gave_the_agent_is_masked(self, tmp_path, monkeypatch, unraisable):
        log = tmp_path / "agent.jsonl"
        monkeypatch.setenv("WFPY_TEST_API_KEY", "sk-from-the-environment-0123")
        _, _, error, meta = _fire(
            log, "--die", "refused sk-from-the-environment-0123 and wf-config-value-4567",
            options={"_wf_env": {"PLAIN_SETTING": "wf-config-value-4567"}},
        )
        # The agent's command line, which the error names, carries the text
        # here: only what it said on stderr is held.
        marker = "The agent's stderr ended with:\n"
        for said in (str(error).split(marker)[1], meta["acpError"].split(marker)[1],
                     meta["stderr"]):
            assert said == "refused <WFPY_TEST_API_KEY> and <PLAIN_SETTING>\n" \
                           "fatal: the agent gives up"
        _nothing_left(log, unraisable)

    def test_an_agent_that_says_nothing_adds_nothing(self, tmp_path, unraisable):
        log = tmp_path / "agent.jsonl"
        _, _, error, meta = _fire(log)
        assert error is None
        assert "stderr" not in meta
        _nothing_left(log, unraisable)


@needs_proc
class TestTheReaderEndsWithTheAgent:
    """The reader of the agent's stderr has ended when the client returns,
    on each path it closes by, and nothing of the turn is left pending."""

    @staticmethod
    def _run(log: Path, *agent_args: str, cancel_when_started: Path | None = None,
             stuck_timeout: int = 20) -> tuple[object, list[str]]:
        argv = [sys.executable, str(FAKE_AGENT), str(log), *agent_args]

        async def main():
            turn = asyncio.ensure_future(acp_client.invoke_opencode_acp(
                "Answer.", cwd=str(log.parent), agent_argv=argv,
                stuck_timeout=stuck_timeout, max_retries=1))
            if cancel_when_started is not None:
                deadline = time.monotonic() + 20
                while not (cancel_when_started / "started").exists():
                    assert time.monotonic() < deadline, "the agent's turn did not start"
                    await asyncio.sleep(0.05)
                turn.cancel()
            outcome = (await asyncio.gather(turn, return_exceptions=True))[0]
            pending = [repr(t) for t in asyncio.all_tasks() if t is not asyncio.current_task()]
            return outcome, pending

        return asyncio.run(main())

    def test_an_answered_turn(self, tmp_path, unraisable):
        log = tmp_path / "agent.jsonl"
        outcome, pending = self._run(log, "--stderr-mb", "1")
        assert isinstance(outcome, dict) and outcome["stderr"].endswith("stderr done")
        assert pending == []
        _nothing_left(log, unraisable)

    def test_an_agent_that_dies(self, tmp_path, unraisable):
        log = tmp_path / "agent.jsonl"
        outcome, pending = self._run(log, "--die", "out of memory")
        assert isinstance(outcome, Exception)
        assert outcome.agent_stderr == "out of memory\nfatal: the agent gives up"
        assert pending == []
        _nothing_left(log, unraisable)

    def test_a_turn_cancelled_by_its_caller(self, tmp_path, unraisable):
        """A stop of the run cancels the caller."""
        log = tmp_path / "agent.jsonl"
        held = tmp_path / "held"
        held.mkdir()
        outcome, pending = self._run(log, "--stderr-mb", "1", "--hold", str(held),
                                     cancel_when_started=held)
        assert isinstance(outcome, asyncio.CancelledError)
        assert pending == []
        _nothing_left(log, unraisable)

    def test_an_agent_that_leaves_its_stderr_open(self, tmp_path, unraisable):
        """A process the agent started keeps the pipe open after the agent
        has ended: the reader is given `_AGENT_END_S` and then stopped."""
        log = tmp_path / "agent.jsonl"
        left = tmp_path / "left"
        left.mkdir()
        started = time.monotonic()
        try:
            outcome, pending = self._run(log, "--leave-child", str(left))
            assert isinstance(outcome, dict) and '"reply 1"' in outcome["text"]
            assert pending == []
            assert time.monotonic() - started < 15
            _nothing_left(log, unraisable)
        finally:
            child = left / "child"
            if child.exists():
                try:
                    os.kill(int(child.read_text()), 9)
                except ProcessLookupError:
                    pass

    def test_a_turn_given_up_as_stuck(self, tmp_path, unraisable):
        log = tmp_path / "agent.jsonl"
        held = tmp_path / "held"
        held.mkdir()
        outcome, pending = self._run(log, "--hold", str(held), stuck_timeout=1)
        assert isinstance(outcome, TimeoutError)
        assert pending == []
        _nothing_left(log, unraisable)


class TestTheTail:
    def test_it_keeps_the_last_bytes_from_a_line_start(self):
        tail = acp_client.StderrTail(limit=10)
        tail.feed(b"first line\nsecond\nthird\n")
        assert tail.total == 24
        assert tail.text() == "[18 bytes before]\nthird"

    def test_a_tail_of_one_line_is_kept_as_it_is(self):
        tail = acp_client.StderrTail(limit=4)
        tail.feed(b"abcdefgh")
        assert tail.text() == "[4 bytes before]\nefgh"

    def test_bytes_that_are_not_utf8_are_replaced(self):
        tail = acp_client.StderrTail()
        tail.feed(b"caf\xe9\n")
        assert tail.text() == "caf\ufffd"


class _Transport:
    """A transport of queues: what the agent sends is put in `inbox`, the
    client's replies are kept by id."""

    def __init__(self, replies_awaited: int):
        self.inbox: asyncio.Queue = asyncio.Queue()
        self.replies: dict = {}
        self.awaited = replies_awaited
        self.replied = asyncio.Event()

    async def send(self, message):
        if "id" in message and "method" not in message:
            self.replies[message["id"]] = message
            if len(self.replies) == self.awaited:
                self.replied.set()

    async def receive(self):
        return await self.inbox.get()

    async def close(self):
        pass


def _through_the_connection(messages: list[dict], replies_awaited: int = 1):
    """The messages, as an agent's lines, through the SDK's own connection
    and wfpy's wrapper: the client and the replies by id. The last message is
    a request: a notification is handled to its end in one step of the loop,
    and a reply takes several, so its reply is sent after the notifications
    before it were handled."""
    from acp.client.connection import ClientSideConnection

    async def drive():
        transport = _Transport(replies_awaited)
        client = SimpleClient()
        connection = ClientSideConnection(client, transport)
        _drop_unrouted_notifications(connection)
        for message in messages:
            transport.inbox.put_nowait(message)
        await asyncio.wait_for(transport.replied.wait(), timeout=10)
        await connection.close()
        return client, transport.replies

    return asyncio.run(drive())


def _notification(method: str, params: dict) -> dict:
    return {"jsonrpc": "2.0", "method": method, "params": params}


def _update(update: dict) -> dict:
    return _notification("session/update", {"sessionId": "s", "update": update})


_LAST = {"jsonrpc": "2.0", "id": 99, "method": "wfpy/never_heard_of", "params": {}}


def _warnings(caplog) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]


class TestAnUpdateOfAKindTheSdkDoesNotKnow:
    def test_it_is_named_once_a_kind_and_the_turn_goes_on(self, caplog):
        messages = [
            _update({"sessionUpdate": "brand_new_kind", "detail": 1}),
            _update({"sessionUpdate": "brand_new_kind", "detail": 2}),
            _update({"sessionUpdate": "agent_message_chunk",
                     "content": {"type": "text", "text": "an answer"}}),
            _update({"sessionUpdate": "other_new_kind"}),
            _LAST,
        ]
        with caplog.at_level("INFO"):
            client, replies = _through_the_connection(messages)
        assert client.response_text == "an answer"
        assert replies[99]["error"]["code"] == -32601
        unknown = "The agent sent a session update of a kind wfpy does not know: {} (ignored)"
        assert _warnings(caplog) == [unknown.format("brand_new_kind"),
                                     unknown.format("other_new_kind")]
        assert not [r for r in caplog.records if r.exc_info]

    def test_a_known_kind_that_does_not_validate_keeps_its_traceback(self, caplog):
        """Not an agent newer than the SDK: one that sent a broken update."""
        messages = [_update({"sessionUpdate": "agent_message_chunk"}), _LAST]
        with caplog.at_level("INFO"):
            _through_the_connection(messages)
        assert [r.levelname for r in caplog.records if r.exc_info] == ["ERROR"]

    @needs_proc
    def test_from_an_agent_process(self, tmp_path, caplog):
        """The fake agent sends two updates of a new kind before its answer."""
        log = tmp_path / "agent.jsonl"
        with caplog.at_level("INFO"):
            text, _, error, _ = _fire(log, "--unknown-update", "agent_mood")
        assert error is None and '"reply 1"' in text
        said = [r.getMessage() for r in caplog.records
                if r.name == "wfpy.acp_client" and r.levelno >= logging.WARNING]
        assert said == [
            "The agent sent a session update of a kind wfpy does not know: agent_mood (ignored)"
        ]
        assert not [r for r in caplog.records if r.exc_info]


_TERMINAL_CALLS = [
    ("terminal/create", {"sessionId": "s", "command": "ls"}),
    ("terminal/output", {"sessionId": "s", "terminalId": "t"}),
    ("terminal/wait_for_exit", {"sessionId": "s", "terminalId": "t"}),
    ("terminal/kill", {"sessionId": "s", "terminalId": "t"}),
    ("terminal/release", {"sessionId": "s", "terminalId": "t"}),
]


class TestTheTerminalMethods:
    """wfpy advertises no terminal; an agent MUST NOT call a terminal method
    then (the protocol's Terminals page). One that does is told the method
    is not available, the JSON-RPC error for it."""

    def test_wfpy_advertises_no_terminal(self):
        from acp.client.connection import ClientSideConnection

        sent: list[dict] = []

        class Transport(_Transport):
            async def send(self, message):
                sent.append(message)
                await self.inbox.put({"jsonrpc": "2.0", "id": message["id"],
                                      "result": {"protocolVersion": 1}})

        async def drive():
            connection = ClientSideConnection(SimpleClient(), Transport(0))
            await connection.initialize(protocol_version=1, client_capabilities=None,
                                        client_info=None)
            await connection.close()

        asyncio.run(drive())
        capabilities = sent[0]["params"].get("clientCapabilities", {})
        assert not capabilities.get("terminal", False)
        fs = capabilities.get("fs", {})
        assert not fs.get("readTextFile", False) and not fs.get("writeTextFile", False)

    @pytest.mark.parametrize("method, params", _TERMINAL_CALLS,
                             ids=[m for m, _ in _TERMINAL_CALLS])
    def test_each_is_refused_as_a_method_not_found(self, method, params, caplog):
        request = {"jsonrpc": "2.0", "id": 1, "method": method, "params": params}
        with caplog.at_level("INFO"):
            _, replies = _through_the_connection([request])
        assert "result" not in replies[1]
        assert replies[1]["error"] == {"code": -32601, "message": "Method not found",
                                       "data": {"method": method}}
        assert _warnings(caplog) == [
            f"The agent called {method}, and wfpy offers no terminal (refused)"
        ]

    def test_the_warning_is_once_a_method_and_connection(self, caplog):
        requests = [{"jsonrpc": "2.0", "id": n, "method": "terminal/create",
                     "params": {"sessionId": "s", "command": "ls"}} for n in (1, 2)]
        with caplog.at_level("INFO"):
            _, replies = _through_the_connection(requests, 2)
        assert [replies[n]["error"]["code"] for n in (1, 2)] == [-32601, -32601]
        assert len(_warnings(caplog)) == 1


class TestTheFileSystemAndExtensionMethods:
    """wfpy advertises `fs` false, so an agent MUST NOT call `fs/*`. These
    read and wrote any path from wfpy's process, outside whatever confines
    the agent; an extension request was answered `{}`. Each is refused."""

    def test_a_read_of_a_file_that_exists_is_refused(self, tmp_path, caplog):
        secret = tmp_path / "notes.txt"
        secret.write_text("the content of the file", encoding="utf-8")
        requests = [{"jsonrpc": "2.0", "id": n, "method": "fs/read_text_file",
                     "params": {"sessionId": "s", "path": str(secret)}} for n in (1, 2)]
        with caplog.at_level("INFO"):
            _, replies = _through_the_connection(requests, 2)
        for n in (1, 2):
            assert replies[n]["error"] == {"code": -32601, "message": "Method not found",
                                           "data": {"method": "fs/read_text_file"}}
        assert "the content of the file" not in repr(replies)
        assert _warnings(caplog) == [
            "The agent called fs/read_text_file, and wfpy offers no file system access (refused)"
        ]

    def test_a_write_makes_no_file_and_no_folder(self, tmp_path, caplog):
        target = tmp_path / "made" / "by" / "the-agent.txt"
        request = {"jsonrpc": "2.0", "id": 1, "method": "fs/write_text_file",
                   "params": {"sessionId": "s", "path": str(target), "content": "written"}}
        with caplog.at_level("INFO"):
            _, replies = _through_the_connection([request])
        assert replies[1]["error"] == {"code": -32601, "message": "Method not found",
                                       "data": {"method": "fs/write_text_file"}}
        assert not (tmp_path / "made").exists()
        assert _warnings(caplog) == [
            "The agent called fs/write_text_file, and wfpy offers no file system access (refused)"
        ]

    def test_an_extension_request_is_refused(self, caplog):
        request = {"jsonrpc": "2.0", "id": 1, "method": "_vendor/do_something",
                   "params": {"x": 1}}
        with caplog.at_level("INFO"):
            _, replies = _through_the_connection([request])
        assert replies[1]["error"] == {"code": -32601, "message": "Method not found",
                                       "data": {"method": "_vendor/do_something"}}
        assert _warnings(caplog) == ["Extension method not implemented: vendor/do_something"]

    def test_an_extension_notification_is_still_passed_over(self, caplog):
        messages = [_notification("_vendor/said_something", {}), _LAST]
        with caplog.at_level("INFO"):
            _, replies = _through_the_connection(messages)
        assert _warnings(caplog) == [
            "Extension notification not implemented: vendor/said_something"
        ]


_SPENT = {
    "poolId": "plan", "label": "Plan usage", "state": "exhausted",
    "description": "Your plan's limit is reached",
    "meters": [{"meterId": "5h", "label": "5-hour limit", "status": "exceeded",
                "resetsAt": "2026-12-28T03:00:00Z"},
               {"meterId": "week", "label": "Weekly limit", "status": "ok"}],
    "url": "https://example.invalid/usage",
}
_SPENT_SAID = ("The agent says its quota Plan usage is used up: Your plan's limit is reached; "
               "5-hour limit exceeded, resets at 2026-12-28T03:00:00Z; "
               "https://example.invalid/usage")


def _quota(*pools) -> dict:
    return _notification("quota/status_update", {"pools": list(pools)})


class TestAQuotaThatRanOut:
    def test_a_pool_used_up_is_said_once_a_pool_and_state(self, caplog):
        fine = {"poolId": "extra", "label": "Extra credits", "state": "available", "meters": []}
        messages = [
            _quota(_SPENT, fine),
            _quota(_SPENT, fine),
            _quota({**_SPENT, "state": "unavailable"}),
            _quota({"poolId": "odd", "state": "paused_by_provider", "meters": []}),
            _update({"sessionUpdate": "agent_message_chunk",
                     "content": {"type": "text", "text": "an answer"}}),
            _LAST,
        ]
        with caplog.at_level("DEBUG"):
            client, _ = _through_the_connection(messages)
        assert client.response_text == "an answer"
        # Read whole: no update was given up on.
        assert not [r for r in caplog.records if "quota update not read" in r.getMessage()]
        assert _warnings(caplog) == [
            _SPENT_SAID,
            "The agent says its quota Plan usage is not available (unavailable): "
            "Your plan's limit is reached; 5-hour limit exceeded, resets at "
            "2026-12-28T03:00:00Z; https://example.invalid/usage",
            "The agent says its quota odd is not available (paused_by_provider)",
        ]
        assert not [r for r in caplog.records if r.exc_info]

    def test_a_pool_available_again_is_said_when_it_runs_out_again(self, caplog):
        messages = [_quota(_SPENT), _quota({**_SPENT, "state": "available"}), _quota(_SPENT), _LAST]
        with caplog.at_level("INFO"):
            _through_the_connection(messages)
        assert _warnings(caplog) == [_SPENT_SAID, _SPENT_SAID]

    def test_nothing_for_pools_that_are_fine_or_say_no_state(self, caplog):
        messages = [_quota({"poolId": "a", "state": "available", "meters": []},
                           {"poolId": "b", "meters": []}), _quota(), _LAST]
        with caplog.at_level("INFO"):
            _through_the_connection(messages)
        assert _warnings(caplog) == []

    def test_an_update_that_does_not_read_fails_nothing(self, caplog):
        messages = [
            _notification("quota/status_update", {"pools": "none"}),
            _notification("quota/status_update", {"pools": [3, None, {"state": "exhausted"}]}),
            {"jsonrpc": "2.0", "method": "quota/status_update"},
            _update({"sessionUpdate": "agent_message_chunk",
                     "content": {"type": "text", "text": "an answer"}}),
            _LAST,
        ]
        with caplog.at_level("INFO"):
            client, _ = _through_the_connection(messages)
        assert client.response_text == "an answer"
        assert _warnings(caplog) == []
        assert not [r for r in caplog.records if r.exc_info]

    @needs_proc
    @pytest.mark.parametrize("opencode", [False, True], ids=["agent", "opencode"])
    def test_a_prompt_refused_for_quota_says_it_is_the_quota(self, tmp_path, caplog, monkeypatch,
                                                              opencode):
        """And OpenCode's CLI is not tried: it would meet the same quota."""
        cli_calls: list[object] = []
        monkeypatch.setattr(rt, "_invoke_agent_opencode_cli",
                            lambda *a, **k: cli_calls.append(a) or ("", [], None, {}))
        log = tmp_path / "agent.jsonl"
        with caplog.at_level("INFO"):
            _, _, error, meta = _fire(log, "--quota", opencode=opencode)
        message = str(error)
        assert message.startswith("ACP agent '")
        assert message.endswith(
            "failed: The agent refused the prompt: its quota is used up: Plan usage "
            "(5-hour limit exceeded, resets at 2026-12-28T03:00:00Z) (Quota exceeded)"
        )
        assert meta["acpQuotaExceeded"] is True
        assert cli_calls == []
        said = [r.getMessage() for r in caplog.records
                if r.name == "wfpy.acp_client" and r.levelno >= logging.WARNING]
        assert said[0] == ("The agent says its quota Plan usage is used up: "
                           "5-hour limit exceeded, resets at 2026-12-28T03:00:00Z")
        assert said.count(said[0]) == 1


# The review of the four faults: the mask of the stderr tail (F1), one door
# for an agent's text (F2), the wait for the reader's end (F3).

_KEY = "sk-ant-" + "Q" * 20 + "Z" * 20


class TestWhichValuesAreSecrets:
    @pytest.mark.parametrize("name", ["GITHUB_PAT", "OPENAI_API_KEY", "ANTHROPIC_API_KEY",
                                      "DB_PASSWORD", "MYSQL_PWD", "NPM_TOKEN", "APIKEY",
                                      "AWS_SECRET_ACCESS_KEY", "GH_ACCESSTOKEN", "SSH_AUTH_SOCK",
                                      "DOCKER_PASS", "GOOGLE_CREDENTIALS", "session_cookie"])
    def test_a_name_that_says_it_holds_one(self, name):
        assert secret_name(name)

    @pytest.mark.parametrize("name", ["PATH", "HOME", "PASSAGE", "AUTHOR", "KEYBOARD_LAYOUT",
                                      "TERM", "LANG", "PYTHONPATH", "XDG_SESSION_TYPE",
                                      "DBUS_SESSION_BUS_ADDRESS"])
    def test_a_name_that_does_not(self, name):
        assert not secret_name(name)

    def test_short_values_and_words_are_not_masked(self):
        found = secret_values({"GITHUB_PAT": "ghp_" + "a1" * 18, "DB_PASSWORD": "wonderful",
                               "API_KEY": "1234567", "PATH": "/usr/local/bin:/usr/bin"},
                              {"MODE": "fast", "ENDPOINT": "http://127.0.0.1:9/v1"})
        assert found == {"GITHUB_PAT": "ghp_" + "a1" * 18, "ENDPOINT": "http://127.0.0.1:9/v1"}


class TestTheFormsOfASecret:
    """Held: as written, percent-encoded, JSON-escaped, a shell's backslash
    before a character, a line break (written or escaped) between two
    characters. Not held: base64, hex, any other encoding of the whole."""

    @pytest.mark.parametrize("written", [
        _KEY,
        _KEY[:20] + "\n" + _KEY[20:],
        _KEY[:20] + "\r\n" + _KEY[20:],
        _KEY[:20] + "\\n" + _KEY[20:],
        "".join(f"%{ord(c):02X}" for c in _KEY),
        "".join(f"\\u{ord(c):04x}" for c in _KEY),
        "".join("\\" + c for c in _KEY),
    ], ids=["written", "newline", "crlf", "json-newline", "percent", "json-u", "shell"])
    def test_each_form_is_masked(self, written):
        said = AgentText({"ANTHROPIC_API_KEY": _KEY}).said(f"error: {written} refused")
        assert said == "error: <ANTHROPIC_API_KEY> refused"


class TestTheTailsCut:
    @staticmethod
    def _tail(stream: bytes) -> str:
        tail = acp_client.StderrTail()
        tail.feed(stream)
        return tail.text(AgentText({"ANTHROPIC_API_KEY": _KEY}))

    @pytest.mark.parametrize("inside", range(0, len(_KEY) + 1, 3))
    def test_a_secret_across_the_cut_of_a_long_line_is_never_said(self, inside):
        """One line longer than the tail, the cut at every place of the key."""
        limit = acp_client.STDERR_TAIL_BYTES
        stream = b"a" * 5000 + _KEY.encode() + b"b" * (limit - len(_KEY) + inside) + b"\n"
        said = self._tail(stream)
        for width in range(6, len(_KEY)):
            assert _KEY[-width:] not in said and _KEY[:width] not in said

    def test_a_secret_cut_from_its_start_by_the_kept_bytes_is_never_said(self):
        room = acp_client.STDERR_TAIL_BYTES + acp_client.StderrTail.MARGIN
        stream = b"x" * 100 + _KEY.encode() + b"y" * (room - 25) + b"\nlast\n"
        said = self._tail(stream)
        assert "ZZZZZ" not in said and said.endswith("last")

    def test_the_end_of_a_long_secret_at_the_start_of_the_kept_bytes_is_never_said(self):
        """The kept text begins inside a secret wider than the margin, and the
        masks after it leave the rest short: the first `longest` characters of
        what was kept are never said, so the secret's end is not either."""
        secret = "€" * 300 + "k9" * 150
        said = AgentText({"LONG_TOKEN": secret})
        raw = secret[200:] + secret * 5 + "\n"
        text, _ = said.tail(raw, acp_client.STDERR_TAIL_BYTES, cut_before=1)
        assert all(secret[i:i + 6] not in text for i in range(len(secret) - 6))

    @needs_proc
    def test_through_a_firing(self, tmp_path, monkeypatch, unraisable):
        log = tmp_path / "agent.jsonl"
        monkeypatch.setenv("ANTHROPIC_API_KEY", _KEY)
        line = "a" * 5000 + _KEY + "b" * (acp_client.STDERR_TAIL_BYTES - 40)
        _, _, error, meta = _fire(log, "--die", line)
        marker = "The agent's stderr ended with:\n"
        for said in (str(error).split(marker)[1], meta["stderr"]):
            assert "ZZZZZ" not in said and said.endswith("fatal: the agent gives up")
        _nothing_left(log, unraisable)

    @needs_proc
    def test_a_github_pat_is_masked(self, tmp_path, monkeypatch, unraisable):
        log = tmp_path / "agent.jsonl"
        pat = "ghp_" + "Ab1" * 12
        monkeypatch.setenv("GITHUB_PAT", pat)
        _, _, error, meta = _fire(log, "--die", "push refused for " + pat[:20] + "\n" + pat[20:])
        assert meta["stderr"] == "push refused for <GITHUB_PAT>\nfatal: the agent gives up"
        _nothing_left(log, unraisable)


_OSC52 = "\x1b]52;c;aGVsbG8=\x07"


class TestTheAgentsTextIsShownNeverRun:
    def test_controls_are_made_visible_and_newlines_and_tabs_kept(self):
        said = AgentText().said("a\tb\nc" + _OSC52 + "\x9b2J\r")
        assert said == "a\tb\nc\\x1b]52;c;aGVsbG8=\\x07\\x9b2J\\x0d"

    def test_a_text_is_bound_in_bytes(self):
        assert len(AgentText().said("é" * 10000).encode()) <= 4096

    @needs_proc
    def test_in_the_stderr_tail(self, tmp_path, unraisable):
        log = tmp_path / "agent.jsonl"
        _, _, error, meta = _fire(log, "--die", "look" + _OSC52)
        # The agent's command line, which the error names, carries the text
        # here: what the agent said is held.
        marker = "The agent's stderr ended with:\n"
        for text in (str(error).split(marker)[1], meta["stderr"],
                     meta["acpError"].split(marker)[1]):
            assert "\x1b" not in text and "\x07" not in text
        assert "look\\x1b]52;c;aGVsbG8=\\x07" in meta["stderr"]
        _nothing_left(log, unraisable)

    def test_in_the_quota_warning(self, caplog):
        pool = {"poolId": "p", "label": "Plan" + _OSC52, "state": "exhausted",
                "description": "d" * 100000, "url": "https://x.invalid/" + _OSC52, "meters": []}
        with caplog.at_level("INFO"):
            _through_the_connection([_quota(pool), _LAST])
        (said,) = _warnings(caplog)
        assert said.startswith("The agent says its quota Plan\\x1b]52;c;aGVsbG8=\\x07 is used up")
        assert "\x1b" not in said and len(said.encode()) <= 4096

    def test_in_the_quota_refusal(self):
        import acp

        exc = acp.RequestError(-32003, "Quota exceeded" + _OSC52,
                               {"pools": [{"poolId": "p", "label": "Plan" + _OSC52}]})
        error = acp_client._turn_error(exc, None, AgentText())
        assert "\x1b" not in str(error) and "\\x1b]52" in str(error)
        assert error.quota_exceeded

    def test_every_line_of_the_client_goes_through_the_door(self):
        """The client logs through `_SaidLog` only, prints nothing; the ACP
        firing says an error only by `_acp_failure_said` and the tail only as
        the call's door said it."""
        import ast

        tree = ast.parse(Path(acp_client.__file__).read_text(encoding="utf-8"))
        (door,) = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "_SaidLog"]
        inside = {id(n) for n in ast.walk(door)}
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and id(node) not in inside:
                called = ast.unparse(node.func)
                assert not called.startswith(("logger.", "print", "sys.std")), called
                assert not called.startswith("logging.") or called == "logging.getLogger"
        runtime = ast.parse(Path(rt.__file__).read_text(encoding="utf-8"))
        (firing,) = [n for n in runtime.body
                     if isinstance(n, ast.FunctionDef) and n.name == "_invoke_agent_opencode_acp"]
        for node in ast.walk(firing):
            if isinstance(node, ast.FormattedValue):
                assert ast.unparse(node.value) != "acp_exc", ast.unparse(node)
            if isinstance(node, ast.Call) and ast.unparse(node.func) in ("str", "repr", "format"):
                assert [ast.unparse(a) for a in node.args][:1] != ["acp_exc"], ast.unparse(node)
        assert _agent_text.AgentText is AgentText


@needs_proc
class TestTheReadersWait:
    def test_the_agents_last_words_after_it_ended_are_in_the_tail(self, tmp_path, unraisable):
        """A process the agent started writes its last line 0.5 s after the
        agent exited: the reader, given its time to the end of the pipe,
        has it; a reader cancelled at the agent's end would not."""
        log = tmp_path / "agent.jsonl"
        _, _, error, meta = _fire(log, "--late-line", "the model file is missing")
        assert meta["stderr"] == "the model file is missing"
        assert str(error).endswith("The agent's stderr ended with:\nthe model file is missing")
        _nothing_left(log, unraisable)
