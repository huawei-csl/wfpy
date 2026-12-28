"""A fake ACP agent for the tests: a connector that runs no model.

Run as `python fake_acp_agent.py LOG [LOAD] [--model M] [--unreachable]
[--echo-env NAME]`, the command line of an ACP agent. It answers each prompt
with a JSON reply, `reply N` on the port `Out` for the Nth prompt the file
LOG holds, and appends the prompt and its session to LOG. LOAD says what it
does with `session/load`: left out, it does not offer it; `ok`, it offers it
and loads any session; `fail`, it offers it and refuses every load.

`--model M` offers a `model` config option, on M, as OpenCode 2 does.
`--unreachable` answers each prompt as OpenCode 2.4 does when the server of
its model refuses the connection: a retry it announces, then the error.
`--echo-env NAME` replies with the value of the variable NAME of its
environment, or `<unset>`, instead of `reply N`.
`--cancel` ends each turn as `cancelled`, as Codex does when a permission
request is refused.
`--hold DIR` takes a while over each turn, as a model does: it writes its
pid to DIR/started, waits for DIR/go (60 s at most), answers, and writes
DIR/done. It keeps SIGINT's default action, as an agent written in Node or
in a language whose runtime has no handler of its own does: a SIGINT ends it.
`--stderr-mb N` writes N MB to its stderr during each turn, before its
answer, in lines of 1 KB, and a last line `stderr done`.
`--die TEXT` writes TEXT and a line `fatal: the agent gives up` to its
stderr during the turn and exits with status 3, the turn unanswered.
`--unknown-update KIND` sends, before its answer, two `session/update`s of a
kind no schema has, `KIND`, as an agent newer than the SDK would.
`--quota` reports, during the turn, a quota pool `Plan usage` used up (twice)
and another available, then refuses the prompt as `Quota exceeded` (-32003),
as an agent on an account at its limit would.
`--leave-child DIR` starts, during the turn, a process that sleeps 30 s
with its stderr, and writes its pid to DIR/child: the agent's stderr stays
open after the agent has ended, as when an agent leaves a tool running.
`--late-line TEXT` starts, during the turn, a process that writes TEXT to
the agent's stderr 0.5 s later, and exits with status 3 at once: the agent's
last words come after the agent has ended.
`--facts 1` writes, as it starts, what it has of a terminal (its session,
its group, its stdin, whether `/dev/tty` opens) as JSON where
`tests/terminal_facts.py` writes it.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import signal
import time
import uuid
from pathlib import Path
from typing import Any

from acp import RequestError, run_agent
from acp.schema import (
    AgentCapabilities,
    AgentMessageChunk,
    InitializeResponse,
    LoadSessionResponse,
    NewSessionResponse,
    PromptResponse,
    SessionConfigOptionSelect,
    SessionConfigSelectOption,
    SessionInfoUpdate,
    SetSessionConfigOptionResponse,
    TextContentBlock,
)

# Set from the command line in `main`, so that importing this file is safe.
LOG = Path()
LOAD = ""
MODEL = ""
UNREACHABLE = False
ECHO_ENV = ""
HOLD = ""
CANCEL = False
STDERR_MB = 0
DIE = ""
UNKNOWN_UPDATE = ""
QUOTA = False
LEAVE_CHILD = ""
LATE_LINE = ""

# The pool a `--quota` agent reports used up.
SPENT_POOL = {
    "poolId": "plan", "label": "Plan usage", "state": "exhausted",
    "meters": [{"meterId": "5h", "label": "5-hour limit", "status": "exceeded",
                "resetsAt": "2026-12-28T03:00:00Z"}],
}

# What OpenCode 2.4 answers a prompt with when the server of its model
# refuses the connection, after its retries.
REFUSED = "ECONNREFUSED: Unable to connect. Is the computer able to access the url?"


class FakeAgent:
    def on_connect(self, conn: Any) -> None:
        self.conn = conn

    async def initialize(self, protocol_version: int, **kwargs: Any) -> InitializeResponse:
        return InitializeResponse(
            protocol_version=protocol_version,
            agent_capabilities=AgentCapabilities(load_session=bool(LOAD)),
        )

    def _options(self) -> list[Any] | None:
        if not MODEL:
            return None
        return [SessionConfigOptionSelect(
            id="model", name="Model", category="model", current_value=MODEL,
            options=[SessionConfigSelectOption(value=MODEL, name=MODEL)],
        )]

    async def new_session(self, cwd: str, **kwargs: Any) -> NewSessionResponse:
        return NewSessionResponse(session_id=f"fake-{uuid.uuid4().hex[:8]}",
                                  config_options=self._options())

    async def set_config_option(self, config_id: str, session_id: str, value: Any,
                                **kwargs: Any) -> SetSessionConfigOptionResponse:
        if config_id != "model" or value != MODEL:
            raise RequestError.invalid_params({"configId": config_id, "value": value})
        return SetSessionConfigOptionResponse(config_options=self._options() or [])

    async def load_session(self, cwd: str, session_id: str, **kwargs: Any) -> LoadSessionResponse:
        if LOAD != "ok":
            raise RequestError.resource_not_found(session_id)
        return LoadSessionResponse()

    async def prompt(self, session_id: str, prompt: list[Any], **kwargs: Any) -> PromptResponse:
        text = "".join(getattr(block, "text", "") or "" for block in prompt)
        seen = LOG.read_text(encoding="utf-8").splitlines() if LOG.exists() else []
        with LOG.open("a", encoding="utf-8") as log:
            log.write(json.dumps({"session": session_id, "prompt": text}) + "\n")
        if UNREACHABLE:
            await self.conn.session_update(session_id, SessionInfoUpdate(
                session_update="session_info_update",
                field_meta={"opencode/retry": {"attempt": 2, "error": {
                    "type": "provider.transport", "message": REFUSED}}},
            ))
            raise RequestError(-32603, f"Internal error: {REFUSED}",
                               {"service": "session", "errorName": "provider.transport"})
        if STDERR_MB:
            line = b"e" * 1023 + b"\n"
            for _ in range(STDERR_MB * 1024):
                os.write(2, line)
            os.write(2, b"stderr done\n")
        if DIE:
            os.write(2, DIE.encode() + b"\nfatal: the agent gives up\n")
            os._exit(3)
        if LATE_LINE:
            import subprocess
            import sys

            subprocess.Popen([sys.executable, "-c",
                              "import os, sys, time; time.sleep(0.5); "
                              "os.write(2, sys.argv[1].encode() + b'\\n')", LATE_LINE],
                             stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL)
            os._exit(3)
        if LEAVE_CHILD:
            import subprocess
            import sys

            child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"],
                                     stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL)
            (Path(LEAVE_CHILD) / "child").write_text(str(child.pid), encoding="utf-8")
        if QUOTA:
            for pools in ([SPENT_POOL, {"poolId": "extra", "state": "available", "meters": []}],
                          [SPENT_POOL]):
                await self.conn._conn.send_notification("quota/status_update", {"pools": pools})
            raise RequestError(-32003, "Quota exceeded", {"pools": [SPENT_POOL]})
        if UNKNOWN_UPDATE:
            for _ in range(2):
                await self.conn._conn.send_notification("session/update", {
                    "sessionId": session_id,
                    "update": {"sessionUpdate": UNKNOWN_UPDATE, "detail": 1},
                })
        if HOLD:
            held = Path(HOLD)
            # Written beside and renamed: a reader that sees it reads the pid.
            (held / ".started.part").write_text(str(os.getpid()), encoding="utf-8")
            os.replace(held / ".started.part", held / "started")
            deadline = time.monotonic() + 60
            while not (held / "go").exists() and time.monotonic() < deadline:
                await asyncio.sleep(0.05)
        out = os.environ.get(ECHO_ENV, "<unset>") if ECHO_ENV else f"reply {len(seen) + 1}"
        reply = json.dumps({"outputs": {"Out": out}})
        await self.conn.session_update(
            session_id,
            AgentMessageChunk(
                session_update="agent_message_chunk",
                content=TextContentBlock(type="text", text=reply),
            ),
        )
        if HOLD:
            (Path(HOLD) / "done").write_text("1", encoding="utf-8")
        return PromptResponse(stop_reason="cancelled" if CANCEL else "end_turn")


def main() -> None:
    global LOG, LOAD, MODEL, UNREACHABLE, ECHO_ENV, HOLD, CANCEL
    global STDERR_MB, DIE, UNKNOWN_UPDATE, QUOTA, LEAVE_CHILD, LATE_LINE
    parser = argparse.ArgumentParser()
    parser.add_argument("log")
    parser.add_argument("load", nargs="?", default="")
    parser.add_argument("--model", default="")
    parser.add_argument("--unreachable", action="store_true")
    parser.add_argument("--echo-env", default="")
    parser.add_argument("--hold", default="")
    parser.add_argument("--cancel", action="store_true")
    parser.add_argument("--facts", default="")
    parser.add_argument("--stderr-mb", type=int, default=0)
    parser.add_argument("--die", default="")
    parser.add_argument("--unknown-update", default="")
    parser.add_argument("--quota", action="store_true")
    parser.add_argument("--leave-child", default="")
    parser.add_argument("--late-line", default="")
    args = parser.parse_args()
    if args.facts:
        import runpy

        runpy.run_path(str(Path(__file__).with_name("terminal_facts.py")), run_name="__main__")
    LOG, LOAD, MODEL = Path(args.log), args.load, args.model
    UNREACHABLE, ECHO_ENV, HOLD = args.unreachable, args.echo_env, args.hold
    CANCEL = args.cancel
    STDERR_MB, DIE, UNKNOWN_UPDATE = args.stderr_mb, args.die, args.unknown_update
    QUOTA, LEAVE_CHILD, LATE_LINE = args.quota, args.leave_child, args.late_line
    if HOLD:
        signal.signal(signal.SIGINT, signal.SIG_DFL)
    asyncio.run(run_agent(FakeAgent()))


if __name__ == "__main__":
    main()
