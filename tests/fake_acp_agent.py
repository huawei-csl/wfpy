"""A fake ACP agent for the tests: a connector that runs no model.

Run as `python fake_acp_agent.py LOG [LOAD]`, the command line of an ACP
agent. It answers each prompt with a JSON reply, `reply N` on the port `Out`
for the Nth prompt the file LOG holds, and appends the prompt and its
session to LOG. LOAD says what it does with `session/load`: left out, it
does not offer it; `ok`, it offers it and loads any session; `fail`, it
offers it and refuses every load. (The command line, not the environment:
wfpy gives an ACP agent the environment its connector names.)
"""

from __future__ import annotations

import asyncio
import json
import sys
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
    TextContentBlock,
)

# Set from the command line in `main`, so that importing this file is safe.
LOG = Path()
LOAD = ""


class FakeAgent:
    def on_connect(self, conn: Any) -> None:
        self.conn = conn

    async def initialize(self, protocol_version: int, **kwargs: Any) -> InitializeResponse:
        return InitializeResponse(
            protocol_version=protocol_version,
            agent_capabilities=AgentCapabilities(load_session=bool(LOAD)),
        )

    async def new_session(self, cwd: str, **kwargs: Any) -> NewSessionResponse:
        return NewSessionResponse(session_id=f"fake-{uuid.uuid4().hex[:8]}")

    async def load_session(self, cwd: str, session_id: str, **kwargs: Any) -> LoadSessionResponse:
        if LOAD != "ok":
            raise RequestError.resource_not_found(session_id)
        return LoadSessionResponse()

    async def prompt(self, session_id: str, prompt: list[Any], **kwargs: Any) -> PromptResponse:
        text = "".join(getattr(block, "text", "") or "" for block in prompt)
        seen = LOG.read_text(encoding="utf-8").splitlines() if LOG.exists() else []
        with LOG.open("a", encoding="utf-8") as log:
            log.write(json.dumps({"session": session_id, "prompt": text}) + "\n")
        reply = json.dumps({"outputs": {"Out": f"reply {len(seen) + 1}"}})
        await self.conn.session_update(
            session_id,
            AgentMessageChunk(
                session_update="agent_message_chunk",
                content=TextContentBlock(type="text", text=reply),
            ),
        )
        return PromptResponse(stop_reason="end_turn")


def main() -> None:
    global LOG, LOAD
    LOG = Path(sys.argv[1])
    LOAD = sys.argv[2] if len(sys.argv) > 2 else ""
    asyncio.run(run_agent(FakeAgent()))


if __name__ == "__main__":
    main()
