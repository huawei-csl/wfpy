"""Live run event stream — a tiny localhost SSE server for the IDE to observe a run.

A workflow run can stream agent message deltas, tool calls, and lifecycle events to
any read-only observer (the IDE) over Server-Sent Events, instead of the observer
polling ``run.*.live.json`` files. The run owns the stream; the observer just reads
it. The bound port is published in ``run.wf-stream.live.json`` next to the other live
files so the IDE can discover and connect to it.

Design notes:
- One server per run, bound to ``127.0.0.1:0`` (an ephemeral free port).
- ``GET /events`` is the SSE endpoint; each connection drains its own queue.
- ``publish()`` fans an event out to all current subscribers; it never blocks the run
  (bounded per-subscriber queues drop oldest on overflow so a slow/stale observer
  can't back-pressure execution).
- A reader that connects late, or that fell so far behind that its queue was
  full, is given what it missed (`_missed`): where each agent stands, whatever
  the length of the run, and the last `_RECENT` events, in the order they were
  said, each with ``replay: true``. An event keeps its ``seq``, which only rises.
- Read-only: there are no mutating endpoints. Observing cannot affect the run.
"""

from __future__ import annotations

import collections
import json
import logging
import queue
import secrets
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Optional
from urllib.parse import parse_qs, urlparse

logger = logging.getLogger(__name__)

# Per-subscriber buffered events. Bounded so a stalled observer can't grow memory or
# back-pressure the run; one that overflows is given what it missed in short (`_catch_up`).
_SUBSCRIBER_QUEUE_MAX = 2048
# The last events, given to a reader that missed them.
_RECENT = 512
# Seconds the SSE loop waits for an event before emitting a keepalive comment.
_KEEPALIVE_INTERVAL = 15.0
# The marker `stop()` puts on each subscriber's queue after the last event.
_CLOSING = "run.stream.closing"
# Seconds `stop(drain=True)` waits for each observer to have been sent every
# event published before it (`run.finished` last): the process may end next,
# and the observers' threads are daemons.
DRAIN_S = 1.0


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class RunEventStream:
    """A localhost SSE server that broadcasts a run's live events to observers."""

    def __init__(self, run_id: str = "") -> None:
        self.run_id = run_id
        self.port: Optional[int] = None
        # Per-run bearer token. Even though the server is bound to loopback, a token
        # (required on every request) prevents other local processes and DNS-rebinding
        # web pages from reading the agent stream. Published only in the local
        # run.wf-stream.live.json discovery file.
        self.token = secrets.token_urlsafe(24)
        self._server: Optional[ThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None
        self._subscribers: set[queue.Queue[dict[str, Any]]] = set()
        self._lock = threading.Lock()
        self._seq = 0
        self._closed = threading.Event()
        # What a reader that missed events is given (`_missed`): the last ones,
        # the run's first, and where each agent stands (`_note`).
        self._recent: collections.deque[dict[str, Any]] = collections.deque(maxlen=_RECENT)
        self._first: dict[str, Any] | None = None
        self._standing: dict[str, dict[str, dict[str, Any]]] = {}

    # ── lifecycle ────────────────────────────────────────────────────────────
    def start(self) -> int:
        """Bind a free port and start serving in a background thread. Returns the port."""
        if self._server is not None:
            return self.port  # type: ignore[return-value]
        port = _find_free_port()
        stream = self

        class _Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *_args: Any) -> None:  # silence default stderr logging
                pass

            def _host_ok(self) -> bool:
                # Only accept loopback Host headers. Blocks DNS-rebinding: a web page on
                # some domain resolving to 127.0.0.1 would send Host: <domain>:<port>.
                host = (self.headers.get("Host") or "").strip()
                hostname = host.rsplit(":", 1)[0].strip("[]").lower() if host else ""
                return hostname in ("127.0.0.1", "localhost", "::1")

            def _authed(self) -> bool:
                parsed = urlparse(self.path)
                token = (parse_qs(parsed.query).get("token") or [""])[0]
                if not token:
                    auth = self.headers.get("Authorization") or ""
                    if auth.startswith("Bearer "):
                        token = auth[len("Bearer "):].strip()
                # Constant-time compare to avoid token-guessing via timing.
                return bool(token) and secrets.compare_digest(token, stream.token)

            def _reject(self, code: int) -> None:
                self.send_response(code)
                self.send_header("Content-Length", "0")
                self.end_headers()

            def do_GET(self) -> None:  # noqa: N802
                if not self._host_ok():
                    self._reject(403)
                    return
                if not self._authed():
                    self._reject(401)
                    return
                path = urlparse(self.path).path
                if path in ("/health", "/"):
                    body = json.dumps({"ok": True, "runId": stream.run_id}).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                if path != "/events":
                    self._reject(404)
                    return
                self._serve_events()

            def _serve_events(self) -> None:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "keep-alive")
                self.end_headers()
                q = stream._subscribe()
                try:
                    self.wfile.write(b": connected\n\n")
                    self.wfile.flush()
                    while True:
                        # Once the stream is closed, what is queued still goes
                        # out (`run.finished` is published just before), then
                        # the loop ends.
                        try:
                            if stream._closed.is_set():
                                event = q.get_nowait()
                            else:
                                event = q.get(timeout=_KEEPALIVE_INTERVAL)
                        except queue.Empty:
                            if stream._closed.is_set():
                                break
                            self.wfile.write(b": keepalive\n\n")
                            self.wfile.flush()
                            continue
                        if event.get("type") == _CLOSING:
                            break
                        payload = json.dumps(event, default=str)
                        self.wfile.write(f"data: {payload}\n\n".encode())
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass  # observer disconnected
                finally:
                    stream._unsubscribe(q)

        self._server = ThreadingHTTPServer(("127.0.0.1", port), _Handler)
        self._server.daemon_threads = True
        self._thread = threading.Thread(
            target=self._server.serve_forever, name="wf-run-event-stream", daemon=True
        )
        self._thread.start()
        self.port = port
        logger.info("Run event stream listening on http://127.0.0.1:%d/events", port)
        return port

    def stop(self, drain: bool = False) -> None:
        """Close the stream. With ``drain``, first wait `DRAIN_S` at most for
        each observer to have been sent every event published before."""
        self._closed.set()
        # Wake any blocked SSE loops: they send what is queued and exit.
        with self._lock:
            subs = list(self._subscribers)
        for q in subs:
            try:
                q.put_nowait({"type": _CLOSING})
            except queue.Full:
                pass  # the loop ends on an empty queue once closed
        if drain:
            ends = time.monotonic() + DRAIN_S
            while time.monotonic() < ends:
                with self._lock:
                    if not self._subscribers:
                        break
                time.sleep(0.01)
        if self._server is not None:
            try:
                self._server.shutdown()
                self._server.server_close()
            except Exception:  # best-effort teardown
                pass
            self._server = None

    # ── publish / subscribe ──────────────────────────────────────────────────
    def publish(self, event: dict[str, Any]) -> None:
        """Broadcast one event to all current subscribers (non-blocking)."""
        if self._closed.is_set():
            return
        with self._lock:
            self._seq += 1
            event = {"seq": self._seq, **event}
            self._recent.append(event)
            self._note(event)
            # Under the lock: two agents' events reach a reader in the order
            # of their `seq`, by which it knows what it has read.
            for q in self._subscribers:
                try:
                    q.put_nowait(event)
                except queue.Full:
                    self._catch_up(q)

    def _note(self, event: dict[str, Any]) -> None:
        """Where the event's agent stands: the start of its firing (or of the
        firing's last turn), its last stage and the question it waits on; once
        the firing has ended, its end alone, so that a reader whose connection
        broke meanwhile hears it. Four events an agent at most."""
        kind = str(event.get("type"))
        instance = event.get("instance")
        if kind == "run.started":
            self._first = event
        if not instance:
            return
        if kind in ("agent.message.start", "agent.message.end"):
            self._standing[str(instance)] = {"message": event}
        elif kind.startswith("agent.generation."):
            self._standing.setdefault(str(instance), {})["stage"] = event
        elif kind == "agent.question.requested":
            self._standing.setdefault(str(instance), {})["question"] = event
        elif kind == "agent.question.answered":
            self._standing.setdefault(str(instance), {}).pop("question", None)

    def _missed(self, since: int = 0) -> list[dict[str, Any]]:
        """What a reader that has read nothing from the event ``since`` on is
        given: the last events, and those before them that say how the run and
        its agents stand."""
        kept = [event for agent in self._standing.values() for event in agent.values()]
        if self._first is not None:
            kept.append(self._first)
        missed = {event["seq"]: event for event in (*kept, *self._recent)}
        given = [{**missed[seq], "replay": True} for seq in sorted(missed) if seq >= since]
        return given[-(_SUBSCRIBER_QUEUE_MAX - 1) :]

    def _catch_up(self, q: queue.Queue[dict[str, Any]]) -> None:
        """A reader's queue is full: what it holds makes room for what says
        where the run is now. In one hold of the queue's own lock, so that the
        reader takes nothing in between."""
        with q.mutex:
            since = q.queue[0].get("seq", 0) if q.queue else 0
            q.queue.clear()
            q.queue.extend(self._missed(since))

    def _subscribe(self) -> queue.Queue[dict[str, Any]]:
        q: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=_SUBSCRIBER_QUEUE_MAX)
        with self._lock:
            for event in self._missed():
                q.put_nowait(event)
            self._subscribers.add(q)
        return q

    def _unsubscribe(self, q: queue.Queue[dict[str, Any]]) -> None:
        with self._lock:
            self._subscribers.discard(q)
