"""Where a generation agent's firing is, while it is there: the events of the
run's stream that say its stages (docs/generation-progress.md, the contract an
IDE reads) and the lines a person reads.

A `Progress` is one firing's. The transport tells it each stage as it comes
(`_generation_runtime.invoke_generation`, `_http_media_runtime.invoke`): it
publishes the stage's event at once, and a thread of its own says the stage in
a line, which it alone writes. No line of a stage is written by the thread that
reads a model host, nor by the firing's: a reader that has stopped reading
holds back that line and nothing else.

On a terminal the line is rewritten in place, the time moving; the firing's
next line takes its place. Elsewhere (a pipe, a file) a line is said when a
stage has lasted ``SAID_AFTER_S``, and one every ``PROGRESS_LINE_S`` while it
lasts, however many its steps."""

from __future__ import annotations

import threading
import time
from typing import Any, Callable

from wfpy._stdio_runtime import remove_status_line, say, status_line

#: How long a stage lasts before a line says it: a model that is loaded in an
#: instant, or a picture made in one, says its end alone.
SAID_AFTER_S = 1.0
#: How often a stage, or a download, that goes on says where it is where its
#: lines are not a terminal's.
PROGRESS_LINE_S = 10.0
#: How often the thread looks at the stage: what a terminal's line can lag.
_TICK_S = 0.25
#: The longest the firing waits for its line to be taken away before it says
#: its own: a reader that has stopped reading holds back a line, not a firing.
_QUIET_S = 0.2

#: What each ``starting`` is, for a person, by its ``what``.
STARTS = {
    "host": "starting the model host",
    "look": "looking at how much memory the run's models need",
    "model": "starting the model's process",
}
_WAITS = {"room": "room", "model": "the model", "device": "the device"}


class _Stage:
    """A stage the lines say: its words, and when it began."""

    def __init__(self, words: str, before_s: float = 0.0, announced: bool = False) -> None:
        self.words = words
        self.at = time.monotonic()
        #: The time it had taken before (a load that waited in the middle).
        self.before_s = before_s
        #: A line of the run's has said that it began.
        self.announced = announced
        #: The steps done and their count, of a generation.
        self.steps: tuple[int, int] | None = None

    def text(self, now: float, timed: bool = True) -> str:
        from wfpy._generation_runtime import _duration

        words, steps = self.words, self.steps
        if steps is not None:
            words = f"step {steps[0]} of {steps[1]}" if steps[1] else f"step {steps[0]}"
        if not timed:
            return words
        return f"{words}, {_duration(int(now - self.at + self.before_s))}"


class Progress:
    """The stages of one firing of the agent ``instance`` with the model
    ``name``. ``publish`` is the firing's own way into the run's events, or
    None; ``generations`` the run's, whose interrupt ends the lines."""

    def __init__(self, instance: str, name: str, publish: Any, generations: Any = None) -> None:
        from wfpy._model_host_client import _Wakers

        self.prefix = f"[wfpy][agent] {instance}: "
        self.name = name
        self.publish: Callable[[dict[str, Any]], None] | None = (
            publish if callable(publish) else None
        )
        self.generations = generations
        #: Replaced whole, never changed under the thread that reads it (but
        #: for its steps, one tuple).
        self._stage: _Stage | None = None
        self._closed = False
        #: Asked and done: how many times the line was to be taken away.
        self._quiet_asked = 0
        self._quiet_done = 0
        self._wakers = _Wakers()
        self._thread: threading.Thread | None = None
        #: The load's own time so far, and when it last went on.
        self._load_s = 0.0
        self._load_since: float | None = None
        self._last = ""

    # ── The stages, as the transport tells them ──────────────────────────

    def _event(self, kind: str, **fields: Any) -> None:
        self._last = kind
        if self.publish is not None:
            at = round(time.time(), 3)
            self.publish({"type": f"agent.generation.{kind}", **fields, "at": at})

    def starting(self, what: str) -> None:
        """Something is started before the load: ``host``, ``look``, ``model``."""
        words = STARTS[what]
        stage = self._stage
        if self._last == "starting" and stage is not None and stage.words == words:
            return  # its process, then its engine's library: one stage
        self._event("starting", what=what, name=self.name)
        self._show(_Stage(words))

    def load_event(self, event: dict[str, Any]) -> None:
        """An event of the load's, from the model host."""
        kind = str(event.get("event"))
        fields = {k: v for k, v in event.items() if k not in ("id", "event")}
        if kind == "starting":
            self.starting("model")
        elif kind == "building" or (
            kind == "loading" and (event.get("joined") or self._last == "waiting")
        ):
            self._loading()
        elif kind == "loading":
            # The host has the request: a load of its own, from its start.
            self._load_s, self._load_since = 0.0, None
        elif kind == "waiting":
            self._not_loading()
            self._waiting(fields)
        elif kind == "downloading":
            self._not_loading()
            self._event(kind, **fields)
            self._show(None)  # the download's own lines say it
        elif kind == "downloaded":
            self._event(kind, **fields)
            self._loading()

    def _loading(self) -> None:
        if self._last == "loading":
            return
        self._load_since = time.monotonic()
        self._event("loading", name=self.name, seconds=round(self._load_s, 1))
        self._show(_Stage("loading the model", before_s=self._load_s))

    def _not_loading(self) -> None:
        if self._load_since is not None:
            self._load_s += time.monotonic() - self._load_since
            self._load_since = None

    def _waiting(self, fields: dict[str, Any]) -> None:
        self._event("waiting", **fields)
        what = _WAITS.get(str(fields.get("for")), "its turn")
        self._show(_Stage(f"waiting for {what}", announced=True))

    def loaded(self, reply: dict[str, Any]) -> None:
        """The model is ready; the lines after it are the run's."""
        self._load_s, self._load_since = 0.0, None
        said = {key: reply[key] for key in ("startMs", "roomWaitMs") if key in reply}
        self._event("loaded", name=self.name, loadMs=int(reply.get("loadMs") or 0), **said)
        self.quiet()

    def event(self, event: dict[str, Any]) -> None:
        """An event of the generation's, from the model host."""
        kind = str(event.get("event"))
        fields = {k: v for k, v in event.items() if k not in ("id", "event")}
        if kind == "waiting":
            self._waiting(fields)
            return
        self._event(kind, **fields)
        if kind == "started":
            self._show(_Stage("generating"))
        elif kind == "step":
            self._step(int(event.get("step") or 0), int(event.get("steps") or 0))

    def _step(self, step: int, steps: int) -> None:
        stage = self._stage
        if steps and step >= steps:
            # What it made is decoded and written: no step says how far.
            self._show(_Stage("finishing"))
        elif stage is not None:
            stage.steps = (step, steps)

    def requested(self, api: str) -> None:
        """A request goes to a server (``http-media``)."""
        self._event("requested", api=api)
        self._show(_Stage("waiting for the server"))

    # ── The lines ────────────────────────────────────────────────────────

    def _show(self, stage: _Stage | None) -> None:
        self._stage = stage
        if stage is not None and self._thread is None and not self._closed:
            thread = threading.Thread(target=self._say, name="wfpy-progress", daemon=True)
            self._thread = thread
            try:
                thread.start()
            except RuntimeError:  # "can't start new thread": no lines
                self._closed = True
        self._wakers.wake()

    def quiet(self) -> None:
        """Take the line away, so that the next one of the firing takes its
        place, and say nothing until the next stage."""
        self._stage = None
        self._quiet_asked += 1
        asked = self._quiet_asked
        self._wakers.wake()
        thread = self._thread
        if thread is not None and thread.is_alive():
            self._wakers.wait_for(lambda: self._quiet_done >= asked, _QUIET_S)

    def close(self) -> None:
        """The firing's end: the line taken away, and its thread ended."""
        self._stage = None
        self._closed = True
        self._wakers.wake()
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(_QUIET_S)

    def _say(self) -> None:
        """The thread of the lines."""
        shown: _Stage | None = None
        drawn = ""
        said_at: float | None = None
        while True:
            asked, closed, stage = self._quiet_asked, self._closed, self._stage
            if closed or stage is None or getattr(self.generations, "interrupted", False):
                # Closed, between two stages, or its run is stopping: the
                # line that says so is not followed by one of a stage.
                remove_status_line(self)
                self._quiet_done = asked
                shown = None
                self._wakers.wake()
                if closed:
                    return
                self._wakers.wait_for(
                    lambda: self._closed or self._quiet_asked != asked or self._stage is not stage,
                    None,
                )
                continue
            now = time.monotonic()
            if stage is not shown:
                shown, drawn = stage, ""
                said_at = stage.at if stage.announced else None
            if now - stage.at >= SAID_AFTER_S:
                text = self.prefix + stage.text(now)
                if text != drawn and status_line(text, self):
                    drawn = text
                elif text != drawn and (said_at is None or now - said_at >= PROGRESS_LINE_S):
                    # Its first line says no time: it has just begun.
                    say(text if said_at is not None else self.prefix + stage.text(now, timed=False))
                    said_at = now
            self._wakers.wait_for(lambda: self._closed or self._stage is not stage, _TICK_S)
