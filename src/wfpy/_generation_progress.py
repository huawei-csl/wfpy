"""Where a generation agent's firing is, while it is there: the events of the
run's stream that say its stages (docs/generation-progress.md, the contract an
IDE reads) and the lines a person reads.

A `Progress` is one firing's; a `Looking` a run's check of its models, before
it has events. The transport tells it each stage as it comes
(`_generation_runtime.invoke_generation`, `_http_media_runtime.invoke`): it
publishes the stage's event at once, and a thread of its own says the stage in
a line, which it alone writes. No line of a stage is written by the thread that
reads a model host, nor by the firing's: a reader that has stopped reading
holds back that line and nothing else.

On a terminal, under a command of ``wfpy``, the line is rewritten in place, the
time moving; the firing's next line takes its place, and the agents that have
something to say at once take turns on it (`_stdio_runtime.status_line`).
Elsewhere (a pipe, a file, a program that calls ``run()``) a line is said when
a stage has lasted ``SAID_AFTER_S``, and one every ``PROGRESS_LINE_S`` while it
lasts, however many its steps."""

from __future__ import annotations

import _thread
import time
from typing import Any, Callable

from wfpy._stdio_runtime import (
    give_up_turn,
    is_terminal,
    remove_status_line,
    say,
    status_line,
)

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

    def __init__(
        self,
        words: str,
        before_s: float = 0.0,
        announced: bool = False,
        after: float | None = None,
    ) -> None:
        self.words = words
        self.at = time.monotonic()
        #: The time it had taken before (a load that waited in the middle).
        self.before_s = before_s
        #: A line of the run's has said that it began.
        self.announced = announced
        #: How long it lasts before a line says it.
        self.after = SAID_AFTER_S if after is None else after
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


class _Lines:
    """The line of the stage something is in, after ``prefix``, written by a
    thread of its own from the first stage to `close`. Every wait here can be
    the main thread's, which a Ctrl-C interrupts (`_Wakers`)."""

    def __init__(self, prefix: str, stream: Any = None) -> None:
        from wfpy._model_host_client import _Wakers

        self.prefix = prefix
        #: Where its lines go: stdout, as it is when a line is said, or this.
        self.stream = stream
        #: Replaced whole, never changed under the thread that reads it (but
        #: for its steps, one tuple).
        self._stage: _Stage | None = None
        self._running = False
        #: Set by `close`, or by a caller an interrupt may keep from it.
        self.closed = False
        #: Asked and done: how many times the line was to be taken away.
        self._quiet_asked = 0
        self._quiet_done = 0
        self._wakers = _Wakers()

    def _stopping(self) -> bool:
        """Whether the run is stopping, and says so itself."""
        return False

    def _show(self, stage: _Stage | None) -> None:
        self._stage = stage
        if stage is not None and not self._running and not self.closed:
            # Not a `threading.Thread`, whose start waits in a way that an
            # interrupt of the main thread breaks (`_Wakers`).
            self._running = True
            try:
                _thread.start_new_thread(self._run, ())
            except RuntimeError:  # "can't start new thread": no lines
                self._running, self.closed = False, True
        self._wakers.wake()

    def quiet(self) -> None:
        """Take the line away, so that the next one of the firing takes its
        place, and say nothing until the next stage."""
        self._stage = None
        self._quiet_asked += 1
        asked = self._quiet_asked
        self._wakers.wake()
        if self._running:
            self._wakers.wait_for(lambda: self._quiet_done >= asked, _QUIET_S)

    def close(self) -> None:
        """The end of what it says: the line taken away, its thread ended."""
        self._stage = None
        self.closed = True
        self._wakers.wake()
        if self._running:
            self._wakers.wait_for(lambda: not self._running, _QUIET_S)

    def _run(self) -> None:
        try:
            self._say()
        finally:
            self._running = False
            self._wakers.wake()

    def _say(self) -> None:
        """The thread of the lines."""
        shown: _Stage | None = None
        said_at: float | None = None
        while True:
            asked, closed, stage = self._quiet_asked, self.closed, self._stage
            if closed or stage is None or self._stopping():
                # Closed, between two stages, or its run is stopping: the
                # line that says so is not followed by one of a stage.
                remove_status_line(self)
                self._quiet_done = asked
                shown = None
                self._wakers.wake()
                if closed:
                    return
                self._wakers.wait_for(
                    lambda: self.closed or self._quiet_asked != asked or self._stage is not stage,
                    None,
                )
                continue
            now = time.monotonic()
            if stage is not shown:
                # A new stage has nothing to say yet: the last one's turn ends.
                give_up_turn(self)
                shown = stage
                said_at = stage.at if stage.announced else None
            if now - stage.at >= stage.after:
                text = stage.text(now)
                if status_line(text, self, lead=self.prefix, stream=self.stream):
                    pass  # said again at each look, so that the turns go on
                elif said_at is None or now - said_at >= PROGRESS_LINE_S:
                    # Its first line says no time: it has just begun.
                    said = stage.text(now, timed=False) if said_at is None else text
                    say(self.prefix + said, file=self.stream)
                    said_at = now
            self._wakers.wait_for(lambda: self.closed or self._stage is not stage, _TICK_S)


class Progress(_Lines):
    """The stages of one firing of the agent ``instance`` with the model
    ``name``. ``publish`` is the firing's own way into the run's events, or
    None; ``generations`` the run's, whose interrupt ends the lines."""

    def __init__(self, instance: str, name: str, publish: Any, generations: Any = None) -> None:
        super().__init__(f"[wfpy][agent] {instance}: ")
        self.name = name
        self.publish: Callable[[dict[str, Any]], None] | None = (
            publish if callable(publish) else None
        )
        self.generations = generations
        #: The load's own time so far, when it last went on, and whether it
        #: waits in its middle.
        self._load_s = 0.0
        self._load_since: float | None = None
        self._load_waits = False
        self._last = ""

    # ── The stages, as the transport tells them ──────────────────────────

    def _stopping(self) -> bool:
        return bool(getattr(self.generations, "interrupted", False))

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
            kind == "loading" and (event.get("joined") or self._load_waits)
        ):
            self._loading()
        elif kind == "loading":
            # The host has the request: a load of its own, from its start (a
            # model released under the generation is loaded a second time).
            self._load_s, self._load_since = 0.0, None
        elif kind == "waiting":
            self._not_loading()
            self._load_waits = True
            self._waiting(fields)
        elif kind == "downloading":
            self._not_loading()
            self._event(kind, **fields)
            self._show(None)  # the download's own lines say it
        elif kind == "downloaded":
            self._event(kind, **fields)
            self._loading()

    def _loading(self) -> None:
        self._load_waits = False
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


class Looking(_Lines):
    """The lines of a check of models: which one it looks for, by the rule of
    a stage, once the check has lasted ``SAID_AFTER_S``. A run's, before it
    starts (`_models_needed.check_before_run`): the run has no folder and no
    events yet, so they are lines alone. A command's whose stdout is its
    answer (``wfpy models needed``, ``wfpy models list --check``) names
    ``stream``, its stderr, and says them where that is a terminal alone: a
    program reads there what went wrong. The check is on the caller's thread,
    the main one of a command."""

    def __init__(self, stream: Any = None) -> None:
        super().__init__("[wfpy] ", stream)
        self._began = time.monotonic()
        self.closed = stream is not None and not is_terminal(stream)

    def at(self, kind: str, name: str) -> None:
        """The check comes to the ``kind`` (``model``, ``lora``) ``name``."""
        what = "LoRA" if kind == "lora" else "model"
        # Models found in an instant each are not a line each.
        after = max(_TICK_S, SAID_AFTER_S - (time.monotonic() - self._began))
        self._show(_Stage(f"looking for the {what} {name}", after=after))

    def entry(self, entry: Any) -> None:
        """The same of an entry of `_models_needed`. None where the check says
        its own lines: how far it has read files placed by hand."""
        if entry is None:
            self._show(None)
        else:
            self.at(str(entry.row["kind"]), str(entry.row["name"]))
