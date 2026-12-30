"""The start and the end of an agent's firing in the run's event stream.

A viewer of a run (an IDE's strip of running agents) learns that an agent
is at work from ``agent.message.start`` and that it is done from
``agent.message.end`` and its ``stopReason``. Each transport published its
own (the ACP turn's, its CLI fallback's), some none (a generation, ``mock``,
``http-media``, a CLI agent that does not stream), and none said a firing
that failed after its turn ended well (a reply a check refused, retries
exhausted): such an agent was shown done in a run that failed.

So the runner publishes the two for every agent firing, once each, and the
transports' own are held: a transport's ``agent.message.start`` is not
passed on, and the fields of its last ``agent.message.end`` (its
``stopReason``, its ``session``) go into the one end the firing's outcome
gives (`FiringEvents.end`). A firing can hold more than one turn (a reply
the runner asks again for: a repair, an empty output, a validator's
refusal): a transport's ``agent.message.start`` after its first turn ended
is passed on, with ``fire`` and ``turn``, so that a viewer shows the new
turn's text from its start, and the end of every turn but the firing's
last is held as the first is. Every other event of the firing passes as
it comes. The end adds:

- ``outcome``: ``ended``, ``failed`` or ``stopped`` (stopped by the run's
  stop, which is not a failure: the run's line says ``stopped ... by the
  run's stop``);
- ``error``: the first line of the error a failed or stopped firing raised,
  the text the run's own line prints (an ``http-media`` error has been
  through that transport's redaction by then), and beside it what a failed
  generation says in fields (``code``, ``reason``, ``fix`` and the others of
  `_failure_fields`), the same as in the run's record;
- ``fire``: the firing's number, as the run's lines count it;

and its ``stopReason`` is ``error`` for a failed firing and ``cancelled``
for a stopped one, which a client that reads only ``stopReason`` shows as
such. ``agent.message.start`` carries ``fire`` too: one per firing, and
one more for each turn past its first. A firing that a stop
at once leaves running is ended ``stopped`` before ``run.finished``
(`close_open`), one that had ended at its look and is still closing
``ended``, as the record says each, and its own end, if it comes, is not
published again; a firing's own end is published once its end is settled
(`runner._step_actor`, after `_atomic_firing.happened`), never before;
if it comes first, it says ``stopped`` too, with no ``error``: the stop
at once settled the firing at its look (`_stop_runtime.Firing.settle`,
read through `runner._settled`), and what its end raises after is the
stop's own doing."""

from __future__ import annotations

import threading
from typing import Any

from wfpy._failure_fields import fields_of

#: The outcomes of a firing, and the ``stopReason`` each gives when the
#: transport's own does not hold.
STOP_REASONS = {"ended": "end_turn", "failed": "error", "stopped": "cancelled"}

_OPEN: dict[int, set["FiringEvents"]] = {}
_LOCK = threading.Lock()


class FiringEvents:
    """The events of one agent firing, given to its transport as its
    ``_wf_event_publish``."""

    def __init__(self, stream: Any, instance: str, fire: int, firing: Any = None) -> None:
        self.stream = stream
        self.instance = instance
        self.fire = fire
        #: The firing's record entry (`_stop_runtime.Firing`), whose end is
        #: settled once: what `close_open` says of a firing whose own end
        #: has not come yet.
        self.firing = firing
        self.held: dict[str, Any] = {}
        self.ended = False
        # The transport's turns so far, and whether one ended since the
        # last start.
        self.turns = 0
        self.turn_ended = False

    def _send(self, event: dict[str, Any]) -> None:
        try:
            self.stream.publish({"instance": self.instance, **event})
        except Exception:
            pass

    def publish(self, event: dict[str, Any]) -> None:
        kind = event.get("type")
        if kind == "agent.message.start":
            self.turns += 1
            if self.turns > 1 and self.turn_ended:
                self._send({**event, "fire": self.fire, "turn": self.turns})
            self.turn_ended = False
            return
        if kind == "agent.message.end":
            self.held = {k: v for k, v in event.items() if k != "type"}
            self.turn_ended = True
            return
        self._send(event)

    def end(
        self,
        outcome: str,
        error: BaseException | None = None,
        error_line: str | None = None,
        fields: dict[str, Any] | None = None,
    ) -> None:
        """Publish the firing's one end; nothing after the first. The
        error's line is *error*'s, or *error_line* as the record says it, and
        its fields *error*'s, or *fields*."""
        with _LOCK:
            if self.ended:
                return
            self.ended = True
            _OPEN.get(id(self.stream), set()).discard(self)
        event: dict[str, Any] = {"type": "agent.message.end", **self.held}
        if outcome != "ended" or not event.get("stopReason"):
            event["stopReason"] = STOP_REASONS[outcome]
        event["outcome"] = outcome
        event["fire"] = self.fire
        if error is not None:
            # The run's record says the same line (`_stop_runtime.Firing`).
            from wfpy._stop_runtime import error_line as line_of

            event["error"], fields = line_of(error), fields_of(error)
        elif error_line is not None:
            event["error"] = error_line
        event = {**(fields or {}), **event}
        self._send(event)


def begin(stream: Any, instance: str, fire: int, firing: Any = None) -> FiringEvents:
    """A firing of agent ``instance`` starts: its ``agent.message.start``.
    *firing*, its record entry (`_stop_runtime.Firing`), where the run
    keeps one."""
    events = FiringEvents(stream, instance, fire, firing)
    with _LOCK:
        _OPEN.setdefault(id(stream), set()).add(events)
    events._send({"type": "agent.message.start", "fire": fire})
    return events


def close_open(stream: Any, outcome: str = "stopped") -> None:
    """End every firing of ``stream`` still open: the run's stream ends (a
    stop at once leaves firings running). Each as its end was settled
    (`_stop_runtime.Firing.settle`: a firing that had ended at the stop's
    look and is still closing is ``ended``, as the record says it), and as
    ``outcome`` where it was not."""
    with _LOCK:
        left = list(_OPEN.pop(id(stream), set()))
    for events in left:
        firing = events.firing
        settled = firing.outcome if firing is not None else None
        if settled is None:
            events.end(outcome)
        else:
            events.end(settled, error_line=firing.error, fields=firing.fields)
