"""The firing journal: what each firing did, and replaying it.

Every firing that completes appends one line to ``run.wf-journal.jsonl``:
which actor fired, the tokens it took from each queue (as a digest), the
tokens it put on each queue, and the actor's state afterwards. A run is then
resumable from any step its queue trace shows (``run(resume_from=...,
at_step=N)``): the run starts again from its inputs, and each actor's first
firings -- those the original run had completed by step N -- are replayed from
the journal instead of run.

Replaying per actor rather than restoring a snapshot is what makes this sound
with parallel workers. A snapshot taken at step N can hold half of a firing
still in flight; but in a dataflow network each actor sees the same sequence of
tokens however its firings interleave with others', so its k-th firing can be
replayed whenever its inputs arrive. A replayed firing checks that the tokens
it takes are the ones the original took. When they are not -- an agent upstream
answered differently -- replay stops there, and the run carries on live.

See ``docs/proposals/resume.md``.
"""

from __future__ import annotations

import bisect
import collections
import hashlib
import json
import mmap
import os
import re
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import IO, TYPE_CHECKING, Any

from wfpy._checkpoint_runtime import (
    NotResumable,
    actor_state,
    decode,
    encode,
    restore_actor_state,
)
from wfpy._connection_rules import RESULT_OF

if TYPE_CHECKING:
    from wfpy._run_artifacts import QueueTraceStep

JOURNAL = "run.wf-journal.jsonl"
VERSION = 1


def _landing(queue: Any, via: tuple[Any, ...] = ()) -> Iterator[tuple[Any, tuple[Any, ...]]]:
    """The queues a token put on *queue* lands on, each with the nested
    workflow output edges (`runner._Outlet`) it goes through."""
    targets = getattr(queue, "targets", None)
    if targets is None:
        yield queue, via
        return
    for target in targets:
        yield from _landing(target, (*via, queue))


def _output_names(actor: Any) -> dict[int, tuple[str, Any, tuple[Any, ...]]]:
    """Each queue a firing of *actor* puts on, by the name its journal entry
    gives it: a queue of the actor's own plan by its id; one of another plan,
    reached through a nested workflow's output port (`runner._Outlet`), by
    that plan's instance path from the run's root, ``:``, and its id
    (``:i.Out-->c.In`` on the top level, ``m:i.Out-->c.In`` inside ``m``), so
    that no two queues of a run are named alike whatever their plans. Keyed
    by the queue's identity: ``(name, queue, the outlets it goes through)``."""
    names: dict[int, tuple[str, Any, tuple[Any, ...]]] = {}
    for queues in actor.out_queues.values():
        for queue in queues:
            for final, via in _landing(queue):
                if via:
                    where = "/".join(via[-1].target_plan.overlay_path_prefix)
                    name = f"{where}:{final.id}"
                else:
                    name = final.id
                names.setdefault(id(final), (name, final, via))
    return names


def actor_path(plan: Any, actor: Any) -> str:
    """The actor's name, under the nested workflows it is in: ``child/leaf``."""
    return "/".join([*plan.overlay_path_prefix, actor.name])


def _digest(encoded: list[Any]) -> str:
    return hashlib.sha256(json.dumps(encoded, sort_keys=True).encode("utf-8")).hexdigest()


def _grouped(log: list[tuple[Any, Any]]) -> list[tuple[Any, list[Any]]]:
    """The values in *log* per queue, queues in the order first touched."""
    by_queue: dict[int, tuple[Any, list[Any]]] = {}
    for queue, value in log:
        by_queue.setdefault(id(queue), (queue, []))[1].append(value)
    return list(by_queue.values())


class Journal:
    """Appends the run's firings, and replays another run's."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.seq = 0
        self._lock = threading.Lock()
        self._file: IO[str] | None = path.open("a", encoding="utf-8")
        # Replay: actor path -> that actor's firings still to replay, in order.
        self._replay: dict[str, collections.deque[dict[str, Any]]] = {}
        self.replaying = False
        self.replay_stopped: str | None = None

    # ── Writing ───────────────────────────────────────────────────────────

    def _write(self, line: dict[str, Any]) -> None:
        if self._file is None:
            return
        from wfpy._run_artifacts import PartedJsonEncoder

        self._file.write(json.dumps(line, cls=PartedJsonEncoder) + "\n")
        self._file.flush()

    def header(
        self,
        *,
        workflow_name: str,
        graph: str,
        inputs: dict[str, Any] | None,
        resumed_from: str | None = None,
        resumed_from_checkpoint: str | None = None,
    ) -> None:
        from wfpy._checkpoint_runtime import CONTROL_SCHEME, GRAPH_SCHEME, wfpy_version

        head: dict[str, Any] = {
            "version": VERSION,
            "wfpyVersion": wfpy_version(),
            "graphScheme": GRAPH_SCHEME,
            "controlScheme": CONTROL_SCHEME,
            "workflowName": workflow_name,
            "graph": graph,
            # A firing of this run sent on every port it produces (`left_out`).
            "sendsOnEveryPort": True,
        }
        if resumed_from is not None:
            head["resumedFrom"] = resumed_from
            if resumed_from_checkpoint is not None:
                # The checkpoint file it started from, resolved: a resume of
                # this run starts from it again (no inputs, no step).
                head["resumedFromCheckpoint"] = resumed_from_checkpoint
        else:
            try:
                head["inputs"] = encode(inputs or {}, "inputs")
            except NotResumable as exc:
                head["inputsNotSaved"] = str(exc)
        with self._lock:
            self._write({"header": head})

    def record(
        self,
        plan: Any,
        actor: Any,
        taken: list[tuple[Any, Any]],
        put: list[tuple[Any, Any]],
        context_version: int,
        *,
        replayed: bool = False,
    ) -> int:
        """Append one completed firing; returns its sequence number."""
        path = actor_path(plan, actor)
        entry: dict[str, Any] = {"actor": path, "fireCount": actor.fire_count}
        if actor.control is not None:
            # Its tokens are another node's, handed on (`step_before_sent`).
            entry["control"] = actor.control.kind
        if replayed:
            entry["replayed"] = True
        try:
            entry["consumed"] = [
                [queue.id, len(values), _digest([encode(v, path) for v in values])]
                for queue, values in _grouped(taken)
            ]
            names = _output_names(actor)
            produced: list[list[Any]] = []
            for queue, values in _grouped(put):
                name = names[id(queue)][0] if id(queue) in names else queue.id
                produced.append([name, [encode(v, f"{path}->{name}") for v in values]])
            entry["produced"] = produced
            entry.update(actor_state(actor, encode, path))
            if plan.context_version != context_version:
                entry["context"] = {
                    "store": encode(plan.context_store, "context"),
                    "version": plan.context_version,
                    "commitSeq": plan.context_commit_seq,
                }
        except NotResumable as exc:
            # Recorded all the same, so the steps keep their numbers; a resume
            # replays up to this firing and runs it live.
            for key in ("consumed", "produced", "state", "chatHistory", "context"):
                entry.pop(key, None)
            entry["notReplayable"] = str(exc)
        with self._lock:
            self.seq += 1
            entry["seq"] = self.seq
            self._write(entry)
            return self.seq

    def close(self) -> None:
        with self._lock:
            if self._file is not None:
                self._file.close()
                self._file = None

    # ── Replaying ─────────────────────────────────────────────────────────

    def load_replay(self, entries: list[dict[str, Any]]) -> None:
        """Replay *entries* (another run's firings, in order) as they come due."""
        for entry in entries:
            self._replay.setdefault(entry["actor"], collections.deque()).append(entry)
        self.replaying = bool(self._replay)

    def pending(self) -> bool:
        return any(self._replay.values())

    @property
    def to_replay(self) -> list[dict[str, Any]]:
        """The firings still to replay."""
        return [entry for due in self._replay.values() for entry in due]

    def stop_replay(self, reason: str) -> None:
        """Run everything live from here; the first reason is kept."""
        if self.replaying:
            self.replay_stopped = reason
        self.replaying = False
        self._replay.clear()

    def replay_firing(self, plan: Any, actor: Any, firing: Any = None) -> bool | None:
        """Replay *actor*'s next recorded firing.

        ``None``: nothing to replay for it, so fire it live. ``False``: its
        recorded inputs have not all arrived yet. ``True``: replayed. With
        *firing* (the runner's ``_atomic_firing`` around it), its entry is
        written through ``firing.journal``: a write that fails leaves the
        replayed firing happened, and is raised after it.
        """
        due = self._replay.get(actor_path(plan, actor))
        if not due:
            return None
        entry = due[0]
        if "notReplayable" in entry:
            self.stop_replay(f"{entry['actor']}: {entry['notReplayable']}")
            return None

        in_queues = {q.id: q for queues in actor.in_queues.values() for q in queues}
        taking: list[tuple[Any, int]] = []
        for queue_id, count, digest in entry["consumed"]:
            queue = in_queues.get(queue_id)
            if queue is None:
                self.stop_replay(f"{entry['actor']}: no input queue {queue_id}")
                return None
            if queue.size() < count:
                return False
            try:
                arrived = [encode(v, entry["actor"]) for v in queue.peek(count)]
            except NotResumable:
                arrived = None
            if arrived is None or _digest(arrived) != digest:
                self.stop_replay(
                    f"{entry['actor']} (firing {entry['fireCount']}): its inputs differ "
                    "from the original run's"
                )
                return None
            taking.append((queue, count))

        # A nested workflow's output edge (`runner._Outlet`) put its tokens
        # on its parent's queues, which the entry names (`_output_names`):
        # each is put back there, as it was then, and recorded on the edges
        # it went through. An entry that names a queue the actor has not is
        # another graph's: the replay stops there, before anything is taken.
        out_queues = {name: (final, via) for name, final, via in _output_names(actor).values()}
        for queue_id, _tokens in entry["produced"]:
            if queue_id not in out_queues:
                self.stop_replay(f"{entry['actor']}: no output queue {queue_id}")
                return None

        due.popleft()
        taken: list[tuple[Any, Any]] = []
        for queue, count in taking:
            for _ in range(count):
                taken.append((queue, queue.dequeue()))

        put: list[tuple[Any, Any]] = []
        from wfpy._run_artifacts import _record_edge, _record_edge_token

        for queue_id, tokens in entry["produced"]:
            queue, via = out_queues[queue_id]
            for token in tokens:
                value = decode(token)
                queue.enqueue(value)
                for outlet in via:
                    _record_edge(outlet.sub_plan, outlet, value)
                _record_edge_token(via[-1].target_plan if via else plan, queue, value)
                put.append((queue, value))
                if via:
                    via[-1].landed()

        actor.fire_count = entry["fireCount"]
        restore_actor_state(actor, entry)
        context_version = plan.context_version
        context = entry.get("context")
        if context is not None:
            # In place: a nested workflow's plan shares its parent's store
            # (`runner._step_workflow`), which a new dict would leave as it was.
            store = decode(context["store"])
            plan.context_store.clear()
            plan.context_store.update(store or {})
            plan.context_version = context["version"]
            plan.context_commit_seq = context["commitSeq"]
        if firing is None:
            self.record(plan, actor, taken, put, context_version, replayed=True)
        else:
            firing.journal(
                lambda: self.record(plan, actor, taken, put, context_version, replayed=True)
            )
        return True


def load_journal(run_dir: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """The header and the firings of the journal in *run_dir*."""
    path = run_dir / JOURNAL
    if not path.is_file():
        raise FileNotFoundError(
            f"no {JOURNAL} in {run_dir}: the run was made without a queue trace, or "
            "by a wfpy that did not keep one"
        )
    header: dict[str, Any] | None = None
    entries: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except ValueError:
            break  # a line cut short by a run that was killed: the rest is gone
        if "header" in record:
            header = record["header"]
        else:
            entries.append(record)
    if header is None:
        raise ValueError(f"{path} has no header line")
    return header, entries


def left_out(
    plan: Any, run_dir: Path, replayed: list[dict[str, Any]] | None
) -> dict[tuple[str, str], int]:
    """How many firings of *run_dir*'s run sent nothing on a port that their
    action sends on, by the node and the port (no port where the node has
    several actions that read the same). wfpy let a firing do so once, and
    since it does not, a journal's header says ``sendsOnEveryPort``. Of the
    firings *replayed* alone; None for all that the journal holds."""
    try:
        with open(run_dir / JOURNAL, encoding="utf-8") as journal:
            header = json.loads(journal.readline()).get("header") or {}
        if header.get("sendsOnEveryPort"):
            return {}
        entries = load_journal(run_dir)[1] if replayed is None else replayed
    except (OSError, ValueError, AttributeError):
        return {}
    actors: dict[str, Any] = {}
    plans = [plan]
    for one in plans:
        for actor in one.actors:
            actors[actor_path(one, actor)] = actor
            if actor.sub_plan is not None:
                # As its firing will name it (`runner._run_sub_plan`).
                actor.sub_plan.overlay_path_prefix = [*one.overlay_path_prefix, actor.name]
                plans.append(actor.sub_plan)
    found: dict[tuple[str, str], int] = collections.Counter()
    for entry in entries:
        actor = actors.get(entry["actor"])
        if actor is not None and "produced" in entry:
            missing = _ports_left_out(actor, entry)
            if missing:
                found[entry["actor"], missing[0] if len(missing) == 1 else ""] += 1
    return dict(found)


def _ports_left_out(actor: Any, entry: dict[str, Any]) -> list[str]:
    """The ports on which a recorded firing of *actor* sent nothing, though
    each action that reads what it read sends on one of them."""
    from wfpy.core import TaskMeta

    if not isinstance(actor.meta, TaskMeta) or actor.kind != "internal":
        return []
    names = _output_names(actor)
    read = {queue_id for queue_id, _count, _digest_of in entry["consumed"]}
    sent = {name for name, _tokens in entry["produced"]}
    missing: list[str] = []
    for adef in actor.meta.actions:
        consumes = actor.in_queues if adef.consumes is None else adef.consumes
        if {actor.in_queues[port][0].id for port in consumes if actor.in_queues.get(port)} != read:
            continue
        left = [
            port
            for port in adef.produces or {}
            if any(
                names[id(final)][0] not in sent
                for queue in actor.out_queues.get(port, [])
                for final, _via in _landing(queue)
            )
        ]
        if not left:
            return []  # it may be this action that fired
        missing += [port for port in left if port not in missing]
    return missing


def _whole_seq(entries: list[dict[str, Any]]) -> int:
    """The last firing the journal holds whole: its entries are written in
    order, one line each, so a line cut short by a process ended in its
    write is the last, which `load_journal` drops with what follows."""
    return int(entries[-1].get("seq", 0)) if entries else 0


def journalled_steps(steps: list[dict[str, Any]], entries: list[dict[str, Any]]) -> int:
    """How many of the trace's *steps*, from the first, a resume can start
    at: each up to the first whose firings (``journalSeq``) the journal's
    *entries* do not hold whole. A step is taken once its firing is
    journalled, but its count of firings is read beside the others' writes,
    and the trace and the journal are written apart: a stop at once can
    find a step whose firing is in no whole line."""
    held = _whole_seq(entries)
    count = 0
    for step in steps:
        seq = step.get("journalSeq")
        if seq is None or int(seq) > held:
            break
        count += 1
    return count


def has_inputs(run_dir: Path) -> bool:
    """Whether *run_dir*'s journal holds the inputs its run started from, so
    that the run can be resumed at its step 0 (``--at-step 0``)."""
    try:
        with open(run_dir / JOURNAL, encoding="utf-8") as journal:
            first = journal.readline()
        return "inputs" in json.loads(first).get("header", {})
    except (OSError, ValueError, AttributeError):
        return False


#: How a run that did not finish is resumed, as its record's
#: ``error.resumeBy`` and its line say it (`resume_by`). Each is a
#: continuation, ``wfpy run --resume-from <it>`` with no ``--at-step``: what
#: ended is kept. A run again at a step (``--at-step``) is another thing,
#: said by the record's ``resumableAtStep``.
RESUME_BY = ("checkpoint", "journal", "resumedFromCheckpoint", "none")


def resume_by(run_dir: Path, resumed_from_checkpoint: str | None) -> str:
    """How the run of *run_dir*, which did not finish (it failed, or was
    stopped), is continued, from its files and the checkpoint it was itself
    resumed from: from its own checkpoint (written, and resumable); from
    its journal (`continues`), where no checkpoint was written; from that
    checkpoint again, where its journal is not there to read; or not at
    all. A checkpoint written but not resumable holds state that cannot be
    saved, which its journal could not replay either: not continued."""
    from wfpy._checkpoint_runtime import CHECKPOINT

    if _resumable_checkpoint(run_dir):
        return "checkpoint"
    if (run_dir / CHECKPOINT).is_file():
        return "none"
    if continues(run_dir):
        return "journal"
    if resumed_from_checkpoint is not None:
        return "resumedFromCheckpoint"
    return "none"


def said_at_a_step(run_dir: Path, resume_by: str) -> bool:
    """Whether the record of *run_dir*'s run, continued as *resume_by* says,
    says the step it can be run again at (``resumableAtStep``) and the
    firings a continuation keeps past it (``firingsEndedPastTheStep``):
    where its journal holds its inputs and it is not continued from its
    checkpoint. A run with a resumable checkpoint says neither; one started
    from a checkpoint has no inputs to run again from."""
    return resume_by != "checkpoint" and has_inputs(run_dir)


def continues(run_dir: Path) -> bool:
    """Whether *run_dir*'s journal can be continued (`continuation`): it
    holds the inputs its run started from, or names the checkpoint it
    started from."""
    try:
        with open(run_dir / JOURNAL, encoding="utf-8") as journal:
            head = json.loads(journal.readline()).get("header", {})
    except (OSError, ValueError, AttributeError):
        return False
    return isinstance(head, dict) and ("inputs" in head or "resumedFromCheckpoint" in head)


def _resumable_checkpoint(run_dir: Path) -> bool:
    """Whether *run_dir* holds a checkpoint a resume takes (its
    ``resumable``)."""
    from wfpy._checkpoint_runtime import CHECKPOINT

    try:
        checkpoint = json.loads((run_dir / CHECKPOINT).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return isinstance(checkpoint, dict) and checkpoint.get("resumable") is True


def resumable_step(run_dir: Path) -> int:
    """The last step of *run_dir* a run again at a step can take, read from
    its files on disk as they are now (`journalled_steps` of its trace and
    its journal): the record's ``resumableAtStep``, and the last
    `entries_at_step` takes. 0 when there is none.

    Read without parsing the tokens either file holds (`_trace_steps`,
    `last_whole_seq`), so that a stop at once reads it within its bound
    whatever the size of the run's values."""
    try:
        steps = _trace_steps(run_dir / "run.wf-queues.json")
        held = last_whole_seq(run_dir)
    except (OSError, ValueError):
        return 0
    count = 0
    for step in steps:
        seq = step.get("journalSeq")
        if seq is None or int(seq) > held:
            break
        count += 1
    return count


#: The trace each run of this process placed, by its path: the file's
#: status as it was placed (inode, size, time) and its steps as
#: `_trace_steps` gives them (`note_trace`).
_TRACES: dict[str, tuple[tuple[int, int, int], list[dict[str, Any]]]] = {}


def _light(steps: list[Any]) -> list[dict[str, Any]]:
    """Of each of a trace's *steps*, what a resume reads of it: its actor,
    the actor's kind and its journal position."""
    return [
        {
            "actorInstanceName": step.get("actorInstanceName"),
            "actorKind": step.get("actorKind"),
            "journalSeq": step.get("journalSeq"),
        }
        for step in steps
    ]


def note_trace(path: Path, placed: Any, steps: list[QueueTraceStep]) -> None:
    """Keep what a resume reads of the trace's *steps* just placed at *path*
    (*placed*: its `os.stat_result`), as `_light` gives it of the file."""
    key = (placed.st_ino, placed.st_size, placed.st_mtime_ns)
    _TRACES[str(path)] = (
        key,
        [
            {
                "actorInstanceName": step.actor_instance_name,
                "actorKind": step.actor_kind,
                "journalSeq": step.journal_seq,
            }
            for step in steps
        ],
    )


def _trace_steps(path: Path) -> list[dict[str, Any]]:
    """The steps of the trace at *path*, each its actor and journal
    position: as this process placed it, where the file is still that one,
    else parsed."""
    known = _TRACES.get(str(path))
    status = os.stat(path)
    if known is not None and known[0] == (status.st_ino, status.st_size, status.st_mtime_ns):
        return known[1]
    trace = json.loads(path.read_text(encoding="utf-8"))
    steps = trace.get("steps") if isinstance(trace, dict) else None
    return _light(list(steps or []))


#: The end of a journal line as `Journal.record` writes it: ``seq`` last.
_SEQ_AT_END = re.compile(rb'"seq": (\d+)\}$')


def last_whole_seq(run_dir: Path) -> int:
    """`_whole_seq` of *run_dir*'s journal, from `journal_heads`: no value
    of a line parsed."""
    heads = journal_heads(run_dir)
    return int(heads[-1]["seq"]) if heads else 0


def entries_at_step(
    run_dir: Path, step: int, entries: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """The firings of *entries* that a run again at step *step* replays:
    those the trace's first *step* steps hold, and no other. Step 0 is the
    run's start: nothing is replayed.

    Chosen per actor, not by one cut-off. With parallel workers another
    actor's firing can be journalled between a firing's own journal entry and
    its step in the trace, so "everything journalled by step N" holds a firing
    the trace puts after N. So an actor the trace shows replays its entries up
    to its own last step at or before N; an actor inside a nested workflow
    follows that workflow's steps (its path starts with the workflow's name).
    The firings of an actor the trace never shows have no step: a top-level
    firing that ended as a stop at once wrote the trace, a nested workflow
    whose own firing has no step, which is one step, at the end of that
    firing. A firing that ended inside one that a stop at once cut, and a
    top-level firing whose step the trace does not hold, is past every step,
    fired again by a run again at any step, kept by a continuation
    (`continuation`; the record's ``firingsEndedPastTheStep``).
    """
    if step < 0:
        raise ValueError(f"at_step must be 0 or more, not {step}")
    if step == 0:
        return []
    steps = _steps_of(run_dir)
    if step <= len(steps) and any("journalSeq" not in entry for entry in steps[:step]):
        raise ValueError(
            f"{run_dir}'s trace carries no journal positions: the run was made by a wfpy "
            "that did not keep a journal"
        )
    held = journalled_steps(steps, entries)
    if not steps:
        raise ValueError(
            f"{run_dir} has no step {step}: no firing of it completed a step; it can be run "
            "again from its start, at step 0"
        )
    if step > held:
        if held == 0:
            raise ValueError(
                f"{run_dir} has no step {step}: its journal holds no step whole; it can be "
                "run again from its start, at step 0"
            )
        raise ValueError(f"{run_dir} has no step {step}; its steps are 1 to {held}")
    return _held_at(steps, step, entries)


def step_before_sent(
    run_dir: Path, upto: int, plan_path: tuple[str, ...], queue_id: str, waiting: int
) -> int:
    """The last step at or before *upto* of *run_dir*'s run whose run again
    (`entries_at_step`) replays no firing that sent the first of the *waiting*
    tokens on the queue *queue_id* of the plan at *plan_path*. An `if_` and a
    `loop` make no value, and hand on what they were sent: the firing that is
    meant is the one that sent it to them. 0, the run's start, where no line of
    the journal says who sent it (the workflow's own input)."""
    try:
        entries, steps = load_journal(run_dir)[1], _steps_of(run_dir)
    except (OSError, ValueError):
        return 0
    sent = _sent_on(entries, "/".join(plan_path), queue_id)
    if len(sent) < waiting:
        return 0
    sender = sent[-waiting]
    while "control" in sender:
        taken = _handed_on(sender, queue_id)
        if taken is None:
            return 0
        # Of the plan the construct is in, which may be a nested workflow's.
        here, queue_id, place = _plan_of(sender), taken, 0
        for entry in entries:
            if int(entry["seq"]) >= int(sender["seq"]):
                break
            if _plan_of(entry) == here:
                place += sum(n for name, n, _ in entry.get("consumed") or [] if name == queue_id)
        sent = _sent_on(entries, here, queue_id)
        if len(sent) <= place:
            return 0
        sender = sent[place]
    seq = int(sender["seq"])
    at = [entry for entry in entries if int(entry["seq"]) == seq]
    # What a step holds, the next ones hold too.
    return bisect.bisect_left(range(1, upto + 1), 1, key=lambda n: len(_held_at(steps, n, at)))


def _plan_of(entry: dict[str, Any]) -> str:
    """The instance path of the plan the actor of a firing is in."""
    return str(entry["actor"]).rpartition("/")[0]


def _sent_on(entries: list[dict[str, Any]], here: str, queue_id: str) -> list[dict[str, Any]]:
    """The firing that sent each token of the queue *queue_id* of the plan at
    *here*, in their order: one of that plan, or one of a nested workflow,
    which names the queue with its plan (`_output_names`)."""
    return [
        entry
        for entry in entries
        for name, values in entry.get("produced") or []
        if name == f"{here}:{queue_id}" or (name == queue_id and _plan_of(entry) == here)
        for _value in values
    ]


def _handed_on(entry: dict[str, Any], queue_id: str) -> str | None:
    """Of a firing of an `if_` or a `loop`, the queue it took what it put on
    *queue_id* from: the same connection, where it waited for the choice
    (``s.Out-->a.In@c``), else what it read that is no condition of its own."""
    taken = [str(name) for name, _count, _digest_of in entry.get("consumed") or []]
    edge = (queue_id, queue_id.rpartition("@")[0])
    waited = [name for name in taken if "@" in name and name.rpartition("@")[0] in edge]
    if waited:
        return waited[0]
    name = str(entry["actor"]).rpartition("/")[2]
    read = [q for q in taken if q.endswith(tuple(f"-->{name}.{p}" for p in _GIVES))]
    return read[0] if read else None


#: The ports whose tokens an `if_` or a `loop` gives, whole or item by item.
_GIVES = ("iter", *RESULT_OF.values())


def continuation(run_dir: Path, entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The firings of *entries* a continuation of *run_dir*'s run from its
    journal replays: every one whose line is whole (`load_journal`), at any
    depth, as done, as a checkpoint keeps what ended. A firing whose line is
    whole has happened: its outputs were queued, or are queued by its
    replay."""
    return list(entries)


def _steps_of(run_dir: Path) -> list[dict[str, Any]]:
    """The trace's steps."""
    trace_path = run_dir / "run.wf-queues.json"
    if not trace_path.is_file():
        raise FileNotFoundError(
            f"no run.wf-queues.json in {run_dir}, which says the run's steps: the run ended "
            "before it wrote the file, or an earlier wfpy made it and it completed no step. "
            "It can be run again from its start, at step 0"
        )
    steps = json.loads(trace_path.read_text(encoding="utf-8")).get("steps") or []
    return list(steps)


def _held_at(
    steps: list[dict[str, Any]], step: int, entries: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """The firings of *entries* the trace's steps up to *step* hold, per
    actor (`entries_at_step`); none at step 0.

    A firing of an actor the trace shows, or of one inside it, is held up to
    that actor's own last step at or before *step*, whose ``journalSeq`` is the
    journal's length when it was taken. A firing of an actor the trace never
    shows is one whose step it does not hold (a top-level firing that ended as
    a stop at once wrote the trace, a firing inside a nested workflow that has
    no step), which no step holds."""
    if step == 0:
        return []
    upto: dict[str, int] = {}
    for entry in steps[:step]:
        upto[entry["actorInstanceName"]] = int(entry["journalSeq"])
    return [e for e in entries if int(e["seq"]) <= upto.get(e["actor"].split("/", 1)[0], 0)]


def past_the_step(run_dir: Path, step: int, entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The firings of *entries* a continuation keeps that a run again at
    step *step* fires again: each one whole in the journal that no step up
    to *step* holds (a firing inside a composite whose own firing has no
    step, one whose step the trace does not hold). None at the last step
    of a run that finished."""
    if step == 0:
        held: set[int] = set()
    else:
        try:
            steps = _trace_steps(run_dir / "run.wf-queues.json")
        except FileNotFoundError:
            steps = _steps_of(run_dir)  # its own words
        held = {int(entry["seq"]) for entry in _held_at(steps, step, entries)}
    return [entry for entry in entries if int(entry["seq"]) not in held]


#: The start of a firing's line as `Journal.record` writes it.
_HEAD = re.compile(rb'^\{"actor": ("(?:[^"\\\\]|\\\\.)*"), "fireCount": (-?\d+)[,}]')


def journal_heads(run_dir: Path) -> list[dict[str, Any]]:
    """The ``actor``, ``fireCount`` and ``seq`` of each firing *run_dir*'s
    journal holds whole, as `load_journal` gives them, read from each line's
    start and end without parsing the values between: a stop at once reads
    them within its bound whatever the size of the run's tokens. A line of
    another form is read by `load_journal`, and so is the whole journal
    then."""
    path = run_dir / JOURNAL
    heads: list[dict[str, Any]] = []
    with open(path, "rb") as journal:
        size = os.fstat(journal.fileno()).st_size
        # Mapped, not read: no copy of a line, and no read call per block of
        # it (each a wait for the interpreter's lock, which a busy thread of
        # the run can make long).
        whole = True
        if size:
            with mmap.mmap(journal.fileno(), size, access=mmap.ACCESS_READ) as text:
                at = 0
                while at < size:
                    end_at = text.find(b"\n", at)
                    ended = end_at >= 0
                    stop = end_at if ended else size
                    first = text[at : min(stop, at + 4096)]
                    last = text[max(at, stop - 64) : stop]
                    at = stop + 1
                    if first.startswith(b'{"header"') or not (first + last).strip():
                        continue
                    if not ended and not last.rstrip().endswith(b"}"):
                        break  # a last line cut short, which load_journal drops
                    head = _HEAD.match(first)
                    seq = _SEQ_AT_END.search(last.rstrip())
                    if not ended or head is None or seq is None:
                        whole = False  # read whole below
                        break
                    heads.append(
                        {
                            "actor": json.loads(head.group(1)),
                            "fireCount": int(head.group(2)),
                            "seq": int(seq.group(1)),
                        }
                    )
        if whole:
            return heads
    _, entries = load_journal(run_dir)
    return [
        {"actor": e["actor"], "fireCount": e.get("fireCount", 1), "seq": e["seq"]} for e in entries
    ]


def past_the_step_said(run_dir: Path, step: int) -> list[dict[str, Any]]:
    """`past_the_step` of *run_dir*'s files as they are on disk, at the
    record's ``resumableAtStep`` *step*, each firing as the record's lists
    say one (``instance``, ``entityInstanceName``,
    ``entityInstancePath``, ``fire``, ``outcome``), with its journal line's
    ``journalSeq``: the record's ``firingsEndedPastTheStep``."""
    try:
        past = past_the_step(run_dir, step, journal_heads(run_dir))
    except (OSError, ValueError):
        return []
    said = []
    for entry in past:
        path = str(entry["actor"]).split("/")
        said.append(
            {
                "instance": str(entry["actor"]),
                "entityInstanceName": path[-1],
                "entityInstancePath": path,
                "fire": int(entry.get("fireCount", 1)) - 1,
                "outcome": "ended",
                "journalSeq": int(entry["seq"]),
            }
        )
    return said
