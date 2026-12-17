# Proposal: time on tokens

**Status:** phase 1 (tags carried) is implemented. Phases 2 and 3 are proposed.
**Affects:** wfpy (the queues, the choice of an action, the journal and the
checkpoint, the end of a run); dialogram and wfpy-ide read new fields of the
journal and need no new contract.
**Release:** 2.0.0, with [wfpy as a service](service.md). The phases are at the
end.

The workflows wfpy runs are no longer short. A place-and-route round takes half
an hour and an agent turn takes minutes, and the workflows asked for next do not
start when somebody types a command: they start at 02:00, they wait for an
answer until a deadline, they collect what a day produced and report it at
17:00. Products such as n8n and Zapier are built around these needs (a schedule
trigger, a delay, a digest, a wait with a timeout).

The runtime handles the causal side of a workflow well. A firing takes its
tokens atomically, a queue keeps their order, the journal records every firing,
and a run can be resumed at any step and replayed. Lingua Franca, in its turn,
has shown how logical time makes a concurrent program deterministic: every event
carries a tag, and the tags (not the threads) decide the order.

However, nothing in wfpy says *when*. A token is a bare value, and time lives
outside the graph:

- **Time is a runtime option.** `timeout_ms`, the stuck window of an ACP agent
  and `elicit_timeout_ms` are settings of `run()`. A workflow cannot react to
  any of them: no action fires because an answer is late.
- **A choice between ports depends on thread timing.** When two actions of one
  actor read different ports, the one whose token arrives first fires. With
  parallel workers the arrival order is the scheduler's, so two runs of one
  graph may choose differently.
- **A run ends at quiescence.** When nothing can fire, `execute_plan` returns.
  A workflow that has to act tomorrow has nothing to wait in.
- **The record has an order and no time axis.** The journal numbers the
  firings. It does not say when a token was due, nor how late a firing was.

We propose to put time on the tokens, in the style of Lingua Franca, and to
keep the actions of wfpy as they are: a port is still a FIFO queue, an action
still consumes several tokens under a guard, and schedules and priorities keep
their meaning. In particular, we propose:

- a tag on every token, and one rule for the tag of a firing (The model);
- a `delay` on an action and an `after` on a connection (Declaring time);
- timers and events from outside as ordinary sources (Sources of time);
- a choice between actions by time, which is the same under any number of
  workers (Choice by time);
- a run that waits, on the wall clock or on a logical clock (The run that
  waits);
- the tags in the journal and the checkpoint (In the runtime).

## What already exists

Less of this is new than it looks, because the runtime already keeps the place
where a tag belongs.

| piece | what it does today | what it lacks |
| --- | --- | --- |
| `Queue` (`runner.py`) | a deque of bare values, one consumer per queue | nothing beside the value |
| the firing log (`_atomic_firing`) | collects what a firing took and put, per thread, in order | the time of either |
| the journal (`run.wf-journal.jsonl`) | one entry per firing: tokens consumed (a digest), tokens produced, the actor's state | no time at all |
| the checkpoint | the queues and every actor's state, written when a run fails or is stopped | written at no other moment |
| `@source` | a producer that emits one resource once | it cannot emit later, or again |
| the choice of an action (`_ordered_internal_actions`) | schedule, then priority, then declaration order | no notion of which token is earlier |

The observability proposal ([observability.md](observability.md), phase 1) adds
the measured duration of a firing to the journal entry. We read that duration and do
not replace it: a measured duration is physical time, and what we add here is
logical time. The two meet in one place (Two times).

## What is taken from Lingua Franca, and what is left

We take the tag and the role it plays. We leave the reaction and its port.

| Lingua Franca | here |
| --- | --- |
| every event has a tag, and events are processed in tag order | **taken**: every token has a tag, and a choice between tokens is by tag |
| a reaction is logically instantaneous | **taken** for an action that declares no delay |
| a logical action with a delay, `after` on a connection | **taken**: `delay` on an action, `after` on a connection |
| a timer with an offset and a period | **taken**, as a source, with a calendar rule added |
| a physical action takes its tag from the wall clock | **taken** for events from outside, and for firings whose duration is not declared |
| a deadline compares the tag with the wall clock | **taken**, as the lateness of a firing |
| a port holds one value per tag, present or absent | **left**: a port is a FIFO queue, and an action consumes as many tokens as it declares |
| a microstep orders events of equal time | **left**: the order of a queue already orders tokens of equal tag |
| reactions, ordered by their position in a reactor | **left**: actions, guards, schedules and priorities stay |
| one global event queue | **left**: actors still fire in parallel, and only an actor that chooses by time may have to wait |

## The model

**A tag is a time**: an integer number of microseconds since the Unix epoch, in
UTC. Lingua Franca counts nanoseconds. We count microseconds: they are enough for
agents and tools, and they stay exact in JSON as JavaScript reads it (the IDE's
case).

**Every token carries a tag.** An action receives the bare value, as today, and
a guard does too. An action that wants the time asks the context object it may
already declare: `ctx.time` is the time of the firing (its start, as an aware
`datetime`; `ctx.tag` is the same as an integer), and `ctx.lateness` how far the
wall clock is past it.

**Every actor has a clock**, the end of its last firing. It starts at the start
of the run.

**A firing has a start and an end:**

- its start is the latest tag among the tokens it consumes, or the actor's
  clock if that is later;
- its end is its start plus its delay;
- every token it produces carries the end as its tag, and the actor's clock
  moves to the end.

This is the rule of timed dataflow, the one TURNUS applies to an execution
trace, and it has two consequences worth stating. An action that joins two
ports waits for both tokens and fires at the later one; there is no "absent"
input to handle. In addition, the tags on a queue never decrease, because the
clock of the producer never does. Thus, a queue is ordered by time as well as
by arrival.

**The delay of a firing** is, in this order:

1. the `delay` its action declares;
2. for an action of a task, which is Python run in place: zero;
3. for a tool or an agent, whose duration nobody can know in advance: the
   duration measured on a live run, and the one the journal recorded on a
   replay.

The third case is the physical action of Lingua Franca. As a matter of fact,
the tags of a live run then depend on how long an agent took, which is the
truth of the matter. However, a run stays reproducible thanks to the journal: a
replay uses the recorded tags (never the clock).

A measured end is fixed when the firing puts its first token, and not when it
returns. With parallel workers a consumer may take that token while the
producer still runs, so the tag it carries cannot change afterwards. Every
actor kind puts its tokens once it has its result; hence, the end is the
duration of the work.

### Two times

A token has one tag. In addition, the runtime keeps a second number beside it:
the wall clock when the token was put. The difference is the lateness. A daily tick is
tagged 07:00 even when the machine woke at 07:03, so the workflow can name its
report by the day it stands for, and it can read that it is three minutes late.
On a live run with no timer and no declared delay, the two numbers differ
little. However, they part when a run starts late, resumes after a restart, or
is replayed.

## Declaring time

Three places take a duration. A duration is written with `seconds(...)`,
`minutes(...)`, `hours(...)` or `days(...)`.

```python
@action(consumes={"In": 1}, produces={"Out": 1}, delay=seconds(2))
def forward(self, item):          # the actor is busy for two seconds
    return item

connect(ask.Out, review.Late, after=minutes(10))   # the token arrives ten minutes later

return At(report, when)           # `when` is an aware datetime: tagged not before it
```

- **`delay` on an action** is how long the firing takes. The actor's clock
  advances, so an actor with a delay spaces its firings: a rate limit is one
  action with a delay.
- **`after` on a connection** is latency on the edge. The actor is free
  meanwhile. Since it is one constant per queue, the queue stays ordered.
- **`At(value, when)`** tags one produced token "not before `when`". It is how
  an action says "release this at 17:00". The tag is the later of the firing's
  end and `when`, raised to the last tag on that queue if needed, so that the
  queue stays ordered.

## Sources of time

**A timer** is a source that emits a token at each of its tags.

```python
@timer(at="07:00", tz="Europe/Zurich")      # one token a day
class Morning:
    class Ports:
        Tick = Port[Tick](direction="out")

@timer(every=minutes(5))                    # one token every five minutes
class Poll:
    class Ports:
        Tick = Port[Tick](direction="out")
```

A time of day needs a calendar rule and a time zone, since a period of 24 hours
drifts by an hour at each daylight-saving change. `every` is a plain period
counted from the start of the run. The token is a `Tick`: the tag it stands for
and its index.

**An outside source** is a source the environment feeds: a webhook, an answer a
person gives, a file that appears. Its token is tagged with the wall clock at
arrival. This proposal defines the source and the call that injects a token
(`plan.inject(source, value)`); who listens for the event is the service's
business ([service.md](service.md)).

Both are actors like any other. Thus, a workflow that has to start at a time of
day is a nested workflow fed by a timer (one firing per tick):

```python
@workflow(inputs={}, outputs={})
def daily() -> None:
    morning = Morning()
    report = nightly_report()               # a workflow, an actor here
    connect(morning.Tick, report.Start)
```

## Choice by time

Today an action is firable when it is activated (allowed by the schedule, its
tokens present, its guards true) and no activated action has a higher priority.
One stage is added:

> Among the activated actions, the one whose firing would start earliest is
> firable. Priority, then declaration order, decide between actions that would
> start at the same time.

As a result, a timeout needs no construct of its own. It is two actions on two
ports:

```python
@task
class Review:
    class Ports:
        Answer = Port[str](direction="in")
        Late = Port[str](direction="in")
        Out = Port[str](direction="out")
        Escalate = Port[str](direction="out")

    @action(consumes={"Answer": 1}, produces={"Out": 1})
    def take(self, answer: str) -> str:
        return answer

    @action(consumes={"Late": 1}, produces={"Escalate": 1})
    def give_up(self, request: str) -> str:
        return request
```

with `connect(ask.Out, review.Late, after=minutes(10))`. A schedule, or a guard
on a request number, drops the `Late` token of a request that was answered in
time.

### The bound

"Earliest" is only safe when no earlier token can still arrive on the other
ports. Therefore, an actor needs a lower bound on the tag of the next token,
for each input port it chooses on:

- a queue that holds a token: the tag at its head;
- an empty queue whose producer is firing: the start of that firing plus its
  declared delay, or plus the time elapsed so far when the delay is measured;
- an empty queue whose producer is idle: the earliest that producer could
  start, from its clock and the bounds of its own inputs, plus its smallest
  delay;
- a timer: its next tag. A source that has finished: never.

In each case the `after` of the connection is added. An action may fire at tag
*t* when every other port the actor chooses on has a bound later than *t*, or
holds a token of its own to compare.

Three points keep this cheap:

1. **Only an actor that chooses between ports waits.** An actor whose actions
   all read the same ports has nothing to compare, and it fires as today. Most
   actors are of this kind.
2. **On the wall clock the bound moves by itself.** The bound of a firing with
   a measured delay grows with the clock, so the scheduler only has to look
   again when the clock passes the tag it is waiting on.
3. **A cycle needs a delay.** A cycle with no delay on it gives a bound that
   never advances. When such a cycle feeds a choice by time, the plan is
   refused at build time, with the cycle named, as Lingua Franca refuses a
   causality loop.

## The run that waits

**Two clocks.** A run is on the wall clock or on a logical one.

- **Wall clock** (the default for a run with a timer): a token whose tag is in
  the future is held until the wall clock reaches it.
- **Logical clock** (`run(..., clock="logical")`, `wfpy run --logical-time`):
  when nothing can fire, the clock jumps to the next tag. A month of daily
  activations runs in the time its firings take. A firing with a measured
  delay must then declare one, be mocked, or be replayed from a journal; the
  run refuses otherwise, and names the actor.

**Quiescence is no longer the end.** When nothing can fire and a timer or an
outside source may still produce, the run is *idle*: it writes a checkpoint,
which now carries the time of its next wake, and it waits. A run ends when
nothing can fire and nothing can produce, when it reaches the time or the
number of activations it was given (`until=`, `activations=`), or when it is
asked to stop.

**Stop and cancel.** A run can be asked to stop: firings in flight finish, the
checkpoint is written, and the run returns. Moreover, a firing can be asked to
cancel:
an agent's turn is cancelled through its transport, a tool's process is ended,
and the firing gives its tokens back, as a failed one does today.

**The step limit.** Finally, `MAX_STEPS` (100,000 firings) counts the firings
of one activation (not of the run), so that a run that lives for weeks does not
read as an infinite loop.

## In the runtime

**The queue keeps the tag, and the call sites do not change.** `Queue.items`
holds the values, as today, and `Queue.tags` the tag of each, in step (the
first draft of this proposal put a pair in `items`; the tests and the plan's
outputs read `items` as bare values, and they keep doing so). `dequeue`, `peek`
and `try_dequeue` return bare values, and note the tags in the firing log,
which already notes the values. `enqueue` stamps the token with the end of the
firing in progress. As a result, the thirty-odd places that take or put a
token are untouched. The exceptions are the places that carry a token across a
boundary without firing (a nested workflow's inputs and outputs, `if_` and
`loop`), which pass the tag along, and the checkpoint, which reads and writes
both.

A token put before the run begins, or past the queue's own calls, carries no
tag, which reads as the start of the run. The tags of a queue never decrease:
a token put with an earlier tag than the last one is raised to it. In phase 1
this happens in one place, where two streams merge: two actors that feed one
output port of a nested workflow. The port hands its tokens on in the order of
its connections, so a token may arrive behind a later one. Ordering a merge by
time belongs to phase 3.

**A composite has no firing of its own.** A nested workflow is transparent to
time: each token goes in with the tag it has, and comes out with the one the
actors inside gave it. An iteration of a `loop` starts where the one before it
ended, and an `if_` ends when its branch does; both read the clocks of the
actors they ran. Therefore, a nested workflow keeps a clock too (the latest
among the actors inside it).

**The journal entry** gains `start` and `end`, the tag of each produced token
where it differs from `end` (phase 2, with `At`), and the wall clock when the
firing began (`wall`). The header gains the start of the run (`start`), which a
replay takes as its own. The file's version becomes 2. A version 1 journal
still replays: its firings have no tags, and they are given the start of the
run.

**The checkpoint** gains the tag of every queued token (`tags`, beside
`tokens`), every actor's clock (through `actor_state`, so the journal carries
it too), the start of the run (`epoch`), and, in phase 2, each timer's next tag
and the next wake. Its version becomes 2, and a version 1 checkpoint resumes
with every tag at the start of the resumed run.

**A workflow without time behaves as before.** With no timer, no `delay`, no
`after` and no actor that chooses between ports, every rule above reduces to
what the runtime does now. In fact, this is the test of phase 1: every example
and the whole suite pass unchanged.

## What this does not give

- **It does not stop a firing by itself.** A timeout chooses what fires next.
  Interrupting an agent in the middle of a turn is the cancel above, and a
  workflow has to ask for it.
- **Tags of a live run are not reproducible between two live runs.** An agent
  that answers faster gives earlier tags. A replay is reproducible; two fresh
  runs are not, and cannot be.
- **An error is still not a token.** A firing that fails stops the run. Retry
  with a growing `after` needs a failed firing to produce a token on an error
  port, which is a proposal of its own.
- **A choice by time costs a wait.** On a logical clock, an actor that chooses
  between a port fed by a long firing and a timer waits for that firing. This
  is correct, and it is slower than taking what is there.

## Phasing

1. **Tags carried** (implemented; `tests/test_timed_tokens.py`). The tag in the
   queue, the actor clock, `delay`, `after`, `ctx.time`, and version 2 of the
   journal and the checkpoint. Nothing is ordered by a tag yet. Done when the
   suite passes unchanged and a replay reproduces the tags of the run it
   replays.
2. **The run that waits.** Timers, `At`, outside sources, the idle checkpoint,
   stop and cancel, the logical clock, the step limit per activation. Done when
   a daily workflow passes a simulated month in seconds, and a run killed while
   idle resumes without losing a tick.
3. **Choice by time.** The firable rule, the bound, the refusal of a cycle with
   no delay. Done when a timeout, a digest and a debounce are examples in
   `examples/`, and each chooses the same way with one worker and with many.

Phase 3 changes which action fires in an existing workflow whose actor chooses
between ports. Hence, the three phases belong to a major release.

## Open questions

- **Microseconds or nanoseconds.** We propose microseconds for the sake of
  JSON. Nanoseconds would match Lingua Franca and need the tags written as
  strings.
- **The delay of a task's action.** We propose zero, which keeps a workflow of
  tasks reproducible. Measuring it, as for a tool, would make the timeline
  truer and every test dependent on the machine.
- **The calendar rule.** `at=` and `every=` cover a time of day and a period.
  Whether a cron expression is worth a parser of our own, or a dependency, is
  not decided.
- **Choice by time as the default.** We propose it for every actor. The
  alternative is to ask for it per task, which keeps old workflows as they are
  and leaves the nondeterminism where nobody asked.
- **A late token.** A tick that is hours late (after a restart) is delivered,
  and the workflow reads its lateness. Whether a timer should also be able to drop
  late ticks itself, or keep only the latest, is not decided.
