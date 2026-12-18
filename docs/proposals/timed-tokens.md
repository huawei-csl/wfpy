# Proposal: time on tokens

**Status:** phases 1 (tags carried) and 2 (the run that waits) are implemented,
the second without the outside source and without the cancelling of a firing.
Phase 3 is proposed.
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
clock of the run is past it.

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

**The shared context carries time too.** The context (`@context`) is no
token: a firing reads and writes it beside the tokens it takes and puts. Left
without time, a value written by a firing that ends at 90 was read by one that
starts at 70, whichever of the two the workers ran first. Three rules close
this, and they are those of a queue:

- a write carries the end of its firing as its tag;
- a write whose tag is later than the clock of the run is *held* until then,
  as a token is: the value is not in the context before the firing that gives
  it has ended (one tagged after `until` never lands, not even behind a write
  made at once past `until`, and a verbose run reports it as it does a token
  left on a queue);
- a firing that reads a path starts no earlier than the tag that path was last
  written at, as it does for a token it takes.

The tag of a path never decreases (a write that carries an earlier one is
raised to the last). A path stands for what is under it and for what holds it
(`global.plan` for `global.plan.steps`), and an agent, which is given a view of
the context with its request, has read every path that the view shows.

A write is held when the end of its firing is later than the clock of the run:
that of an action with a `delay`, or of one whose start a reading raised past
the clock. A tool and an agent write at once, at the time they have taken so
far; on the logical clock that time is later than the clock of the run until
the firing has ended. The context takes its writes as follows:

- held writes land in the order of their tags;
- a write made at once lands behind what is held for an earlier tag, and never
  behind what is held past `until`, which the clock does not reach;
- a write that comes with an earlier tag than its path already has is raised
  to it, as a token put on a queue is, and its value replaces the one there. A
  write made after the clock has passed its tag is therefore not put back in
  the order of the tags (see the limits below).

Two writes are outside these rules, and each for a reason:

- **An action that declares an output and gives nothing did not fire** (it
  took no token and moved no state of its schedule), so there is no firing
  whose end its write could wait for. It is made at the start of that asking.
  Held for the delay of the action, it would land as time that moved, have
  the action asked again, and so be written again without end.
- **The runtime's own record of a tool call carries no time.** Each call of a
  tool is noted under `tools.calls.<name>`, and the default view of an agent
  shows `tools.*`. This log is the runtime's record of what has run so far, in
  real time, and no value that one firing gives another. Timed, it made every
  agent of a run start no earlier than the last tool call before it, and a
  choice downstream then depended on the number of workers. Untimed, it is
  read as it was before time: an agent whose view shows it may see a call
  whose firing ends after its own start, and is not raised by it, so what the
  agent is shown depends on what has already run (see the limits below). A
  write that a workflow's own code makes under `tools.*` is timed as any
  other.

### Two times

A token has one tag. In addition, a run has a clock (the wall clock, unless
it is asked for the logical one), and the difference between the clock and the
tag of a firing is its lateness. A daily tick is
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

As implemented, the stage applies where there is something to choose and a
time to choose by:

- **to an actor whose actions read different input ports.** Actions that read
  the same ports (one that takes two tokens of a port, one that takes one)
  fire as they always did;
- **in a timed run** (a timer, a `delay`, an `after` or an `At`). In a
  workflow that declares no time every tag is the start of the run, the rule
  would decide nothing, and the bound below would only make its actors wait.
  Such a workflow chooses as it did before this proposal.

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
3. **A cycle needs no refusal.** A cycle with no delay on it gives a bound
   that never advances. The first draft refused such a plan at build time, as
   Lingua Franca refuses a causality loop. However, the commonest cycle is an
   actor that sends itself a token (the debounce), and a run already has the
   moment that settles the others, so nothing is refused (see below).

**As implemented.** The bound is read on demand, by the actor that chooses,
from its port upstream through the graph (`_token_bound` in `runner.py`): a
queue, then what feeds it, through a nested workflow in either direction, an
`if_` and a `loop`. Five rules complete the list above.

- **One moment.** The bound is read from many places while other actors
  fire. It is only sound if no token is between two places when it is read.
  Hence, a firing is marked on its actor before its first token leaves a
  queue, and a token that moves without a firing (across the boundary of a
  nested workflow, into an `if_` or a `loop`, out of a timer) moves under
  one lock of the run, the one a choice is made under
  (`RunClock.choice_lock`). In addition, the count of activity of the run
  moves with every token put or taken, with the queue held. A reading that
  finds the count where it was is of one moment; another is read again
  (three times at most, then the actor waits).
- **Its own firing.** What the firing of the actor would cause cannot come
  before that firing. The search therefore stops at the actor that chooses,
  and a loop back to itself is never waited for.
- **A source that has nothing to fire.** An actor with no input whose
  schedule and guards leave it nothing to fire gives nothing until it has
  fired again: they read its own state, which only a firing of it changes. An
  actor that waited for it is asked again when that is known. A source whose
  action *ran* and gave nothing is still waited for, since what the action
  read (the shared context) is another firing's to change. An agent with no
  input gives nothing once it has fired its count.
- **Actions on the same ports.** Of the actions that read the same ports, the
  first that is activated stands for all, in the order they always had. Time
  decides between it and the actions on other ports.
- **The quiet instant.** When nothing in the run can fire at an instant and
  nothing is in flight, the earliest waiting choice is let go (the first in
  the workflow, for two with the same start), before the clock moves. Nothing
  earlier can then be produced at that instant, so the choice is the right
  one; and of two actors that wait for each other on a cycle with no delay,
  one goes. Time never passes over a choice. The step limit does not take a
  choice let go for the run going quiet, so a cycle that is let go for ever
  still meets it.

On the wall clock, a choice that only waits for firings whose end is measured
asks to be looked at again when the time they have run passes its own start
(`RuntimeActor.choice_wake`). No event says that this time has come, so every
scheduler asks in each pass (`_due_choices`). A limit on a tool thus fires
while the tool still runs.

Actors that do not choose between ports never take the lock of the run, and
read no bound.

## The run that waits

**Held and busy.** A run has a clock, and a tag is compared with it. A token
whose tag is later than the clock is *held*: its consumer does not see it yet.
An actor whose clock (the end of its last firing) is later is *busy*: it fires
nothing yet. These two rules make a `delay` and an `after` a wait, and they are
the whole of it: the clock never makes a tag, and only says when one is due.

**Two clocks.** A run is on the wall clock or on a logical one.

- **Wall clock** (the default): the run waits for the next tag for real.
- **Logical clock** (`run(..., clock="logical")`, `wfpy run --logical-time`):
  the clock stands still while something can fire, and jumps to the next tag
  when nothing can. A month of daily activations runs in the time its firings
  take. The time that a measured firing took (a tool, an agent) has passed for
  real. The logical clock is therefore set forward to the end of such a
  firing, which is the one way it moves without a jump. Our first draft
  refused such a firing;
  nothing can declare the delay of a tool or of an agent yet, and a mocked
  agent cannot be told from a real one, so the refusal would have closed the
  logical clock to every workflow that has one.

A workflow that declares no time (no timer, no `delay`, no `after`, no `At`)
is not concerned by either clock: no tag of it is compared with the clock
(`RunClock.timed`), and it runs as it always did. On one machine the
comparison would be harmless, since every tag is already past. It is not for a
run resumed where the clock is behind: such a run would be held for the
difference. A run that is given `until` is the exception: it is told where to
end, which is a time, so it is a timed run whatever its workflow declares, and
in every respect (an actor that chooses between ports chooses by time in it).
Without that, `--until` on a loop of agents that declares nothing was read and
then ignored, and the loop ran on.

The wall clock of a run is the time of day, which follows a machine that slept
(a steady clock stops for the night), except that it never goes back. When the
time of day is set back under a run, the clock of the run stands still until
the time of day has caught up with it. The alternative (to keep running on a
steady clock) never stalls. It gives a time of day in a timer early by the
correction, for as long as the run lives.

**Time passes in one place.** Only the scheduler of the top plan waits or
jumps. A nested workflow, the branch of an `if_` and the body of a `loop` fire
what can fire now and give the hand back; their firing stays under way
(`RuntimeActor.pending`, which a failure already used) and the run comes back
to it once the clock has moved. Our first implementation let each scheduler wait
for itself: a loop fed by a timer then never ended an iteration, since the
timer's next tick was always still to come, and a wait inside a nested
workflow kept a worker from everything else. An `if_` or an iteration of a
`loop` ends once nothing in its scopes is held or busy. A nested workflow
takes its tokens as they come while its firing waits, so what is inside it
runs as it would laid flat in the workflow around. (Our second implementation
fed it only when the firing before had ended: a slow actor inside then kept
the quick one beside it from its inputs, and with `until` those were lost.)
What a firing under way has produced so far goes on at once.
The scheduler counts what moves in the run (`RunClock.activity`), so a
composite that gives the hand back is not taken for one that did nothing.

A scheduler reads what it waits for *before* it asks its actors to fire, never
after. The wall clock moves between two readings. Asked after, a wait that
ended in between is neither fired (it was not due yet) nor counted (it is no
longer to come), and the scheduler ends with a token queued. An independent
review of the first implementation found exactly this, in the plan, in a
nested workflow and in a loop. A second review found the two places the rule
still missed. The outputs of a nested workflow were taken before the reading
(a token that came due between the two was delivered twice). And an actor is
held until there is progress when it answers that it has nothing to fire: an
answer that comes back after a wait has ended is stale, and held the actor for
good. Time is therefore counted beside progress, and an actor is held for the
pair it was asked at.

A timer may be declared in a nested workflow. A tick to come keeps no firing
of that workflow under way; a tick that is due starts one, as a token on each
of its inputs does. In the branch of an `if_` or the body of a `loop` a timer
is refused before the run starts. It runs for the whole run and a branch only
while its `if_` fires, so an iteration would have no end. An `if_` or a `loop`
whose firing waits carries on after everything else has fired. The actors
outside it thus go to the workers, and to the trace, as they always do.

A tick is given by the scheduler of its plan itself, and not through the
workers, where a pool that is full would keep it behind a long firing. With
`activations` the ticks of a run are given in the order of their tags (and of
the workflow, for two at the same time), however late they are. The number
says how many ticks the run gives, hence which: without the order, a run that
was late gave other ticks than one that was on time, and two workflows that
each hold a timer raced for the last one.

**Quiescence is no longer the end.** When nothing can fire and a held token, a
busy actor or a timer is still to come, the run waits (or jumps). When that
wait is a second or more the run is *idle*: it writes its checkpoint first,
with the tag it waits for (`idle.wake`), so that a run killed while it waits
resumes from there. A run ends when nothing can fire and nothing is to come,
when it reaches the time or the number of ticks it was given (`until=`,
`activations=`; both are kept by the checkpoint and by the journal's header),
or when it is asked to stop. On the logical clock a run with a timer must be
given one of the two bounds.

The clock of a run stops at `until`. A token tagged at or before it is
delivered. One tagged later is never released, whatever the time it is when
the last firings under way end, so the run gives the same on both clocks. The
tick due at `until` itself is not given: what it starts (a tool, an agent)
would run for a result that is never delivered.

The idle checkpoint is the only one a run that waits writes. A run killed
between two idle moments therefore resumes from the last one, and fires again
what had fired since (at least once, as for any run resumed from a
checkpoint).

**Stop and cancel.** A run can be asked to stop (`run(stop=event)`): firings in
flight finish, nothing new starts, the checkpoint is written, and the run
raises `RunStopped`. Moreover, a firing can be asked to cancel: an agent's turn
is cancelled through its transport, a tool's process is ended, and the firing
gives its tokens back, as a failed one does today. The cancelling of a firing
is not implemented yet; it belongs with the worker of
[the service](service.md), which is what would ask for it.

**The step limit.** Finally, `MAX_STEPS` (100,000 firings) is a guard against
a cycle that never ends, and a run that lives for weeks must not read as one.
The two clocks need two rules.

- **On the logical clock** it counts the firings between two ticks, or two
  idle moments (not those of the run). A jump of the clock is neither: a cycle
  that has a delay would otherwise run for ever there, with no error. A tick
  starts the count again only if the run had gone quiet before it, so a cycle
  with no delay is still seen beside a timer.
- **On the wall clock** time passes by itself, and that count has no good
  place to start again: a pipeline fed by a timer may never be quiet between
  two ticks, a run that catches up on the ticks it missed gives them without a
  pause, and a task that feeds itself every half second never waits long
  enough to be called idle. Each of them met the limit after some hours or
  weeks of healthy work. What a cycle that never ends has, and none of them
  has, is that it fires without time moving. The limit there is therefore on
  the firings of **one actor at one tag, with no wait of the run between
  them**. A task with no input fires at the same tag each time its turn
  comes, for weeks. Its count starts again each time it is asked and has
  nothing to fire: this is what tells a task that waits for something outside
  it (a file, the shared context) from a source that never stops, which is
  never asked in vain. (A nested workflow is not counted, since its clock is
  the latest inside it; a cycle through it goes through an actor that is.) A
  cycle with a delay, however short, is a timer written by hand, and lives as
  long as one.

The limit holds inside the branch of an `if_` and the body of a `loop` as
well (it did not before this proposal, and a cycle there ran for ever). On
the wall clock of a timed run it is the same count on each actor. Elsewhere
it is the count of the firings of one branch or one iteration. It is kept
over the waits of that firing, as a jump of the clock does not start the count
again outside, and it starts again at a tick given since the firing was last
carried on, as it does outside. No timer stands inside a branch, so periodic
work there is fed by a timer outside, and a branch that is still at work on
one tick when the next comes is one firing for the whole run: counted without
a new start, it met the limit after some hours of healthy work.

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
a token put with an earlier tag than the last one is raised to it. This
happens behind an `At` (the tokens put after it wait for it), and it happened
in phase 1 where two actors feed one output port of a nested workflow. Since
phase 2 each of the two tokens is held inside until its time, so the port
hands them on in the order of their tags.

**The clock is one object for the run** (`RunClock`, on the plan and on every
sub-plan and queue): the start of the run, the mode, the bounds, and the event
that asks the run to stop. `Queue.size`, `peek` and the dequeues see the
released tokens only, which is why no call site had to learn about time, and
`_next_wake` gathers what a run still waits for (a held token, a busy actor, a
timer, and the same inside each composite whose firing is under way). A timer
is a task whose one action the runtime fires itself; the number of its next
tick is task state, so a checkpoint and a journal carry it.

**A composite has no firing of its own.** A nested workflow is transparent to
time: each token goes in with the tag it has, and comes out with the one the
actors inside gave it. An iteration of a `loop` starts where the one before it
ended, and an `if_` ends when its branch does; both read the clocks of the
actors they ran. Therefore, a nested workflow keeps a clock too (the latest
among the actors inside it).

**The context keeps its tags beside its store** (`ContextTime`, one object
for the run): the tag of each written path, and the writes still held. A held
write lands once the clock has passed it, whoever looks first: a firing that
reads or writes, or the scheduler, which counts it in what the run waits for
(so a run does not end before it, and an action that looked at the context
and gave nothing is asked again when it lands). The tags are kept as a tree of
the parts of the paths, so that a path is stamped, and its tag read, in the
length of the path and not in the number of paths written. While a run fires,
the tags and the store are read and changed with the context's lock held. The
checkpoint keeps the tags, by path, and the held writes, and so does the
journal entry of a firing that wrote.

**The journal entry** gains `start` and `end`, the tag of each produced token
where it differs from `end` (`later`, written for an `At`), and the wall clock
when the firing began (`wall`). The header gains the start of the run
(`start`) and its clock (`clock`), which a replay takes as its own. The file's
version becomes 2. A version 1 journal
still replays: its firings have no tags, and they are given the start of the
run.

**The checkpoint** gains the tag of every queued token (`tags`, beside
`tokens`), every actor's clock (through `actor_state`, so the journal carries
it too), the start of the run (`epoch`), the clock of the run (`clock`: its
mode, where the logical clock stands, and the bounds that are left), and, for
a run that is idle, the tag it waits for (`idle`, in the place of `failed`).
Its version becomes 2, and a version 1 checkpoint resumes with every tag at
the start of the resumed run.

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
- **A choice may be answered later than its tag on the wall clock.** A choice
  that waits for an idle actor which could fire by itself (it holds a token
  and its guard says no) is answered when that actor has fired or the run is
  quiet at that instant. One in the branch of an `if_` or the body of a
  `loop` is answered when nothing of its plan is in flight (see the next
  point). The firing still carries the right tag; it is the moment of the
  call that is late. An actor is asked again when a tool or an agent it
  waits for takes its tokens (from then on the end of that firing rises
  with the clock, and no token says so), wherever in the run the two are.
  A firing with a declared delay that takes its tokens one after the other
  is read between two of them with the start it has so far, and the actor
  that read it is asked again only when that firing ends. The end of a
  firing that an actor read is said to it wherever in the run the two are:
  a filter in another workflow that drops its token lets the actor go.
- **An if or a loop runs when nothing of its plan is in flight.** A branch or
  a body runs on the scheduler's thread, between the firings of the plan
  around it, which is older than this proposal. In a run with no time that
  moment always comes. In a timed run it may not: beside a pipeline that a
  timer keeps busy without a pause, an `if_` waits for its turn, and a token
  that time releases into its branch is taken only then (its tag is right,
  and it is late). Holding the workers back until the if has run was tried
  and withdrawn: one long firing in flight then froze everything else of the
  plan for as long as it ran. The way out is a branch that runs on the
  workers like any other actor, which is a change of its own. Until then, a
  timed workflow keeps the work that must be on time outside an `if_` or a
  `loop`, or puts the busy pipeline in a nested workflow (which has its own
  scheduler).
- **The limit of steps reads a task with no input by what it answers.** One
  that finds something to fire each time it is asked, a hundred thousand
  times with no wait of the run between (a backlog it drains beside a long
  firing), meets the limit as a source that never stops does. In addition, a
  loop that closes through the shared context alone, between tasks with no
  input, is not seen: each of them is asked in vain between two of its
  firings.
- **A write to the shared context is checked when it is made, not when it
  lands.** The version check of two writers (`baseVersion`) is a check of the
  firings: a held write moves the version when its firing makes it. A firing
  that read the context before such a write landed, and writes after it, is
  therefore not refused; how the two writes are ordered is the next point.
- **A write made after the clock has passed its tag is not put back in the
  order of the tags.** It is applied when it is made, and its tag is raised to
  the one its path already has; a write with a later tag that has landed
  before it is overwritten. This happens when the body of a firing runs
  longer in real time than the clock takes to pass its tag: on the wall
  clock, or on the logical clock once a measured firing has moved it. An
  action with a delay of 10 ms whose body sleeps 300 ms then writes after one
  with a delay of 30 ms has landed; the path holds the value of the earlier
  tag, and the run can end with a different value with one worker and with
  four. Against a write that is still held the order is kept, since that one
  lands after it; against one that has landed it is not.
- **What an agent is shown of the log of the tool calls depends on what has
  already run.** The log (`tools.calls.<name>`) carries no time, so an agent
  whose view shows it may see a call whose firing ends after its own start,
  and its start is not raised by it. Its view, and so its answer, can then
  differ between one worker and four, as in a run with no time. Two ways out
  are open and not decided: leave `tools.calls` out of an agent's default view
  in a timed run, or show it only the entries tagged at or before its start.
- **The bound is read a hundred connections upstream.** Past that, what can
  still arrive is taken as not known, and the actor waits for the instant to
  be quiet. The choice is the same; it is made later.
- **The inputs of a nested workflow are not chosen between.** A nested
  workflow starts when it has a token on each of its inputs, as it always
  did. An actor inside it that chooses between two of them is asked once both
  are there: it chooses rightly by their tags, and it is no timeout. A token
  that waits at such a boundary is also the one case in which a token of an
  earlier tag reaches an actor after it was let go at a quiet instant. The
  actor that chooses belongs beside the nested workflow, not in it.
- **A guard is read as a function of state and tokens.** The bound does not
  evaluate the guards of the actors upstream: it takes an actor that holds a
  token as one that may fire. A guard that reads the wall clock or a file can
  be answered differently when it is asked again.
- **Two actors on one output port of a nested workflow are not merged by
  time.** Each token is held inside until its time (phase 2), which orders
  them on the wall clock; the port itself does not choose.

## Phasing

1. **Tags carried** (implemented; `tests/test_timed_tokens.py`). The tag in the
   queue, the actor clock, `delay`, `after`, `ctx.time`, and version 2 of the
   journal and the checkpoint. Nothing is ordered by a tag yet. Done when the
   suite passes unchanged and a replay reproduces the tags of the run it
   replays.
2. **The run that waits** (implemented; `tests/test_run_clock.py`). Timers,
   `At`, the two clocks, the idle checkpoint, stop, `until` and `activations`,
   the step limit per activation. A daily workflow passes a simulated month in
   seconds, and a run killed while idle resumes without losing a tick. Two
   items of this phase are still to do: the outside source (with
   `plan.inject`) and the cancelling of a firing in flight. A stop of the
   command line by a signal is not wired either, so that the way an IDE stops
   a run does not change before the service decides it.
3. **Choice by time** (implemented; `tests/test_choice_by_time.py`). The
   firable rule, the bound read through the graph, and the quiet instant in
   the place of the refusal of a cycle with no delay. A timeout, a digest and
   a debounce are examples 19 to 21, and each chooses the same way with one
   worker and with four.

Phase 3 changes which action fires in a workflow whose actor chooses between
ports, once that workflow declares time. A workflow written before this
proposal declares none, and is not touched by it. Phase 2 is what changes an
existing run (the wall clock is the default), hence the three phases belong to
a major release.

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
- **Choice by time as the default.** The first draft proposed it for every
  actor. As implemented it is the rule of every actor that chooses between
  ports *in a timed run*, and of none in a run that declares no time: there
  the tags are all equal, and the bound would cost a wait for nothing. The
  alternative is to ask for it per task, which leaves the nondeterminism where
  nobody asked.
- **A cycle with no delay.** It is not refused. Two actors that wait for each
  other at the same instant are let go in the order of the workflow, which is
  deterministic and is not derived from time. Whether a warning at build time
  is worth its noise (the debounce is such a cycle, with a latency on it) is
  not decided.
- **The default clock.** We made the wall clock the default of every run, so
  a declared `delay` waits for real. The alternative keeps a run with no timer
  on the logical clock, where a `delay` only moves the tags (what phase 1
  did), and asks for the wall clock by name.
- **The end at `until`.** The tick due at `until` itself is not given, so an
  hourly timer in a run of five hours ticks four times. The alternative gives
  it, and lets a tool run for a result that is dropped. A third way moves the
  first tick of `every` to the start of the run, as a Lingua Franca timer with
  no offset does; five hours then hold five ticks.
- **A late token.** A tick that is hours late (after a restart) is delivered,
  and the workflow reads its lateness. Whether a timer should also be able to drop
  late ticks itself, or keep only the latest, is not decided.
