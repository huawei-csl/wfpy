# Dataflow concepts

wfpy orchestrates agents and tools as a **dataflow graph** rather than as a
script. This page explains that model. It assumes no dataflow background, and
every construct it describes is exercised by a runnable example under
[`examples/`](../examples/).

In wfpy you describe a system of **actors** that pass **tokens** to each other
along FIFO channels, and the runtime decides when each actor runs. It is an
actor-dataflow model, expressed entirely in Python decorators and run directly.

## Why a graph instead of a script

A script runs your steps in the order you wrote them. A dataflow graph
*describes* how components are connected and lets the runtime decide when each
runs. For agent orchestration that buys four things:

- **Independent work runs concurrently for free.** Two agents that don't depend
  on each other run at the same time, with no threading code.
- **Branching and repetition are ordinary structure.** Routing is a guard;
  looping is a feedback edge; "wait for all of these" is a join. No control-flow
  scaffolding around your calls.
- **Actors keep state between firings.** A node is a long-lived object, so an
  agent that needs conversation memory just keeps it in a field.
- **The graph is data.** `wfpy plan` exports it as JSON — the IDE draws and edits
  it. A script can't be drawn.

The cost is thinking about *when* a node runs instead of writing the order down.
The rest of this page is that model.

## The model in one minute

- Nodes are **actors** — instances of a `@task`, `@agent`, or `@tool` class.
- Actors have typed **ports** — named inputs and outputs.
- Edges are **queues**: FIFO, holding **tokens** (values in transit).
- An actor performs its work in **firings**. A firing runs one **action**, which
  consumes tokens from input ports, may update state, and produces tokens on
  output ports.
- An action fires only when its declared inputs are present (and its guard, if
  any, is true). The scheduler keeps firing whatever is ready.

Nobody calls anybody. The availability of tokens is what causes work to happen.

## Actors, ports, and actions

```python
from wfpy import task, action, Port

@task
class Doubler:
    class Ports:
        In = Port[int](direction="in")
        Out = Port[int](direction="out")

    @action(consumes={"In": 1}, produces={"Out": 1})
    def double(self, x: int) -> int:
        return x * 2
```

An **action** declares its token rates explicitly:

- `consumes={"In": 1}` reads one token from `In` per firing and binds its value
  to a parameter. It is also a *firing condition*: no token, no firing. Consumed
  tokens bind to the method's parameters **by position, in port order** — the
  parameter names are documentation, not a lookup key.
- `produces={"Out": 1}` emits one token on `Out`, valued by the return.

State the direction of every port: `direction="in"` or `direction="out"`. A
port declared without one (`Port[int]()`, which is `direction="inout"`) is
still taken for an output when it is named `out`, `output`, `result`,
`report`, or `summary` and for an input by any other name, but it is
deprecated. wfpy warns of it at the line that declares it, with the direction
to write to keep what the workflow does, and wfpy 2.0 will refuse it.

**Always decorate actions with `@action`.** A bare method named `action` is
inferred for convenience, but it only produces output when it carries a return
annotation — a silent trap. `@action` is explicit and never surprising.

### Producing on several ports, or none

An action produces exactly the ports in its `produces=`. For several ports,
return a **tuple in port-declaration order** (a dict keyed by port name, or a
list by position, also work):

```python
@action(consumes={"In": 1}, produces={"P": 1, "N": 1})
def split(self, x: int):
    return (x, -x)          # P <- x, N <- -x
```

An action that produces **nothing** — a sink, or a state-only step — simply has
no `produces=` and returns `None`:

```python
@action(consumes={"In": 1})            # no produces -> emits nothing
def record(self, x: int) -> None:
    self._log.append(x)
    return None
```

## Guards

A **guard** is a firing condition beyond token availability — a predicate on the
token values, the actor's state, or both. It receives the same arguments the
action would, and *peeks* without consuming: if it's false, the token stays for
another action.

```python
from wfpy import action, guard

@action(consumes={"In": 1}, produces={"P": 1})
@guard(lambda self, x: x >= 0)
def positive(self, x: int) -> int:
    return x

@action(consumes={"In": 1}, produces={"N": 1})
@guard(lambda self, x: x < 0)
def negative(self, x: int) -> int:
    return x
```

`@action` on the outside, `@guard` directly above the method. This is how you
route on data without a control node — several actions, each guarded (see
[`04_guarded_actions.py`](../examples/04_guarded_actions.py)).

## State versus parameters

Because wfpy is plain Python, state is just a field — no special type wrapper.
Annotated fields are classified by whether they have a default:

```python
@task
class Accumulator:
    step: int          # no default        -> parameter, fixed at construction
    total: int = 0     # has a default     -> state, persists across firings
    _seen: int = 0     # leading underscore -> state
```

**Parameters** have no default and are passed when you construct the actor
(`Accumulator(step=2)`). **State** fields have a default (their initial value)
and persist for the actor's life, across every firing — where a running tally,
or an agent's history, lives.

A consequence worth remembering: giving a field a default makes it *state*, so a
"parameter with a default" is not expressible — parameters are required.

## Action selection

An actor with several actions may have more than one ready at once. Which fires
is resolved in three stages:

1. **Eligible** — allowed by the schedule (if any).
2. **Activated** — eligible, *and* enough tokens are present, *and* all guards
   are true.
3. **Firable** — activated, and no higher-priority activated action exists.

Any firable action may fire. If several are firable, the choice is
**nondeterministic** — the model does not specify it. (This runtime happens to
break ties by declaration order, but relying on that is what schedules and
priorities are for.)

In a run that declares time, actions that read different ports are chosen by
the time of their tokens first: see [Choosing by time](#choosing-by-time).

### Schedules

A **schedule** sequences actions with a finite state machine — a nested
`Schedule` class with an initial state and `(state, action, next_state)`
transitions. It makes an otherwise nondeterministic actor deterministic:

```python
class Schedule:
    initial = "s1"
    transitions = [("s1", "a", "s2"), ("s2", "b", "s1")]  # strict alternation
```

### Priorities

A **priority** ranks actions so a definite one wins when several are activated —
a nested `Priority` class whose `rules` list orders action names high-to-low.
The idiomatic use is a deterministic case-statement with overlapping guards (see
[`07_priorities.py`](../examples/07_priorities.py)).

## The scheduler

**wfpy runs ready actors in parallel by default** — each round, every actor that
can fire is dispatched to a thread pool. Pass `max_workers=1` for sequential,
reproducible firing order (useful in tests and when debugging).

```python
run(my_workflow, inputs={"In": 1})                 # parallel (default)
run(my_workflow, inputs={"In": 1}, max_workers=1)  # sequential
```

For agent orchestration this is the main event: fanning out to five agents and
joining their results needs no concurrency code, because five actors became
ready in the same round.

## Building networks

A **workflow** (`@workflow`) instantiates actors and `connect(source, target)`s
their ports. It may declare boundary ports with `@workflow(inputs=..., outputs=...)`
— seeded and read via `run(inputs=...)` — or be *closed*, with its sources and
sinks as actors inside.

- **Feeding a stream.** `run(inputs=...)` seeds **one token** per port. To inject
  a *sequence*, use `loop([...])`, which emits one token per item, or a source
  actor (below).
- **Sources.** A task with no input ports whose action fires on its own. A
  zero-input action must declare `consumes={}` **explicitly** (an omitted
  `consumes` means "infer from inputs" and never fires). A state guard makes it
  terminate:

  ```python
  @action(consumes={}, produces={"Out": 1})
  @guard(lambda self: self.sent < self.n)
  def emit(self) -> int: ...
  ```

- **Sinks.** A task with no output ports, whose action has no `produces=`.
- **Fan-out.** Connect one output to several consumers; each gets its own copy
  of every token. Fan-out is a property of *outputs*.
- **Feedback.** An edge from a later actor back to an earlier one, seeded by a
  delay ("initial token") actor — this is how a running-sum ring, or an agent
  generate→check→revise loop, is built. See
  [`08_networks.py`](../examples/08_networks.py).

## Agents are actors

An `@agent` is a task: it has ports, fires when its inputs are ready, keeps state
the same way, and is wired with the same `connect()`. Only the firing body
differs — it calls a model instead of running your Python. So everything above
applies to agents: guards route agent output, schedules sequence multi-step
agents, feedback builds repair loops.

`transport="mock"` runs an agent with no model, network, or credentials — it
emits `mock_outputs` (synthesising any undeclared port from its type), so an
agent graph is runnable and testable in CI. Swapping to a real transport changes
nothing else about the graph. See
[`09_agents_are_actors.py`](../examples/09_agents_are_actors.py).

An agent with no input port has nothing to wait for. It fires once in a run, and
`@agent(fireable_without_input=N)` makes that N times. N is 1 or more: 0 is
refused when the class is made, since the agent would never fire. The count is for the run,
not for each token that passes by: inside a child workflow or a `loop()` body
that handles three items, such an agent still fires once. An agent that has to
answer each item takes it on an input port. On an agent that has input ports,
the same count is how many times it may fire with nothing on them.

## Time on tokens

Every token carries a **tag**: a time, in microseconds since the Unix epoch
(UTC). An action and its guard still receive bare values. The tag travels
beside the value, and the runtime applies one rule to every firing:

- a firing **starts** at the latest tag among the tokens it takes, or at the
  end of the actor's last firing (its *clock*) when that is later;
- it **ends** at its start plus its **delay**;
- every token it produces carries the end.

The delay is the one the action declares. An action that declares none takes
no time, and a tool or an agent takes the time it ran on the wall clock. A
workflow that declares no time stays at the start of its run. It behaves as it
always did.

```python
from wfpy import action, connect, seconds, minutes

@action(consumes={"In": 1}, produces={"Out": 1}, delay=seconds(2))
def forward(self, item, ctx):       # the actor is busy for two seconds
    print(ctx.time, ctx.lateness)   # the time of the firing, and how late it runs
    return item

connect(ask.Out, review.Late, after=minutes(10))   # the token arrives ten minutes later
```

- **`delay`** on an action is how long the firing takes. The actor's clock
  advances, so an actor with a delay spaces its firings: a rate limit is one
  action with a delay.
- **`after`** on a connection is latency on the edge. The producer is free
  meanwhile.
- **`ctx.time`** is the time of the firing (an aware `datetime`, `ctx.tag` as
  the integer), and **`ctx.lateness`** how far the clock of the run is past it.

A duration is written with its unit (`seconds`, `minutes`, `hours`, `days`, or
a `datetime.timedelta`). A bare number is refused. An action that joins two
ports fires at the later of its two tokens. A nested workflow passes each tag
along, an iteration of a `loop()` starts where the one before it ended, and an
`if_()` ends when its branch does.

We call this logical time (not the wall clock): the tags of a run say when
each firing happened on a timeline where only the declared and the measured
delays count. The journal records the start and the end of every firing.
Hence, a run resumed at a step replays the tags it had.

### The clock of a run

A run has a clock, and a tag is compared with it:

- a token whose tag is later than the clock is **held** (its consumer does not
  see it yet);
- an actor whose last firing has not ended is **busy** (it fires nothing
  until the clock reaches its own).

Thus, a `delay` or an `after` is a wait, and not only a number on a token. A
workflow that declares no time (no timer, no `delay`, no `after`, no `At`) is
not concerned: no tag of it is compared with the clock, so nothing is ever
held, whatever the clock of the machine says. A run that is given `until` is
the exception: it is told where to end, so it is a timed run whatever its
workflow declares (in every respect, the choice by time included), and
`until` bounds a loop of agents that declares nothing.

The clock is one of two.

- **The wall clock** (the default). The run waits for the next tag for real:
  an action with `delay=seconds(2)` is called every two seconds. It is the
  time of day, except that it never goes back: when the time of day is set
  back under a run, the clock of the run stands still until the time of day
  has caught up with it.
- **The logical clock** (`run(..., clock="logical")`, `wfpy run
  --logical-time`). The clock stands still while something can fire, and jumps
  to the next tag when nothing can. A month of daily activations then takes the
  time of its firings, which is how a test or a simulation runs. The time that
  a tool or an agent took is measured and has passed for real, so the logical
  clock moves forward by it as well.

A **timer** is a source of time. It has no input and one output port, on which
it emits a `Tick` at each of its tags.

```python
from wfpy import At, Port, Tick, minutes, timer

@timer(at="07:00", tz="Europe/Zurich")      # one tick a day
class Morning:
    class Ports:
        Tick = Port[Tick](direction="out")

@timer(every=minutes(5))                    # one tick every five minutes
class Poll:
    class Ports:
        Tick = Port[Tick](direction="out")
```

A time of day needs its time zone, and follows the clocks of that zone through
their changes (a period of 24 hours would drift by an hour twice a year).
`every` is a plain period counted from the start of the run. A tick stands for
its own time (`tick.time`, `tick.index`), whenever it is delivered: a run that
was down delivers the ticks it missed one after the other, and the action that
reads one reads how late it is (`ctx.lateness`). A workflow that has to start
at a time of day is a nested workflow fed by a timer.

An action can also say when its token is released, by returning it in an
`At`: `return At(reminder, ctx.time + timedelta(hours=4))`. A queue stays first
in, first out, so the tokens behind it wait for it.

A run with a timer does not end by itself. It ends at the time or after the
number of ticks it is given (`until=`, `activations=`; `--until`,
`--activations`), or when it is asked to stop (`run(stop=event)`, which raises
`RunStopped` once the firings in flight have finished). On the logical clock
one of the two bounds is required.

The clock of a run stops at `until`. What is tagged at or before it is
delivered, what is tagged later is not (it stays where it is), and the tick due
at `until` itself is not given, since what it starts could not end in time. An
hourly timer in a run of five hours thus ticks four times; `activations=5` is
the way to ask for five whole activations. The ticks that are counted are
given in the order of their times (and of the workflow, for two at the same
time), however late they are: the number says which ticks the run gives, and
the same ones on both clocks.

While it waits a second or more with nothing to fire, a run is **idle**: it
writes `run.wf-checkpoint.json` first, with the tag it waits for. A run killed
while idle resumes from there (`--resume-from`), on the same clock and with the
same bounds, and loses no tick. A run killed between two idle moments resumes
from the last one, and what had fired since fires again.

Time passes in one place. A nested workflow, the branch of an `if_()` and the
body of a `loop()` fire what can fire now and give the hand back; only the
scheduler of the top workflow waits or jumps. An `if_()` or an iteration of a
`loop()` ends once nothing in it is held or busy. A nested workflow is
transparent to time: it takes its tokens as they come, also while something
inside it waits, and what is inside runs as it would laid flat in the workflow
around. What a firing under way has produced so far goes on at once: the actors
after it do not wait for its end.

A timer may be declared in a nested workflow: a tick that is due starts a
firing of that workflow, as a token on each of its inputs does. It may not be
declared in the branch of an `if_()` or the body of a `loop()` (the run is
refused): a timer runs for the whole run, and a branch only while its `if_()`
fires. Declare it outside and connect its tick in.

The limit of steps of a run is a guard against a cycle that never ends, and a
run that lives for weeks is not one. On the logical clock it counts the
firings between two ticks, or two idle moments, and not those of the whole
run. A jump of the clock is neither, so a cycle that has a delay still meets
the limit there, and a tick starts the count again only if the run had gone
quiet before it, so a cycle with no delay meets it beside a timer too. On the
wall clock time passes by itself, and the limit is on the firings of one actor
at one tag with no wait of the run between them: a cycle with no delay meets
it, and a pipeline that is never quiet between two ticks, or a task that feeds
itself with a delay, does not. A task with no input is counted anew each time
it is asked and has nothing to fire, so one that waits for something outside
the run is not taken for a source that never stops. The limit holds inside
the branch of an `if_()` and the body of a `loop()` too: there it counts the
firings of one branch or one iteration, and starts again at each tick as it
does outside (work that a timer feeds into a branch is not a cycle).

The shared context (`@context`) carries time as a queue does. A write has the
tag of the end of its firing, and a write whose time has not come is held
until then: that of an action with a `delay`, or of one whose start a reading
raised past the clock. A tool or an agent writes at once. Held writes land in
the order of their tags, and a write made at once lands behind what is held
for an earlier tag; a write that comes with an earlier tag than its path
already has is raised to it, as a token put on a queue is, and its value
replaces the one there. A firing that reads a path starts no earlier than the
tag it was last written at. So a value is never read before the time of the
firing that gave it. Two writes carry no later time: that of an action that
declares an output and gives nothing (it did not fire, and writes at once),
and the runtime's own log of the calls of a tool (`tools.calls`). That log is
the runtime's record of what has run so far, in real time, and no value
passed between firings: an agent that is shown it may see a call whose firing
ends after its own start, and is not raised by it, so what it is shown
depends on what has already run, as in a run with no time.

### Choosing by time

An actor whose actions read **different input ports** chooses between them:
an answer on one port or a limit on another, an item or a flush. Schedules,
guards and priorities still say which actions are activated. In a run that
declares time, one more rule decides between those:

- of the activated actions, the one whose firing would **start earliest**
  fires. The start is the latest tag among the tokens it would take, or the
  clock of the actor when that is later;
- two that would start together go by priority, then by the order they are
  declared.

```python
@task
class Review:
    class Ports:
        Answer = Port[str](direction="in")
        Late = Port[str](direction="in")
        Out = Port[str](direction="out")

    @action(consumes={"Answer": 1}, produces={"Out": 1})
    def take(self, answer): ...

    @action(consumes={"Late": 1}, produces={"Out": 1})
    def give_up(self, request): ...

connect(requests.Out, ask.In)
connect(requests.Out, review.Late, after=minutes(10))   # the limit
connect(ask.Out, review.Answer)
```

Whichever comes first on the timeline, the answer or the limit, is taken
first. The choice does not depend on which token the scheduler happened to
hand over first. Thus, a run chooses the same way with one worker as with
many, late as on time, and resumed as in one go. A timeout
([`19_timeout.py`](../examples/19_timeout.py)), a digest
([`20_digest.py`](../examples/20_digest.py)) and a debounce
([`21_debounce.py`](../examples/21_debounce.py)) are this rule and nothing
else.

The earliest token an actor holds is the earliest only if no earlier one can
still arrive on a port it has nothing on. Before it fires, the actor
therefore reads what can still come there. We call it a **bound**: a tag that
the next token of that port is not before. The actor **waits** while the
bound is not later than the start it has. The bound is read from the graph,
upstream of the port:

- a token that is there, held or not, has its tag;
- a timer gives its next tick;
- an actor gives nothing before its clock, nor before the tokens its actions
  need. The smallest delay it declares and the latency of the connection add
  to that;
- a firing under way ends at its end when it declared one. A tool or an agent
  that is running gives nothing before the time it has run so far;
- a nested workflow, an `if_()` and a `loop()` are read through;
- a source whose guards leave it nothing to fire gives nothing more, and
  neither does an agent that has fired its count;
- what the actor's own firing causes (a loop back to itself) is never waited
  for.

Nothing is written for it. A `delay` and an `after` are what make a bound
late, and an actor never waits long behind them.

When nothing else in the run can fire at an instant, the earliest waiting
choice goes (the first in the workflow, for two with the same start). Only
then does the clock move. Time never passes over a choice, and two actors
that each wait for the other on a cycle with no delay do not deadlock.

The rule has its limits.

- It applies **in a timed run only**. A workflow that declares no time
  chooses as it always did, by priority and declaration.
- It applies **between ports**. Actions that read the same ports (one that
  takes two tokens of a port, one that takes one) keep their order: the first
  that is activated fires, as it always did.
- It applies **to the ports of an actor**, and not to the inputs of a nested
  workflow, which starts when it has a token on each of them. An actor that
  chooses between two inputs of its workflow is asked once both are there.
- A guard is taken to depend on the state of the actor and on its tokens. One
  that reads the wall clock or a file may be answered differently when it is
  asked again.

On the wall clock, the moment a choice is answered can be later than its tag
(the tag itself is right). A limit on a tool fires while the tool still runs.
However, a choice that waits for an idle actor which could fire by itself is
answered when that actor has fired or the instant is quiet. One in the branch
of an `if_()` or the body of a `loop()` is answered when nothing of its plan
is in flight. A branch runs between the firings of the plan around it, so
beside a pipeline that a timer keeps busy without a pause, an `if_()` or a
`loop()` waits for its turn, and so does a token that time releases into it.
Work that must be on time belongs outside them.

A source that the environment feeds and the cancelling of a firing in flight
(a limit that stops the agent it gives up on) are the next steps of
[the proposal](proposals/timed-tokens.md).

## Beyond the core model

The tasks, guards, schedules, and priorities above are the dataflow core. wfpy
layers orchestration constructs on top of it: `@agent` (above), `@tool` for
external processes, `@viewer` for inspecting a run, `@context` and `@config`,
and the `if_()` / `loop()` control nodes. See the README for that surface.

## Sharp edges

Behaviours that are easy to trip over, all verified against the current version.

- **Always use `@action`.** A bare `def action` with no return annotation
  produces nothing, silently. `@action` (with explicit `consumes`/`produces`)
  never surprises.
- **A zero-input action needs `consumes={}` explicitly.** Omitting `consumes`
  means "infer from input ports"; such an action never fires on its own when the
  actor has any input port.
- **Inputs do not fan in.** An input port reads from a single source; a second
  edge into the same port is silently ignored. To merge streams, give the actor
  one input port per source (a join) — see 03 and 06.
- **No backpressure.** Queues are unbounded, so a feedback loop must
  *self-terminate* (a guard eventually stops production). An endless generator
  runs forever.
- **Parameters can't have defaults.** A default makes the field state. Parameters
  are required at construction.
- **Action parameters bind by position, not name.** Keep the parameter order
  aligned with the port order in `consumes`.
