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
- A key is the name of a port of the class: the word it is declared with, or
  the one its `name=` gives. Where `consumes` names no input port of a node's
  class, that action can never fire: wfpy warns of it at the action's line, and
  the node's other actions fire. It warns of a key of `produces` that names no
  output port too. Nothing is said of a base class alone, which may name ports
  that only its subclasses declare.
- The same two words name a port in a tool's `{in.<port>}` and `{out.<port>}`,
  in `mock_outputs`, in the `ports` of a validator or a language server, in a
  validator's `{input_<port>}`, and in the prompt and the `roles` of a
  generation agent. The queues, the payload an agent is given and the files of
  a run use the name.

State the direction of every port: `direction="in"` or `direction="out"`. It
is the port's side whatever the port is called (`Report` may be an input). A
port declared without one (`Port[int]()`, which is `direction="inout"`) is
still taken for an output when it is named `out`, `output`, `result`,
`report`, or `summary` and for an input by any other name, but it is
deprecated. wfpy warns of it at the line that declares it, with the direction
to write to keep what the workflow does, and wfpy 2.0 will refuse it.

**Always decorate actions with `@action`.** A bare method named `action` is
inferred for convenience, but it only produces output when it carries a return
annotation — a silent trap. It takes one input for each of its parameters, in
the order the class declares its inputs, and wfpy warns of a class with more
inputs than its `action` has parameters. `@action` is explicit and never
surprising.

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
another action. It reads a copy of the token, so a guard that changes what it
reads changes nothing the action, or another node, reads.

It is asked again each time any node fires, for as long as its token waits. One that
reads a large picture or array has it copied each time: where such a token may wait
long, send what the guard asks about (its size) on a port of its own, and ask about
that.

A guard whose code never reads the token
(`lambda self, image: len(self.pictures) < self.count`) is given the token itself, and
costs no copy. wfpy looks through the guard's code to know, and copies the token
wherever it is in doubt. Two ways to the token do not show in that code:

- a function the guard calls that looks into the guard's own variables, through
  `sys._getframe`;
- `locals`, `eval` or the like under another name, where the guard reaches it through
  an object, a module, a dict, a list or a `partial`, or where it is set during the run.

Do not change the token by either: the action and the other nodes would read it
changed.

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
  of every token (see [below](#a-token-is-a-value-of-its-own)). Fan-out is a
  property of *outputs*.
- **Choice and iteration.** `c = if_(p.Out)` runs its `then` or its `else_`
  block for each value `p` sends, and `l = loop(s.Out)` its body for each item
  of each list `s` sends (`l.item`). A port given so is a connection: the same
  as `c = if_()` with `connect(p.Out, c.cond)`, and `l = loop()` with
  `connect(s.Out, l.iter)`. A workflow's own input is connected by its name,
  `connect("Go", c.cond)`; `if_("Go")` is a text, which is always true. `None`
  sent to a condition is false. A value sent to a `loop` that is no list or
  other iterable stops the run with an error. A construct has one source: a
  value written in its call, or a connection, and both are an error before the
  run.

  A port is given as it is. The body of a workflow runs once, before any value
  is sent, so `if_(p.Out == "PASS")` would compare the port, not what `p` sends,
  and is refused before the run. A condition on a value is a node's work:

  ```python
  passed = IsPass()  # a task whose action returns `verdict == "PASS"`
  connect(p.Out, passed.In)
  c = if_(passed.Out)
  ```
- **Feedback.** An edge from a later actor back to an earlier one, seeded by a
  delay ("initial token") actor — this is how a running-sum ring, or an agent
  generate→check→revise loop, is built. See
  [`08_networks.py`](../examples/08_networks.py).
- **A choice in a loop.** An `if_()` or a `loop()` in a loop's body or in a
  branch is one node of it. It runs one branch, or its own body, when it
  fires, and a value written in it (`if_(FAST)`, `loop([1, 2])`) is read each
  time the body around it runs. Write a list there, not an iterator: an
  iterator is empty the second time. A value written inside a nested workflow
  is read once in the run, also when the nested workflow is in a loop's body.

## A token is a value of its own

Nodes share nothing but queues. A value is copied as it is sent, and copied again
for each task that reads it. So a task may go on filling a list it has sent, and a
consumer may sort the list it was given: no other node reads the difference. The
values you give `run(inputs=...)` are copied too, and so are the outputs `run()`
returns.

- **A value that nothing can change goes as it is**: a number, text, `bytes`, a
  path, a date or a time, a `Decimal`, a `Fraction`, a `UUID`, an IP address, an enum
  member, a tuple of these. A large `bytes` costs nothing. A large list, array or
  picture is copied once as it is sent and once for each task that reads it; where
  that is too much, write it to a file and send the `File`. A frozen dataclass is
  copied too, since its fields may hold a list.
- **Your own class is copied as Python copies it**, by `copy.deepcopy`'s rules: its
  `__deepcopy__` where it has one. A class whose `__deepcopy__` returns `self` says
  that its values never change, and wfpy hands them on as they are: use it for a
  value that is large and only read. One whose `__getstate__` leaves a part out
  loses that part. An exception is copied with its text, its attributes and its
  traceback, whatever its constructor takes.
- **A picture of Pillow is copied whole**, with what the file it was opened from
  said beside the pixels (a PNG's `text`, a TIFF's tags). A file of several frames
  or sizes (an animated GIF, an icon) reads each as it is asked for, and is refused:
  send its path.
- **A copy is not the same object.** To mark a token (the end of a stream), send
  `None`, an enum member or a bare `object()`, which are still found by `is` on the
  other side. An instance of your own class is not, nor by `==`, unless the class
  has an `__eq__` (a dataclass has one).
- **A value that cannot be copied stops the run**: a generator, an open file, a
  lock, a socket, a database connection, or an object that holds one. The error
  names the node, the port and what to send instead: *A generator cannot go on a
  port (reader.Lines): wfpy gives each node its own copy of a token, and this has
  none. Send a list of its items.* A row of `sqlite3` has no copy either: send
  `dict(row)`.
- **What a copy does not reach is still shared**: what a function you send holds (its
  closure), what a `weakref` leads to, and the `bytearray` a `re.Match` was made over.
  So is an object you give two nodes as a parameter: it never goes on a queue.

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
- **A port is no value.** In a workflow's body these are an error before the
  run: a port in `==`, `!=`, `<`, `<=`, `>`, `>=` or `in`, a port tested as true
  or false (`not p.Out`, `p.Out and q.Out`, `if p.Out:`), and a port computed
  with (`p.Out + 1`). See *Choice and iteration* above.

  `is` cannot be an error, since Python asks the port nothing. Only `is None`
  and `is not None` mean anything, for a helper that may be given no port.
  `p.Out is True` runs, and is false for every value `p` sends: a drawing warns
  of it. The text of a port (`f"{p.Out}"`) is the port's name, not a value.

  To ask whether two ports are the same port, compare their texts:

  ```python
  if str(port) not in [str(one) for one in seen]:
      seen.append(port)
  ```
- **A port takes one connection.** An output port can be connected to any
  number of input ports, and each gets its own copy of every token. An input
  port has exactly one connection into it, and so has an output of the workflow
  itself. A second one is an error: the workflow does not start, and the message
  names the port, the two that go into it and their lines. This holds for every
  kind of node, a `@viewer` too. To join streams, give the actor one input port
  for each source — see 03 and 06.
- **A connection joins two ports that go together, or the workflow does not
  start.** It goes from an output to an input, and a workflow's own port must be
  one its `inputs=` or `outputs=` declares, where it declares any. The two types
  must go together (`str` into `int` does not, `int` into `float` does). Where
  both ports say an extension, the name of the file that comes must end in the one
  the input says: `.report.json` goes into `.json`, and `.png` does not. A node in
  one branch of an `if_` is not connected to one in the other, nor one `loop`'s to
  another's. The same
  connection is written once. Say `Port[object]` for a port that takes any value.
- **No backpressure.** Queues are unbounded, so a feedback loop must
  *self-terminate* (a guard eventually stops production). An endless generator
  runs forever.
- **Parameters can't have defaults.** A default makes the field state. Parameters
  are required at construction.
- **Action parameters bind by position, not name.** Keep the parameter order
  aligned with the port order in `consumes`.
