---
name: wfpy-graph-composition
description: "Wire wfpy nodes into a graph - nest sub-workflows, declare boundary ports, branch and repeat with Python's own if and for, build a feedback loop that terminates, and join streams when a port takes one connection only. Use when composing a workflow from actors, nesting workflows, adding a branch, a loop or a retry edge, or deciding what becomes a sub-workflow. Triggers: connect, sub-workflow, nested workflow, boundary port, branch, if, for, feedback edge, loop, retry, fan in, merge node, quiescence, workflow outputs."
---

# Composing a wfpy graph

## Nesting

A sub-workflow is instantiated like any other node and exposes its boundary ports as
attributes:

```python
@workflow(inputs={"Kernel": str},
          outputs={"Report": File(ext=".md"), "Verdict": str})
def repair_flow() -> None:
    runner, decide, writer = RunKernel(run_mode="sim"), Decide(budget=2), WriteReport()
    connect("Kernel", runner.Initial)       # a string names a boundary port
    connect(runner.Result, decide.Result)
    connect(decide.Retry, runner.Retry)     # the feedback edge
    connect(decide.Done, writer.Done)
    connect(writer.Report, "Report")
    connect(writer.Verdict, "Verdict")

# and in the caller:
flow = repair_flow()
connect(kernel.Out, flow.Kernel)
connect(flow.Report, view.Report)
```

**Declare `ext=` on boundary outputs too, not only on the producing port.** At a
sub-workflow boundary the declared ext is the only thing that names the materialized copy;
the source path's own suffix is not consulted. Measured: a writer returned `report.md` and
its own copy came out `writer__Report__0.md`, while the boundary re-export of the same file
came out `flow__Report__0`, with no extension, because the boundary output was declared as
a bare `File`. Declared `File(ext=".md")`, it came out `flow__Report__0.md`.

**A sub-workflow fires only when every connected boundary input holds a token, and takes
one from each.** One firing is one token per connected input in, and the child run until
nothing in it can fire; nothing else crosses the boundary in, but its outputs stream out as
its nodes make them, before the child is done (a consumer in the parent fires on them while
the child still runs). An input the parent leaves unconnected is not waited for: a child with
the inputs `A` and `B`, fed three tokens on `A` alone, fires three times. So a stream on one
input beside a single token on another is read once. Measured: a sub-workflow with the inputs `Prompt`
(a stream of four) and `Batch` (one token) fired once and gave one picture; the other three
prompts stayed in the parent's queue, under `leftovers` as
`{"queueId": "prompts.Out-->paint.Prompt", "count": 3}`. The same `Paint` node put in the
parent's graph gave four. A node that gathers a stream with a token it keeps stays in the
graph of the node that sends the stream: give a sub-workflow one token on every input for
each firing you want from it.

**A node belongs to the graph of the body that makes it.** A sub-workflow's body builds a
graph of its own, so it cannot connect a node of its parent, however the node reaches it (an
argument, a dataclass, a closure, a module global): `connect()` refuses it at its line and
names the boundary port as the way across. Make every node inside a workflow's body, never
at import, and on the body's own thread: a node made on a thread the body starts (a
`ThreadPoolExecutor`) belongs to no graph, and `connect()` refuses it. Give each call on
such a helper a copy of the body's context of its own,
`pool.submit(contextvars.copy_context().run, Node, ...)` (one copy cannot be entered by two
threads at once); `asyncio.to_thread` copies it.

A phase earns a sub-workflow when it has its own inputs and outputs and could be swapped
out. A step that only transforms one token is a task. Nesting one task is noise; nesting a
four-actor measurement phase that two top-level workflows share is the point.

## A branch is Python's `if`, and a loop is Python's `for`

The body of a workflow runs once, when the network is built and before any value is sent.
What the network has is said there, by Python, over the workflow's arguments:

```python
@workflow(inputs={"In": str}, outputs={"Out": str})
def flow(limit: int = 5, fast: bool = True):
    if fast and limit > 3:
        only = Step()
        connect("In", only.In)
        connect(only.Out, "Out")
    else:
        first, last = Step(), Step()
        connect("In", first.In)
        connect(first.Out, last.In)
        connect(last.Out, "Out")

@workflow(inputs={"In": str}, outputs={"Out": str})
def chain(n: int = 3):
    stages = []
    for i in range(n):
        stages.append(Step())
    connect("In", stages[0].In)
    for i in range(n - 1):
        connect(stages[i].Out, stages[i + 1].In)
    connect(stages[-1].Out, "Out")
```

- **Only the side that is true is made**, and a `for` makes its nodes once for each item. Two
  sides may each connect into one port, since one of them alone is there.
- **The condition is an expression of the arguments.** A workflow that is run by itself has
  their defaults, and a parent gives others in its call: `chain(n=5)`. `wfpy plan` draws the
  network that the defaults give.
- **A port is no value.** `if p.Out:` and `if p.Out == "PASS":` ask the port, not what `p`
  sends, and are refused. A choice by a value is a node's own (below).
- **`if_()` and `loop()` are gone** since 1.5.0. A call of either is refused, with what to
  write.

## Several values come from a node that sends them

`run(inputs=...)` gives one token on each input. A stream comes from a task that reads
nothing and has a guard that says there is one more:

```python
@task
class Numbers:
    values: list
    sent: int = 0

    class Ports:
        Out = Port[int](direction="out")

    @action(consumes={}, produces={"Out": 1})
    @guard(lambda self: self.sent < len(self.values))
    def send(self):
        self.sent += 1
        return self.values[self.sent - 1]
```

- **To wait for a whole stream, count.** Connect it to a node that knows how many values it
  waits for, with two guarded actions: one counts and sends nothing, the other sends at the
  last value.
- **A token is used once.** A node that takes a stream on one port and a single value on
  another fires once. Keep the value in the state of a node, or send it with the items.

## A choice by a value is an action's guard

Give the task that decides an output port for each way, and an action for each with a guard.
Each port goes to its own node, and a node with a port and an action for each way joins the
results:

```python
@task
class Route:
    class Ports:
        In = Port[int](direction="in")
        Big = Port[int](direction="out")
        Small = Port[int](direction="out")

    @action(consumes={"In": 1}, produces={"Big": 1})
    @guard(lambda self, x: x > 10)
    def big(self, x): return x

    @action(consumes={"In": 1}, produces={"Small": 1})
    @guard(lambda self, x: x <= 10)
    def small(self, x): return x

@task
class Merge:
    class Ports:
        Big = Port[str](direction="in")
        Small = Port[str](direction="in")
        Out = Port[str](direction="out")

    @action(consumes={"Big": 1}, produces={"Out": 1})
    def from_big(self, x): return x

    @action(consumes={"Small": 1}, produces={"Out": 1})
    def from_small(self, x): return x

@workflow(outputs={"Out": str})
def sort():
    numbers, route, merge = Numbers(values=[30, 4, 50]), Route(), Merge()
    slow, quick = Slow(), Quick()
    connect(numbers.Out, route.In)
    connect(route.Big, slow.In)
    connect(route.Small, quick.In)
    connect(slow.Out, merge.Big)
    connect(quick.Out, merge.Small)
    connect(merge.Out, "Out")
```

**The results come as they are made, not in the order of the values.** Where the order
matters, send a number with each value.

## When the input determines the number of stages

A count that is an argument of the workflow is a `for` in its body. When the stage count
comes from a plan, which is a token, keep a single executor in the parent. The
executor can consume a generated workflow file as a token and run a child graph
with one worker per planned stage. `examples/advanced/03_data_shaped_workflow.py`
shows the same pattern with one counting node per input file.

For independent stages, bound the child graph to the resources available with
`@workflow(max_workers=N)`: no more than N of its nodes fire at once. Join results by
stage ID and check them against the plan, including failed or missing stages. Return
the child run directory with the summary. The queue trace of the parent
(`run.wf-queues.json`) shows the executor firing. The `run.wf-run.json` of the child
lists its workers, and its own queue trace shows their firings.

## A port takes one connection

An output port can be connected to any number of input ports, and each gets its own copy
of every token. An input port has **exactly one** connection into it. A second one is an
error, and the workflow does not start: `wfpy run` and `wfpy plan` print
`Error: b.Out cannot go into t.In: a.Out is already connected to it. See lines 20 and 21 of
flow.py. ...`, and `run()` raises it as a `ValueError`. This is the most common wiring
mistake. The rule has no exception: it holds for every kind of node, a `@viewer` too, and for
an output of the workflow itself (`connect(a.Out, "Out")` and `connect(b.Out, "Out")`), in a
nested workflow as at the top. The same `connect(a.Out, t.In)` written twice is an error too.

**To join streams, give the node one input port for each producer.** A `@viewer` with two
input ports shows what comes on either.

So the head of a feedback loop needs **two input ports on one actor**, and a schedule that
says in which order they are read:

```python
@task
class RunKernel:
    class Ports:
        Initial = Port[str](direction="in")     # from the boundary
        Retry   = Port[str](direction="in")     # from the feedback edge
        Result  = Port[Outcome](direction="out")

    class Schedule:
        initial = "fresh"
        transitions = [
            ("fresh",   "from_initial", "looping"),
            ("looping", "from_retry",   "looping"),
        ]

    @action(consumes={"Initial": 1}, produces={"Result": 1})
    def from_initial(self, kernel): return self._run(kernel)

    @action(consumes={"Retry": 1}, produces={"Result": 1})
    def from_retry(self, kernel): return self._run(kernel)
```

Without the schedule both actions are eligible at any time, and which port is read first
when both hold a token is left to the order of the methods in the file.

When the thing in the loop is a **sub-workflow**, whose boundary has one `Kernel` input,
put a small merge node in front of it instead. That keeps the sub-workflow reusable and
makes the join visible in the graph rather than hidden inside a task:

```python
merge = MergeKernel()                  # Initial + Retry -> Out
connect("Kernel", merge.Initial)
connect(merge.Out, simulate.Kernel)
connect(candidate.Kernel, merge.Retry)   # the feedback edge
```

Note the asymmetry: a `@task` can have two input ports consumed by two different actions
(OR), **and** two consumed together by one action (`consumes={"A": 1, "B": 1}`, AND). An
`@agent` only has the AND form; see `wfpy-agent-nodes`.

## A connection joins two ports that go together

wfpy compares the two ends of every `connect()` when the graph is built, and a workflow with
a connection that breaks one of these rules does not start. The message says what is wrong,
the line of the `connect()` and what to write:

- **From an output to an input.** A port that says `direction="inout"` may stand on either
  side.
- **A string is a port the workflow declares.** `connect("Kernal", a.In)` in a workflow with
  `inputs={"Kernel": str}` is refused, and the message lists the inputs there are.
- **The two types go together.** `str` into `int` does not, nor `list[str]` into `list[int]`,
  nor `bool` into `int`. `int` into `float` does, and so do `File` and `Path` into each other
  and into `str`. A `str` into a `File` does not: declare the port that gives the path as a
  `File` too. Declare `Port[object]` for a port that takes any value.
- **The file ends as the input says.** `File(ext=".png")` into `File(ext=".json")` is
  refused. `.report.json` into `.json` goes, since the name ends in `.json`, and `.json` into
  `.report.json` does not. A port that says no extension goes with every one, so a node that
  reads any file declares `Port[File]`.

Declare what a port really gives, since nothing converts a value on its way.

## A feedback loop has no backpressure, so it must stop itself

A feedback edge is just an edge. Nothing throttles it, and nothing ends it. **Every cycle
needs a counter that only goes up**, checked by the guard that re-enters the loop:

```python
budget: int                        # a parameter
_rounds: int = 0                   # state

class Priority:                    # the exits of the loop, as a case statement
    rules = [["accept", "ask_again", "give_up"]]

@action(consumes={"Result": 1}, produces={"Retry": 1})
@guard(lambda self, r: self._rounds < self.budget)
def ask_again(self, r):
    self._rounds += 1              # increment on the way round, not in the guard
    ...
```

The node that decides has several actions on one port, so it gets a `Priority`: accept
first, ask again while the budget lasts, and give up last, with no guard, so that the loop
always has an exit that can fire. `wfpy-actor-authoring` has the whole node, with the
`Schedule` that ends it after its exit.

Independent cycles need independent counters. If a loop can re-enter for two different
reasons (a slower candidate, and one that failed to build) give each its own budget, and
bound the total deliberately (`rounds × repairs`).

A node with **no input port at all** is a cycle too: nothing has to arrive for it to fire,
so nothing stops it. A `@task` action with `consumes={}` and no guard would fire for ever,
and is refused before the run. Give it a guard that stops it, or a latch, as `@source` does
for you: a `Schedule` with one transition out of its initial state fires the action once. An
`@agent` with no input port has the latch built in: it fires once, or as many times as
`fireable_without_input` in its decorator says (see `wfpy-agent-nodes`).

Make every exit route to a node that **writes something**. A loop whose exit leads nowhere
reaches quiescence with no report, which looks exactly like a hang.

## Count the nodes you meant to build

`wfpy plan <file> --workflow <name> --format graph` prints the graph as JSON. Read it back:

```bash
wfpy plan src/optimize.py --workflow optimize_kernel --format graph \
  | python3 -c "import json,sys; g=json.load(sys.stdin)['graph']; \
      [print(n['kind'], n['label'], n.get('type','')) for n in g['nodes']]; \
      print('edges:', len(g['edges']))"
```

`kind` distinguishes `source` / `internal` (a `@task`) / `agent` / `viewer` / `workflow`,
so a sub-workflow you expected to nest shows as `workflow` and a node you forgot to wire
shows with no edges. The workflow's own boundary ports are listed too, as `wf-input` and
`wf-output`; leave them out of the count. Counting `"kind"` occurrences in the raw text
does **not** give a node count; parse `graph.nodes`.

The nodes come after those ports in the order the body makes them, and each has one name, in
the drawing, the run's trace, its journal and the leftovers alike:

- **The name the statement that makes it binds** (`painter = Painter()`), never a later second
  name (`q = painter`).
- **The nodes of a `for` are numbered in the order they are made.** `stage = Stage()` in a loop
  of three gives `stage`, `stage_1` and `stage_2`, and the queue between the first two is
  `stage.Out-->stage_1.In`. So it is of a sub-workflow: `child/step` and `child_1/step` in the
  journal.
- **After the loop, `stage` in the body is the last one made.** `connect(stage.Out, "Out")`
  below the loop joins the node that the run calls `stage_2`.
- **Outside a loop, a name that is bound again** before the body returns is the later node's.
  The earlier one takes the first-written name that still holds it.
- **A node made under no name**, as in `[Stage() for _ in range(3)]`, takes a name that holds it
  as the body returns: a `for one in stages:` over the list leaves the last one called `one`.
  Any other keeps its class's name, numbered as the nodes of that class are made (`stage`,
  `stage_1`).

## When a run does nothing

Quiescence with no error means some port never received a token. `run.wf-queues.json` in
the run directory has one step per firing, each with every queue's size, so a producer
that emitted nothing is immediately visible, and `leftovers` names the queues that still
held tokens at the end: a node waiting on its other inputs, or a queue nothing reads. A
queue inside a sub-workflow is there too, named by the path of the instance it is in, as
the firing journal names that instance's nodes: `child/inner:copy.Out-->two.A`, with
`"instancePath": ["child", "inner"]`. A nested workflow is one step, as it ends, and what
fires inside it has none. So a `stepCount` of 0 says that no step was completed, not that
nothing fired. `run.wf-journal.jsonl` has a line for each firing that ended, and `leftovers`
says what waits. Work backwards from the first empty queue to the action that should have
filled it, and check it against the action-return rules in `wfpy-actor-authoring`.
