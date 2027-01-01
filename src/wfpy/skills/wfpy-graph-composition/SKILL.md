---
name: wfpy-graph-composition
description: "Wire wfpy nodes into a graph - nest sub-workflows, declare boundary ports, build a feedback loop that terminates, and join streams when a port takes one connection only. Use when composing a workflow from actors, nesting workflows, adding a loop or a retry edge, or deciding what becomes a sub-workflow. Triggers: connect, sub-workflow, nested workflow, boundary port, feedback edge, loop, retry, fan in, merge node, quiescence, workflow outputs."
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
threads at once); `asyncio.to_thread` copies it. An `if_`'s branches and a `loop`'s body
are part of the body around them and use its nodes freely.

A phase earns a sub-workflow when it has its own inputs and outputs and could be swapped
out. A step that only transforms one token is a task. Nesting one task is noise; nesting a
four-actor measurement phase that two top-level workflows share is the point.

## When the input determines the number of stages

Keep a single executor in the parent when the stage count comes from a plan. The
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
mistake. The rule has no exception: it holds for every kind of node, a `@viewer` too, for an
`if_`'s `cond`, a `loop`'s `iter`, and an output of the workflow itself
(`connect(a.Out, "Out")` and `connect(b.Out, "Out")`), in a nested workflow as at the top.
The same `connect(a.Out, t.In)` written twice is an error too.

**To join streams, give the node one input port for each producer.** A `@viewer` with two
input ports shows what comes on either.

So a loop head needs **two input ports on one actor**, and a schedule that says in which
order they are read:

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

**The two branches of an `if_` give one result through the `if_` itself**, which has an input
port for each branch and one output, so they need no such node:

```python
branch = if_(value)
with branch.then:
    yes = Yes()
    connect("In", yes.In)
    connect(yes.Out, branch.from_then)
with branch.else_:
    no = No()
    connect("In", no.In)
    connect(no.Out, branch.from_else)
connect(branch.result, "Out")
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
- **Not across the branches of an `if_`, nor from one `loop` into another.** To have one result
  of two branches, connect them to the `if_`'s `from_then` and `from_else`.

Declare what a port really gives, since nothing converts a value on its way.

## `if_` chooses once for each condition, and `loop` gives its items at once

Both are nodes that fire as any other does. Neither runs what is in it, and neither knows
when the work in it has ended.

- **One condition lets one value of each connection through.** `c = if_(p.Out)` takes a
  condition and one value of each connection into its branches. The branch it chooses gets its
  own, and the value meant for the other is dropped. So send a condition for each value, or
  write the choice, `if_(FAST)`, which holds for the whole run.
- **`c.result` keeps the order of the conditions**, whichever branch is quicker. A value goes
  past a branch with `connect(x.Out, c.from_else)`. With one side alone connected, a condition
  that chooses the other gives nothing.
- **A node that sends each value on one side only has chosen already.** A task with a `Good`
  and a `Bad` port needs no `if_`: connect each port to its own node. Into the two branches of
  an `if_`, its values wait for one on the other port.
- **Make a node that stands between two nodes of a branch in that branch.** Made outside, it
  waits for the branch while the `if_` waits for it, and neither fires.
- **A branch gives one value for each condition.** One that gives nothing for a condition leaves
  its place to its next value, so the results no longer match the conditions. Give a value that
  says so, such as `None`, on a port that takes it.
- **A loop gives every item at once.** The nodes in its body work side by side, and one may
  have its third item while another has its first. To wait for the work, count: connect what the
  body gives to a node that knows how many values it waits for, with two guarded actions: one
  counts and sends nothing, the other sends at the last value.
- **A value from outside a loop is used once**, not for each item. Keep it in the state of a
  node, or send it with the items.
- **There is no `out`.** `c.out` and `l.out` are refused, with what to write.

## A loop has no backpressure, so it must stop itself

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

The nodes come after those ports in the order the body makes them, `if_` and `loop`
included. A node is named by the name the statement that makes it binds it to
(`painter = Painter()`), never by a later second name (`q = painter`, a loop variable);
if that name is bound again before the body returns, the node takes the first-written
name that still holds it, and a node with none keeps its class's name (`painter_1`). The
run's records, the journal and the leftovers use the same names.

## When a run does nothing

Quiescence with no error means some port never received a token. `run.wf-queues.json` in
the run directory has one step per firing, each with every queue's size, so a producer
that emitted nothing is immediately visible, and `leftovers` names the queues that still
held tokens at the end: a node waiting on its other inputs, or a queue nothing reads. A
queue inside a sub-workflow is there too, named by the path of the instance it is in, as
the firing journal names that instance's nodes: `child/inner:copy.Out-->two.A`, with
`"instancePath": ["child", "inner"]`. A value that waits for the choice of an `if_` has the
name of that `if_` beside it, `"waitsAt": "branch"`: no condition came for it, or a value of
another connection into its branches did not. A condition that waits names each such
connection, `"waitsFor": ["f.Out-->u.In"]`. `branch.cond-->branch.result` counts the
conditions whose result did not come. `wfpy run` says an `if_` that still waits in a line
below the outputs: `The if_ "branch" still waits: ...`, with what to do. A nested workflow is one step, as it ends, and what
fires inside it has none. So a `stepCount` of 0 says that no step was completed, not that
nothing fired. `run.wf-journal.jsonl` has a line for each firing that ended, and `leftovers`
says what waits. Work backwards from the first empty queue to the
action that should have filled it, and check it against the action-return rules in
`wfpy-actor-authoring`.
