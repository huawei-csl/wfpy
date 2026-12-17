# Examples

A tutorial-ordered introduction to wfpy's dataflow programming model. Each file
introduces one idea, is runnable, and is executed by `tests/test_examples.py` on
every test run — so an example that stops working fails CI rather than rotting.

Read [`docs/dataflow-concepts.md`](../docs/dataflow-concepts.md) alongside these;
the examples use its vocabulary (actor, token, firing, guard) without
re-explaining it.

Every example runs two ways:

```bash
python examples/01_simple_task.py            # runs it, prints the result
wfpy run examples/01_simple_task.py --input In=21   # same graph, via the CLI
wfpy plan examples/01_simple_task.py --format graph # the graph as JSON
```

Nothing here needs credentials, a network, or an optional dependency — the one
agent example (09) uses the offline `transport="mock"`.

## The dataflow model

Plain `@task` actors, so the semantics stay in the foreground. Everything here
applies unchanged to agents, because an `@agent` *is* an actor (09).

| | Example | Introduces |
|---|---|---|
| 01 | [`01_simple_task.py`](01_simple_task.py) | Ports, `@action(consumes=, produces=)`, tokens, firings |
| 02 | [`02_pipeline.py`](02_pipeline.py) | Chaining tasks; parameters (annotated field, no default) |
| 03 | [`03_streams_and_nondeterminism.py`](03_streams_and_nondeterminism.py) | Several actions per task; `loop()` streams; nondeterminism |
| 04 | [`04_guarded_actions.py`](04_guarded_actions.py) | `@guard` — firing conditions on values and state |
| 05 | [`05_state.py`](05_state.py) | State fields (annotated field *with* a default) |
| 06 | [`06_schedules.py`](06_schedules.py) | `class Schedule` — an FSM sequencing a task's actions |
| 07 | [`07_priorities.py`](07_priorities.py) | `class Priority` — deterministic action ordering |
| 08 | [`08_networks.py`](08_networks.py) | Sources, sinks, fan-out, and self-terminating feedback |
| 09 | [`09_agents_are_actors.py`](09_agents_are_actors.py) | An `@agent` is a task; the offline `mock` transport |

## Agent orchestration

The patterns you reach for when wiring LLMs together. Each runs offline via
`transport="mock"` and is CI-tested; swap in a real transport unchanged.

| | Example | Pattern |
|---|---|---|
| 10 | [`10_parallel_agents.py`](10_parallel_agents.py) | Fan out to parallel specialists, reduce with a task (map-reduce) |
| 11 | [`11_routing.py`](11_routing.py) | Dispatch each request to the right specialist (guard routing) |
| 12 | [`12_repair_loop.py`](12_repair_loop.py) | Generate → check → revise until good (feedback loop) |

## Larger workflows, and the IDE

Five workflows that the README of wfpy-ide records at work. They run offline
and are CI-tested like the others. Their docstrings say what to try in the
IDE.

| | Example | Shows |
|---|---|---|
| 13 | [`13_nested_workflows.py`](13_nested_workflows.py) | A workflow, imported from [`triage.py`](triage.py), used as one node of another |
| 14 | [`14_html_report.py`](14_html_report.py) | A `File` port and a `@viewer` that opens the HTML an agent wrote |
| 15 | [`15_report_pipeline.py`](15_report_pipeline.py) | Eleven nodes: fan out, join, chain, join again (for trying the layouts) |
| 16 | [`16_chat_start.py`](16_chat_start.py) | The smallest agent workflow, a starting point for the agent chat |
| 17 | [`17_writer_critic.py`](17_writer_critic.py) | A writer agent and a critic agent in a loop, bounded by an editor task |

## Time

Workflows that run by the clock. They are run on the logical clock, where a
quarter of an hour takes no time, and are CI-tested like the others.

| | Example | Shows |
|---|---|---|
| 18 | [`18_time.py`](18_time.py) | A `@timer`, an action with a `delay`, a connection with a latency, and the two clocks of a run |
| 19 | [`19_timeout.py`](19_timeout.py) | A limit on an answer, as two actions on two ports: the choice by time |
| 20 | [`20_digest.py`](20_digest.py) | What came since the last one, at each hour: two timers into one task |
| 21 | [`21_debounce.py`](21_debounce.py) | Act once the events have stopped: a token an actor sends itself, later |

## Advanced: workflows that write workflows

[`advanced/`](advanced/README.md) holds five more, in which an agent emits a
workflow file as a token and a node of the same graph runs it: a graph that
follows its data, recursion, and a repair loop for a generated workflow that
fails. They run offline by default, are executed by
`tests/test_examples_advanced.py`, and three of them take a real agent through
an environment variable.

## Reading order

01 → 02 establish tasks, ports, and wiring. 03 introduces multiple actions (and
the nondeterminism that motivates 06 and 07). 04 adds guards, 05 adds state — the
two things that make an actor more than a function. 06 (schedules) and 07
(priorities) are the two ways to make action selection deterministic. 08 is the
network-level view: sources, sinks, fan-out, feedback. 09 is the payoff — an LLM
agent slotted into the same model. 10–12 then apply that model to
multi-agent orchestration: fan out and reduce, route, and loop. 13–17 build
larger workflows from the same pieces: a workflow as a node, files and
viewers, a graph of eleven nodes, and a loop with an agent on both sides.
