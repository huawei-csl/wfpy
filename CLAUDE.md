# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

`wfpy` is a Pythonic framework for agentic workflows built on actor-dataflow semantics: FIFO-queued dataflow scheduling with round-robin actor execution, multi-action tasks with guards, and external tool / LLM agent integration. Python 3.10+.

## Commands

```bash
# Install (use the package dir as project root, not the monorepo root)
.venv/bin/python -m pip install -e ".[dev]"          # core dev
.venv/bin/python -m pip install -e ".[dev,agent]"    # + agent/MCP features

# Tests
.venv/bin/python -m pytest tests/ -q
.venv/bin/python -m pytest tests/test_runner.py -k nested_function_workflow_composition -q
.venv/bin/python -m pytest tests/test_cli.py -q
.venv/bin/python -m pytest tests/test_rewrite.py -q

# Type check — clean; keep it that way. strict=true lives in pyproject, so the
# bare command is already strict. `wfpy.acp_client` is exempted there (unannotated).
.venv/bin/python -m mypy src/wfpy

# Lint / format (configured in pyproject.toml, no CI/pre-commit enforcing it)
.venv/bin/python -m ruff check src tests
.venv/bin/python -m ruff format src tests

# Run a workflow
.venv/bin/wfpy run <workflow>.py
```

## Architecture

```
src/wfpy/
├── types.py       Port, Resource, File, Map type descriptors + kind helpers
├── core.py        @task, @action, @guard, @workflow, @agent, @tool, @viewer,
│                  @context, @streaming, @pipeline, @keep, @config decorators;
│                  field/port classification; agent alias normalization
├── graph.py       connect(), if_(), loop(); WorkflowGraph builder; active
│                  graph context (_current_graph); actor registration + rename
├── runner.py      Queue, RuntimeActor, FifoPlan; build_plan(), execute_plan(),
│                  run() orchestration; _step_actor dispatch; _step_agent,
│                  _step_internal, _step_workflow, _step_control_*; _invoke_agent()
├── cli.py         `wfpy run|plan` entry-point; _load_module() sys.path bootstrap
├── skills.py      The Agent Skills wfpy ships (skills/*/SKILL.md, package data) and
│                  `wfpy skills install|path|list`; `wfpy skills <file>` is cli.py's
├── rewrite.py     RewriteEngine — sidecar rewrite ops + nested workflow export
├── sidecar.py     Sidecar runtime (nested workflow export + invocation)
├── sidecar_cli.py Sidecar CLI entry-point (wfpy-sidecar-op)
├── partial.py     AST partial-graph builder (used by `wfpy plan --format
│                  graph --best-effort` fallback)
├── _source_repair.py    Text of a file with syntax faults made to parse again,
│                        line for line (drawing only: never run, never written)
├── _drawable_source.py  The repaired text with its nodes and connections kept;
│                        marks the faults on the sidecar's static graph
├── _static_plan.py      `plan --format graph --best-effort` for a file that
│                        does not import: the static export through the
│                        runtime's exporter, the error on the nodes it is in
├── workflow_identity.py  Workflow identity helpers
├── _agent_*_runtime.py   Agent subsystem modules (cli, io, prompt, request,
│                         tools, validation) — split out of runner.py
├── _agent_staging_runtime.py  CLI agent file input staging + payload building
├── _step_external_runtime.py  Subprocess tool actor execution + placeholder sub
├── _action_runtime.py         Internal action execution (_try_fire_action)
├── _invoke_runtime.py         Agent LLM invocation, retry, chat history
├── _graph_export.py           Graph JSON export (diagram IR serialization)
├── _graph_context.py          Shared _current_graph variable (breaks core↔graph cycle)
├── _agent_decorator.py        @agent decorator config parsing helpers
├── _run_finalization.py       Run finalization (overlays, artifacts, run record)
├── _checkpoint_runtime.py     Run checkpoints: capture/restore a plan's state,
│                              run.wf-checkpoint.json, resume_from
├── _journal_runtime.py        Firing journal (run.wf-journal.jsonl) + per-actor
│                              replay for resume_from + at_step
├── _workflow_instance.py      Workflow instances (child(instance=...)) + run discovery
├── _time_runtime.py           Time on tokens: tags (µs since the epoch), durations
│                              (seconds(...)), FiringTime: a firing's start and end,
│                              RunClock: the run's clock (wall or logical), timers
├── _context_runtime.py   Shared-context (@context) runtime
├── _lsp_client.py        LSP client for agent LSP integration
├── _mcp_client.py        MCP (Model Context Protocol) client
├── _plan_outputs_runtime.py  Plan output serialization
├── _run_artifacts.py     Run artifact writers (run.wf-queues.json, etc.)
└── _validation_runtime.py    Input/port validation + run_port_validators
```

Public API is re-exported from `src/wfpy/__init__.py`.

## Key Concepts

- **Ports**: `Port[T]()` defaults to `direction="inout"`. Names `out|output|result|report|summary` are treated as outputs; everything else defaults to input. Same heuristic drives auto-inferred actions and class-based workflow I/O. A port without `direction="in"` or `"out"` is deprecated since 1.4.1: `types.extract_ports` warns (`FutureWarning`, at the declaration's line), the sidecar's graph carries the same text as a warning on the node, and for a connection the sidecar holds such a port to the side its name gives (`tests/test_port_without_direction.py`). Write new ports with a direction; the test suite ignores the warning for the ones it still has.
- **Fields**: Annotated fields with no default = workflow parameters. Annotated fields with defaults, or names starting with `_` = persistent task state.
- **Active graph**: `connect()`, `if_()`, and `loop()` only work when `graph._current_graph` is set (inside a `@workflow` body).
- **Agent kwargs**: `@agent` accepts both snake_case and GUI/editor camelCase (`claudeAgent`, `usePrompt`, `lspServers`, `fireableWithoutInput`, etc.); camelCase wins when both are present.
- **Agent invoke contract**: `_invoke_agent()` returns a 4-tuple `(response_text, firing_messages, error, debug_meta)`. `tests/conftest.py::mock_invoke_agent` and runner tests patch that exact shape — do not change it.
- **Class-based `@workflow`**: reads a `connections` attribute only; the `build()` method mentioned in a runner comment is not implemented.

## Gotchas

- Nested function-style workflow composition depends on both `core._active_wf_builder_depth` and `runner._build_workflow_graph()`. The wrapper/proxy path and the locals-snapshot rename path must stay in sync.
- Actor instance names come from workflow locals at builder return, even without `connect()` (see `tests/test_instance_names.py`). If names change, inspect locals capture/rename before touching graph export.
- `cli._load_module()` prepends the workflow module dir, its package parents, and the nearest project root to `sys.path`. Prefer fixing that logic over adding per-example `sys.path` hacks.
- `RewriteEngine.export_workflow_graph()` resolves nested child workflows recursively, including `from ... import ...` imports, with recursion guards.
- `run()` defaults `queue_trace=True`; writes `run.wf-queues.json`, `run.wf-run.json`, and appends `run-log.jsonl`. `keep_intermediates=True` copies `work/` into the run output.
- A run that fails writes `run.wf-checkpoint.json` (queues, actor/control state, sub-plans, context); `run(resume_from=...)` / `wfpy run --resume-from` restores it into a freshly built plan. A firing that raises gives its tokens back (`_atomic_firing`); nested workflows and if/loop are composite, not wrapped, and mark an interrupted firing in `RuntimeActor.pending`. New per-actor runtime state must be added to `_checkpoint_runtime.actor_state/restore_actor_state` (shared by the checkpoint and the journal) or a resume silently loses it.
- Every wrapped firing is journalled (`run.wf-journal.jsonl`, on whenever `queue_trace` is); `run(resume_from=..., at_step=N)` replays each actor's first firings from it (`Journal.replay_firing`, called from `_step_actor`), chosen per actor by `_journal_runtime.entries_at_step` — not by one journal cut-off, which races with parallel workers. Token writes during a firing must go through `Queue.enqueue`/`dequeue` so the journal sees them.
- Every token has a tag (`docs/proposals/timed-tokens.md`, phase 1): `Queue.tags` runs in step with `Queue.items`, which stays bare values. A firing's time is `_atomic_firing(actor, plan).time`: its start rises with each token taken, and `Queue.enqueue` stamps a token with its end, fixed at the first put. Code that moves a token without firing (a nested workflow's boundary, `if_`, `loop`) must take it with `dequeue_tagged` and put it with `enqueue(value, tag=...)`, or the tag is lost. An actor's `clock` is in `actor_state`; a control node's is in its `control` entry. `None` for a tag or a clock reads as the start of the run (`FifoPlan.epoch`), plus the queue's `after` for a tag (`_token_tag`). A nested workflow's clock is the latest of its sub-plan's actors (`_run_sub_plan`); `_finish_control` ends an if or a loop at the latest clock in its scopes. The tags of a queue never decrease: `enqueue` raises an earlier one, which happens behind an `At`.
- A run has a clock (`RunClock`, phase 2 of the same proposal; one object on the plan, every sub-plan and every queue). A token whose tag is later is held: `Queue.size`, `peek` and the dequeues see the released tokens only (`Queue.released()` gives them, `Queue.items`/`total()` every token: the checkpoint, the leftovers). An actor whose `clock` is later is busy (`_is_busy`, checked in `_step_actor`). Nothing is compared with the clock until `RunClock.timed` is set (a timer, a `delay`, an `after` at `build_plan`; an `At` when it is put): a workflow that declares no time must never be held. Only the top `execute_plan` moves time (`clock.proceed(wake)`, `moves_time=True`): a sub-plan, a branch and a body return when nothing can fire now, and their firing stays in `RuntimeActor.pending` while something in them is held or busy (`FifoPlan.waiting_for`, `pending["waiting"]`). **A scheduler reads `_wakes` first in its pass (before it takes the plan's outputs, before it asks its actors to fire), never after**, and takes a pass as empty only if `RunClock.activity` did not move either (`Queue` bumps it on every put and take, `_step_actor` on every firing): the wall clock moves between two readings, and the other order loses or doubles tokens. An actor that answers "nothing to fire" is held until there is progress *or time has moved* since it was asked (`blocked_until_progress` holds the pair `(progress seq, time_seq)`): an answer that comes back after a wait has ended must not hold it. Time has moved when the earliest thing *still to come* changes (`coming` in `execute_plan`: a held token, a busy actor, a tick to come), which is why `_wakes` gives four kinds apart: a tick that is due and not given yet (one inside a nested workflow) must not stand as the earliest, or it hides everything that comes due behind it, and a `choice_wake` changes at every asking. The wait while firings are in flight is bounded by `coming` too, in every plan (a sub-plan gives its own ticks), and by the next tick of the plan's own timers, read again after the pass gave its ticks; a tick that is due and not its timer's to give yet (`activations`) bounds the wait at 10 ms and no shorter, and a run that is stopping reads no timer. A nested workflow whose firing waits (`pending["waiting"]`) takes its next tokens as they come; one a failure interrupted does not. A new thing a run can wait for must be added to `_wakes`, in the kind it is, or the run ends before it comes. An if or a loop runs on the scheduler's thread with nothing of its plan in flight, and one whose firing waits carries on last, in a pass with nothing else to fire: beside a pipeline that is never quiet it is starved (a documented limit; holding submissions back until it had run was tried and froze the rest of the plan behind one long firing). The step limit on the wall clock is on the firings of one actor at one tag with no wait of the run between (`RuntimeActor.limit_at`, `limit_count`, `RunClock.waits`; a nested workflow actor is not counted); on the logical clock it is the count between two ticks or idles. `run(until=...)` and a replay of a run that had one set `RunClock.timed`. A timer is a task the runtime fires (`_step_timer`, from the scheduler thread of its plan: `_give_ticks`, never the pool nor a control firing); its tick number is the state field `_wfpy_timer_index`; one inside an if or a loop is refused (`_check_timers`). With `activations`, `_tick_to_give` gives the ticks of the whole run in the order of their tags (`RunClock.timers`, filled by `_check_timers`). The clock stops at `until` (`horizon()` is capped), and the tick due at `until` is not given. The checkpoint keeps the clock (`clock`: mode, `timed`, logical time, `until`, `activations`), the journal's header keeps `clock`, `until` and `activations`, and an idle run writes a checkpoint with `idle` in the place of `failed` (`FifoPlan.on_idle`). Tests of timed workflows run on the logical clock (`clock="logical"`); `tests/test_run_clock.py` holds the few that wait for real.
- An actor whose actions read different input ports chooses by time in a timed run (phase 3 of the same proposal; `RuntimeActor.chooses` at `build_plan`, `_chooses_between` per schedule state, `_step_choice`): the activated action that would start earliest fires, then priority and declaration. Of the actions that read the same ports the first activated stands for all (`settled` in `_choose_by_time`), so they keep their order between themselves. Before it fires the actor reads what can still arrive on a port it lacks a token on (`_token_bound`, upstream through `_producer_bound`, `_actor_bound`, `_control_bound`) and waits (`RuntimeActor.choice` holds the start it waits with) while an earlier token can come. **The bound is only sound if no token is between two places when it is read.** Three things hold that, and a new kind of actor or a new way a token moves needs all three and its case in `_producer_bound`, or a choice fires too early under parallel workers: (1) a firing is shown on its actor (`RuntimeActor.firing`) before its first token leaves a queue (`_atomic_firing.__enter__`; under `RunClock.choice_lock` for an actor that chooses) and until its tokens are put, or given back when it failed, and it is read as under way only from its first take (`FiringTime.under_way`, set by `_taking` with the queue held, once the firing's start is raised by the token and before the token leaves): an actor that is merely asked, and has nothing to fire, must not be waited for, nor read as a firing that began at its clock (an agent copies the shared context before it looks at its inputs). A firing that takes no token says that it is under way where it is certain to fire, before what it spends says that it is spent (`_fires_with_no_token`: an agent out of its budget; `begins_with_no_token` for a tool or a design with no input connected). No firing is under way for being asked. Each token a measured firing takes has the actors that choose asked again, in every plan of the run (`_ask_choices_again`, from `_log_taken`; the actor that read it may sit in a nested workflow whose own scheduler is running): from then on its end rises with the clock, and no token says so. It is not said as progress, which would ask every waiting actor of every running workflow again at each take: it moves `FifoPlan._scheduler_choices_seq`, the third thing an actor is held for, and that only for an actor that chooses or a nested workflow that holds one (`RuntimeActor.holds_chooser`, set at `build_plan`). A scheduler reads `_scheduler_wake_seq` at the top of its pass and waits only if nothing was said since, or such a word said during the pass is lost for the length of the wait; (2) a token that moves without a firing (the boundary of a nested workflow, a control node taking its token, a timer's tick, live or replayed) moves under `choice_lock`, which a choice is made under; (3) `RunClock.note()` is called with the queue's lock held on every put, take and give-back, and `_step_choice` takes a reading only if `clock.activity` is the same before and after it (`_CHOICE_READINGS` tries, then it waits). What an actor's own firing causes is never waited for (`look.chooser`). An actor with no input gives nothing more once its schedule and guards left it nothing to fire (`RuntimeActor.declined`); one whose action ran and gave nothing (`body_runs`) is still waited for, since it may read the shared context; an agent with no input gives nothing once its budget is spent. When nothing moved and nothing is in flight, the top `execute_plan` asks every waiting choice once more (`asked_again_at`: what it waits with may have been read while the run still moved) and then lets the earliest go (`RunClock.release`, `_waiting_choices`) *before* `clock.proceed`: time never passes over a choice, and a cycle with no delay is not refused. The word holds for the whole asking (`released_at`), and a choice let go does not set `went_quiet` (the step limit). A composite whose inside waits with a choice stays under way (`FifoPlan.choosing`, `_has_waiting_choice`). On the wall clock a choice that waits only for measured firings sets `RuntimeActor.choice_wake`; `_wakes` counts it until it is due, and each scheduler asks `_due_choices` in every pass (the time may come due before a scheduler saw it was waited for). What a chooser inside a nested workflow asked for is said once per actor and time (`told`), never in every pass: said in every pass it asks everything again without end, and an if around that workflow never gets its turn. Only an actor that fires by its actions chooses (`_fires_by_actions`: a tool or an agent class may carry actions, and fires by none). The bound is read `_LOOK_DEPTH` connections upstream, then answers "not known". None of this runs unless `RunClock.timed` is set and the actor chooses between ports. `tests/test_choice_by_time.py` runs every case with one worker and with four; its tie tests (`test_a_token_on_its_way_...`) are the ones that fail when the bound or the firing mark is wrong.
- CLI `--agent-tools` auto-discovers `agent-tools.json` beside the workflow file. Without the flag, the registry is not auto-loaded.
- `wfpy plan --format graph --best-effort` falls back to the AST partial-graph builder in `partial.py`; plain `plan` does not. A file that does not import or parse is drawn by `_static_plan.py` from the sidecar's static export (`RewriteEngine.export_workflow_graph`), so a change of that export's payload (node kinds, port ids, scope names) is a change of this document: `tests/test_static_plan.py` holds it against the runtime's on every example.
- Do not use system `/tmp` for repo work or scratch — use the repo-local `.tmp/` directory.

## Tests

- `tests/conftest.py` provides env cleanup fixtures and `mock_invoke_agent`.
- `test_acp_simple.py` is skipped unless the optional `agent` extra is installed.
  With the extra, it drives a real OpenCode agent (three tests, real model
  turns); pass `--ignore tests/test_acp_simple.py` to leave it out. CI runs the
  suite with `.[dev]` on every Python (the `agent` tests skip) and once with
  `.[dev,agent]` without that file (`test-agent`).
- `tests/test_dependency_docs.py` holds the README's Dependencies table to the
  bounds in `pyproject.toml`: change a pin and the table in one commit.
- `tests/test_version.py` holds the README's install lines and the CHANGELOG's
  first section to the version in `pyproject.toml`; a release changes the
  three in one commit. `wfpy.__version__` is read from the installed
  distribution, so an editable install says the version it was installed at.
- `tests/test_shipped_skill_claims.py` runs what the shipped skills
  (`src/wfpy/skills/*/SKILL.md`) say wfpy does, one small workflow a sentence.
  A failure there means a skill is wrong now: change the skill's text and the
  test in the commit that changes the behaviour.
- `tests/test_examples.py` runs every tutorial example (`examples/NN_*.py`)
  and `tests/test_examples_advanced.py` every one in `examples/advanced/`
  (workflows that write and run workflows, each child a `wfpy run`
  subprocess). Both hold a table of what each example gives: a new example
  needs an entry, and its docstring a `Run it::` block. Examples stay offline
  by default: no credentials, no network, no optional extra.
