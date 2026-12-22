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
├── cli.py         `wfpy run|plan` entry-point; _load_module() sys.path bootstrap;
│                  `wfpy models list [--check]|pull`
├── connectors.py  The `[connectors.*]`, `[hosts.*]` and `[models.*]` tables of
│                  the user's and the workspace's connectors.toml, key by key
├── skills.py      The Agent Skills wfpy ships (skills/*/SKILL.md, package data) and
│                  `wfpy skills install|path|list`; `wfpy skills <file>` is cli.py's
├── rewrite.py     RewriteEngine — sidecar rewrite ops + nested workflow export
├── sidecar.py     Sidecar runtime (nested workflow export + invocation)
├── sidecar_cli.py Sidecar CLI entry-point (wfpy-sidecar-op)
├── partial.py     AST partial-graph builder (used by `wfpy plan --format
│                  graph --best-effort` fallback)
├── _source_bytes.py     A workflow file's bytes as the text Python reads (PEP 263,
│                        `\n` line ends) and that text as bytes again, in the
│                        file's encoding, byte order mark and line ends
├── _source_repair.py    Text of a file with syntax faults made to parse again,
│                        line for line (drawing only: never run, never written)
├── _drawable_source.py  The repaired text with its nodes and connections kept;
│                        marks the faults on the sidecar's static graph
├── _static_plan.py      `plan --format graph --best-effort` for a file that
│                        does not import: the static export through the
│                        runtime's exporter, the error on the nodes it is in
├── _agent_source.py     An `@agent` decorator read from the source, without
│                        running it: `meta.agent` and the `agent` annotation
│                        of the static exports, the `expressions` of the
│                        runtime's, and the check of an `@agent` class an
│                        edit leaves (wfpy's decorator applied to a stand-in)
├── workflow_identity.py  Workflow identity helpers
├── _agent_*_runtime.py   Agent subsystem modules (cli, io, prompt, request,
│                         tools, validation) — split out of runner.py
├── _agent_staging_runtime.py  CLI agent file input staging + payload building
├── _step_external_runtime.py  Subprocess tool actor execution + placeholder sub
├── _action_runtime.py         Internal action execution (_try_fire_action)
├── _invoke_runtime.py         Agent LLM invocation, retry, chat history
├── _generation_runtime.py     Generation agents (transport="local"): the class
│                              checks, the option schema, the prompt template,
│                              the seeds, the download permission, one firing
│                              as the 4-tuple, and `agent_transports` (the
│                              sidecar's feature `agentTransports`)
├── _model_host.py             The model host program, run by its path
│                              (`<python> -I _model_host.py`): the protocol,
│                              the model pool, the fake engine, the diffusers
│                              engine (its libraries imported at first use),
│                              the memory budget, the safety checks, and the
│                              download process (`--download <host pid>`);
│                              stdlib only
├── _model_host_client.py      wfpy's side of a host: start, requests, cancel,
│                              interrupt, host death, the bounds on every wait,
│                              the registry counting runs
├── _graph_export.py           Graph JSON export (diagram IR serialization)
├── _graph_context.py          Shared _current_graph variable (breaks core↔graph cycle)
├── _agent_decorator.py        @agent decorator config parsing helpers
├── _run_finalization.py       Run finalization (overlays, artifacts, run record)
├── _checkpoint_runtime.py     Run checkpoints: capture/restore a plan's state,
│                              run.wf-checkpoint.json, resume_from
├── _journal_runtime.py        Firing journal (run.wf-journal.jsonl) + per-actor
│                              replay for resume_from + at_step
├── _workflow_instance.py      Workflow instances (child(instance=...)) + run discovery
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
- **Port order**: a class's ports are in the order its `Ports` namespace keeps (inherited ones after, alphabetical), source or none; `types.extract_ports` reads only each port's line, by its own parse of the class (`_assigned_lines`: from 3.13 the block `inspect` gives, before 3.13 the whole file, never `inspect`'s parse) under a file name whose warnings a filter of wfpy's ignores. A bare `Port[T]` is replaced in the class that writes it, never in a `Ports` that inherits it. An inferred `action` takes its arguments, and a generation agent with no template its prompt, in that order (`tests/test_ports_read_from_the_class.py`).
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
- CLI `--agent-tools` auto-discovers `agent-tools.json` beside the workflow file. Without the flag, the registry is not auto-loaded.
- `wfpy plan --format graph --best-effort` falls back to the AST partial-graph builder in `partial.py`; plain `plan` does not. A file that does not import or parse is drawn by `_static_plan.py` from the sidecar's static export (`RewriteEngine.export_workflow_graph`), so a change of that export's payload (node kinds, port ids, scope names) is a change of this document: `tests/test_static_plan.py` holds it against the runtime's on every example.
- An agent's `meta.agent` is said three ways: by the runtime (`_graph_export._build_agent_meta`, and for a generation agent `_generation_agent_meta`), by the sidecar's static export (`metadata.agent`, from `_agent_source.static_agent`) and by the document of a file that does not import (`_static_plan` copies the sidecar's). The static ones give the runtime's keys and values where the source writes a value that can be read, and a field written as an expression only in `expressions` (a name is not followed to its value); they read only a decorator the file binds to wfpy's `agent` (`_agent_source.wfpy_name`, aliases included, as `rewrite._wfpy_decorator_keywords` reads one), on a class known to be the one a run has (`not_in_force`), and say `unread` with the reason otherwise: a value is withheld where it is not known, never said wrongly. They give the `agent` annotation (`definitionAnnotations`, `static_annotation`) with each argument as the runtime's says it or not at all: the runtime's own export of the class the decorator makes of the stand-in when the check takes it, otherwise only the arguments the runtime copies from one keyword (`_COPIED`), and none for a decorator said `unread`. Dialogram draws an agent's card from it (it reads `lspServers` as names), and derives a bare `@agent` when it is missing. An argument the runtime derives (`lspServers`, `usePrompt`, `timeoutMs`) is never said from the source's own text. The runtime's `timeoutFrom` is what the decorator records (`TaskMeta.agent_timeout_from`), and its `expressions` are read from the class the decorator was applied to (`TaskMeta.agent_site`, `_source_text.class_at`): before Python 3.13 `inspect` finds the first class of a name in a file. `tests/test_static_plan.py` (`_same_agent`) holds the examples to the runtime's, and `tests/test_agent_options_export.py` the forms the examples never use. A new key of `meta.agent` goes in both builders. The engine is given the file's faults (`RewriteEngine(..., faults)`): without them a decorator a syntax error cuts reads as a bare `@agent`, and `unread` is not said.
- The rewrite reads an edit's `true`, `false` and `null` as Python at any depth of a display (`rewrite._json_names_to_python`), never inside a call, an attribute or a subscript, and never renames a key inside a value. `options` is written from JSON (`_options_from_edit`), merged into the file's dict display entry by entry (`_merged_dict_display`, which keeps every comment where it is), and refused where the file computes it. Each op of the engine that can change a class statement checks each `@agent` class the edit changed by applying wfpy's own decorator to a class made of what the source writes (`_agent_source.check_agent_class`, `_stand_in`): the two that write the decorator's arguments (merge, `updateDefinitionAnnotation`) are wrapped by `rewrite._checks_agent_arguments` and refused with the decorator's message (`invalid_agent`) when the decorator took the class before and refuses it after; every other (ports, parameters, other decorators, a new class) by `_checks_agents`, never refused by the check, and written with a warning instead (`agent_broken_by_edit`). A class refused before as after is written with the refusal as a warning (`agent_refused`, in words that say what the class was), and one whose source does not say what the decorator would be given (a name the check does not follow, a call, a base it cannot make, a type it does not read) with a warning saying why (`unchecked_agent`). An op that edits only a workflow's body is not wrapped; a new op in `sidecar._MUTATION_OPS` gets its kind in `CHECKED_BY_OP` of `tests/test_agent_edit_check.py`, which fails until it has one. `renamePort` renames, in the same op, a generation agent's `roles` key and the `{in.X}`/`{out.X}` placeholders of its `prompt` and `negative_prompt` written as literals; `deleteEntityPort` drops the port's `roles` entry; both do so in the decorator of each class of the same file that has the port as its own by the method resolution order the file shows, its bases written by their names or by a top-level alias (`RewriteEngine._port_holders`, `_agent_source.port_holders`); a subclass that may have it by a reading the rewrite does not make, or one in a file the IDE names, refuses the edit where it names the port, and a subclass in a file the IDE does not name is not seen. The check covers each class of the same file that derives from a changed one by its name, a top-level alias or its `Ports` (`_agent_source.related_names`), made with its bases where they are classes of the file (`_agent_source._made_base`). What a reading takes of a whole module (its bindings, the other uses of each name, each class made) is read once per parsed tree and kept on that tree (`_agent_source._Facts`), so that a file read again is read anew: a drawing reads one class for each node, and a pass over the module for each makes a drawing of many nodes quadratic. The warnings go in the ok reply's `diagnostic.warnings`. `tests/test_agent_edit_check.py` holds the answers to a real import of the edited file, word for word: a form or an edit the check reads otherwise gets a row there; it imports by compiling the text (a `.pyc` written within the same second as a same-size edit is stale).
- `sidecar.FEATURES["agentTransports"]` is an object, not a flag: an IDE reads flags as `features[name] === true`. It is built from `_generation_runtime`'s own tables (`OPTIONS`, `_USED`, `_FORCED`, `_IGNORED`, `_REFUSED`, `TRANSPORT_ALIASES`), so a new option or transport alias is in it with no edit there (a new kind of option is said as a type an editor knows, in `_option_schema`: a `sampler` is a `str` with its `values`); a new field of `AgentSpec` must be put in one of `_USED`, `_FORCED`, `_IGNORED` or `_REFUSED`, and `tests/test_agent_transports_feature.py`, which holds each part to what the decorator does, fails until it is.
- A model host (`_model_host.py`) is the one process wfpy keeps between firings: an ACP agent's process ends with each firing. It starts at the first firing that needs it (`_model_host_client.REGISTRY.host_for`), never at plan build, and ends when the last `run()` in the process ends (`run_started`/`run_finished` around `execute_plan`), when its stdin closes, or when its parent pid changes or wfpy's pid (`WFPY_MODEL_HOST_PARENT`) is gone (`PARENT_POLL_S`: a fork of wfpy can hold its stdin). That pid is watched only when the host's pid namespace is wfpy's (`WFPY_MODEL_HOST_PID_NS`): a sandbox with a namespace of its own would make every wfpy look gone. A closing host is never handed out: `host_for` waits for it to end and starts another, replaces at once a host whose process has exited, and checks the run's interrupt in every wait (the start lock, the close) and before it starts a host. Every path a host ends by goes through `ModelHost._finish` (signal the process group before reaping the host, never after, then stop the readers, close the pipes, leave the registry): the registry holds running hosts only, so a test that must see every host it started installs a `REGISTRY.on_start` listener. A Ctrl-C cancels only the interrupted run's generations (`Generations` in `plan.options["_wf_generations"]`, set by `run()` before nested plans copy the options; `_cancel_generations_on_interrupt` in `execute_plan` wakes them before the executor joins); another run keeps its host and its generations unless a host ignores the cancel and is killed after the grace. A firing in a `loop()`/`if_()` body runs on the scheduler's thread, so the KeyboardInterrupt is raised inside `generate()`'s own wait: that path must cancel as the other does (`_stop_interrupted`). Every wait on a host is bounded: `timeout_ms` plus `cancel_grace_s` for everything but the load (from the `loading` event, `load_timeout_s`) and the wait for a model or a slot (from `waiting`, `wait_timeout_s`); a new wait needs its bound and its message naming the limit. The main thread waits in the client too (a firing in a control body, `wfpy models pull`, a run's close of its hosts), and a `KeyboardInterrupt` comes between any two of its instructions: a wait it can be in never blocks in a `threading.Condition` or `threading.Event` (an interrupt inside one replaces itself with `RuntimeError: cannot release un-acquired lock`, or leaves the lock held, and the host's reader blocks for ever), but goes through `_Wakers.wait_for` (a lock of the waiter's own, which a wake releases, the state read without a lock; not `queue.SimpleQueue.get` with a timeout, which CPython up to 3.12 can leave blocked for good; `ModelHost.wait_until`, `_Latch` for an event), takes a lock only by `with` on a `_Guard`, never on a `threading.Lock` (from Python 3.14 a `with` calls `__enter__` as a call of its own, and an interrupt as it returns leaves the lock held; a `_Guard` is a C `RLock` whose `__enter__` is Python and gives the lock back when interrupted after the acquire; a PEP 523 frame evaluator, as some debuggers install, reopens the window), and a lock held across a span is a `_Claim`, asked for inside the `try` with a token the `finally` gives back by `held.pop(token, False)`, one call into C. Each wait sleeps `_INTERRUPT_POLL_S` at a time: on a free-threaded Python a SIGINT that comes just before a sleep does not wake it. `tests/test_model_host_client_interrupts.py` raises the interrupt at every point of each such wait where CPython handles a signal (opcode events, and `c_return` events for the end of a call into C) and checks on another thread (a `_Guard` is re-entrant): a new wait the main thread can be in gets a case there. A new request or event goes in three places: `Host.handle` and its method in `_model_host.py`, the client's call in `_model_host_client.py`, and the protocol table of `docs/proposals/generation-agents.md`. Nothing but protocol lines may reach the host's stdout: `main()` points descriptor 1 at stderr before any engine is imported, so an engine prints freely, but code must write protocol lines through `Host.send` only. The host file is stdlib-only, Python 3.10 syntax, and imports nothing of wfpy (it runs on another interpreter). `tests/test_generation_agents.py` fails if a test leaves a host running; wait on the host's events (`wait_for_event`, `wait_started`) or poll a state under a deadline, never on a sleep being long enough: a sleep stands only for a slow host (a wrapper that starts the interpreter late), and a bound on wall time is an upper bound seconds wider than the time expected.
- The diffusers engine is tested offline against stand-ins: `tests/model_host_stubs` holds small `diffusers`, `torch`, `huggingface_hub` and `PIL` packages that a test puts on a host's path (the stub host of `tests/test_generation_diffusers.py`). They behave as the real libraries do where the engine depends on it (the refusals and their words, a pipeline's steps at a strength, SDXL's VAE upcast and the error that leaves it in float32, PyTorch's caching allocator, the hub's unique partial files), and record what was called in `WFPY_STUB_LOG`. A stand-in that agrees with a mistake of the engine hides it: the review of pull request 2 found five such. `python tests/manual/check_real_model.py --drift`, run by the interpreter of a host with the real libraries (`CUDA_VISIBLE_DEVICES="" <host python> -I tests/manual/check_real_model.py --drift`), holds every name the stand-ins define, their parameters, and the library text they copy, to the real libraries: a change that calls something new of a library adds it to the stand-in, as the library behaves, and reruns the drift check. The rest of that script runs the real model on a GPU (`--memory-cases` takes most of 32 GB, `--pull-cache <empty folder>` downloads); pytest does not collect it. A download runs in a process of the host's (`<python> -I _model_host.py --download <host pid>`), never in the host, so that a cancel kills it and the host keeps its models; it is ended, and its partial files removed, by `_Download.end`, which the host's own end calls too (`_end_downloads`, within `DOWNLOAD_END_S`); a download whose host is gone without ending it ends by its own watch of the host and removes its own partial files, which `test_a_download_ends_with_a_wfpy_killed_outright[wfpy-and-host-*]` holds (the other cases go through the host's end). A download killed with its host's process group cannot remove its partial files: wfpy's every kill of a host goes through `ModelHost._signal_group`, which on Linux and macOS, for a host that was sent a request that may download (`_may_download`), stops the group, reads the partial files its processes hold open from `/proc` (on macOS from libproc, `_model_host._darwin_open_files`, by ctypes: the host file stays stdlib only), kills it and removes them (`_model_host_client._end_group`), only those in a cache the host named in a `downloading` event and only while the path names the file held (device and inode; the host's `_partials`/`_remove` hold to the same, and remove before the kill; `test_only_a_partial_file_of_the_hosts_cache_is_removed`), and `WFPY_GROUP_END_TRACE` names a file it writes its steps to; `test_a_host_ended_by_wfpy_leaves_no_partial_file`, `test_a_download_past_cancel_grace_s_leaves_no_partial_file` and `test_ctrl_c_during_models_pull_stops_the_download` hold the ways a host is killed. A generation that takes its host past `memory_mb` or `headroom_mb` is not refused: the engine says it in the reply (`overBudget`, `_past_the_budget`) and the run prints one line naming the file that set the setting (`HostSpec.source`, from `connectors._LIMITS`). A stopped process runs no watch: a download the host stopped (`SIGSTOP`, to read its files) when the host died is continued by the host's end only through its own `prctl(PR_SET_PDEATHSIG, SIGCONT)` (`_continued_by_the_hosts_end`, Linux only; the signal comes when the host's thread that started the download ends, and that thread lives until `_Download.end`), and the host stops only a download that has asked for it, which names itself `wfpy-download` once it has (`_continued_at_the_hosts_end`); `[while-it-stopped-the-download]` holds it. macOS has no such call: there the host stops every download, and a host killed outright in that stop leaves it stopped (a limit the proposal states). The macOS ways are tested on Linux: `tests/macos_fakes` answers libproc's calls from `/proc` with the structures xnu's `sys/proc_info.h` declares, and `os.waitid` as macOS answers it (a stopped child as `CLD_STOPPED`, which `_model_host_client._exit_status` does not read as an exit); the tests of a download's end run both ways (`on_system`, `[macos-on-linux]`), and a host on `macos_stub_python` takes them too. A fact of macOS those fakes assume is checked on a Mac before it is relied on. A pipeline that raised is not called again (`HostError(untrusted=True)`, `Host._release_untrusted`), but a `ValueError` before the first step is its check of the options (`bad-options`, the model kept), and the engine's own `Cancelled` keeps the model. A generation that waited for a model so released is answered `released`, and the client loads the model again and sends it again, `RELOADS_AT_MOST` times at most (`_model_host_client.generate`); each load and wait keeps its own bound. A new option of the engine goes in `_generation_runtime.OPTIONS`, in `_model_host._call_arguments`, and in the options table of `docs/proposals/generation-agents.md`; a new error code in `_model_host.ERROR_CODES` and the proposal's table of codes. A LoRA (`options["loras"]`) is loaded into a loaded model once (`DiffusersEngine._attach`, adapter name from its file's path) into the modules every form of the model shares (`from_pipe`), and between two calls every adapter of a model is loaded and off: a call turns its own on (`_turn_on`) and the `finally` of the generation turns them off (`_turn_off`), so a new path that calls a pipeline keeps that, or another agent's call runs with a LoRA it did not name. A LoRA is not in the model's key; its memory is added to the model's figures and goes with the model. A LoRA is used whole or refused: `_attach` counts the layers its file has weights for (`_lora_layers`) against the layers that took the adapter (`_layers_holding`) and reads diffusers' warning of unexpected keys (`_LibraryWarnings`, whose words the drift check holds); a correct pairing gives no such warning, so a change that accepts that warning accepts a LoRA of another model. One file under two names of one call is refused before any load (`_refuse_a_file_named_twice`): `set_adapters` with one adapter twice keeps the last weight. `download = true` counts in the user's connectors file only, and only outside the project: a workspace that sets it is refused, its `false` is read, and a user's file inside the folder that holds `.wfpy` grants nothing (`connectors.load_models`). A test that sends a child process a SIGINT sets the child's handler first (`signal.signal(signal.SIGINT, signal.default_int_handler)`): a job that a script puts in the background ignores SIGINT, its pytest too, and a Python started with SIGINT ignored keeps it ignored.
- A generation agent's firing (`is_generation` in `runner._step_agent`) reads none of a conversing agent's settings: not `_build_effective_agent_prompt` (its prompt is `_generation_runtime.prompt_template` filled from the text inputs, or the text inputs alone when there is no template), not the tools mode (its own nor the run's `--agent-cli-tools-mode`), not the context budget (`_record_agent_chat_history` is skipped, and `_checkpoint_runtime.restore_actor_state` does not bound its history). A field the proposal calls ignored is accepted at any value the class takes, so a new read of an agent field on that path skips a generation agent, or `check_agent_class` refuses the values the read fails on (as it refuses a `cli_tools_mode` that is not the default); `test_a_field_said_ignored_or_forced_is_not_read_by_a_run` runs each such field at a value other than its default, most of them of a wrong type or range (`context_budget="abc"`, which a conversing agent's run fails on).
- Every read and every write of a workflow's source goes through `_source_bytes` (`read_source`, `source_text`, `SourceFile.encode`; in `rewrite.py`, `_read_source` and `_encoded`): never `open(..., encoding="utf-8")` or `read_text`/`write_text` on a `.py` file. Its text is what Python reads (the compiler's PEP 263: a lone CR ends a line, a coding line under code is none, a byte order mark refuses any other coding line; no byte order mark in the text, every line end `\n`), so line numbers and columns are Python's; a write puts back the file's encoding, byte order mark and line ends, and refuses what would change bytes the edit did not ask for. By default a write is refused when the file's bytes, or the new ones, are not UTF-8 (`non_utf8_bytes`), because the IDE reads a file back and undoes as UTF-8 text; a request with `nonUtf8Writes: true` in its `args` turns that off (`non_utf8_writes`, set around the op and the package export in `sidecar.py`), and any value but `true` or `false` is refused. `RewriteEngine.save` has one handler from its first copy to its last rename: on any exception there (a `KeyboardInterrupt` too, which it raises again) it removes every file of the save's own copy prefix and puts back the files it placed, and an `OSError` of a rename counts as no rename; nothing in the handler may end it before the restore. It does not cover a second interrupt in the handler, an interrupt after the last rename (the files whole, that engine's revision stale) or a process killed outright; `tests/test_source_bytes.py` raises an interrupt at every point of the renames. A drawing, and `cli._load_module`'s look at the source before the import, read a file Python's rule cannot read by `lenient_text` (its bytes as UTF-8, with the reason): a drawing shows the reason as a fault at its line, and whether the file imports is Python's to say. The revision (`rewrite._source_revision`) stays the SHA-256 of the text as UTF-8: an ordinary file's revision is the hash of its bytes, and a CRLF file has its LF twin's. `tests/test_source_bytes.py` holds each form against its ordinary twin, the reading against `compile()` on the Python that runs it, and the edits by default and with the field.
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
- `tests/test_agent_binary_file_inputs.py` holds the payload an agent is
  given for a text `File` input, byte for byte, to text recorded before
  binary files were given by path (`_agent_staging_runtime._binary_media_type`
  is the rule). A change of the payload's shape changes those records in the
  same commit.
- `tests/test_examples.py` runs every tutorial example (`examples/NN_*.py`)
  and `tests/test_examples_advanced.py` every one in `examples/advanced/`
  (workflows that write and run workflows, each child a `wfpy run`
  subprocess). Both hold a table of what each example gives: a new example
  needs an entry, and its docstring a `Run it::` block. Examples stay offline
  by default: no credentials, no network, no optional extra.
