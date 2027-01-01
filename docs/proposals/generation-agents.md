# Proposal: generation models as agents

**Status:** accepted. Pull request 1 (the common surface and the local
transport on the fake engine) is built; the others are not. A prototype of the
local transport ran inside the wfpy process and was measured on 2026-12-18.
Its findings are quoted where they decide something.
**Affects:** wfpy (the `@agent` decorator, the agent step, two new transports,
a model host program, `connectors.toml`, a `wfpy models` command, the graph
export, the rewrite engine, the sidecar, two extras); dialogram and wfpy-ide (a
field set per transport, which they read from the sidecar).
**Release:** 1.5.0. The pull requests are listed at the end.

People now ask wfpy to run workflows that make pictures as well as text. An
agent writes a description, a model draws it, a critic agent looks at the
picture and sends it back, and the picture becomes the first frame of a short
video. In each of these workflows the model that draws is one actor among
agents, tools and checks. The run around it must resume after a failure, as
any wfpy run does.

The runtime already handles the actor side of this. A firing takes its tokens
atomically. A `File` token is the path of a file in the run folder. The journal
records every firing, and a resume replays it. An agent also keeps something
across its firings: a stateful HTTP agent keeps its chat history
(`RuntimeActor.chat_history`), and an ACP or CLI agent keeps a session id
(`RuntimeActor.agent_cli_session_ids`).

However, nothing in wfpy runs a generation model as a node:

- **Every agent transport is text in and text out.** The HTTP transport reads
  the text of a chat answer and drops anything else (`_invoke_runtime.
  _invoke_agent`, the HTTP path). The ACP client keeps the text chunks of the
  agent's messages (`acp_client.py`). The CLI transports read stdout. No
  transport returns bytes.
- **An image becomes a token only as a path that an agent wrote.** The Plotter
  template (`templates/agent/plotter.py`) has an ACP agent with native tools
  write a PNG and answer with its path, which `_agent_io_runtime.
  _materialize_agent_file_outputs` copies. A language model, its turn and its
  cost come before every image.
- **A task or a tool that runs a model loads it at every firing.** The second
  study (section 4.2) measured this on this project's GPU machine. A new
  process per image took 15.5 to 16.2 s per image, against 3.8 s per image with
  the model kept loaded. Five images took 79.4 s against 26.0 s.
- **A model kept in a task's state becomes state the runtime saves.** After
  each firing, the journal and the checkpoint encode every task field of the
  actor (`_checkpoint_runtime.actor_state`). An object that is not a plain
  value is encoded with `pickle` (`_checkpoint_runtime._encode_object`). A
  pipeline holding 3.3 GB of weights in a field would be pickled into the
  journal at every firing. Where pickling fails, the firing would be marked
  `notReplayable` instead (`Journal.record`). This is inferred from the code;
  it was not run.
- **No process outlives a firing.** The ACP transport starts its agent process
  at each firing and stops it when the firing ends (`acp_client.
  invoke_opencode_acp`: `await client.start()` at line 1040, `await
  client.stop()` in a `finally` at line 1090). It carries the session over to
  the next process through `session/load`. MCP connections are opened and
  closed per call (`_mcp_client.close_all_mcp_clients`, whose docstring says
  so). A loaded model would be the first thing wfpy keeps alive between
  firings.
- **No setting says where a model runs.** wfpy has no setting for which Python
  and which PyTorch build load a model, which GPU it uses, how much memory it
  may take, or whether a run may download it.

We propose to make a generation model an agent, reached through a transport of
`@agent`. In particular, we propose:

- one surface for every generation agent: the decorator's arguments, the prompt
  as a template, the options, the inputs and outputs, the seeds, and what a
  failed validator does (The common surface);
- `transport="local"`: a model that wfpy loads with diffusers and keeps for the
  run, in a model host process that wfpy starts (The local transport);
- `transport="http-media"`: an image or video server, or a hosted API, reached
  over the OpenAI-shaped media endpoints (The HTTP media transport);
- video on both transports (Video);
- what the journal, the checkpoint, the graph export, the IDE, the logs, the
  skills and the examples see (What the rest of the system sees);
- the pull requests of 1.5.0 in order, and what 1.5.0 does not do.

## What was decided before this proposal

The maintainer took five decisions. This proposal designs for them and does
not reopen them.

1. **A generation model is an agent**, reached through a transport of `@agent`.
   It is not a new node kind, a task or a tool. The agent is the actor that
   owns the model across firings, and a model kept in memory makes the
   workflow faster (measured above).
2. **1.5.0 covers three things:** local image models, image servers and hosted
   APIs over HTTP, and video models.
3. **A local model runs in a model host process from the first release.** wfpy
   starts the host at the first firing that needs it and keeps it for the run.
   The reason is measured: inside the wfpy process, one busy Python thread
   slowed a 2 s generation to 145 s (second study, section 4.3).
4. **A run downloads a model only when allowed.** If a model is not in the
   local cache, the run fails with a message that names what allows the
   download.
5. **Binary `File` inputs are passed to any agent by path**, not read into the
   payload as text. That change is built separately and changes
   `_agent_staging_runtime._build_file_input_meta`; whether a file is binary
   is decided by `_agent_staging_runtime._binary_media_type`, from the file's
   first bytes and its size. This proposal assumes its result: a binary input appears in the payload's `fileInputs` as `{"path",
   "sizeBytes", "binary": true, "mediaType", "note"}`, without `content`.

The record of decision 3 says the host is kept "like ACP's agent process", and
the second study says the same ("the way the ACP transport starts an agent
process and keeps it", its summary and section 3). The code does not do that
(the last item of the list above). The decision can still be built as made.
The only difference is that the host's lifecycle is new code (Lifecycle,
below), not a reuse of the ACP transport.

Two studies were written for this release on 2026-12-18. Neither is in the
repository.

- **The first study (media generation)** recommended a `@generate` decorator
  over `@task` and rejected a generation transport on `@agent`. Decision 1
  withdraws that rejection. Its analysis of remote APIs is used below, where
  still current.
- **The second study (a small local image model)** measured
  `segmind/Segmind-Vega` on a Quadro GV100 and built the prototype quoted
  here.

## What exists

### An agent today

An agent is a class under `@agent`. Each firing sends one request and parses
one reply. The step is `runner._step_agent`:

1. It takes one token per input port (`_dequeue_agent_inputs`).
2. It builds a JSON payload: `instance`, `parameters`, `inputs`, `fileInputs`,
   the context view and the output ports.
3. It calls `_invoke_runtime._invoke_agent`.
4. It parses the reply as `{"outputs": {port: value}}`
   (`_parse_agent_outputs`).
5. It writes the `File` outputs (`_materialize_agent_file_outputs`).
6. It runs the agent's validators and the port validators.
7. It puts one token on each output port.

`_invoke_agent` returns `(response_text, firing_messages, error, debug_meta)`.
`conftest.py` and the runner tests depend on that shape.

| transport | reached through | kept across firings | sends | reads back |
| --- | --- | --- | --- | --- |
| `http` | a POST to a chat endpoint (`_invoke_agent`'s HTTP path, with `httpx` from the `agent` extra) | the chat history of a stateful agent | the payload as the user's text | the text of the answer |
| `acp` | an agent process over stdio, started from a connector (`connectors.py`) at each firing | the session id; the process is stopped at the end of each firing | one text block | text chunks |
| `opencode-cli`, `claude-cli`, `codex-cli` | one command per firing (`_agent_cli_runtime.py`) | a CLI session id | the prompt as text | stdout |
| `mock` | nothing (`_mock_agent_runtime.invoke_mock_agent`) | nothing | nothing | `mock_outputs`, or a value made from each port's type |

Three facts about this code make a generation transport cheap to add:

- **The `mock` transport already never converses.** `_invoke_agent` returns its
  4-tuple before any provider or key is resolved (`_invoke_runtime.
  _invoke_agent`, the first branch). A generation transport takes the same
  early return.
- **An agent already returns a file as a path.** If a value is the path of an
  existing file, it is copied byte for byte to
  `{actor}__{port}__{fire_count}{ext}` (`_materialize_agent_file_outputs`,
  `shutil.copy2`). The provenance stamp skips a file that does not decode as
  text. The prototype's PNG outputs passed through it unchanged.
- **Some fields already belong to one transport.** `mock_outputs` is read by
  the mock alone, `connector` and `mode` by ACP alone, `cli_tools_mode` by the
  CLI transports, and `provider` and `endpoint` by HTTP. `AgentSpec`
  (`core.py`) has 33 fields; a mock firing depends on four of them.

### What the servers and ComfyUI do well

Many programs keep an image model loaded and serve it. Each does something
wfpy should not redo:

- **They keep a model across runs.** stable-diffusion.cpp's `sd-server`
  releases its weights after `--weight-residency-ttl` seconds of idleness; the
  default is `-1`, which means never (its server README, read 2026-12-18).
  Ollama keeps a model "in memory for 5 minutes" after the last request by
  default (https://docs.ollama.com/faq, read for the second study and not
  checked again). A wfpy run that starts after another one finds the model
  already loaded.
- **They serve several clients and queue their jobs.** `sd-server`'s own
  asynchronous API answers with a job id, a queue position and a progress
  object, holds up to 64 pending jobs by default, and refuses more with HTTP
  429. vLLM-Omni and SGLang queue video jobs behind a scheduler (sources in The
  HTTP media transport).
- **They accept one request shape.** LocalAI, vLLM-Omni, `sd-server` and SGLang
  each serve `POST /v1/images/generations` in the shape of OpenAI's Images API.
  vLLM-Omni and SGLang also serve one job shape for video, `POST /v1/videos`
  (sources in The HTTP media transport). A client written once reaches all of
  them, with the differences listed in The image request.

ComfyUI makes the pipeline itself the graph:

- a checkpoint loader puts MODEL, CLIP and VAE values on edges;
- a text encoder turns CLIP and text into CONDITIONING;
- a sampler takes MODEL, CONDITIONING and a LATENT;
- a decoder turns the LATENT into an image.

That design gives three real benefits:

- **Recombination without code.** Another VAE, two LoRAs at chosen strengths, a
  ControlNet with its control image, or a second sampler for a high-resolution
  pass is each a node and a wire.
- **Intermediate values.** A latent can go to a second sampler without a decode
  and an encode, and conditionings can be mixed.
- **Caching per node, and models kept in memory.** ComfyUI re-runs only the
  nodes whose inputs changed. It keeps models in GPU memory between prompts by
  default ("smart memory") and frees them on `/free`
  (https://docs.comfy.org/development/comfyui-server/startup-flags and
  https://docs.comfy.org/development/comfyui-server/comms_routes, read for the
  second study). Its routes "exist to serve the ComfyUI web UI", with "No
  compatibility guarantee across releases".

ComfyUI is the better tool for exploring one image's pipeline by hand. wfpy's
place is the workflow in which the model is one actor among agents, tools and
checks, and which must be able to resume.

### Why the model does not go on an edge

A wfpy token is data. Three mechanisms depend on that:

- **The journal encodes every token a firing took and put** (`Journal.record`,
  `_journal_runtime.py`). A replay decodes the tokens that were put and
  enqueues them without running the actor (`Journal.replay_firing`).
- **The checkpoint encodes every queue when a run fails**
  (`_checkpoint_runtime.py`). `--resume-from` puts the tokens back into a newly
  built plan, possibly in another process on another day.
- **A child workflow started as `wfpy run`** (the advanced examples) receives
  its inputs in another process.

A MODEL value is a handle to GPU memory:

- **Encoded,** it is either gigabytes of pickled tensors per token
  (`_checkpoint_runtime._encode_object` falls back to `pickle.dumps`), or a
  firing the journal cannot replay.
- **Decoded in another process,** it is either a copy loaded again or nothing.
- **Sent to two consumers,** one handle is one pipeline called by two workers
  at once, and a diffusers pipeline fails then. Two threads calling one loaded
  Vega pipeline both raised `IndexError: index 9 is out of bounds for dimension
  0 with size 9` (second study, section 4.3). The diffusers server guide warns
  of this: "The scheduler, in particular, is not thread-safe"
  (https://huggingface.co/docs/diffusers/main/en/using-diffusers/create_a_server,
  read for the second study).

Hence the model belongs to an actor, as decision 1 says, and the tokens stay
data: prompts, reference images, and the files the model writes.

## The common surface

Every generation agent is declared and fires the same way, on either
transport. The transports differ only in where the model is and which options
it takes.

### The decorator

A generation agent is an `@agent` whose `transport` is `local` or `http-media`.
Its kind, image, video or audio, comes from its output ports. All of them have
an image extension, or all of them a video extension, or all of them an audio
extension (`.wav`, `.flac`, `.mp3`, `.ogg`), or the decorator refuses the
class. The kinds are one table (`_generation_runtime.KINDS`: each kind's
extensions, its default `timeout_ms`, its status), which the checks, the
sidecar's `agentTransports` and the static reading of a class read, and the
host holds the same extensions (`driver.KIND_EXTS`). An audio agent
runs on the fake engine and on the diffusers engine (see Sound); its
`status` in `agentTransports` is `available`. It takes no image input and
runs on `local` only.


```python
@agent(
    prompt="{in.Subject}, watercolor illustration",
    transport="local",
    model="vega",                       # a [models.vega] table, a hub id or a folder
    options={"size": "1024x1024", "steps": 25, "guidance": 9.0,
             "negative_prompt": "blurry, low quality", "seed": 1},
)
class Illustrate:
    class Ports:
        Subject = Port[str](direction="in")
        Image = Port[File](direction="out", ext=".png")
```

One argument is new: `options` (see The options). Each of the 33 fields of
`AgentSpec` is used, forced, ignored or refused:

| fields | on a generation agent | how it is said |
| --- | --- | --- |
| `prompt`, `use_prompt` | the prompt template; with `use_prompt=False`, or a prompt that is empty or only spaces, there is no template and the prompt is the text inputs (see The prompt is a template) | `TypeError` when the class is made, for an agent with no template and no text input |
| `model` | required: what to load, or what to ask a server for | `TypeError` when the class is made, if missing |
| `timeout_ms` | the limit on one generation (see Timeouts and cancel) | |
| `fireable_without_input` | as for any agent | |
| `output_validators` of kind `cmd` | run on the file; a failure fires again with a new seed | |
| `transport` | `local` or `http-media` | |
| `provider`, `endpoint` | `http-media`: which server (see Endpoint, key and model) | refused on `local` |
| `stateful` | forced to `False`: a model keeps no conversation | the export shows `stateful=false` |
| `use_skill`, `use_skill_hooks`, `context_budget`, `truncation_strategy`, `lsp_language_id`, `lsp_severity_threshold`, `lsp_max_repair_attempts` | ignored: each acts only through a history, a skill or an LSP, and a generation agent has none of these; its run does not act on them, whatever the value the class takes | nothing: the export writes them, and an IDE writes them back |
| `claude_agent`, `use_claude_agent`, `skill`, `ask_user`, `ask_permissions`, `mcp_servers`, `mcp_server_configs`, `lsp_servers`, `lsp_command`, `lsp_args`, `lsp_extra_flags`, `output_validators` of kind `lsp`, `connector`, `mode`, `cli_tools_mode`, `variant` (`reasoningEffort`), `mock_outputs` | refused when given a value other than its default | `TypeError` when the class is made |

The refusal is one message. It names every refused argument and the reason,
in the manner of the refusal of `fireable_without_input=0` in `core.agent`:

```
Illustrate: transport='local' runs a generation model, which takes no
conversation and no tools: remove skill= and mcp_servers=.
```

`cli_tools_mode` is taken when a conversing agent reads it as its default,
`wfpy-none` (spelled `none`, `disabled` or `off` too, in any case); any other
value is refused, `native` and a value that is no mode alike, which would
fail a conversing agent's run. A generation agent's run reads no tools mode,
the run's `--agent-cli-tools-mode` included.

An ignored field is not acted on, whatever its value: a value a conversing
agent's run fails on, such as `context_budget="abc"` (the bound of its
history), fails neither a firing nor a resume of a generation agent. A
camelCase `contextBudget` or `lspMaxRepairAttempts` that is not an integer
is refused when the class is made, for every agent, by its conversion.

What separates ignored from refused is what a reader of the file would
believe:

- `skill=` or an MCP server says that the model uses them, and it would not, so
  they are refused.
- A context budget left at a value the IDE wrote back tells a reader nothing
  they would act on, so it is ignored.

Only generation agents are checked. An agent on another transport is made as
today, except that `options=` is refused on it, since no other transport reads
it.

The default of `timeout_ms` becomes `None` in the decorator's signature. When
the class is made, `None` is replaced by the transport's default:

| agent | default `timeout_ms` |
| --- | --- |
| conversing transports | 120,000 ms (unchanged) |
| image agent | 600,000 ms |
| video agent | 3,600,000 ms |

`AgentSpec.timeout_ms` stays an integer, and the export writes the value in
force. For an agent on a conversing transport, nothing changes: the same
`AgentSpec`, and the same export, byte for byte, of every example (compared
against the parent commit) and of an agent on each of the six transports
(`tests/test_generation_agents.py`). The rewrite engine reads the source, not
the `AgentSpec`, so its round trip does not see the default.

### The prompt is a template

An LLM agent receives its inputs in the payload and its prompt as an
instruction. A generation model takes one string. The prompt of a generation
agent is therefore a template. Its placeholders are those of a tool's
arguments (`_step_external_runtime._substitute_tool_placeholders`, whose
`_PLACEHOLDER_RE` is `\{(in|out|param)(?:\.(\w+))?\}`):

- `{in.Port}` is the text of the input port `Port`: its name, or the
  attribute that declares it.
- `{in}` is the text of the only text input. It is refused when there are
  several text inputs.
- `{param.name}` is the agent's parameter `name`: an annotated field with no
  default, which the payload already carries under `parameters`.
- `{out.Port}` is refused: a model writes its outputs and does not read their
  paths.

A brace group whose head is `in`, `param` or `out`, in any case and with
spaces around it, followed by a dot or by the closing brace, and that is not
one of these placeholders (`{in.}`, `{ in.Subject }`, `{IN.Subject}`,
`{in.Subject.x}`, `{ param }`) is refused when the class is made, and the
message gives the form to write (`{param}` gets "a parameter needs a name:
{param.<name>}"). Any other brace group is prose and passes through: a
dynamic prompt's `{in a forest|on a beach}`, emphasis such as `{in focus}` or
`{{in the rain}}`, a negative prompt's `{out of focus}`. A
placeholder in double braces, `{{in.Subject}}`, is filled and keeps the outer
braces (`{a fox}`), as in a tool's arguments: the tools' placeholders have no
escape, and the template adds none.

The prototype spelled a placeholder `{Port}`. We keep the tools' spelling, for
two reasons:

- One placeholder syntax across wfpy is one thing to learn and one regular
  expression to maintain.
- A prompt is prose. Nobody writes `{in.Port}` by accident, but `{red}` in "a
  {red} ball" would be a placeholder in the prototype's spelling, and an error.

A text input is one of:

- a `str` port, which gives its value;
- a port of another plain type, which gives its value as JSON;
- a `File` port that is not an image, which gives its text (the payload carries
  it as `content`).

These rules are checked when the class is made:

- A placeholder that names no text input is refused.
- `options["negative_prompt"]` is a template too, with the same placeholders
  and the same checks, and an input it names is used: `negative_prompt =
  "{in.Avoid}"` takes what to avoid from the port `Avoid`.
- If the prompt names at least one input, every text input must be named by
  the prompt or by the negative prompt; otherwise the class is refused,
  because an input that is never used is a mistake. The message names the
  inputs that neither names. An input named by both is used by both.
- If the prompt names no input, the text inputs that the negative prompt
  does not name follow the prompt in the order of the ports, separated by
  commas. For example, `"watercolor"` and an input `"a fox"` give
  `"watercolor, a fox"`; an input the negative prompt names is not added.
- With no template (`use_prompt=False`, or a prompt that is empty or only
  spaces), the prompt is those text inputs alone, in the order of the ports,
  separated by commas: inputs `"a fox"` and `"a hill"` give `"a fox, a
  hill"`. Each text is taken without the spaces around it, and an empty one
  is left out. The order of the ports is the order of the prompt, so an
  editor that reorders the ports of such an agent changes its prompt. An
  agent with no template and no text input outside the negative prompt
  would give the model no prompt at any firing, and is refused, unless it
  gives the model a file (whether the model does without a text is then its
  engine's to say, before the run); a negative prompt is not a prompt.

An agent fireable without input (`fireable_without_input`) can fire with no
token on a text input. Each placeholder of that input is then the empty
string, and the text around it stays: `"{in.Subject}, watercolor"` gives
`", watercolor"`. No separator is tidied away; the model gets what the
template says, and a placeholder never reaches it as text. With no template,
such a firing gives the model the empty prompt.

### The options

The options are one dictionary, `options=`, checked when the class is made:

| key | type | transports | meaning |
| --- | --- | --- | --- |
| `size` | `"WIDTHxHEIGHT"` | both, image and video | the size of the image or of the frames; the model's or the server's default if absent |
| `seed` | int | both | the base seed (see Seeds); default 0; on `http-media` the option is refused where the dialect sends no seed (OpenAI), whose firings still derive and record one |
| `steps` | int | both | denoising steps; on `http-media`, where the dialect takes it (not OpenAI) |
| `guidance` | float | both | classifier-free guidance scale; on `http-media`, where the dialect takes it |
| `negative_prompt` | str (template) | both | what the model should avoid; on `http-media`, where the dialect takes it |
| `roles` | `{port: role}` | both, image and video | what each image input is (see Inputs) |
| `frames` | int | `local`, video | the number of frames; a pipeline may make another count, and the run says the count written beside the count asked, with the rule where one holds for every count: CogVideoX gives back 1, 8, 9, 16, 17, ... (a multiple of 8, or one more) as asked, and changes any other (5 gives 8, 10 gives 9, 13 gives 16; see Video); the model's default if absent (49 for CogVideoX-2b) |
| `fps` | int | `local`, video | frames per second of the file written, and the pipeline's `frame_rate` where its call takes one (LTX); without it, the call's `frame_rate` default (LTX's 25), else the rate diffusers' own example of the family writes (CogVideoX 8, Wan 16, Sana Video 16, Kandinsky 5 24, Motif 24; see Video), else 8, which the run line names as wfpy's default. A `.gif` holds a frame's time in hundredths of a second, truncated (`export_to_gif` writes `1000 // fps` ms): 8 fps is 12 hundredths, 8.33 in the file, 30 is 33.3, 60 is 100, and above 100 is refused; the run says the file's rate when it is not the one asked |
| `vae_tiling` | bool, default true | `local`, video | whether the VAE decodes the frames in tiles; on unless the agent turns it off, since CogVideoX-2b's decode at its defaults does not fit a GPU of 32 GB untiled (see Video). For a video agent the model table's `vae_tiling = false` has no effect: the call's own default is on |
| `seconds` | float, more than 0 | `local`, audio | the length of a sound, given to the call's argument of a length in seconds (`_SECONDS_ARGUMENTS`: `audio_end_in_s`, `audio_length_in_s`, `audio_duration_s`, `audio_duration`, `duration`); the pipeline's default if absent (Stable Audio Open's longest, 47.55 s), at most 600 s (`SOUND_MAX_SECONDS`, the option's `high`: a class past it is refused where it is made), a length past the model's longest, read from its configs (`longest_sound`), refused before the run (see Sound). The fake engine writes a mono 16-bit WAV at 16 kHz, 2 s where absent, at most 600 s |
| `strength` | float, 0 to 1 | `local`, image and video | how far an image-to-image result goes from its reference |
| `revision`, `variant` | str | `local` | the revision and the weight variant of a hub id named in `model=` |
| `sampler` | str, a name of wfpy's table | `local`, image | the scheduler of one call (see Engines): `euler`, `euler-a`, `heun`, `dpm++-2m`, `dpm++-2m-karras`, `dpm++-2m-sde`, `dpm++-2m-sde-karras`, `unipc`, `ddim`, `lcm`; the model's own if absent |
| `shift` | float, more than 0 | `local` | the shift of a flow-matching model's noise schedule for this agent's calls: its scheduler made again from its own config with the shift under the key its class reads (`SHIFTS`: `shift` for `FlowMatchEulerDiscreteScheduler`, `flow_shift` for `UniPCMultistepScheduler` and `DPMSolverMultistepScheduler` with `use_flow_sigmas`, Wan's and Sana's), and put back after the call. Refused (`bad-options`, the model kept) by any other scheduler, by one with `use_dynamic_shifting` (FLUX's: it shifts by the picture's size), and by UniPC or DPM-Solver with a flag their `set_timesteps` reads before `use_flow_sigmas` (`use_karras_sigmas`, `use_exponential_sigmas`, `use_beta_sigmas`, DPM-Solver's `use_lu_lambdas`: `SHIFT_BEFORE`, held by the drift check), each of which then reads no `flow_shift`; beside a `sampler` the shift is checked first, so neither is dropped; the model's own if absent. A card's "flow shift" (Wan's 5.0 at 720p, 3.0 at 480p) is this option; `inspect` says whether a model takes it (`options.shift`) |
| `loras` | `{name: weight}`, each weight from -4 to 4 | `local`, image | the LoRA adapters of this agent's calls, each at its weight: a name is a `[loras.*]` table, a folder or `.safetensors` file, or a hub id (see LoRAs) |
| `quality`, `background`, `moderation`, `output_compression` | str or int | `http-media` | the OpenAI fields of the same names, sent where the dialect's route takes them |
| `api` | str | `http-media` | the server's dialect: `openai` (the default), `localai`, `vllm-omni`, `sd-server`, `sglang` (see The image request) |
| `extra` | dict | both | on `http-media`, fields sent unchanged, at the top level of the request, none of the fields the transport writes (`OWNED_FIELDS`) nor, when `api` is named, the dialect's field of an option; on `local`, arguments given to the pipeline's call as written (see Engines) |

- **A key the transport does not take is refused**, with the list of keys it
  does take. A value of the wrong type is refused, and so is a number that is
  not finite (`nan`, `inf`).
- **A size is at most 8192 on each side** (`MAX_SIDE`): eight times the 1024
  of the largest image of the models named here, so that a mistyped size
  (`"10240x1024"`) is refused when the class is made, not when it asks a
  model for more memory than a device has.
- **A key the server does not take is an error, never dropped.** If the
  transport takes the key and the server does not (`steps` on OpenAI's Images
  API), the error comes when the class is made if the dialect is named in the
  decorator, or else at the first firing. Either way it is never dropped
  silently.

The output format is not an option: it is the extension of the output port.

Machine settings are not options either. Which interpreter runs the model, on
which device, at which precision and with which cache all change from machine
to machine, so they belong in `connectors.toml` (see Configuration). A
workflow file says what it makes; the machine's file says where it is made.

**Built as one dictionary**, as recommended; the maintainer may still choose
named arguments before the release. The schema is one table,
`_generation_runtime.OPTIONS`, from which the checks read each key's type,
range, transports and kind. The reasons for the choice:

- **The dictionary.** `@agent` takes 63 keyword arguments today: 33 fields and
  their camelCase spellings (`core.agent`). Ten generation arguments with their
  spellings would add twenty more, each meaningless on five of the seven
  transports. A dictionary checked per transport refuses an unknown key when
  the class is made, which is all a named argument would give. Its cost is in
  the IDE: a dictionary is shown as one field unless the IDE draws its keys,
  which it can do from the schema the sidecar gives (see The IDE).
- **Named arguments** (`steps=25, size="1024x1024"`) read more plainly in a
  signature and in a completion list. Their cost is the twenty new arguments
  and a rule in the decorator for each.

### Inputs

- **Text inputs** fill the template (see above).
- **Image inputs** are `File` ports whose extension is an image's (`.png`,
  `.jpg`, `.jpeg`, `.webp`), or that `options["roles"]` names. The file reaches
  the transport by its path (decision 5). A generation agent never reads it as
  text.
- **On `local` the host opens the file the token names.** The staging copies
  a file input under the run's `work/agent-inputs/` for the ACP and CLI
  transports only, so a generation agent gets no copy. A file on an image
  input that is not an image fails the firing with `bad-input`, which names
  the role and the path. A text file there is one: the staging gives its path
  beside its content, and the content is not read.
- **An image is read as it is shown.** Its EXIF orientation is applied
  first (`PIL.ImageOps.exif_transpose`): a camera stores a portrait as a
  landscape with an orientation, and a plain read gave the model the
  landscape. A 16-bit greyscale image (Pillow's `I;16` modes, and mode `I`
  with every value from 0 to 65,535, which some versions of Pillow open a
  16-bit PNG in) is scaled from 0..65,535 to 8 bits before it is made RGB,
  or a mask L: Pillow's conversion clips such a value to 255, which made a
  16-bit reference white: on Vega, image to image from a grey gradient of 0
  to 65,535 made an image of mean grey 254.1 of 255, and makes one of 127.3
  with the scaling. An image wfpy cannot know the white of is refused with
  `bad-input`, which names its mode and asks for an 8-bit or 16-bit
  greyscale image or an RGB one: mode `I` with a value outside 0..65,535,
  and mode `F` (floating point, white at 1.0 in one file and at 255 in
  another). Read as they were, a float image of 0 to 1 came out black, and
  one of 32-bit integers up to 100,000 all 0.
- **A single image input needs no role.** It is the reference image of an
  image-to-image generation, or the first frame of a video.
- **Two or more image inputs each need a role**, given in `options["roles"]`:

| role | local | http-media |
| --- | --- | --- |
| `reference` | image to image (`AutoPipelineForImage2Image.from_pipe` on the loaded pipeline); the first frame of an image-to-video model | the image of an edit request (`/images/edits`), in the field the dialect reads |
| `mask` | inpainting (`AutoPipelineForInpainting.from_pipe`); needs a `reference` | the mask of an edit request, where the dialect's edits take one (OpenAI, LocalAI, sd-server); refused on the others |
| `control` | a ControlNet's control image; needs a ControlNet in the options | refused |

The `control` role is part of the surface so that its name is fixed now. Its
ControlNet weights are not in 1.5.0 (see What 1.5.0 does not do), so the role
is refused when the class is made. `options["strength"]` needs a `reference`.

**A video or a sound** is an input of a `local` agent too, whatever the agent
makes: a `File` input with a video's extension (`.mp4`, `.gif`) has the role
`video`, one with a sound's the role `sound`, and `options["roles"]` gives
either to a port of another extension. One of each at most. They reach the
engine by their path, as an image does. Which inputs a model takes is its
engine's to say (docs/proposals/engines.md): the diffusers engine takes no
video and no sound.

**What only the engine knows is refused before the run, not at the class**: an
input the engine does not take, or a text it needs, a sampler's name, a name of
`extra` the engine sets itself, an output's extension it does not write. `wfpy
run` refuses to start, and `wfpy models needed` says each with what to do; an
edit that makes one is written.

A `File` input with none of these extensions and without a role is a text input.
Whether its file is binary is known only when it fires: a binary file there
fails the firing with a `ValueError` that names the port and the media type.
For an image, the message names the extensions of an image input (`.png`,
`.jpg`, `.jpeg`, `.webp`), and the port's own when it has another one, or a
role. An
image input that has no file when it fires says why: its path does not exist,
is a directory, or cannot be read (with the system's reason).

### Outputs

Each output port is a `File` port with an image extension (`.png`, `.jpg`,
`.jpeg`, `.webp`), a video extension (`.mp4`, `.gif`) or an audio extension
(`.wav`, `.flac`, `.mp3`, `.ogg`). A sound's item of the reply says
`seconds`, `sampleRate`, `channels`, `samples` and `format` in place of
`width` and `height`, and the run's line its length, rate and channels
(`generated Sound: 1.5 s, 16000 Hz, mono, seed ...`). One firing puts one
token on each port, as every firing in wfpy does
(`tests/test_shipped_skill_claims.py`,
`test_one_firing_is_one_token_so_a_count_of_produces_is_one`).

- Two images per firing are two ports, each with its own seed.
- Four images from one prompt are four firings, or four ports.

The step chooses where each file is written. The path is under the folder
where `_step_agent` writes an agent's files today (`<run>/work`, or the nested
workflow's own folder):

```
generated/{actor}__{port}__{fire_count}__a{attempt}{ext}
```

The step passes the folder to the transport (`_wf_out_dir`), which names
the files, writes them and returns their paths. `_materialize_agent_file_outputs` then copies each file to
`{actor}__{port}__{fire_count}{ext}`, as it does for any agent.

The copy is kept rather than having the transport write the final path,
because `shutil.copy2` raises `SameFileError` when a file is copied onto
itself. The files under `generated/` also stay, so every attempt that ended
well is kept under its attempt's name (`__a{attempt}`), the ones a
validator refused included, also when a later attempt is interrupted. The
file delivered is the last attempt's. The cost is one copy per output.

### Seeds

A firing's seed is derived, never drawn at random:

```
seed = first 4 bytes of SHA-256(JSON [base, instance path, fire count, attempt, port])
       as a big-endian integer, masked to 31 bits
```

- **base** is `options["seed"]`, 0 by default.
- **instance path** is the actor's path through the nested workflows it is in,
  as the journal names it (`_journal_runtime.actor_path`: `child/leaf`). The
  prototype used the local actor name (the payload's `instance`). Two
  instances of one nested workflow share that name, so both drew the same
  image. The path differs between them.
- **fire count** is the actor's `fire_count` when it fires. It counts from 0,
  is kept by the checkpoint and the journal, and is not reset between firings
  of a nested workflow, whose sub-plan lives for the whole run
  (`_step_workflow`). This existing count is the seeds' only state: nothing is
  added to `_checkpoint_runtime.actor_state`, and a resume and a replay at a
  step give the first run's seeds (tested).
- **attempt** is 0, then 1, 2 and so on for each new generation after a failed
  validator.
- **port** is the output port's name.

The same graph therefore gives the same seeds in every run, and each firing
and each attempt gets its own seed. Thirty-one bits fit a signed 32-bit
integer, which every server we read accepts. The step passes the instance
path, the fire count and the attempt to the transport as private keys of the
options it already gives `_invoke_agent`. The keys are `_wf_instance_path`,
`_wf_fire_count` and `_wf_attempt`, beside `_wf_env` and `_wf_event_publish`
(`runner._step_agent`), together with `_wf_out_dir`, the folder chosen above,
and `_wf_input_ports`, which tells text inputs from image inputs.

**A seed is handed to the library as it is.** wfpy gives the pipeline the
same seed and the same request every time; whether they give the same bytes
is PyTorch's, the pipeline's and the hardware's, and wfpy promises it
nowhere. PyTorch's note on reproducibility promises nothing without
`torch.use_deterministic_algorithms(True)`, and some of its kernels
(`index_add_` and `scatter_add_` on CUDA among them) may add in another order
at each call. What was measured is one machine: two Quadro GV100s, CUDA 12.6,
PyTorch 2.14.1, diffusers 0.43. The second study (section
4.4) measured two processes whose images, with one seed and one setting,
differed in 85 to 92 per cent of their pixels, by 1.5 to 2.2 levels out of 255
on average, and `torch.use_deterministic_algorithms(True)` did not make them
equal; 1.5.0's review found the same with SDXL through the host (five files of
six, two to three tenths of a level apart on average, up to 95), and found its
cause in the card, not in the arithmetic. This machine's two GV100s run with
ECC off, and on one of them, a card with a memory fault, of 28 GB written
with known bytes (four patterns written by a kernel, and random bytes from
the host) and read back, 128 bytes read zero at the same offsets in every
process: two places of 64 bytes, each
scattered over about 17 KB in two byte lanes (offsets ending in 3 and b) that
repeat. Each load
of SDXL's UNet placed one of its tensors there (64 of its values zero, another
tensor each time, the file's values on the CPU before the move), and a
generation's activations could land there too. With those two places held
back (the probe allocates them first and keeps them), SDXL gave the same file
in three hosts and in every call of each, and Vega with VegaRT the same in two
hosts, three calls each, also beside SDXL. On the other card, a Quadro
GV100 with ECC off whose memory probe is clean (the same test of 28 GB found
no byte that differs), the seed check with nothing held back gave one file of
six (three hosts and three calls in one, SDXL, sha256 `8be55e6876ff3675`),
the file the faulty card gives with the guard. Alone, on its own inputs, the
second text encoder was the same bits in 30 calls of each of three processes,
under 100 MB of free memory and beside GEMMs on another stream; so were a
convolution of the UNet under four states of the allocator and a GEMM in 50
calls. Nothing was measured on `mps` (round 7 of the Mac's checks asks
it: three processes, three calls in one, a release and a load again in the
same process, and beside another model), on the CPU (where `threads` changes the order of the sums), with other
pipelines, an offloaded model, `max_concurrent` above 1, video, or other
drivers. What wfpy holds to is the seed and the request; a card whose memory
loses bits (ECC off, or a fault ECC cannot correct) loses the same bytes, and
the journal's file is the one copy of a firing's output that wfpy keeps (see
The journal, the checkpoint and replay).
`python engines/diffusers/tests/manual/check_real_model.py ... --only seed` makes one seed three
times in three hosts and three times in one, and compares the files: it
shows the symptom of such a card.

On `http-media`, a server that takes no seed (OpenAI's Images API) receives
none, and `options["seed"]` is refused there. The seed is still derived and
recorded, with `seedsSent: false`, so the debug meta has the same shape on
both transports, and the finish line says "seed not sent (api='openai'
takes none)".

### A failed validator

When an LLM agent's output fails a validator, the agent is sent a repair
prompt (`_step_agent`, the validator loop; on the non-ACP transports the repair
prompt replaces the payload). A model cannot read a repair prompt, and the
payload would be lost.

A generation agent instead calls the transport again with the same payload and
the next attempt number, which gives the next seed. It then validates the new
file. The number of attempts is the existing rule:
`_agent_validation_runtime._max_validator_attempts`, the largest
`max_repair_attempts` of the agent's validators, plus one.

After the last attempt, the last file is delivered with the warning every
agent gives today ("delivering best-effort output", `runner.py:2291`).

A reply that does not parse is a fault of the transport, which builds the
reply itself. The step reads it with `_generation_runtime.parse_reply`, which
needs a file for every output port, and raises otherwise. It does not take the
plain-text fallback (`_single_output_plain_text_fallback_allowed`, which
`_parse_agent_outputs` itself takes for a single `File` output), which would
write the reply's text into a `.png`.

### What is skipped

A generation firing goes through `_step_agent`, but does none of the
following:

- it sends no runtime instruction (`_build_agent_runtime_instruction` is not
  called);
- it keeps no history: the transport returns no messages and `stateful` is
  `False`, so nothing goes into the checkpoint's `chatHistory`;
- it calls no tools or MCP servers, loads no skill, and does not ask the user
  (all refused);
- it does not patch the shared context: the reply has no patch, so
  `_extract_agent_context_patch` returns `None`;
- it sends no repair prompt, for a parse failure or for a validator (above).

It still builds the context view and the payload. Neither takes a measurable
time compared with a generation.

### What is recorded

- **The debug meta** of the 4-tuple carries:
  - the transport, and the engine or the server;
  - the model as resolved: id and revision, or the server's model name;
  - the host: interpreter and device;
  - the rendered prompt and negative prompt;
  - the seed of each port, and the attempt;
  - the options in force;
  - the times: `loadMs`, `waitMs`, `inferenceMs`;
  - for `http-media` only: the endpoint (without its key), the provider,
    the table, the dialect, the key's variable (`keyFrom`, never the key),
    the route, the requests and URL fetches of the firing (`requests`,
    `fetches`), whether the seeds were sent (`seedsSent`), the server's
    usage (`serverUsage`) and each `revised_prompt` (`revisedPrompts`).

  It is written under `agent-debug/` with `--agent-debug`, as for every agent.
- **The file.** A PNG written by the local transport carries a `parameters`
  text chunk with the same facts as JSON, which is the convention other image
  tools follow. Other formats carry nothing in 1.5.0. The `http-media`
  transport never changes the bytes a server returns. A provider's file may
  carry a signed provenance mark, and re-encoding the file or adding a chunk
  can break it.
- **The start and finish lines** (see The start line and the logs).

### The 4-tuple and the agent step

`_invoke_agent` returns what it returns today:
`(json.dumps({"outputs": {port: path}}), [], error, debug_meta)`. The changes
to the step are few; the prototype counted them:

- in `_invoke_agent`: one early return per generation transport, beside the
  mock's;
- in `_normalize_agent_transport` (`_agent_cli_runtime.py`): the two
  transports and their aliases (`local`; `http-media`);
- in `_step_agent`:
  - the private options above;
  - no tool registry and no MCP discovery for a generation firing;
  - a branch in the parse loop: raise, with no repair and no fallback;
  - a branch in the validator loop: fire again with the next attempt;
  - where an agent's files go, now one helper (`_agent_files_dir`) for the
    first attempt and the later ones;
- in `_agent_cli_runtime._agent_start_summary`: the start line;
- in `core.agent`: the checks of the class, and `stateful=False`;
- in `runner.run`: the start and the end of a run, which the model hosts count
  (see Lifecycle).

### What a user writes

```python
from wfpy import File, Port, agent, connect, workflow


@agent(prompt="Write one sentence describing a picture of the subject.",
       transport="acp")
class Describe:
    class Ports:
        Subject = Port[str](direction="in")
        Prompt = Port[str](direction="out")


@agent(prompt="{in.Prompt}, watercolor illustration", transport="local",
       model="vega", options={"size": "1024x1024", "steps": 25, "seed": 1})
class Illustrate:
    class Ports:
        Prompt = Port[str](direction="in")
        Image = Port[File](direction="out", ext=".png")


@agent(prompt="the same scene at dusk", transport="local", model="vega",
       options={"steps": 25, "strength": 0.5})
class Restyle:
    class Ports:
        Reference = Port[File](direction="in", ext=".png")
        Image = Port[File](direction="out", ext=".png")


@workflow(inputs={"Subject": str}, outputs={"Day": File, "Dusk": File})
def illustrated(Subject):
    d, i, r = Describe(), Illustrate(), Restyle()
    connect("Subject", d.Subject)
    connect(d.Prompt, i.Prompt)
    connect(i.Image, r.Reference)
    connect(i.Image, "Day")
    connect(r.Image, "Dusk")
```

The two image agents share one loaded model. The first image waits for the
model to load; the second does not.

## The local transport

`transport="local"` loads a model from Hugging Face with diffusers and keeps it
for the run, in a process of its own.

### The model host

**A model host is a Python process that wfpy starts and owns.** It holds the
loaded models, generates on request and writes the files. It ends when wfpy
tells it to, or when wfpy's end of its pipes closes. Three facts, measured or
read, put the model in a host rather than in the wfpy process:

1. **The Python lock.** A wfpy run is a thread pool: every task's action,
   every agent's payload and reply, and the scheduler all run as threads of one
   process. The second study (section 4.3) measured one 10-step image:

   | setting | time |
   | --- | --- |
   | alone | 1.99 s |
   | with one pure-Python busy loop in another thread of the same process | 145.26 s |
   | with the same loop in another process | 2.00 s |

   Through the prototype, an illustrator's first firing took 13.1 s in a run
   alone, and 41.7 s beside a `@task` that computed for 30 s.
2. **Python and PyTorch versions.**
   - diffusers 0.43.0, transformers 5.27.1 and torch 2.16.0 each require
     Python 3.11 or newer (https://pypi.org/pypi/diffusers/json and the
     others, read 2026-12-18). diffusers 0.41.0 was the last release to accept
     Python 3.10. wfpy supports 3.10.
   - The PyTorch build depends on the GPU. "PyTorch 2.14 is the last release
     with a prebuilt wheel" for Maxwell, Pascal and Volta GPUs
     (https://dev-discuss.pytorch.org/t/notice-cuda-12-6-wheels-will-no-longer-be-published-from-pytorch-2-15-drops-maxwell-pascal-volta/3432,
     read 2026-12-18).
   - The environment rebuilt for this proposal on a Quadro GV100 runs
     `torch 2.14.1+cu126`, whose `torch.cuda.get_arch_list()` includes `sm_70`.
     A default `pip install torch` would install a build that does not.
3. **Failure.** A CUDA out-of-memory error, a driver fault or a crash in a
   native extension ends the process it happens in. In a host, it fails one
   firing. In the wfpy process, it ends the run, possibly before the
   checkpoint is written.

**The host is a file of wfpy, run by its path.** `src/wfpy/_model_host.py`
imports only the standard library. The code of diffusers is an engine's, as
anybody's is (the package `wfpy-diffusers`, `engines/diffusers`): the file loads it by its path in the
processes that need it, and it imports what it needs (torch, diffusers, Pillow)
when it is first used. wfpy starts the host as

```
<python> -I <path of wfpy/_model_host.py>
```

and not as `python -m wfpy.model_host`, for two reasons:

- The host's interpreter is usually another environment, in which wfpy is not
  installed.
- The file that runs is always the one from the wfpy that runs the workflow, so
  both ends of the protocol are the same version.

`-I` keeps the working directory, the user's site directory and the `PYTHON*`
variables out of the host's imports. The file is limited to Python 3.10
syntax, since the `fake` engine runs on wfpy's own interpreter. It holds no
engine. Every engine is a folder of two files, which the model's process loads by
its path (docs/proposals/engines.md), wfpy's own included, the `fake` one
(`src/wfpy/engines/fake`). All of them are read from their source, and a host
writes no file into wfpy's folder nor into an engine's.

A host that is shut in (a container, `bwrap`) has to see wfpy's whole folder, not
the host file alone, and the folder of the engine. wfpy says the folder of an
engine from the one that holds wfpy where the engine is inside it, as two packages
of one `site-packages` are, so that a host that is shown both at another path finds
it. An engine installed elsewhere, as by `pip install -e`, has to be at the same
path in there. A file that the host does not find, cannot read or cannot load is
said with its path and what to do.

**Which interpreter runs a host** is chosen in this order:

1. the `python` key of its `[hosts.<name>]` table;
2. the variable `WFPY_MODEL_PYTHON`;
3. wfpy's own interpreter (`sys.executable`).

The host reports its Python version when it starts. What an engine needs of a
Python is in its data file, and wfpy looks for it in the model's process before
the engine's code is loaded. What is missing is said there, in one sentence for
every engine:

```
the engine 'diffusers' needs torch, diffusers, which the model host 'default' does not have.
  If another Python has them, name that one in [hosts.default] python =
  First, torch: PyTorch, the build for your card: https://pytorch.org
  Then install the other, and what only some models need: /home/me/flow/.venv/bin/python -m pip install 'diffusers>=0.43' 'peft>=0.22'
```

```
the engine 'diffusers' needs Python 3.11 or newer, and the model host 'default' runs Python 3.10
(/usr/bin/python3.10). Name one that has torch, diffusers>=0.43 in [hosts.default] python =
```

The command brings what the `local` extra has and the host lacks: a LoRA, a T5
tokenizer or Wan's prompts then need no second one. Its versions are those of
the engine's data file, which `tests/test_dependency_docs.py` holds to the extra.

A package that is installed and fails to import is said as such, with its error.

On CUDA, the engine compares the device's compute capability with
`torch.cuda.get_arch_list()`. It refuses a build that has no kernels for the
device, and names both, with the device's name and the interpreter to change
(`[hosts.<name>] python =`). A binary for `sm_XY` runs on a device of major X
and a minor of Y or more, and PTX for `compute_XY` on any device of XY or
more. Without that check, the first operator fails with a message about
kernel images that names neither. It also refuses a device the build does not
see: `cuda` where `torch.cuda.is_available()` is false, a `cuda:N` past
`torch.cuda.device_count()` (which `CUDA_VISIBLE_DEVICES` renumbers), and
`mps` where the build has none.

### Each model in a process of its own

**The host is a supervisor, and each model runs in a process of its own.**
The host keeps what is the host's: the protocol with wfpy, the pool of
models, the room and the order in which loads get it, the cancels, and the
downloads. It imports no engine. Each model key gets a process of its own, a
worker, which the host starts as

```
<python> -I <path of wfpy/_model_host.py> --worker <engine> <host pid>
```

with the host's interpreter, and which imports the engine's libraries, loads
the model, generates and writes the files. Two agents that name one key share
its worker and its model, as they shared the model before.

**Why a process a model.** A model is a node of the graph, and nodes share
nothing but the tokens on their queues. Three faults, each found in a review
of a host that held every model in one process, came from state that a
library keeps for the whole process:

- diffusers builds a model's modules with `nn.Module.register_parameter`
  replaced for the whole process (accelerate's `init_empty_weights`). Two
  models built at once in one process fail with `NotImplementedError: Cannot
  copy out of meta tensor`.
- A build sets torch's default dtype to the model's for the whole process. A
  generation of another model that runs meanwhile reads it: Vega with the
  VegaRT LoRA on the `lcm` sampler made grey pictures, with no error, while
  the host loaded Stable Diffusion XL beside it (LCM's scalings overflow in
  float16).
- A pipeline that raised can leave its process's state changed (SDXL's VAE
  left in float32), and the device's peak a generation reports is its
  process's, which a load beside it raised.

A lock around every build, with a turn that keeps generations out of a build,
stops the first two, at the cost of loads and generations that wait for each
other (the first answer to the review was such a turn), and leaves the third. With a process
a model, two models build at the same time, a generation runs beside another
model's build, and a generation's peak is its own model's.

**Where a worker runs.** The host starts every worker from one thread that
lives as long as the host (`_Spawner`), as the host's child and in the host's
process group: never in a session or a group of its own, never by a double
fork. Every kill of the host's group (see When the host dies, and the stop at
once of Lifecycle) therefore ends its workers, and under `wfpy run` they are
wfpy's descendants. On Linux a worker asks the kernel to kill it when the
thread that started it ends (`prctl(PR_SET_PDEATHSIG, SIGKILL)`), which is
the host's end, so that a host killed outright leaves no worker even inside a
library's call. Everywhere, a worker also ends at the end of its stdin and by
its watch of the host's pid, once a second. A worker writes protocol lines
to the host on its stdout, its descriptor 1 pointed at stderr before any
library is imported, as the host does.

**A worker's life.**

- It starts at the first load of its model, or at the run's estimate, which
  reads each model's files in its model's worker (below).
- A release drops the model inside its worker: the engine's release and
  PyTorch's cache given back, as the host did before. The worker then stays,
  empty and warm: its libraries imported, its CUDA context kept. It says
  what PyTorch in it still holds of the device (`memoryNow`), and the pool
  counts what it holds, its context and that figure, as its room. The next
  load of the model runs in it, and costs what a load again cost before.
- An empty worker is ended only when a load needs the room it holds. **A
  load that needs room ends empty workers first, the least recently used
  first, and only then releases idle models, the least recently used
  first.** An empty worker serves no firing, and comes back at the cost of a
  start; an idle model comes back at the cost of a load. The load's reply
  names each worker so ended (`endedEmpty`), and the run says it in one line:

  ```
  [wfpy][agent] paint: ended the process of image-flow, which held no model,
  to make room for image-base (368 MB of the device: its CUDA context and
  what PyTorch kept in it; idle 12.4 s)
  ```

  It is one more kind of holder in `make_room`, served in the same order as
  the loads that wait for room (first come, first served), so the ping-pong
  of two models that do not fit together stays away.
- The host's end ends every worker: their stdin closed, so that a worker
  that holds a model releases it, then each killed past the time left of
  `WORKER_END_AT_EXIT_S` (8 s, within the ten seconds wfpy gives a closing
  host). A host whose parent or wfpy is gone kills them at once.
- The host kills a worker where nothing else stops it: a load cancelled
  inside the library's build, which offers no point at which to stop (after
  `LOAD_CANCEL_KILL_S`, 1 s, or half of `cancel_grace_s` when shorter); a
  generation that does not stop at its cancel (at half of `cancel_grace_s`,
  which wfpy gives the host in `hello` as `cancelGraceS`, so that the host
  answers within the grace and wfpy keeps it); and a pipeline that raised
  (see Engines), whose process is not trusted again. The model then leaves
  the pool, and its next firing loads it in a new worker.
- A worker that dies by itself (an out-of-memory error that kills the
  process, a driver fault, a signal from outside) is answered: its request
  fails with the worker's pid and how it ended, its model leaves the pool,
  and a generation that waited for the model is answered `released`, so
  that wfpy loads it again and sends it again. The host and its other
  models go on.
- The host watches a worker's death while it works for it. A load's room
  and its download are what a worker asks of the host (`ask`), and the host
  answers on the thread that reads the worker's replies: the worker's end
  would be read only once the answer was written. So the wait for room
  looks at the asker at each of its looks, and before it ends or releases
  anything for it, and the download's poll looks at it too: a worker that
  dies there has its load answered at once with its death, nothing is
  released for it once the room comes, and its download is ended by the
  download's own end, its partial files removed. Without it, a load whose
  process died while it waited for room was answered only when room came,
  and an idle model was released for it; a worker killed in its download
  had the download run to its end (in the review, the reply came 44.9 s
  after the kill).
- No model enters the pool for a worker that has ended: a worker that dies
  between its load's reply and the pool's entry has its load answered with
  its death (the entry is made under the host's guard only while the
  worker's end is not seen, and the end is seen before the end's own look
  at the pool takes the guard). Without it, the pool kept a dead model for
  the host's life, every later generation of it failed, and a load of it
  answered at once.
- No call from the host to a worker waits without a bound. A request's own
  calls (a load, a generation, a pull, a LoRA's fetch, a load's start) are
  bounded by wfpy's limits through the request's cancel, past which the
  worker is killed (`kill_after_cancel`). The host's own calls have bounds
  of their own, each message naming its bound. Past it the worker is
  killed as one that died, but for the two calls that run beside a model's
  work, which leave the worker as it is:

  | call | bound | past it | why that long |
  | --- | --- | --- | --- |
  | `release` | `WORKER_RELEASE_S`, 10 s | the worker killed | a pipeline's references dropped, a collection and PyTorch's cache given back; the time a worker ended for room gets to release its model and exit (`WORKER_END_S`). The review measured 0.57 to 0.85 s on the GV100 |
  | `lorasMissing` | `WORKER_LOOK_S`, 10 s | the load that asked fails; the worker, whose model may be generating for another firing, stays | the engine's look for each LoRA that has no file yet, and for the others whether the file is still there: calls to the file system |
  | `estimate` and its `setup` | `WORKER_START_S`, 300 s each | the worker killed | an interpreter that imports PyTorch and diffusers: 4.6 to 5.1 s warm on the GV100, many times that from a cold disk; the reading of a model's index and of the headers of its weights is short beside it, and nothing is loaded |
  | an estimate's `device` with `create` | `WORKER_CONTEXT_S`, 60 s | the estimate goes without the device's figures; the worker stays, marked as one that has not answered (below) | a CUDA context made |

  A release past its bound frees its model's memory by the kill, and its
  `memoryNow` says so: "its process (pid N) did not answer its release
  within 10 s (WORKER_RELEASE_S), and was killed: what it held is free".
- A reading of the device (`device`) has a bound too, `_DEVICE_READ_S`, 5
  s, past which the worker is left as it is: a worker answers it on a
  thread of its own with a few calls into PyTorch, and one deep in a
  library's call that holds Python's lock can be slow to answer (the review
  measured at most 634 ms from a worker generating on the GV100). A worker
  left out is not counted, neither what it holds as room nor its memory as
  free, which can only make the room smaller; it is not asked again until
  it has sent something, so a stopped worker costs a load one bound, once.
  The load's reply names it (`leftOut`: `name`, `pid`, `boundS`), and the
  run says it in one line:

  ```
  [wfpy][agent] paint: the process of image-flow (pid 4242) did not say what
  it holds of the device within 5.0 s: the room for image-base was read
  without it, which only makes the room smaller
  ```

  Without it, a stopped idle worker cost a load of another model 20 s in the
  review (two readings of 10 s), all counted as that load's `loadMs`, with
  nothing said.

**The room counts each process's CUDA context.** On CUDA each worker holds a
context of its own beside its model's weights. A worker makes it after its
room is made when another worker of the host already holds one, the room
counting the largest context measured; in a host that holds nothing on the
device, the first worker makes its context first, since nothing could be
released for it. The context is measured after a first small operation on
the device, which loads the kernels every context holds once it has run
anything: 308 MiB at the context's making, 368 MiB after a first operation,
on the GV100. The figure comes from NVML, the process's own memory on the
device less what PyTorch reserved (`contextFrom` `nvml`); it is measured
again after each load and generation and the largest kept. Where NVML gives
nothing, it is `WFPY_MODEL_HOST_CONTEXT_MB` (`setting`) or assumed at 400 MB
(`assumed`). The room without `memory_mb` is the device's free memory, plus
what PyTorch in each worker holds, plus each worker's context, less
`headroom_mb`. What PyTorch holds includes its cache, which a generation
leaves (SDXL's process held 12,842 MB after a generation at 1024 by 1024,
6,616 of them weights, its generation's figure 3,243): in one process a
load could use that cache, but another process cannot. The host therefore
has each worker give its cache back (`device` with `trim`) when it first
reads the room for a load, when the pool changes while the load waits (a
model loaded, released or done with, a worker ended), and in a last
reading before it lets a load go on a reading made without it, so that what
it counts as room is room when the load allocates. A generation running in
that worker meanwhile loses nothing it holds, only the blocks it had freed.
Each worker gives its cache back and reads the device's free memory in
turn, and the room takes the last reading, the one made once every worker
asked before it had given its cache back: an earlier reading counts a
later worker's cache as used. Taking the
lowest reading, as the host did before, read 896 MB free on the stand-ins
where 1,396 MB were, and released a model for nothing.
The readings of a wait, five a second, give nothing back: when every
reading did, a 40-step generation of a model a load waited behind gave its
cache back 21 times, and a real SDXL generation ran 7 % slower (both
measured in the review).

**The estimate.** The run's `estimate` reads each model's files in its
model's worker, two workers starting at once at most (`ESTIMATE_AT_ONCE`),
and only the first that finds no context on the device makes one to read the
device's figures. An estimate's worker is its model's: it stays, warm, for
the model's first load.

**The downloads stay the host's.** A worker that needs a model or a LoRA
that is not in the cache asks the host, and the download runs in a process
of the host's (see Downloads), whose partial files only the host removes. A
worker never downloads.

**Between the host and a worker.** The host writes JSON requests to a
worker's stdin, one a line, and reads its replies and events; neither is
seen by wfpy. A worker runs each request on a thread of its own, so that it
reads a `cancel` while a generation runs.

| request (host to worker) | what the worker does | reply |
| --- | --- | --- |
| `{"op": "setup", "host": ..., "device": ..., "threads": ..., "memoryMb": ..., "headroomMb": ..., "maxConcurrent": ...}` | records the host's settings and imports its engine's libraries | `pid` |
| `{"op": "load", "request": <load request>, "besides": [...]}` | loads the model, asking the host for its room (`ask` `room`) and for a download (`ask` `download`); `besides` lists the host's other models, for messages | the load's reply, and `figures` (weights, call, context, the process's reserved memory) |
| `{"op": "generate", "request": <generate request>, "othersMb": ..., "besides": [...]}` | generates, asking the host for the room of a LoRA it loads (`ask` `room`, `lora`); `othersMb` is what the host's other workers hold, for the budget's line | the generation's reply, and `figures` |
| `{"op": "release"}` | drops the model, gives PyTorch's cache back, and stays | `memoryNow`, `figures` |
| `{"op": "estimate", "request": <load request>}` | reads the model's files, without loading | the model's figures |
| `{"op": "pull", "request": ...}`, `{"op": "lorasMissing", ...}`, `{"op": "fetchLoras", ...}` | a pull's check, and a LoRA's files, through the host's downloads | as the host's |
| `{"op": "search", "request": ...}`, `{"op": "inspect", "request": ...}` | the host's `search` and `inspect`, in a process of their own that loads nothing and ends with them: the hub's library and diffusers imported, the hub asked, a dry look asked of the host's downloads (`ask` `download`, `dryRun`) | `answer`: the engine's own dict, apart from the line's words, since it may have any key |
| `{"op": "device", "create": ..., "trim": ...}` | the device's figures, its context made first when `create`, and PyTorch's cache given back first when `trim` (when a load first reads its room, when the pool changes while it waits, and before it is let go; and, without `memory_mb`, before another model generates, for an idle process that kept the cache of its own last generation) | `free`, `reserved`, `allocated`, `contextMb`, `contextFrom`, `device`; on `mps`, once the process has asked for room, `free` null, `contextMb` 0, `contextFrom` `mps` and `device`, and no other figure (the room there is `memory_mb`'s, counted from the `figures` of each process's last load, generation or release), and `trim` is not read (the process gives its cache back after each generation and release); on the CPU, or a process that has asked for none, `freeMb` null, and `device` when `create` (the estimate's line names it) |
| `{"op": "cancel", "target": ...}` | marks request `target` | none |
| `{"op": "answer", "target": ..., "number": ..., ...}` | the host's answer to the `ask` of that number: two threads of an engine may ask at once | none |

| event (worker to host) | when |
| --- | --- |
| the events of a load, a generation or a pull (`loading`, `step`, `checking`) | as the host's own; the host sends them on to wfpy with the id of wfpy's request |
| `ask` (each with its `number`; `room`, with `weightsMb`, `device`, `lora`, and `contextMb` and `contextFrom` once the worker holds a context) | before a load's or a LoRA's weights go to the device; the host answers once the room is made, or that the worker should make its context first (`context`), or with the error |
| `ask` (`download`, with the request, the cache, the pattern of its partial files there, `partials`, and the folder whose bytes are what it has fetched, `written`, empty for the files an engine lists, whose store says it) | before a download; the host answers when its download process has ended |
| `crash` (wfpy's own fake engine only) | the fake engine's `crash_at_step`: the host ends with the status given |

A worker is started for an engine by its name (`--worker diffusers <host
pid>`) or by its folder (`--worker <folder> <host pid>`), whose `engine.py`
it loads at its `setup`. The `setup` of a folder's engine carries `about`,
what wfpy read of its `engine.toml` (the `engine` of the request): the
packages and the Python looked for before the code is run, the functions the
file says it has, the defaults of its options and its listed files. A worker
reads its requests from a descriptor of its own, and descriptor 0 is the null
device: a program that an engine starts reads none of them. A process that an
engine forks has the null device in place of both pipes, since the host reads a
worker's end as the end of its pipe. A worker whose engine closed the pipe is
killed after `WORKER_END_S` where its read of the next request already waited,
and otherwise ends by itself with status 88 (`PIPE_CLOSED`), which no `sys.exit`
of an engine gives: that is caught, and said as the engine's failure. Both are
said with "after its code closed the pipe to the host".

**What it costs, measured on the GV100** (the host's Python 3.14.4, torch
2.14.1+cu126, diffusers 0.43.0):

| what | every model in the host's process (412c707) | a process a model |
| --- | --- | --- |
| a model's process, its start (its libraries imported, before the load) | none: the host imports them at its first load | 4.6 to 5.1 s, each model (`startMs` of Vega, SDXL, Sana and CogVideoX-2b) |
| a model's process, its memory | none | 685 MiB of RAM before its context, 794 MiB with it |
| CUDA contexts | one, the host's | one each model's process: 366 MiB by NVML after a first operation (308 MiB at its making) |
| `residency = "firing"`, Vega at 768 by 768, 8 steps, four firings | 12.6 s, then 4.2 to 4.3 s each; peak RSS 2,857 MiB over 2 processes | 13.1 s, then 4.2 to 4.4 s each (the load again in its warm process, 2.3 to 2.4 s); peak RSS 3,018 MiB over 3 processes |
| the run's estimate of four models, the host's start included | 7.1 s; peak RSS 860 MiB, one process | 14.6 s; peak RSS 3,274 MiB over 5 processes, the four models' processes then kept for their first loads |
| `wfpy models list --check` of the same models | 38.3 and 38.9 s; 804 MiB | 38.0 s; 841 MiB over 3 processes; the same output |
| SDXL and Sana resident, after a generation of each, by nvidia-smi | 19,403 MiB (one process, 19,228) | 19,907 MiB (SDXL's process 7,442, its cache given back at Sana's load; Sana's 12,242) |
| the same after Sana's release | 7,626 MiB | 7,894 MiB (Sana's empty process 402 MiB: its context, and the 20 MB `memoryNow` says) |

The figures the replies give match the card: SDXL's process holds its 6,616 MB
of weights, its 366 MB context and what PyTorch kept (7,442 MiB), and Sana's
empty process its context and the 20 MB PyTorch says it holds (402 MiB). The
peak RSS of the four estimate processes is the cost of keeping them warm for
their models' first loads; a run whose models load anyway pays it at the
first load instead.

What the process a model changes, measured the same way on both:

| run | every model in the host's process (412c707) | a process a model |
| --- | --- | --- |
| SDXL and Sana fired together, room for both, `wfpy run` twenty times | 8 of 20 passed; 12 failed, one build reading the other's state (of the ten whose logs were kept, five with "Unsupported device type 'meta'" and one with "Cannot copy out of meta tensor"); the runs that passed took 36.8 to 37.9 s, the two loads 11 to 12.6 s each, side by side in one process | 20 of 20 passed, in 30.8 to 32.8 s: SDXL loaded in 4.9 to 5.6 s and Sana in 10.0 to 13.5 s at the same time, each in its process, warm from the run's estimate; about 6 s a run saved |
| Vega with VegaRT on `lcm` generating while the host loads and releases SDXL, 64 cycles | 68 pictures beside the loads: 59 the plain run's picture, 9 not (3 grey, 6 washed out; a mean difference of 42 to 49 of 255) | 276 pictures beside the loads, every one the plain run's picture, pixel for pixel |
| `two_models_one_card`, `memory_mb = 14000`, `auto` | 70.4 s; Sana released for SDXL, SDXL for Sana, Sana for SDXL: "models were loaded again 2 times in this run, 14.2 s of loading in all" | 70.0 s; the same three releases, each "PyTorch in the model's process holds 20 MB of cuda:0 now", and "loaded again 2 times in this run, 15.0 s of loading in all"; the estimate counts the two contexts (15,990 MB of need, where it was 15,258) |
| Sana's load cancelled 3 s into the library's build, SDXL generating 25 steps meanwhile | the load is not cancelled and runs to its end; SDXL's generation took 15.3 s beside the build in one process | the load answered `cancelled` in 1.4 s, Sana's process ended, the host kept; SDXL's generation took 8.6 s |
| CogVideoX-2b, 9 frames at 720 by 480, 4 steps; Vega with a LoRA | (not run) | the video in its process: 11.8 s to load, 6.7 s to generate, 15,602 MB at its peak; the LoRA's calls are the 276 above |

### The protocol

wfpy and the host exchange JSON objects, one per line. wfpy writes to the
host's stdin and reads its stdout.

- **stderr** is read by a wfpy thread, in pieces of at most 64 KiB, and logged
  at debug level. Its last 50 lines are kept for error messages, each cut to
  its first and last 500 bytes: a library that writes megabytes with no
  newline costs neither memory nor a message nobody can read, and the end of
  a line is where an error says why.
- **stdout** is reserved for the protocol. At start-up, the host keeps the file
  descriptor of stdout for the protocol and points descriptor 1 at stderr. A
  library that prints therefore cannot break a protocol line.
- **A line has a bound on each side.** wfpy reads lines of up to 1 MiB
  (`STDOUT_LINE_BYTES`). The host writes lines of at most 256 KiB
  (`MAX_LINE_BYTES`), each starting with its `id`: an error's message longer
  than 4,000 characters keeps its start and its end, a reply that would be
  longer is replaced by a `failed` error that says so, and such an event is
  not sent. A longer line, which only a host that is not wfpy's would write,
  is not read; the request its start names fails at once with an error that
  names the limit, rather than at its time limit.
- **A request has no size limit.** A prompt of 4 MiB goes to the host whole.
  What protects wfpy from a host that does not read is the time limit of the
  write: a request waits for the pipe at most the time left of its own limit,
  and a generation's cancel at most the time left of its grace.

No image or video crosses the pipe. wfpy names the files to read and the files
to write, which are on the same file system. The host writes only to the
output paths named in a request. It refuses a path that is not absolute, or
whose extension is not that of its port.

Every request carries an `id`, and every reply carries the `id` it answers and
`ok`. Requests may overlap. The host reads them on its main thread and runs
each `load`, `generate`, `pull`, `release` and `estimate` on a thread of its own, so that
it can read a `cancel` while a generation or a download runs. What a model
does, it does in the model's process, through requests of the host's own
that wfpy does not see (see Each model in a process of its own).

| request (wfpy to host) | what the host does | reply |
| --- | --- | --- |
| `{"op": "hello", "protocol": 1, "host": ..., "device": ..., "maxConcurrent": ..., "threads": ..., "memoryMb": ..., "headroomMb": ..., "cancelGraceS": ...}` | checks the protocol version and records the device, the number of slots, PyTorch's CPU threads, the memory budget (see The pool in the host) and wfpy's grace after a cancel, half of which a model's process that does not stop at a cancel is given before the host kills it (see Each model in a process of its own) | `python`, `pid`, `protocol`, `executable` |
| `{"op": "load", "key": ..., "engine": ..., "name": ..., "model": ..., "kind": "image"\|"video"\|"audio", "table": {...}, "asks": [{"agent", "inputs", "options"}], "download": ..., "tokenEnv": ..., "loras": [{"name", "model", "revision", "weightName", "download", "tokenEnv"}], "residency": "auto"\|"firing"\|"run", "firing": ...}` | loads the model, unless the key is already loaded, under the key's load lock; the event `loading` when its load starts, or when it joins another request's load of the key that has started, and `waiting` for `room` (`holders` `same-model-load`) while that other load waits for room, so that wfpy's `load_timeout_s` counts a load's own time only; makes room by releasing idle models as its `residency` allows, or waits for room (`waiting`, `for` `room`, then `loading` again), or refuses with `no-memory` (see Residency); keeps the model for the generation of the same `firing`, 30 s at most; downloads it first when it is not in the cache and `download` is true (see Downloads); `name` is the table's, for messages; the engine is an object (`name`, `folder`, empty for the diffusers engine, `contract`, `version`, `python`, `packages`, `answers`, `defaults`, `extensions`, `writesSound`, `takes`, `files`); `table` is its table's values in force; `asks` is what each agent asks of the model, which is not in the key (what the model does not do for one of them is refused before any weight is read); and `tokenOrigin`, the one server its `tokenEnv` is for, where it lists files; then makes sure the file of each of `loras` is there, downloading it where its `download` allows (a load of a model that is loaded goes through the lock only for a LoRA that is not) | `loadMs` (0 if it was already loaded; the load's own time, a release made for its room in it, as before a process a model: not its wait for room, an empty process's end for it included, not its process's start, not the reading of the other processes for its room, and not the download of its files, which the run's `downloaded` line says), `engine`; from the diffusers engine, `pipeline` (its class), `weightsMb`, `device`, `dtype`, `dtypeParts`, `offload`, `packages` (torch's and diffusers' versions) and `notes`; `linksIn` (an engine of a folder: the temporary folder the links to the model's files are in, where no other place took them), `madeRoom` (for each model released for it: `name`, `weightsMb`, `callMb`, `idleS`, `residency`, `memoryNow`, what PyTorch in that model's process, which stays, holds once it is released), `endedEmpty` (for each empty model process ended for its room: `name`, `heldMb`, `idleS`, `pid`, `device`), `leftOut` (for each model process left out of the reading of the device for its room, having not answered within its bound: `name`, `pid`, `boundS`), `roomWaitMs` (its wait for room, an empty process's end for it included), and `reload` (`why`, `agoS`) for a model loaded again; for a load that loaded, `pid` (the model's process) and `startMs` when that process was started for it; from the diffusers engine on CUDA, `contextMb` and `contextFrom` (`nvml`, `setting` or `assumed`): the CUDA context of the model's process (on `mps`, 0 and `mps`: a Mac's process makes none) |
| `{"op": "estimate", "models": [<load request>...]}` | loads nothing: for each model, its weights as the load's check estimates them (from its files, without a download), its largest generation and its load's time if it has run in this host, and whether the set fits the room (see Residency) | `models` (`key`, `name`, `offload`, `residency`, `loaded`, `weightsMb`, `callMb`, `loadMs`, and `why` where the weights are not known), `contextMb` (on CUDA, the context each model's process holds, counted in `needMb`), `capacityMb` (the room, less the weights of the host's models that the request does not name: another run's), `capacity` (the room in words), `needMb`, `fits` (`null` when not known), `device` (`null` for an engine that reads none, as the fake one), `maxConcurrent` |
| `{"op": "generate", "key": ..., "label": ..., "name": ..., "model": ..., "kind": "image"\|"video"\|"audio", "prompt": ..., "negativePrompt": ..., "options": {...}, "inputs": {role: path}, "outputs": [{"port": ..., "path": ..., "ext": ..., "seed": ...}], "parameters": {...}, "loras": [{"name", "model", "revision", "weightName", "weight"}], "firing": ...}` | waits for the model's lock and a slot on the device, and, without its `firing`'s token, behind a load that waits for its model's room; loads each of `loras` the model does not hold yet into it, and turns them on at their weights for this call only (see LoRAs); generates every output (in one batch with a generator per seed, where the engine can; a video with one call for each output, the step events counted across them, and a cancel taken at the end of a step or between two outputs); writes each file under a hidden name, which has its own once every output is made; puts `parameters` into a PNG | `outputs` (port, path, width, height, frames, `sizeBytes`, and for a video `fps`, `seed`, `framesMade` (the frames the pipeline made; `frames` is the file's, a GIF's read back), `fileFps` (a GIF's rate when its frame time does not give `fps`), `fpsFrom` (`agent`, `call`, `family` or `wfpy`) and `ms` (the port's own call and write)), `record`, what the engine says for the run's record: `steps`, those of one output, and for a video `vaeTiling` (whether its VAE tiled), `framesAsked` when the frames made are not `options.frames`, `framesRule` where a rule holds for every count, and `soundDropped`; `notes`, `waitMs`, `inferenceMs` (the call, without the first load of a LoRA, which `adaptersLoaded` gives), `steps`; with `loras`, `adaptersLoaded` (name, `loadMs`, `weightsMb`) for each it loaded; `notes`, lines for the person, as of a negative prompt that the pipeline did not use; and, on CUDA, `peakMb` from the diffusers engine: the model's weights on the device and what this generation allocated over what was allocated before it, in the model's own process, for a model without an offload; and `overBudget` when the generation took the host past `memory_mb` or `headroom_mb` (`setting`, `limitMb`, `overMb`, `peakMb` held, `allocatedMb`, `othersMb` (what the host's other model processes held, counted against `memory_mb`), `freeMb` for the headroom, `device`, `message`); `releasedAfter` (`name`, `weightsMb`, `idleS`, `residency`, and `callMb` and `memoryNow` where the engine gives them) for a model released after its firing (`residency = "firing"`) |
| `{"op": "cancel", "target": <id>}` | marks request `target`; a generation stops at the end of its current step, a download at once, and a load before its download or the library's load | `ok` at once; request `target` ends with the error `cancelled` |
| `{"op": "release", "key": ...}` | drops the model inside its process and empties PyTorch's cache there; the process stays, empty, for the model's next load | `released`, and `memoryNow` where the engine gives it: what PyTorch in the model's process holds of the device now; `failed`, an error's object (see below), where the engine's own release raised, for which the process was ended |
| `{"op": "pull", "engine": ..., "model": ..., "revision": ..., "variant": ..., "tokenEnv": ..., "download": ..., "discard": ..., "kind": "lora", "weightName": ..., "key": ..., "sizes": ..., "forms": ["image-to-video"], "tasks": {"<agent>": "text-to-image", ...}}` | of an engine of a folder that lists its files, `engine` is the object of a `load`, with `name`, `model`, `download`, `tokenEnv` and `tokenOrigin` beside it and nothing else: the files are looked for in wfpy's cache and downloaded where `download` is true, with no model's process and none of the engine's code; of the hub: with `forms`, `dtypeParts` or `tasks` (what each agent asks of the model's class), what a load would refuse of them is asked too (`refused_before_load`: from the noted folder with the standard library where it can be, else in the model's own process; with `formsWhereNamed`, `list --check`'s, a form only of a class `VIDEO_IMAGE_FORMS` names; with `hubLook`, for a model not in the cache, from the hub's configs), and a folder (`model` a path) is read where it is, `download` false; says whether the model, or with `kind` `lora` the LoRA's file, is in the cache, after a download when `download` is true (see Downloads); with `discard` (a model's), removes what a download that did not finish kept and looks no further; with `key` (a model's load key, `wfpy models needed` and a run's check before it starts) and no `download`, is answered by the host alone where the note of the library's verdict holds (`noted` true; docs/model-downloads.md) or the cache has no folder of the model, and otherwise looks in the model's own process, which stays, empty and warm, for its load; with `sizes`, and the model or LoRA not in the cache, asks the hub what a download would fetch (a download process run with `dryRun`, which stops once the hub has said it, fetches nothing and writes no note) and says it in the event `planned` (the fields of `downloading` that say what a download fetches: `filesTotal`, `bytesTotal`, `sizesUnknown`, ...), none where the look fails, then `downloaded` with `bytes` 0, each of the look's events with `dryRun` true (no download state in the client: the look is bounded by `load_timeout_s`, not `download_stall_s`); the event `checking` first | `cached`, and for a model in the cache `path`, `files`, `bytes`, `downloaded`; else `reason`, and `unfinished` (`filesTotal`, `filesHave`, `bytesTotal`, `bytesHave`, `sizesUnknown`, `partialsKept`, `bytesKept`, `startedAt`); `refusedAtLoad` (`{"image-to-video": <why>, "dtype": <why>, "packages": <why>, "inputs": <why>, "task": <why>, "size": <why>, "length": <why>}`) for what the load would refuse, with `refusedAtLoadParts`, the facts of each by the same key (`case`: `no-image`, `unread`, `package`, `no-such-part`, `part-takes-no-dtype`; `packages`, `host`, `install`, `part`, `parts`, `takes`, `dtype`), from which wfpy makes the person's words (`refusals`, docs/model-downloads.md), `refusedUnread` where the hub's configs could not be read, `hubLooked` where they were asked; with `discard`, `discarded` (that `unfinished`, or null) where the note of a download of wfpy's is beside it (see Downloads); `cache` |
| `{"op": "search", "engine": {...}, "words": [...], "task": ..., "limit": ...}` | `wfpy models search`: the hub's listing of diffusers models for the words, under the task's pipeline tag (`HUB_TASKS`), most downloaded first, in a worker of its own; each with the engine's verdict on the class the listing names (`_form_verdict`: the load's checks of the class, and the class the auto pipelines make by diffusers' `_get_task_class`); no weight fetched, nothing written | `answer`, which holds `task`, `words`, `models` (docs/model-downloads.md) |
| `{"op": "inspect", "engine": {...}, "model": ..., "revision": ..., "variant": ..., "preferVariant": ..., "tokenEnv": ...}` | `wfpy models inspect`: one repository's facts, its `model_index.json` and card read through a cache of their own (removed after), the load's checks applied to that index and the hub's file listing (`_check_listing`, `_check_tokenizers`), the host's device and memory, the weights' bytes once loaded from each file's safetensors header on the hub (`_header_bytes`, as a load counts them), a token given as a pull gives it (`tokenEnv`, else none), and what a pull would fetch, all for `variant`, else for `preferVariant` where the repository has it by the dry look of `sizes` (said in the event `planned`; through a cache of its own where the model has no folder in the host's cache), in a worker of its own; no weight fetched, nothing written | `answer`, which holds the repository's facts, `forms`, `checks`, `weights`, `machine`, `card` (docs/model-downloads.md) |

The host answers every request at once, with its reply or with an event, so
that wfpy can tell a host that works from one that does not answer. A `load`
that loads sends `loading` first, and a `pull` sends `checking`. A download,
in a load or a pull, sends `downloading` when it starts (with the model, the
revision, the cache, `cache`, the only folder in which wfpy's end of the host's
group removes partial files, and the pattern of their names, `partials`, which
the engine gives, `*.incomplete` for the Hugging Face hub's; for the files an
engine lists the two are those of wfpy's own cache, where that pattern names
only parts nobody can go on from; for a LoRA its `lora` name and `weightName`
too), then every second with `bytes` and `seconds` so far,
and `downloaded` at its end. What an engine's own download left of its
unfinished files, and nobody removed, is in `left` (the paths of the first
three) and `leftCount` of `downloaded`, or of the event `left` where the
download was stopped, sent before the stop is over: wfpy says it in the
message of the request, or by itself where an interrupt stopped the download
and nobody waits for that message. Once the hub has said what the download will
fetch (its `dry_run`, before the first byte), each `downloading` also has
`filesTotal`, `filesCached`, `filesDone`, `bytesTotal`, `sizesUnknown`,
`bytesCached`, `bytesDone`, `percent`, `bytesPerSecond` (over the last
`RATE_WINDOW_S`, 10 s), `secondsLeft`, `largestLeft` and `bytesReceived`,
and `downloaded` has `filesTotal`, `filesCached`, `bytesTotal`,
`bytesCached`, `bytesDone` and `bytesPerSecond` (the mean): their meanings
are those of `docs/model-downloads.md`, the contract an IDE reads, and A
download's progress below. A download of the files an engine lists has
`saving`, `waiting` and `bytesToCheck` too, and a check of files placed there
by hand, which a load and a `pull` make whatever `download` says, sends the
same events with `checkOnly`, and where the cache cannot be written with
`notesIn`, the folder of the person's own that has the notes, or with `notKept`
where none takes them. What a check found and could keep nowhere is in
`unwritten`, of the `pull`'s reply
and of a later `pull` of the same wfpy: each file's path, with its hash, size,
times and inode. The host and its processes tell it one another by the same
field. `bytes` is what the repository's files hold on
disk: the hub's Xet downloader (`hf_xet` 1.8.2, measured with
huggingface_hub 2.8.0) keeps a file in memory and writes it whole at its
end, its partial file open at 0 bytes until then, so the figure stays low
and then jumps; wfpy prints it, with a line that says why, only for a hub
that cannot say what it will fetch. A `generate` sends events before its reply,
each with the request's `id`:

- `waiting`, with `for` (`model`, `device` or `room`) and, for a model,
  `holder` (the label of the request that holds it), for room, `holders`,
  a list of `{"name": ..., "holds": ...}`, where `holds` says what the named
  model does: `in-use` (a generation of it in flight or waiting, or a firing
  a load answered), `loading` (a load that has its room), `releasing` (its
  room is coming), `turn` (the load that waits for room ahead of this
  request) or `same-model-load` (a load of the same model that waits for
  room, which this one waits on); when it has to wait; a `load` sends
  `waiting` for `room` too;
- `started`, with `waitMs`, when it holds the model and a slot;
- `step`, with `step` and `steps`, after each step.

A load says where it is, beside `loading`, `waiting` and a download's events:
`starting`, when the model's process is started (the host), and when an engine
of a folder has a `start` to run in it (the worker); and `building`, when the
engine begins the load itself in that process. The first `loading` is the
host's answer to the request. One that joins another request's load of the same
model carries `joined`, true, and has no `building`. While that load downloads, it
is sent the events of that download too, each with `joined`: its `load_timeout_s`
does not count the time, as it does not count that of a download of its own. wfpy
says nothing of them, since the other agent's lines do.

A `pull` that asks an engine's own look sends the files it named in `looked`
events before its reply, each with a part of them, `restsOn`: names of 5,000 files
have no room in one line. The reply has their number, `files`. Where the look says
that the model is not here and its hub is asked next (`sizes`, `hubLook`), one
`looked` event has the reason, `why`, before that: a hub that does not answer within
`load_timeout_s` then leaves a model that is said not to be here, and not one that
could not be checked.

wfpy publishes them on the run's event stream as agent events
(`agent.generation.step` and so on), a load's `waiting` for room included
(`agent.generation.waiting`, as a generation's), and a load's stages as
`agent.generation.starting`, `agent.generation.loading` (a `building`, a join,
or the end of a wait or of a download) and `agent.generation.loaded`. An IDE
shows where a generation is from them and its own clock: their fields and order
are `docs/generation-progress.md`, a contract as `docs/model-downloads.md` is.
The run says the same in lines (`_generation_progress`): one rewritten in place
on a terminal, elsewhere one as a stage has lasted `SAID_AFTER_S` (1 s) and one
every `PROGRESS_LINE_S` (10 s) after it. A thread of the firing's own writes
them, so that a reader that has stopped reading holds neither the thread that
reads the host nor the firing. `loading` and `waiting` are also where
the two waits that `timeout_ms` does not count begin (see Timeouts and
cancel). Tests wait on these events, or poll a state under a deadline. The
sleeps left in them stand for a slow host: an interpreter that starts 2 to 30 s
late, a host stopped for 1.5 s. Where a pass needs such a sleep to outlast
something, it outlasts it many times over (a start of 20 s against one of under
1 s), and a bound on wall time is an upper bound seconds wider than the time
expected.

An error is `{"id": ..., "ok": false, "error": {"code": ..., "message": ...}}`.
Beside the two, each only where it says something:

| field | says |
| --- | --- |
| `lora` | the name of the LoRA the error is of |
| `released` | `true`: the host unloaded the model, whose call raised, and the next firing loads it again. The message does not say it: wfpy does, last |
| `where` | the line of an engine's own code that failed (engines.md), `{"file": "engine.py", "line": 12, "function": "load"}`, for whoever writes the engine. `file` is its path in the engine's folder, and a file Python cannot read has no `function`. The message does not repeat it |
| `engineCode` | the code an engine gave that is none of the codes below, for whoever writes the engine: `code` is `failed` then. The message does not repeat it; the run's record has it (`error.engineCode`), and `wfpy run --verbose` and `wfpy engines check` say it. A model of an `estimate`'s reply has it beside its `why` |
| `parts` | the message in fields: `reason`, `fix` and `detail`, and of an `engine-missing` its `case`, `packages`, `python` and `command`, of a download `page`, or `address` and `file`. The message is made of the same pieces (`_model_host.InParts`), and an error of a model's process or of a download passes them on. A message that has no parts is all reason. A run's record and events have them (`docs/model-downloads.md`, "A failed generation, in fields") |
| `looked` | `true`: an engine's own look said it at a load, that the model is not here or what it refuses. wfpy then removes its note that the model is here (engines.md, "The note") |
| `ended` | `true`, beside `cancelled`: the request did not stop by itself, so its model's process was ended. wfpy says so in place of "at the end of a step" |

**A person reads the reason first.** An IDE shows the first 65 characters or so
of a failure, in an agent's row and in a notification. So wfpy puts a host's
error in one order, in one place (`_generation_runtime._reason_first`): the
agent, the reason, then which engine, model and host it was, then what wfpy did
about it. What it gives is an object (`_failure_fields.FailedGeneration`), and
the line and the fields that a program reads are both made of it.

```
painter: The moon is full. This was the engine 'mine' with the model 'mine',
on the host 'default'. The model was unloaded, and loads again at its next use.
```

What a message has before its reason is said behind it: the repository of the
model or of a LoRA, and the host with its interpreter or its device. A message
of more than one line keeps its lines, and the rest is on a line of its own. A
model or a LoRA that is not here (`not-cached`) has words of its own.

Each code comes with a message written for the person who reads the run's log:

| code | when |
| --- | --- |
| `bad-request` | a request the host cannot read (a fault of wfpy) |
| `bad-options` | the pipeline refused the options before its first step (a size or frame count it does not take), and the pipeline's message is quoted; or the engine refused them before the call (a size that is not a multiple of the pipeline's factor, a `strength` that leaves no step, one LoRA file under two names of `loras`, a `dtype`, an `offload`, a kind of file or a search's task that is none of its own, a LoRA's weight that is no number). The model is kept |
| `engine-missing` | the engine's packages cannot be imported by the host's interpreter; or a package one model or one output needs is missing, said before the load or the first step: `sentencepiece` and `protobuf` for a tokenizer that is one SentencePiece file (the `local` extra), `imageio` and `imageio-ffmpeg`, or an ffmpeg they can find, for an `.mp4` (the `video` extra) (see Video) or a `.flac`, `.mp3` or `.ogg` (see Sound), a package of a component class (`COMPONENT_PACKAGES`: torchsde for Stable Audio Open's scheduler) |
| `device-unsupported` | the PyTorch build has no kernels for the device |
| `unsupported-pipeline` | the model's pipeline cannot be cancelled between steps, diffusers makes no pipeline of the form asked (text to image, image to image, inpainting), a video agent names an image model, or an image agent a video model, or a video agent gives a reference to a model whose class takes no image and whose family's image-to-video class cannot run its weights, by its configs, or that has no such class (see Video) |
| `not-cached` | the model, or a LoRA's file (`lora` names it), is not in the cache, and the request did not allow a download |
| `download-failed` | the download was allowed and failed (the network error is quoted) |
| `unsafe-model` | the model has no safetensors weights for each of its parts, asks for code of its own, or names a pipeline or a component class that diffusers and transformers do not define (see Safety) |
| `no-memory` | a load that does not fit, with every model its residency allows released (see The pool in the host and Residency) |
| `out-of-memory` | the device ran out of memory during a load or a generation; where the pipeline's own call raised it the model is released (see Engines), and where the error came from beside that call (an output's writing) it is kept |
| `bad-input` | a reference or a mask that cannot be read as an image, or whose white wfpy cannot know (32-bit integers beyond 0..65,535, floating point) |
| `cancelled` | the request was cancelled |
| `lora-mismatch` | a LoRA does not fit the model whole: diffusers refused its file while loading it (matrices of other sides, or none of its layers in the model), loaded it into no part of the model (no key of the model's parts), or loaded it in part (some of its layers in the model, the message gives the counts). What was put in is taken out; the model is kept, without the LoRA (see LoRAs) |
| `in-flight` | `wfpy models pull NAME --discard` while a download of that model is fetching a file it kept a part of (the hub holds its `.locks` file lock of that file, read by `flock` without waiting): nothing is removed |
| `blank-output` | a generation made an output of one colour, every pixel the same value (for a video, every frame of one colour; for a sound, a sample that is not finite or every sample silent): its numbers were likely not finite at the model's dtype, or a `sampler` or `extra` argument does not suit the model. Nothing is written, and the model is kept (see Engines, Sound) |
| `released` | a generation's model was released while it waited for it (by the error of the generation before it), or between its load and its request (by the error, or for another model's room once the 30 s it was kept for the firing had passed): wfpy loads the model again and sends the generation again (see Engines) |
| `hub-unreachable` | `search` or `inspect` could not ask the hub: `HF_HUB_OFFLINE` set for the host, no network, a timeout of the hub's library |
| `not-on-the-hub` | `inspect` of a repository or a revision the hub has not (what it says of a private repository too) |
| `no-access` | the hub refused a gated repository's files (a download, `inspect`, `search`): no token was sent, or the token `token_env` names belongs to an account that did not accept the model's licence. The words say to accept the licence on the model's page and, where no token was sent, to name a token variable; never the token (see Sound) |
| `failed` | any other exception: its type and message; the traceback goes to stderr. After a pipeline's, the model is released (see Engines) |

A message the host cannot read gets `bad-request`, and the host goes on: one
that is not JSON or not an object, an `id` or a cancel's `target` that is
neither an integer nor a string, a `maxConcurrent` that is not a count, a
`generate` whose `id` is in flight already, and any exception a message
raises. A last line that the end of stdin cut short is not run. A `cancel`
read before the request it names is kept for it, the last 256 such cancels
at most.

When wfpy closes the host's stdin, the host ends every model's process,
each releasing its model first, and exits with status 0.

### Timeouts and cancel

A GPU call cannot be interrupted in the middle of a step. diffusers calls
`callback_on_step_end` after each step, and its pipelines check an `interrupt`
flag at the top of the step loop (`pipeline_stable_diffusion_xl.py` in
diffusers 0.43.0: `if self.interrupt: continue`). That flag skips the remaining
steps but still decodes the latent. The host instead raises an exception from
the callback when its request is marked. This ends the call before the decode,
which takes 0.84 s for Vega at 1024 by 1024 (measured).

**No wait on a host is unbounded.** `timeout_ms` counts every wait of the
firing on its host but the two below: the writes of its requests, the host's
first answer to each, and the generation itself. When the limit passes:

1. wfpy sends `cancel` and waits 30 s for the reply (`cancel_grace_s` in the
   host's table).
2. A cancelled generation stops within one step: 0.115 s for Vega at 1024 by
   1024 on this machine, several seconds for a video model.
3. A generation that has not stopped at half of the grace, as a GPU step
   does not, has its model's process killed by the host, which answers the
   generation as cancelled within the grace and keeps its other models. If
   no reply comes within the grace time, wfpy kills the host, which loses
   every model it held (see When the host dies).

Either way, the firing raises a `TimeoutError` that names the agent, the model
and the limit, and gives its tokens back. A generation that ends during the
grace, in the decode after its last step that a cancel does not stop, is a
timeout too, said as one that "ended after the limit", and its files are
removed. More generally, a generation that fails, is cancelled or is killed
leaves no file in the run's folders: the engine writes at the path it is
given, with the port's extension that an image library reads to choose the
format, and wfpy removes the path once the call has ended without success,
an interrupt included. A file a validator refused is not such a file: its
generation ended well, and it stays under its attempt's name (see
Outputs).
A wfpy killed outright in the middle of a write can leave the part written.

A host that reads nothing (a frozen main thread, a stopped process) holds no
firing longer than this: a write to its stdin waits on `poll` with the time
left to the limit and the grace, and past it the host is killed, as is a host
that has not answered a request by then. Ending a host does not wait on it
either: `close` takes the lock of the writes for at most 10 s, and kills the
host when it cannot.

Three waits are not counted against `timeout_ms`, and the message at their
limit names it (`load_timeout_s`, `download_stall_s`, `wait_timeout_s`). The
message of each of the four limits of a host's table (these three and
`cancel_grace_s`) gives
its value, its host, and the file that set it, or says that it is wfpy's
default:

```
illustrate: waited longer than wait_timeout_s = 60 s of host 'default', set in
/work/project/.wfpy/connectors.toml, for the model and the device. This was the
engine 'diffusers' with the model 'vega', on the host 'default'.
```

- **The wait for the model's lock or the device's slot,** from the host's
  `waiting` event. That time belongs to another firing's generation, which is
  limited by that firing's own `timeout_ms`. It has its own bound,
  `wait_timeout_s` in the host's table (3600 by default); past it the request
  is cancelled and the firing raises.
- **The load,** from the host's `loading` event, a download it makes
  included, and, where the model has no process (its first load in the
  host, or its first after its process ended or was ended for room), the
  start of that process: an interpreter that imports the engine's
  libraries, said apart as `startMs` (4.6 to 5.1 s on the GV100, many
  times that from a cold disk). It is limited by `load_timeout_s` in the
  host's table (900 by default), the time it spends downloading not
  counted, and the message at the limit names the file that set it. The
  library's load cannot be cancelled, because `from_pretrained` offers no
  hook, so the host kills the model's process of a load that runs past its
  limit, and keeps its other models: the message ends "the model's process
  was stopped, and the host kept". A download past
  it is cancelled instead: the host kills the process that downloads, and is
  killed itself only if it has not answered within `cancel_grace_s`. An
  interrupt cancels a load without waiting for it (see Lifecycle).

### One host per what

**There is one host per `[hosts.<name>]` table per wfpy process**, shared by
every run in that process. A table names an interpreter, a device and an
environment. Agents whose models name the same host share its process and its
memory. A machine with two GPUs declares two tables, one per device, and each
model names the table it runs on.

With no table, a model runs on the host `default`: wfpy's interpreter (or
`WFPY_MODEL_PYTHON`) and the device `auto`. `auto` means the first CUDA device,
else Apple's MPS, else the CPU.

The two alternatives are worse:

- **One host per run** would load a model again for each `run()` in a process
  that runs several at once.
- **One host per model** would not see the memory that other models take on
  the same device, nor serve their loads in turn. Each model does run in a
  process of its own, inside its host, which keeps the room and the order
  for all of them (see Each model in a process of its own); that costs each
  model the import of its libraries (about 5 s on the GV100) and a CUDA
  context.

### When the host dies

A wfpy thread reads the host's stdout. When it reaches the end of the file:

1. It fails every request in flight on that host with `ModelHostDied`. The
   message gives the exit status (or the signal) and the last lines of the
   host's stderr.
2. The firing raises, and `_atomic_firing` gives its tokens back (`runner.py`).
3. The run fails as it would for any agent that raises, and writes its
   checkpoint.

The next firing that needs a host that died starts it again, in a resumed run
or in another run of the same process.

wfpy does not retry a firing whose host died. A crash that comes from the
model, such as an out-of-memory error that kills the process or a driver fault,
happens again on the same inputs. A person should read the message and decide.

Such a crash now ends the model's process, not the host. The host answers the
request that the process was running with the process's pid and how it ended
(`the model's process (pid 41532) ended by signal 9 (SIGKILL) during
its generation`), takes the model out of the pool, and goes on with its
other models. A generation that waited for the model is answered `released`,
and wfpy loads the model again, in a new process, and sends it again, as for
any model released while a generation waited for it (see Engines). The
firing whose generation the crash ended fails, as above, and is not
retried.

If the wfpy process ends without closing the pipes (a `SIGKILL`), the host
reaches the end of its stdin and exits by itself. A process that wfpy forked
holds the write end of that stdin too (`multiprocessing` forks on Linux up to
Python 3.13), and a wfpy killed while one lives would leave the host waiting.
The host therefore also watches its parent and wfpy. It ends once
`os.getppid()` differs from the parent it read when it started, and once
wfpy's own process, whose pid wfpy gives it in `WFPY_MODEL_HOST_PARENT`, no
longer exists. It looks at both when it starts, then every second
(`PARENT_POLL_S`). The parent is the process that started the host, so the
first watch does not see past an interpreter given as a wrapper script that
does not `exec`, nor a wfpy that died before the host read its parent (by
then its parent is another process); the second sees both. A pid can be
reused: a wfpy whose pid another process took within that second is seen by
the first watch and the end of stdin only. `prctl(PR_SET_PDEATHSIG)` is not
used: it fires when the thread that started the child ends, and wfpy starts
hosts from the threads of its pool.

wfpy's pid means something only in wfpy's pid namespace. A host started
through a sandbox that gives it a namespace of its own (`bwrap --unshare-pid`,
firejail, nsjail, `apptainer --pid`) would find no such process and end at
once. wfpy therefore also gives the identity of its namespace (the device and
inode of `/proc/self/ns/pid`) in `WFPY_MODEL_HOST_PID_NS`, and the host
watches wfpy's pid only when its own namespace is the same, or when neither
side has one. Otherwise it says once on its stderr that it does not watch it,
and ends with its parent or the end of its stdin.

wfpy gives the host the names of the folders its processes may make for links
to the files an engine lists, where neither the cache nor the person's own
folder takes them, in `WFPY_MODEL_HOST_LINKS` (separated as `PATH` is, one name
of 16 random hex digits in each folder for temporary files): a worker makes the
first that can be made, with rights for this person alone. The host removes it
as it ends, once its workers have ended, on every path of its own end above.
wfpy removes it too, once the host's group has ended (`ModelHost._finish`), for
a host that was killed: it chose the name, so it need not ask or search. A
folder stays only where wfpy and the host are both killed outright.

The host is started in its own session (`start_new_session=True`), so the
Ctrl-C that a terminal sends to wfpy does not reach the host in the middle of a
step: wfpy cancels the run's generations itself (see Lifecycle). A kill ends
the host's process group, which holds the helpers its engine started (an
ffmpeg, a compile worker), and wfpy's readers of the host's pipes stop once the
host has exited even if a helper in a session of its own still holds them.

The group is signalled only while its leader, the host, is not reaped: a
reaped pid can be another process's by then. wfpy waits for the host's exit
without reaping it (`os.waitid` with `WNOWAIT`), signals the group, and then
reaps the host, under one lock. Where `os.waitid` is missing (macOS before
Python 3.13, as Python's documentation says; not probed on a Mac), the exit is seen by reaping it, and the helpers of a host that
exited by itself are not killed. Only an exit, a kill or a core dump is read
as the host's end (`_exit_status`): macOS's `os.waitid(WEXITED | WNOHANG |
WNOWAIT)` reported a stopped host as `CLD_STOPPED` on the first Mac run
(macOS 26.5.1), which wfpy read as exit status 17, macOS's SIGSTOP.

On Windows, which wfpy does not test, the host gets a process group of its own
(`CREATE_NEW_PROCESS_GROUP`) instead, a kill ends the host alone, and the
pipes are read and written without a time limit. A parent's id does not
change there when the parent exits, and the watch of wfpy's own process does
not run, since `os.kill(pid, 0)` ends a process on Windows rather than ask
whether it exists: only the end of stdin ends a host whose wfpy is gone.
Windows has no fork. Nothing else in the host or its
client is POSIX-only (`os.dup2` of the standard descriptors works on Windows
too).

### The pool in the host

**The key of a loaded model** is `(engine, model, revision, variant, dtype,
kind, offload, vae_tiling)`, and for an engine of a folder `(engine, folder,
model, kind, its table's values)`. The device is the
host's, and a host has one device. Once they exist, the options that change
the weights (a LoRA, another VAE, a ControlNet) join the key. Options that change only one
call are not part of it: the prompt, the size, the steps, the guidance, the
seed and the strength. Two agents that name the same key share one loaded
model. The prototype loaded once for two agents, both in its test and in the
run with the real model (one load, six images).

**One call at a time per loaded model**, under a lock per key, because
concurrent calls on one pipeline fail (measured, above). The image-to-image and
inpainting pipelines are made from the loaded one with `from_pipe`, which
shares its weights and its scheduler (the same object: checked on Vega with
diffusers 0.43). They also share the key's lock, since they share its
modules. A `sampler` and `extra` change one call, not the weights, and are
not part of the key: two agents with different samplers share one loaded
model, and each call runs its own (see Engines).

**One generation at a time per device**, by default: `max_concurrent = 1` in
the host's table. Two models on one GPU can run together where memory allows,
but they share the same compute. With the default, the second one waits, and
a line of the waiting firing says so.

**The memory budget.** The budget is checked when a model loads, and only
then: a generation is never refused for memory. Before a load, the
host estimates the memory the weights need. The estimate is the size of the tensors in the safetensors files
it will read (those of the table's variant, where a part has them), scaled by
the ratio of the loaded dtype to the stored dtype; each file's header gives the
dtype and the size of every tensor, and nothing else of the file is read. A
load fits when the weights of the loaded models, of the models being loaded
and of the one asked for, with the largest generation of a loaded model (the
`max_concurrent` largest, when more than one generation may run at once; a
model loaded again counts its own, kept from before its release), are within
the room:

- with `memory_mb` in the host's table: that figure, on any device; on
  CUDA the need counts each model process's CUDA context beside its
  model's weights, the new process's own included, and what an empty
  process holds, as without it, and a refusal names those figures apart
  from the weights, so that they add up to it ("needs about 502 MB of
  weights and 400 MB for its process's CUDA context, and 598 MB are left of
  memory_mb = 1,500 once the 502 MB of weights loaded and the 400 MB of the
  CUDA contexts of the models' processes are counted");
- without it, on CUDA: the device's free memory (`torch.cuda.mem_get_info`)
  and all the memory PyTorch in the host's model processes holds
  (`torch.cuda.memory_reserved` in each: the loaded models' weights, a load
  under way, a generation's working memory, the cache) and their CUDA
  contexts, less a headroom (`headroom_mb`, 2048 by default). The need
  counts each process's context beside its model's weights, and an empty
  process's context and cache as what it holds. It is
  a figure that nothing the host does moves, only another process on the
  device: the weights of the models the host holds, loads under way
  included, are counted once, on the side of the need. The first version
  of residency added back the weights of the loaded models to the free
  memory and the memory held unused: a load in progress, whose weights are
  partly on the device, was counted twice, and the room understated;
- without it, on a device that gives no figures (the CPU, MPS): there is no
  room to compare with, and nothing is checked.

Before residency (below), the check without `memory_mb` counted the weights
of the model asked for alone, and no generation of a loaded model, and the
check ran on CUDA only. A loaded model's generation is counted in both, since
it needs that room again at its next firing. What a load that does not fit
does depends on the residency of the models loaded (see Residency).

**A model's own generation refuses no load into a host where nothing else
takes room.** The largest generation the host has seen of the model asked
for is counted when the host makes room for it: it releases idle models for
that room, and waits for a model in use or a release under way. Where
nothing else on the host takes room, it does not refuse the load by itself:
the host loads again any model it loaded before under the same budget, as it
did the first time, and only the model's weights can refuse it. A model
takes room when its release would lower what the host needs: its weights on
the device, a release under way (the old instance of the same model's
included), or a generation among the largest counted. An offloaded model,
its weights off the device and its generation not measured, takes none,
idle, in use or kept for the run: beside it a model loads as into an empty
host. A model whose weights are on the device takes room whether its
generation was measured or not. Beside a model that takes room and stays (one
kept for the run, or one in use inside a LoRA's load, which waits for
nothing), the model's own generation is counted as any other, and a load
that does not fit with it is refused, the message naming that generation as
the model's own: `100 MB are left of memory_mb = 1,000 once the 400 MB of
weights loaded and the 500 MB of the largest generation of 'a' itself
(measured before) are counted`. The weights of a model being released are
said as such. The first version of residency left the own generation out
whenever nothing could be moved, and so loaded a model beside one kept for
the run where its generation did not fit; the second counted it beside any
other model, and so refused, beside an idle offloaded model, a reload that
wfpy before residency made.
With one model on a CUDA host the check is the check before residency: its
weights against the room. On the CPU and MPS a `memory_mb` now checks a
load by the files' weights, where before it checked nothing there.

**The headroom, now that generations are counted.** On CUDA without
`memory_mb` the room is less `headroom_mb`, and the need counts the largest
generation of a loaded model besides. Where that generation is known and the
next is of the same shape, the two are a double margin. The headroom stays,
at the same default, for 1.5.0: it is the only margin for what no figure
counts (a generation not seen yet, which the need leaves out; a larger shape
than any seen; the cache's fragmentation; another process on the device that
grows), and a lower default would change what loads for every run of one
model, whose check is otherwise the one before residency. Whether a smaller
headroom is enough once a model's figure is known is a question of
measurements on more devices than one GV100.

A model's figures are its own: its weights on the device (none with an
offload), and what its largest generation allocated over what was allocated
before it (`torch.cuda.max_memory_allocated` after the call, less
`torch.cuda.memory_allocated` before it, the peak reset at the call's start),
the highest over its generations. They are not the process's. The first
version of the engine took the process's reserved memory at a model's first
generation, which counted the models loaded before it and the cache PyTorch
kept: a host with `memory_mb = 20000` that held 12,790 MiB in all refused a
third model of Vega with "0 MB are left", and a host with `headroom_mb =
20000` refused a second when 22,781 MiB were free.

**A figure is its own model's.** The peak PyTorch reports is the process's:
in a host that held every model in one process, a load, a release or
another generation that used the device while a generation ran was in that
generation's peak. In the review, Vega generated while CogVideoX-2b loaded
beside it, in a parallel branch, and Vega's figure became 15,045 MB, its own
being 1,898 MB; kept, it then refused every reload of Vega under `memory_mb
= 16000`. The first answer counted every use of the device and kept a
generation's figure only when nothing else had run beside it (the reply's
`overlapped`, now gone), so that a model used in parallel branches could go
a whole run without a figure. With each model in a process of its own, a
process's peak is its model's alone, and every generation's figure is kept,
whatever ran beside it; with `max_concurrent` above 1 too. Another process
on the device is not in PyTorch's figures at all. A model with an offload is not
measured: its call moves its own weights onto the device and off again, so
that its peak is not a figure the need counts, and its release frees nothing
on the device. The figures are PyTorch's allocated
memory. nvidia-smi shows more for each model's process: the cache PyTorch
keeps, which after a large generation is gigabytes until it is given back,
and the process's CUDA context, which the room counts apart (see Each model
in a process of its own).

A load that does not fit, and for which no idle model can be released, is
refused with `no-memory`, with the figures used. For example, with both
models of Vega kept for the run (the weights of 'cogvideox' are
illustrative; Vega's are measured):

```
host 'default' (cuda:0): loading 'cogvideox' needs about 13,400 MB of
weights, and 10,474 MB are left of memory_mb = 20,000 once the 6,282 MB of
weights loaded and the 3,244 MB of the largest generation of a loaded model
are counted. Loaded: vega (3,141 MB of weights, and 3,244 MB more at its
largest generation, last used 2 s ago), vega-tiled (3,141 MB of weights,
and 3,234 MB more at its largest generation, last used 1 s ago). Kept for
the run (residency = "run", which no load releases): vega, vega-tiled. Name
another host for 'cogvideox' in [models.cogvideox] host =, or give the host
more memory.
```

With `residency = "auto"` the same load releases both models of Vega and
loads, and its message, had it still not fitted, would have said "Released
to make room: vega (3,141 MB of weights), vega-tiled (3,141 MB of weights)"
and "It would not fit with every other model released".

Measured on the GV100 with the case of the review, `memory_mb = 20000`, at
1024 by 1024: Vega in float16 6,385 MB (3,141 of weights and 3,244 at its
generation), the same with the VAE's tiling 6,375, and in bfloat16 9,158.
The three load, and the host then holds 20,318 MiB by nvidia-smi: more than
`memory_mb`, because a model's generation is known only once it has run. The
budget keeps room for the largest generation known, and the bfloat16 model's
first added 6,017 MB, where the largest known had added 3,244 (see What
1.5.0 does not do). For the same reason, a generation larger than a loaded
model's earlier ones can take the host past its budget: in the second round
of the review, a model first used at 512 by 512 and then at 2048 by 2048
took a host of `memory_mb = 20000` to 26,928 MiB.

With a process for each model, each process also kept the cache of its last
generation, which the budget counts nowhere: the same case on a GV100 with
ECC off whose memory probe is clean, beside a desktop that held 2,355 MiB of
it, reached 11,893 MiB of the card with `x` loaded and generated, 21,431 with
`y`, and passed 32,000 with `z`, where the check's watchdog (the desktop's
memory and 2 GB more left free) ended it; each process held about 9,500 MiB:
3,141 of weights, its context and some 6 GB of cache. So under `memory_mb`
each model's process now gives PyTorch's cache back after every generation,
within the budget too (`_gives_its_cache_back`), as a Mac's does always: an
idle model then holds its weights and its context, which the budget counts.
Without `memory_mb` the cache stays for that model's next generation, and a
generation is given its room as a load is (`Host._give_room_to_generate`):
before a model generates on CUDA, each other model's process that is idle
and kept the cache of its own last generation gives it back (`device` with
`trim`, through `_device_figures` and its bound, `_DEVICE_READ_S`, a
process that does not answer within it left out and the generation going
on). The generating process keeps its own cache, and a process busy with a
generation, or kept for a firing, is not asked. The room counts each model
as its weights and the largest generation once, so without this the caches
of idle processes were room no count saw: on the stand-ins, three models
of 502 MB with generations of 500 MB on a card of 2,400 MB each loaded and
generated, and the next generation of the first ran out of memory beside
the other two's caches; on a GV100 an idle process of Vega at 1024 by 1024
held 9,538 MiB against 3,840 under a budget. So a model that generates
again and again beside idle models pays nothing after its first picture,
and a switch from one model to another pays once. Measured on a GV100
beside a desktop (Vega twice, two processes of one host, 1024 by 1024, 8
steps, three sessions of each commit interleaved, twelve pictures a case):
four pictures of one model in a row beside the other took 2,531 ms on
average (sd 38) against 2,536 (sd 54) before, the first of the four 2,591
against 2,555; four pictures alternating between the two took 2,568 ms
(sd 78) against 2,510 (sd 32), about 58 ms or 2 % a picture, of which the
other process's answer is about 37 ms (`waitMs`). The card held at most
15,770 MiB against 21,426. The cost is the trim alone
(`torch.cuda.empty_cache`): giving the cache back after every generation,
with a collection first, cost about 345 ms a picture in the review. Under
`memory_mb` and on `mps` each process still gives its cache back after
every generation, and nothing is asked before one. With the change,
the same case on the same card held 6,192, 10,032 and 13,750 MiB after `x`,
`y` and `z` (2,352 of them the desktop's), and at most 23,830 MiB during
`z`'s generation.

Such a generation is said once it has run. After each generation on CUDA
the model's process compares the memory PyTorch in it held of the device
at the generation's peak (`torch.cuda.max_memory_reserved`, the model's
weights and PyTorch's cache included; nvidia-smi shows the process's CUDA
context on top), with what the host's other model processes held as they
last said it (`othersMb`), with
`memory_mb`, or, without it, the device's memory left free at that peak with
`headroom_mb`; the free memory is read after the peak. It is the memory
held, not the memory allocated (which the load's figures are): at 2048 by
2048, Vega's generation allocated 15,633 MB at its peak and held 26,548 MB.
PyTorch keeps that cache until it is given back, and a later generation's
peak would start from it: once the files of a generation past the budget
are written, or of any generation under `memory_mb` (above), the model's
process gives the cache back (a collection, then `torch.cuda.empty_cache`),
so that a later generation is said only if its own peak goes past the
budget. A generation that was refused, cancelled or failed, and leaves the
model loaded, gives it back at the same places: on a Mac the next one would
be measured from what it left. A generation past the budget still gives its files,
and its reply carries `overBudget`: the setting, the limit, the peak held
and allocated, by how much, what the host holds once the cache is given
back, and a message with those figures. The run says it in one line, with the host, the setting
and the file that set it:

```
[wfpy][agent] still: the generation with model 'vega' took host 'gpu' past
its memory budget (memory_mb, set in <work>/.wfpy/connectors.toml): host
'gpu' (cuda:0) went past memory_mb = 20,000 by <N> MB: PyTorch in the host
held <M> MB of the device at this generation's peak (<A> MB of it
allocated), the loaded models' weights included; it gave PyTorch's cache
back after the generation, and holds <H> MB of the device now. It
generated; a larger generation, or another model loaded beside it, may run
out of the device's memory
```

The generation is not refused beforehand: the host knows a generation's
size once it has run, and an estimate from the pixels would be a guess that
the model, its dtype and its options each move. An exact check before a
generation is possible only for a shape the host has seen: the peak a model
reached at a size, a count of images and its options, kept by the host,
would let it refuse a second generation of that shape that would not fit
(see What 1.5.0 does not do).

A generation that runs out of memory anyway fails with `out-of-memory`,
which names the other loaded models the same way, and the model is released
(see Engines). A load that runs out of memory gives back what it had moved
to the device once its error is gone: a collection first (a pipeline and its
hooks hold each other), then PyTorch's cache. A model loaded with an offload
counts no weights, since its weights do not stay on the device; its
generation is not measured either (see Engines).

### Residency

A workflow may use more than one local model on one host: a picture with
Vega, a video with CogVideoX-2b, a picture again. What the host does with a
model between its firings is the model's **residency**, a key of the host's
table (the default for its models) and of a model's table (which wins over
the host's), read from the user's and the workspace's files key by key as the
other keys are. It is not an option of an agent: two agents on one model
share one loaded model, and what the model's room is decided once, where the
machine is described.

| `residency` | what the host does |
| --- | --- |
| `auto` (the default) | keeps the models that fit together. A load that does not fit ends the empty model processes that a release left (each holding its CUDA context and what PyTorch kept), the least recently used first, and then releases idle models, the least recently used first, until it fits; a model in use, a load under way and a release under way are waited for; a load that would not fit with every other model released is refused with `no-memory` at once, releasing nothing. A model whose release would not lower what the load needs (one with an offload, whose weights are off the device) is never released for room |
| `firing` | releases the model once its generation ends and no other generation of it is in flight or waiting. Each firing loads its model: 2.3 to 3.5 s for Vega and 7 to 9 s for CogVideoX-2b on the GV100 (below). For a device shared with something the host cannot see: a local LLM server on the same GPU, or a Mac, whose CPU and GPU share one memory |
| `run` | keeps the model loaded until the run ends, as wfpy did before residency: a load that does not fit beside it, its own largest generation counted, is refused, and no load releases a model kept for the run |

The names say what keeps a model loaded: nothing but the room (`auto`), its
firing (`firing`), the run (`run`). A loaded model has the residency of its
last load, except that a load that said `run` keeps it for the run whatever
a later load says.

**Never a model in use.** A model is in use while a generation of it runs or
waits for its lock or a slot, and between a firing's load and that firing's
generation: the client puts a token of the firing (`firing`) in both
requests, and the host keeps the model for that generation, 30 s at most
(`RESERVED_S`, for a firing that ended before its generation). Past it, the
hold lapses: the model may be released for room, and a model of residency
`firing` is released then, as its firing's end would have. A model in use
is never released for room. A load that needs the room a model in use holds
sends `waiting` with `for` `room` and the models it waits for (`holders`),
and waits, under the `waiting` bound of the client (`wait_timeout_s`); when
the room is there it sends `loading` again, and its load's time does not
count the wait (`roomWaitMs` gives it).

**Each wait under its own bound.** A load's `load_timeout_s` counts its own
loading only. The client bounds each waiting phase of a load, from a
`waiting` event to the next `loading`, by `wait_timeout_s`, and one load can
have two: a second firing of a model whose first load waits for room waits
on that load (`waiting`, `same-model-load`), and once that load is served
it may wait for room itself, if the model was released in between. The host
says `loading` only when the load starts, or when it joins a load of the
same model that has started. In the review, a second load of a model whose
first load waited for room said `loading` before it blocked on the first,
spent its `load_timeout_s` in that wait, and the client then killed the
host.

**A release is room that is coming.** A model taken out of the pool keeps
its weights on the device until its release ends: the need counts them, and
a load that needs their room waits for the release (`holders` `releasing`)
rather than being refused. That holds for a load of the same model too: its
old instance's weights are counted until their release ends, beside the new
one's. Each release is counted by its instance, not by the model's key: the
first version counted it by key, so a model loaded again and released while
its first release still ran left the device's count raised for the host's
life, and every later generation on the host was said overlapped and gave
no figure. In the review, a load that arrived while a model
of residency `firing` was being released after its firing was refused with
`no-memory`, though the room was there a moment later. A release takes 414
to 604 ms for Vega and 837 to 979 ms for CogVideoX-2b on the GV100 (the
`release` request's own time, three each), after which the host holds 400
MiB by nvidia-smi, its CUDA context.

**Each in turn.** Loads that wait for room wait in the order they came, and
only the first is served: a load that would fit waits behind the first
waiter all the same (first come, first served). A load or a generation of a
model that the first waits for, sent without that model's token, waits
behind it (`waiting`, for `room`, the holder with `holds` `turn`). Without
that, two models that do not
fit together, fired in parallel in a `loop()`, could each be released by the
other's load between its own load and its generation, again and again, or
one could keep the room by firing again and again while the other waited for
`wait_timeout_s`. The tests fire two such models in parallel three times
each, in the workflow's scope and in a `loop()` body: every firing gives its
file, in seconds.

**What a release keeps.** A model's figures (its weights on the device, its
largest generation, its load's time) outlive its release: the estimate gives
them, `overBudget` is said with them, and its next load is checked with
them, its largest generation counted to make room, and to refuse it only
beside a model that takes room and stays (see The memory budget). A figure measured beside other work on the device is not
one of them. A LoRA is loaded into the model again at the
next call that names it, and the image-to-image and inpainting forms are
made again from the new pipeline (`from_pipe`), since a release drops them
with the model. A generation that finds its model released (by another's
load, between its own load and its request, past its 30 s) is answered
`released`, and the client loads the model again and sends it again, as for
a model released after an error (`RELOADS_AT_MOST`).

A reload hands the library the same seed and request again. On the machine
named above, on the card with a memory fault with the guard and on the card
whose memory probe is clean with nothing held back, a reload gave the same
file; whether it does elsewhere is the library's and the card's (see "A seed
is handed to the library as it is" above). The differences measured before
on the card with a memory fault (within one
host, the first generation against the later ones; a reload moving to
another stable value, a mean of 0.14 to 0.2 of 255 on Vega, 2.7 with a LoRA,
pixels up to 176 apart; the first call after a LoRA's load against the next;
two models resident against one) are where a weight, a LoRA's weight or an
activation lands on its two faulty regions, which a load, a release and
another model's load move.

**A release gives the memory back.** The host drops the pipeline and its
forms, collects, and gives PyTorch's cache back (`torch.cuda.empty_cache`,
and on a Mac `torch.mps.empty_cache`: without it PyTorch's MPS allocator
keeps a released model's memory for its own next tensors, and no other
application gets it back); the release's reply says what PyTorch in the
host holds of the device then (`memoryNow`; on MPS the allocator's
`torch.mps.driver_allocated_memory`, its cache included): 20 MB after a
release of Vega or of CogVideoX-2b on the GV100 (below); 10 MB on the Mac
(round 6), whose `footprint` of the process fell to 0.41 GB.

**What the run says.** Before a host's first load, the run tells it the
models the run can ask for, with a new request, `estimate`: every `local`
agent of the plan, in nested workflows and in `loop()` and `if_()` bodies
included, grouped by host. A nested workflow's agents are resolved with the
run's options, as they are when they fire; an agent whose model the run
cannot resolve is said in one line ("not in the estimate of the run's local
models: ..."), and its firing fails with the same error. A host with one
model of the run is not asked, and nothing is said: nothing is released for
room there. The host answers without loading or downloading anything. The
firings of the run that reach the host while the estimate is asked wait for
it, so that every load on the host comes after it; the wait is bounded as
the estimate is. The room the estimate gives is less the weights of the
models of other runs in the host. The run prints two lines, once per host
(the figures here are placeholders; the measured lines are below):

```
[wfpy][agent] model host 'gpu' (cuda), the run's local models: vega (<W> MB
of weights, no generation seen yet); cogvideo (<W> MB of weights, no
generation seen yet); room <R> MB (<F> MB free on the device, and 0 MB the
host's PyTorch holds unused, less headroom_mb = 2,048)
[wfpy][agent] model host 'gpu': they fit together (<N> MB in <R>), and
stay loaded together; residency = "auto", wfpy's default
```

The verdict is one of: they fit together and stay loaded together; they do
not fit together, so an idle model is released when another needs its room
and loaded again at its next firing, with each load's time where it is known;
they do not fit together and a load that does not fit is refused (`run`);
each model is released once its firing ends (`firing`); or whether they fit
is not known, and why. A model not in the cache is said as such (its weights
are not known before its download), one with an offload as counting no
weights on the device, and a model whose files the host cannot read with the
reason. The host is still started at the first firing that needs it, the
estimate is sent then, and a model on a branch not taken is never loaded.
The estimate counts no generation of a model that has not run: "no
generation seen yet". A model that has run in the same host is given with its
generation and its load's time.

A firing whose load released models says so, one line for each (its weights,
its largest generation, how long it had been idle), and a firing that loads a
model released before says when, why and how long the load took ("loaded
vega again in <T> s; it had been released to make room for 'cogvideo', <S> s
before"). A model released after its firing says "released vega after its
firing (residency = "firing", set in ...)".

At the run's end, when a model was loaded again on a host, the run says
what the alternation cost, one line for each such host, and what can be set
instead; no line when nothing was loaded again. Measured, with a picture of
Vega and a video of CogVideoX-2b fired in parallel for each of two subjects
under `memory_mb = 15000`:

```
[wfpy][agent] model host 'gpu': models were loaded again 2 times in this
run, 10.5 s of loading in all; to keep them loaded, give the host more room
(memory_mb in [hosts.gpu]), set residency = "run" in a model's table, or
order the firings so that each model's come together
```

**On a Mac (`mps`).** A model's process says what it holds as a CUDA
process does, from PyTorch's own figures for the process: the Metal
driver's allocation (`torch.mps.driver_allocated_memory`, which, as its
docstring says, includes PyTorch's MPS cache and what MPS and MPSGraph
allocate of their own) in place of CUDA's reserved memory, and the tensors'
(`torch.mps.current_allocated_memory`, no cache in it) in place of CUDA's
allocated memory. It makes no context (`contextMb` 0, `contextFrom`
`mps`). PyTorch keeps no peak on `mps`, so a generation's figure is the
driver's allocation read before the call, at each step's end and at the
generation's end, less the first (`_Peak`): the MPS allocator keeps a block a
tensor gave back in its cache until the cache is emptied, so the reading at
the end holds the decode's peak (assumption b below), and the reading at a
step's end holds a step's activations that the allocator gave back to the
system before the end: past its low watermark it collects its cached blocks
before a new allocation (`MPSAllocator.h` calls the low watermark a soft
limit kept by that collection; the stand-in does the same under
`WFPY_STUB_MPS_LOW_WATERMARK_MB`, and how a real run does it is measured by
round 7). A video's ports are each the same call, whose blocks the next port
takes from the cache, so the reading at the end holds every port's decode.
Then:

- after each picture or video the process gives its cache back
  (`torch.mps.empty_cache`), where on CUDA only a generation past the budget
  or under `memory_mb`
  does: on a Mac that memory is the machine's own, and the Mac's round 6
  saw two idle processes of Vega hold about 12 GB each (`footprint`) against
  3,141 MB of weights, and 0.41 GB once released. The cost is the next
  picture's: its allocator asks the driver for its memory again. That cost
  is measured on the Mac (round 7), not here;
- with `memory_mb`, the host counts the models' weights and their largest
  generations, as measured, against it, releases or refuses as on CUDA,
  counts an empty process by what the driver holds for it (ending one for
  room when that lowers the need), and says a generation that took the
  host past it (`overBudget`, and the run's line: "PyTorch in the model's
  process held N MB of the Mac's memory (mps) at this generation's peak");
- without `memory_mb`, nothing is checked before a load, and no generation
  is checked after it: the machine's free memory is not a figure PyTorch
  gives, so there is nothing to hold `headroom_mb` to. The estimate says
  that whether the models fit is not known, and `auto` keeps every model as
  `run` does;
- `firing` releases each model after its firing whatever the figures.

What a process holds beside PyTorch's MPS allocations (the interpreter and
its libraries: 0.41 GB of `footprint` for a released model's process in round
6) is not counted, as a CUDA process's own RAM is not, though on a Mac it is
the same memory. No model on `mps` is left out for an offload: diffusers'
offloads move the weights between the CPU's memory and a GPU's, which on a
Mac are one memory, and an offloaded model asks no room, so a load with an
`offload` other than `none` is refused on any device but CUDA (`bad-options`)
before its pipeline is made (round 7's case 2f runs it on the Mac). A Mac's process answers `device` with no figure
(the room on `mps` is `memory_mb`'s, counted from what each process said
after its last load, generation or release) and gives its cache back itself,
after each generation and each release: a `trim` is CUDA's only.

On the CPU nothing is measured: PyTorch gives no figure of its own there,
and the host counts the weights against `memory_mb` only.

What the Mac has to confirm, since no Mac runs here (the stand-ins of
`engines/diffusers/tests/model_host_stubs` hold the rest), each with the case of the Mac's
round 7 (`mac-kit/PROMPT-7-MODEL-HOST-FAULTS.md`) that measures it:

- (a) that `driver_allocated_memory` and `current_allocated_memory` are in
  the Mac's PyTorch (2.16.0 in round 6) with the meaning above: case 2c
  (`figures.py`), which prints both around each call;
- (b) that the readings at each step's end and at the generation's end hold
  the call's peak: case 2c's thread, which reads the driver's figure every
  5 ms during each call, its largest set beside the host's readings, at
  512x512, at 1024x1024 and under a low watermark
  (`PYTORCH_MPS_LOW_WATERMARK_RATIO`);
- (c) that `empty_cache` brings the driver's figure, and `footprint`, down
  to about the weights after a picture: cases 2c and 2b;
- (d) what giving the cache back costs the next picture: case 2c's
  alternating calls, after a warm-up call, each following an `empty_cache`
  or not, and case 2a's three pictures before and after the change;
- (e) that what the driver holds for an empty process, which the host
  counts as its hold and ends it for, is what ending it frees: case 2e,
  the `heldMb` of an ended empty process against its `footprint` before
  its end.

**Measured.** On the GV100 of 32 GB, with torch 2.14.1 and diffusers 0.43.0,
a workflow laid out as the shipped skills say: a picture with Segmind Vega
(768 by 768, 20 steps), then a video with CogVideoX-2b (9 frames, 8 steps),
then a picture with Vega again, each firing after the one before. The host's
memory is nvidia-smi's figure for its process, sampled each second; it
includes the CUDA context (about 400 MiB). Every output was written, none
black or of one colour (the video pale, as CogVideoX-2b is at 8 steps).

| run | what the run said | Vega's loads | CogVideoX's load | host's memory |
| --- | --- | --- | --- | --- |
| room for both (no `memory_mb`, `auto`) | 15,866 MB of weights in a room of 29,829 MB; nothing released | one, 3.2 s | 7.2 s | 25,052 MiB at the video's peak, both models loaded; the last picture loads nothing; 34 s in all |
| `memory_mb = 16000`, `auto` | the weights fit (15,866 MB in 16,000), but no generation is counted yet; Vega (1,898 MB at its generation) released for CogVideoX, CogVideoX (2,869 MB at its generation) released for Vega, 1 s idle; the video went past the budget by 4,194 MB (20,194 MB held at its peak), said in its line | 3.5 s, then 3.1 to 3.2 s again, 22 s after its release | 8.5 to 9.0 s | 20,576 MiB at the video's peak; 400 to 402 MiB after each release (PyTorch held 20 MB); 40 s in all |
| `residency = "firing"` | each model released after its firing | 3.5 s, then 2.3 s again | 7.0 s | 20,576 MiB at the video's peak; 400, 402 and 456 MiB after each firing; 38 s in all |
| two subjects, Vega and CogVideoX-2b fired in parallel for each, `memory_mb = 15000`, `auto` | they do not fit together (15,866 MB in 15,000); CogVideoX waited while Vega loaded, Vega waited for CogVideoX's turn, each released for the other; "models were loaded again 2 times in this run, 10.5 s of loading in all" | 3.4 s, then 3.1 s again | 8.4 s, then 7.4 s again | 20,576 MiB at a video's peak; 400 MiB at the least; 57 s in all |

The review's case of a generation beside a load, run again after the fix
(`memory_mb = 16000`, `residency = "firing"`, a generation of Vega of 12
steps while CogVideoX-2b loads, three rounds): each generation of Vega is
said `overlapped` and gives no figure, every reload of Vega is accepted, and
a generation of Vega alone then gives its figure (929 MB at 512 by 512).
With each model in a process of its own, the generations beside the load
give Vega's own figure, and `overlapped` is gone.

A release gave the device back all but the CUDA context, between two
samples a second apart: from 5,796 to 400 MiB for Vega, and from 15,726 to
402 MiB for CogVideoX-2b (in the run of `memory_mb = 16000`). What
`firing` costs here is one load of Vega, 2.3 s, against a run of 38 s; a
model of longer loads costs more each firing.

### Lifecycle

- **A host starts at the first firing that needs it, never at plan build.**
  `wfpy plan`, the sidecar, and a run that fails before the agent fires load
  nothing. A model on an `if_` branch that is not taken is never loaded. A
  resume that replays every firing of a model from the journal never starts its
  host. The first firing pays for the start and the load: the host's start, the
  start of the model's process with its libraries (4.6 to 4.8 s on the
  GV100), and 2.1 to 4.2 s for Vega's weights (measured).
- **A run tells each host its models before the first load.** The plan's
  `local` agents, nested workflows and control bodies included, are listed
  by host at `execute_plan` (`LocalModels`); on a host with more than one of
  them, the first firing sends `estimate` before its load, the other firings
  that reach the host meanwhile wait for it, and the run prints the two lines
  of Residency. Nothing is loaded by it, and the host still starts at that
  firing. The estimate reads each model's files in that model's process, which
  it starts, two at once at most, and which stays for the model's first
  load: on such a host the processes' start shows in the estimate, before
  the first `loading`, where it showed in each first load before. A
  host that does not answer holds the estimate for the firing's `timeout_ms`
  and `cancel_grace_s` at most; the run then says "no estimate of the run's
  local models", leaves the host as it is, and the load goes on under its
  own bound (`load_timeout_s`), which stops a frozen host. With one model on
  a host nothing of this happens.
- **A host ends with the last run in the process.** `run()` counts the runs in
  progress: `run_started` before `execute_plan`, and `run_finished` in its
  `finally` (`runner.run`). When the count
  returns to zero, wfpy closes every host's stdin, waits 10 s, and then ends any
  host that remains. It is a count rather than a flag because a process may run
  several workflows at once. Nothing in wfpy does this today (see What
  exists), so it is new code.
- **An interrupted run cancels its own generations.** `execute_plan` keeps
  the requests the run has on its hosts (`Generations`, one per run, shared by
  its nested workflows). On a Ctrl-C, before the executor waits for the
  firings in flight, it wakes each of them: a generation is cancelled at the
  end of its step, with the usual grace and kill, and a load in progress is
  cancelled without a wait. A download stops at once, since the host kills the
  process that downloads; a load that has not begun its download does not
  begin it; and one in the library's load, which offers no point at which to
  stop, ends with the model's process, which the host kills; the host and
  its other models go on, and the next firing loads the model again. A
  Ctrl-C while a download past its limit is being stopped kills the host. A run interrupted in the middle of a 100 s
  generation raised `KeyboardInterrupt` 100.7 s after it started; it now
  does after 1.0 s, the two steps of 200 ms before the interrupt included.
  Another run in the same process keeps its host and its generations, unless
  a host ignores the cancel and has to be killed. A Ctrl-C raised in a
  generation's own wait does the same, where a program fires one on its main
  thread (every firing of `run()` is on a worker's). The cancel
  is sent, the generation is waited for up to the grace, the model's
  process is killed if it ignores the cancel (the host if the host does not
  answer), the outputs are removed, and the interrupt goes
  on. A second Ctrl-C within that grace kills the host at once. The waits
  of the client that the main thread can be in hold no lock that another
  thread takes while they sleep: a `KeyboardInterrupt` comes between any two
  instructions of that thread, and in `threading.Condition.wait` or
  `threading.Event.wait` it can come after the lock is given up and before
  it is taken back (then `RuntimeError: cannot release un-acquired lock`
  replaces it, and nothing is cancelled), or just after the lock is taken
  (then the lock stays held, and the host's reader blocks for ever). A
  waiter sleeps on a lock of its own, which the reader releases, and reads
  the request's state without a lock (not on a `queue.SimpleQueue`, whose
  first `get` with a timeout CPython 3.10, 3.11 and 3.12 were found to
  leave blocked for minutes under SIGINTs, 1 or 2 times in 20,000 on each,
  and 3.13 and 3.14 never); a lock held across a span is held by a token that
  the span's `finally` gives back in one call into C. A lock taken for a few
  lines is taken by `with` on a `_Guard`, not on a `threading.Lock`: from
  Python 3.14 a `with` calls `__enter__` as a call of its own, and an
  interrupt handled as that call returns is outside the `with`, the lock
  taken (2,264 of 5,000 interrupts of a loop of `with lock:` on 3.14.4, none
  on 3.10 to 3.13). A `_Guard`'s `__enter__` is Python and gives the lock
  back when the interrupt comes after the acquire; a call from Python to
  Python has no check as it returns, unless a frame evaluator of PEP 523 (a
  debugger's or a profiler's) is installed, which makes it a return from C
  and reopens the window on 3.14. Each wait sleeps 0.1 s
  at a time (`_INTERRUPT_POLL_S`): on a free-threaded Python, a SIGINT that
  reaches the main thread just before it sleeps does not wake it, and would
  be raised only at the end of that sleep, the grace's or `timeout_ms`'s. A
  run interrupted while its host starts stops the start at once and kills
  the host it was starting; one table's start does not hold another's. A run
  interrupted while it waits, for a host being closed or for another run's
  start of the same table, stops waiting at once and starts no host; the
  close or the start it waited for goes on.
- **A run that fails** (not an interrupt) lets its firings in flight end as
  they would, so it can wait as long as a generation's `timeout_ms` plus the
  grace, where a conversing agent's default was 120 s. The generation's file
  is in the checkpoint's queues, and a resume carries on with it.
- **A host being closed is not handed out.** A run that starts while the
  last run closes the host waits for that host to end, bounded by the close's
  own limits (10 s for the lock of the writes, 10 s for the exit, then a
  kill), and starts a new one: two hosts of one table never hold a model at
  once. A host whose process has exited holds no model: it is replaced at
  once, without a wait. The end of a run leaves a host being closed already
  to the close under way, so a run interrupted while it waited for that close
  does not wait for it again; wfpy's exit still waits for every host. A
  request written to a host whose stdin is closed fails at once with
  `ModelHostDied`.
- **A run left in a daemon thread when the interpreter exits is not
  interrupted.** The interpreter waits for the threads of every executor
  before it runs the exit handlers (`concurrent.futures` joins them from
  `threading._register_atexit`, which is private, and no public hook runs
  earlier), so the process waits for the generation in flight to end, 100 s
  in the measure above, and wfpy's exit handler then closes the hosts.
- **However a host ends** (closed, killed, or dead), its three pipes are
  closed, its reader threads end, and the registry forgets it: the registry
  holds the running hosts only. 200 runs in one process leave the count of
  descriptors, of threads and of `ModelHost` objects where it was; it grew by
  two descriptors a run before.
- **Nested workflows** run in the parent's process through sub-plans
  (`_step_workflow`, `_run_sub_plan`), so their agents use the same hosts.
- **Children started as `wfpy run` subprocesses** (the advanced examples) are
  other processes, with their own hosts and their own copy of a model. On one
  GPU, a parent and a child that name the same model hold it twice (see What
  1.5.0 does not do).

### Configuration

There are two kinds of settings, kept in two places, in the way ACP already
splits its settings between the decorator and its connector:

- **In the decorator: what the node makes.** The model, given as a name, a hub
  id or a folder, and the options.
- **In `connectors.toml`: where it runs.** Two new kinds of table sit beside
  `[connectors.<name>]`. They live in the same two files and follow the same
  precedence (`connectors.load_connectors`): the user's file is read first,
  then the workspace's `.wfpy/connectors.toml`. A later table overrides an
  earlier one of the same name, key by key.

```toml
# ~/.config/wfpy/connectors.toml: this machine
[hosts.default]
python = "/data/venvs/diffusers/bin/python"   # Python 3.11+, the PyTorch build for this GPU
device = "cuda:1"
env = { HF_HOME = "/data/hf" }

[hosts.cpu]
python = "/data/venvs/diffusers/bin/python"
device = "cpu"
threads = 8

# .wfpy/connectors.toml: the project
[models.vega]
engine = "diffusers"
model = "segmind/Segmind-Vega"
revision = "7714c4363e5856ff974a4f4b068e8691f26d0b40"
variant = "fp16"
dtype = "float16"
host = "default"
```

| `[hosts.<name>]` key | default | meaning |
| --- | --- | --- |
| `python` | `WFPY_MODEL_PYTHON`, else wfpy's interpreter | the host's interpreter |
| `device` | `auto` | `cuda`, `cuda:N`, `mps`, `cpu` or `auto` |
| `env` | none | variables added to the host's environment (`HF_HOME`, `CUDA_VISIBLE_DEVICES`) |
| `threads` | PyTorch's default | CPU threads (`torch.set_num_threads`) |
| `max_concurrent` | 1 | generations at once on the device |
| `memory_mb`, `headroom_mb` | none, 2048 | the memory budget |
| `residency` | `auto` | what the host does with its models between firings, the default of its models: `auto`, `firing` or `run` (see Residency) |
| `load_timeout_s`, `cancel_grace_s`, `wait_timeout_s` | 900, 30, 3600 | the limits on a load (its downloads not counted), on a cancel, and on the wait for a model or a slot |
| `download_stall_s` | 300 | a download (a pull, a run's download before a load, a LoRA's) with no figure of its progress rising for that long (bytes on disk, received, written, files done, bytes held to their hash) is stopped; never bounded by its length (see Downloads); 2 s or more, refused below |

| `[models.<name>]` key | default | meaning |
| --- | --- | --- |
| `engine` | `diffusers` | on `local`, `diffusers`, `fake`, or an engine that an `[engines.<name>]` table or an installed package gives (docs/proposals/engines.md); `http` on `http-media` |
| `model` | the table's name when it is a hub id (`[models."org/vega"]`) | a hub id or a folder; the server's model name for `http` (the table's name if absent). A table with no `model`, no `engine = "fake"` or `"http"` and no hub id for a name defines no model (see Downloads) |
| `revision`, `variant`, `dtype` | none (the hub's default branch), none, `auto` | what is loaded (`auto`: float16 on CUDA and MPS, float32 on the CPU); `dtype` may be a table by part, `{ default = "bfloat16", vae = "float32" }` (see below) |
| `offload`, `vae_tiling` | `none`, `false` | memory savings for large models: `model`, `sequential` or `group` CPU offload, on CUDA only, and the VAE's tiling (see Engines and Video) |
| `host` | `default` | the `[hosts.*]` table it runs on |
| `residency` | the host's | `auto`, `firing` or `run`, over the host's (see Residency) |
| `download` | `false` | whether this machine allows a run to download it; read from the user's file only (see Downloads) |
| `token_env` | none | the variable that holds a Hugging Face token, for a model that needs one; in a workspace's file, the hub's own (`HF_TOKEN`) only, for the hub, through a host that the file did not change (see Trust and safety) |
| `endpoint`, `api`, `api_key_env` | none, `openai`, none | for `engine = "http"`: the server's base URL, its dialect, and the variable that holds its key (see The HTTP media transport) |

A table of `engine = "http"` takes `engine`, `model`, `endpoint`, `api` and
`api_key_env` and no other key (`connectors._HTTP_MODEL_KEYS`): a key of a
loaded model (`revision`, `host`, `download`) is refused, and so is an
endpoint that is no base URL, a dialect wfpy does not know, and an
`api_key_env` that is not a variable's name. A local agent that names such a
table is refused at its firing, and so is an `http-media` agent that names a
table of another engine.

Every key of the two tables is acted on, and one that a table does not take
is refused, so that a key written is never read and ignored. `threads` sets
PyTorch's CPU threads when the diffusers engine is first used; `memory_mb` is
the memory budget of a load on any device and `headroom_mb` of one on CUDA
(see The pool in the host); `residency` is what the host does with a model
between firings, any other value than its three refused with the file and
the table (see Residency); `vae_tiling` tiles the VAE, or says in the load's line that the
pipeline has no VAE that tiles; `download` and `token_env` are described under
Downloads. `download = true` is read from the user's file only: a
workspace's file that sets it is refused when its table is read, and one
that sets `download = false` denies the project the download, over the
user's `true`. `threads` must be 1 or more, `memory_mb` more than 0,
`headroom_mb` 0 or more, and `token_env` the name of a variable. The fake engine's table
refuses `download` and `token_env`, since it downloads nothing; on it
`dtype`, `offload` and `vae_tiling` are part of the loaded model's key, and
that is all they do.

`dtype` is one dtype for the whole model, or a table by part:
`dtype = { default = "bfloat16", vae = "float32" }` loads the VAE in
float32 and every other part in bfloat16 (`default` left out is `auto`).
diffusers loads each part at its own (`DiffusionPipeline.from_pretrained`'s
`torch_dtype` as a dict, which the engine always gives with its `default`:
a part a dict without one leaves out is loaded at float32). A part runs at
another dtype only where the pipeline's code casts what goes into it and
what comes out of it, so a part is taken only for a class and a part the
engine's table holds (`PART_DTYPES`, each entry the library's line that
casts, which the drift check holds): `WanPipeline`'s `vae`, and
`WanImageToVideoPipeline`'s `vae` and `image_encoder` (transformers' CLIP
casts its input to its own dtype, and the pipeline its output to the
transformer's). Every other class and part is refused before any weight
is read (`bad-options`), naming the parts that can, and the model's one
dtype is the way: SDXL's decode does not cast its latents to its VAE's
dtype, so its VAE in float32 fails at the first decode on CUDA and is cast
back to float16 on `mps`, and its own upcast of a float16 VAE is what it
has. A part the pipeline has not is refused naming the parts it has. A
workspace's `dtype` overrides the user's part by part, as `env` does: a
string is the `default` part. The parts are in the model's key, the
weights are counted at each part's dtype (the load, the estimate, and
`inspect --dtype`), the load's reply and line say them (`dtypeParts`,
`float16, vae at float32`), and a one-colour output names the dtypes in
force and the parts the pipeline takes one for.

A host's `python` and `env` are trusted as a connector's `command` and `env`
are, but that a host the project gives either carries no secret (see Trust and
safety): a project checked out with a `.wfpy/connectors.toml` names an
executable that wfpy runs, with that environment, and its tables override the
user's key by key. A `python` that is a bare name is looked up on the `PATH`. One that is
a relative path (it has a slash) is the project's, resolved against the folder
that holds `.wfpy`; the user's file has no such folder and refuses one. An
interpreter that cannot be started fails the firing with a message that names
the agent, the host's table and the file that gave the interpreter.

An agent's `model=` is resolved in this order:

1. the name of a `[models.*]` table;
2. `fake` or `fake:<label>`, which selects the fake engine (see Engines);
3. a folder that exists;
4. a hub id (`organisation/name`).

Any other name is refused before a host is asked of it, at the firing, by
the run's estimate and by `wfpy models pull`, with the tables there are: it
would otherwise be asked of the hub as a repository nobody wrote as one.

A table's name takes precedence over a hub id, so a workspace can pin the
revision of a model that a workflow names by its id. A key that a table does
not take is refused, with the file and the table named, in the way
`connectors._from_table` refuses a bad `stuck_timeout_ms`.

`connectors._read` reads only the `connectors` table of a file today. It is
generalized to read any named kind of table (`connectors`, `hosts`, `models`)
from the same files. `wfpy connectors` is joined by `wfpy models` (below).

### Downloads

This section makes decision 4 exact.

**A download's progress.** The download process asks the hub what it will
fetch before it fetches it: the same call, `snapshot_download` (which
diffusers' `DiffusionPipeline.download` makes, by the name it bound at its
import, after the process has put its own in its place) or `hf_hub_download`
(a LoRA's file), with `dry_run=True`, whose `DryRunFileInfo` gives each
file, its size where the hub gives one, and whether it is in the cache. It
then makes the call with a `tqdm_class` of its own, which draws nothing and
counts what the hub's bars are given: the bytes written (a snapshot's
`Reconstructing ...` bar, to which each file adds its size and its bytes,
or a file's own bar) and the bytes received (a bar whose description says
`downloading bytes`: a snapshot's, which `http_get` feeds with each chunk
over plain HTTP as it writes it, so that it equals the bytes written, and
the Xet downloader with what it receives, which can run ahead of them or
stay below; a LoRA's single file over HTTP has no such bar, and its
`bytesReceived` is null). A file is done when its link in the snapshot is
there. `percent` is cut to one decimal, never rounded up, and is 100 only
once every byte and every file is there. The process says this to its host on its stdout
every `DOWNLOAD_SAMPLE_S`; the host measures the speed over the last
`RATE_WINDOW_S` and sends the fields above. A size the hub does not give
leaves `percent` and `secondsLeft` null: no total is made up. A
huggingface_hub without `dry_run` or `tqdm_class` is called as before, and
the events have `bytes` alone. The dry run is requests of its own: it does
not write the hub's listing of the repository into the cache, so the call
that follows lists it again, and each file's metadata is asked twice. For a
repository of five files over plain HTTP the real huggingface_hub 2.8.0,
against a stand-in server on 127.0.0.1, made 19 requests with the dry run
(10 `HEAD`, 4 calls of the API, 5 downloads) where it made 12 without (5,
2, 5), measured in review: about two more for each file, against the hub's
limit on `resolve` requests, and no more bytes. With `HF_HUB_OFFLINE=1`
the dry run raises, is passed over, and nothing is asked; `models list
--check` and a run not allowed to download start no download process and
make none. `wfpy models pull` and a run say the plan in
one line before the first byte, then how far it is: on a terminal one line
rewritten in place each second (`_stdio_runtime.status_line`, which the next
line anyone writes through `say` or a kept stream, its `writelines` and its
binary buffer included, takes the place of, and which is written again under
it), elsewhere (a pipe, a file, `TERM` unset or `dumb`, a program that calls
`run()`) a line every `PROGRESS_LINE_S`; then the size, the time and the mean speed. A
model already whole is said at once, with no download. `wfpy models pull
--json-lines` gives the same as lines of JSON (`start`, `progress`, one
`end` that is `done`, `stopped` or `failed` with its `code`), and its words
are `docs/model-downloads.md`; a reader of those lines that goes away stops
the pull as a Ctrl-C does (`cli._PullJson.line`, on stdout kept).

**What a stop leaves.** Every end of a download that is not its success (a
Ctrl-C, the terminal or the IDE's window closed, a kill of wfpy or of the
host) removes the hub's own partial files (`*.incomplete`), as said below;
the files it completed stay in the cache, linked from the snapshot, and
what it had of each file in flight stays in a partial file of wfpy's. The
next pull of the same model asks the hub again, finds those files in the
cache (its dry run says so, and the plan line says how much), fetches the
others, and goes on with each file in flight from the bytes kept.

**What belongs to whom.** A partial file is its blob's: its etag names it,
and a pull removes only what its own etag or its own revision's notes name,
holding the file's lock (the hub's own) for the removal; a note is its
download's own file, so no two downloads write one, and `models list
--check` and `--discard` read every note of the model.

**Going on from the bytes kept.** A model's or a LoRA's download fetches its files over
plain HTTP: the download process sets `HF_HUB_DISABLE_XET=1` for itself
(`WFPY_DOWNLOAD_XET=1` keeps Xet), because the Xet downloader keeps nothing
of a file it did not finish (hf_xet 1.8.2's `XetConfig()` has
`chunk_cache.size_bytes = 0`: a retry, or a new pull, fetches the file in
flight whole). The process puts `_continued` in place of the hub's
`file_download._download_to_tmp_and_move`, which the hub's download into the
cache calls by its module's name (`_install_continuation`; a hub without
`_download_to_tmp_and_move`, `http_get`'s `resume_size` or `_chmod_and_move`
is left as it is, and its downloads start over as before): each file is
written into `blobs/<etag>.wfpy-partial`, opened to append, and asked of
the server from the first byte not kept (`http_get(resume_size=...)`, a
`Range` request; a server that answers the whole file has it written again
from its start). A file that went on is held to the hub's size and to its
SHA-256 (a 64-hex etag, an LFS file) or git blob hash (a 40-hex etag)
before the hub's own `_chmod_and_move` makes it the blob; one that does not
match is fetched again from its start, once, and said in `restarted`; a
second mismatch fails the download. A partial of the same file under
another etag (the file changed on the server) is removed and said. The
note lists the partials (`partials`: name, path, bytes), `wfpy models list
--check` says them (`partialsKept`, `bytesKept`), and they go with the note
when the model is whole, or by `wfpy models pull NAME --discard` (the `pull` request's `discard`, which downloads nothing and answers `discarded`, the `unfinished` it removed). The host's and wfpy's ends of a download remove
only `*.incomplete`, so wfpy's partial files survive a stop, a kill of the
host's group and the host's end. A LoRA's download goes on the same way (its
`wfpy models pull`, and a run's `fetchLoras`, which goes through the same
download process): its note is a LoRA's (`"kind": "lora"`, the `weightName`
its pull names, read for that pull only, never for a model's of the same
repository), `models list --check` says it on the LoRA's row, and
`wfpy models pull NAME --discard` removes it. The hub library fetches no single file over plain HTTP
past `MAX_HTTP_DOWNLOAD_SIZE` (50 GB in 2.8): such a model is refused at the
plan, naming `WFPY_DOWNLOAD_XET=1`; `_continued` gives the hub's disk-space
warning (`_check_disk_space`) as the hub's own download does. A part is gone
on from only where the etag is a hash; a part longer than the file, a 200 to
a range and a mirror's etag that is no hash each start the file over, said in
`restarted`; a whole part answered 416 is held to its hash.

Proved on this machine against the real huggingface_hub 2.8.0 and a server
on 127.0.0.1 (`wfpy models pull`, through the host and its download
process, stopped by Ctrl-C at about 60% of a 96 MiB file, then run again:
62,914,560 bytes kept, and the second pull asked the server once, from byte
62,914,560, for 37,748,736 bytes; a file changed on the server, fetched
from 0 and said; a corrupted partial, fetched from 0 once and said). Not
proved: that the Hub's own servers answer a `Range` request on the HTTP
route of a file stored with Xet (its `resolve` URL redirects to a CDN), and
what plain HTTP costs there against Xet. The first real pull that is
stopped and run again shows it: its second pull's plan line says the bytes
kept, and a server that ignores the range has the file fetched again from
its start, which `bytesReceived` shows. The
download writes a note in the model's folder of the cache, a file of its
own (`_Tally.note_name`, `wfpy-pull.<hex>.json`; `PULL_NOTE`, `wfpy-pull.json`,
an older wfpy's, is read as one), beside `blobs`, `refs` and `snapshots`,
written beside and renamed; one that cannot be written leaves the download as it is): the
model, its revision and variant, when it began, each file with its size and
its path. The note is never believed over the cache: `wfpy models list
--check` reads which of those files are in the cache now and says the
model's download did not finish, with what is there of what it needs
(`unfinished`); a model that is whole has none, and the engine removes the
note it finds beside a whole model of the note's own revision and variant
(another's whole copy leaves it). A run's download leaves the same note as a
pull's; a LoRA's leaves none. A note that does not read as one wfpy wrote
(a size that is not a number, a path that is absolute or leaves the model's
folder by `..`) is no note: the model is said from the cache alone. The hub's own scan of the cache warns of
nothing and counts nothing of the note, and its delete of the model takes
the note with it (the drift check holds both against the real library).

**Going on with a file from where it stopped** (not built). huggingface_hub
2.8 resumes a file only inside one call: `http_get` asks for the rest
(`Range`) when its connection breaks. Across calls it does not:
`_download_to_tmp_and_move` writes to a name of its own,
`<etag>.<8 hex>.incomplete`, opened `wb`, and removes it in its `finally`;
no later call looks for one. For wfpy to keep a stopped pull's partial
file, it would have to rename it to a name of its own beside the blob, and
at the next pull give the hub's call that file's bytes, which no argument
of `snapshot_download` takes: it would mean calling `http_get` itself, with
`resume_size`, for each file the dry run lists, in place of the hub's own
download, and the Xet downloader, which holds a file in memory and writes
it at its end, would keep nothing worth resuming. The rule would be: keep a
partial file only on a stop by the person (a Ctrl-C, a closed window) and
only for a download over HTTP; list it in the note with its size; remove it
when the model is whole, when the note's revision is not the one asked, and
in `wfpy models list --check`'s look when the file it names is gone. Its
cost is a download of wfpy's own beside the hub's, kept in step with each
release of the hub, and the tests that hold that no end of a download
leaves a partial file (`_no_whole_weights`, `_incomplete(...) == []` in
about fifteen tests of a stop, a kill or a host's end) would hold it for
each end but that one stop.

**A load never downloads unless allowed.** The host loads with
`from_pretrained(..., local_files_only=True)`. If the model is not in the
cache, the firing fails with the code `not-cached`, and wfpy raises with this
message (filled in with the table's name, the id, the revision and the host):

```
illustrate: model 'vega' (segmind/Segmind-Vega at 7714c43) is not in the
Hugging Face cache of host 'default', and this run may not download it.
  Fetch it first:                wfpy models pull vega
  Or let this run download it:   wfpy run illustrate.py --allow-model-download
  Or allow it on this machine:   download = true in [models.vega] of ~/.config/wfpy/connectors.toml
The host looked: segmind/Segmind-Vega at 7714c43 is not in the Hugging Face
cache of host 'default' (/data/hf/hub): <the hub's own reason>
```

A model in the cache whose download did not end is not in it: the hub lists
the commit's files before it fetches them, and writes each one under a
temporary name that it renames once the file is whole, so a download stopped
at any point leaves a snapshot that the hub calls incomplete. The host also
checks that each part of the model that has a `config.json` has a weight
file, for a copy that has no such listing (one copied by hand). A later
download fetches the rest. huggingface_hub 2.8 gives each temporary file a
name of its own and never takes one up again, so a partial file left behind
stays in the cache for good, up to the size of the file. The host removes
those of a download it ends: it stops the download's process (`SIGSTOP`),
waits until it is stopped, reads which files it has open (`/proc/<pid>/fd`
on Linux, libproc on macOS), removes them, and kills it. The files go before the kill, while
the download is stopped: a host killed between its kill of the download and
the removal would take the paths with it, and a dead process has no files
to read. A file is removed only if it is in the Hugging Face cache of the
download, and only if its path still names the file the process holds (the
same device and inode as the descriptor's): the process can hold open a
link to any file, and in a sandbox with a mount namespace of its own, the
path `/proc` gives can name another file. It ends its downloads so on a cancel,
past `download_stall_s`, and when it ends itself by the end of its stdin or its
parent gone, before it exits, within 3 s in all (`DOWNLOAD_END_S`), each
download on a thread of its own, so that one the disk holds takes none of
that time from another: a run
that a Ctrl-C ends closes its host right after the cancel, which it does not
wait for, and the host must not exit first. The first version of the engine
did, and a Ctrl-C during a run's download left the partial file in each of
eight runs of the review's case. A download whose host is gone without
ending it (a host killed or crashed, alone or with wfpy) sees it within a
second (`PARENT_POLL_S`), and is ended the same way. It cannot do that to
itself: it is many threads, and one of them can open a file after it has read
which it has open, and before it ends. So it starts a process, the host's
file in another mode (`<python> -I _model_host.py --end-download <download's
pid> <cache> <partials> <scratch>`, the cache and the partials again for each
place more, about 0.2 s to start), which stops the download, reads and removes
its files and kills it by the host's own code (`_Download.end`), within the same
3 s. That process reads what the download says in the host's place: first each
unfinished file that an engine's own `fetch` has opened, before the stop, then
each that it opens yet, so that one it had closed is removed too. The download
says them on a thread of its own, so that a process that reads nothing does not
hold it past the 10 s below. It ends the programs that the `fetch` started, and
removes the folder the engine works in (`<scratch>`, empty where there is none).
It loads no library, is in the host's process group, which wfpy ends whole when
only the host died, and ends with the download: past 5 s (`END_LATE_S` more) it
kills the download as it is, removes what the download had closed and that
folder, for 2 s at most (`END_LATE_S`), and ends. Nobody has to wait for it: both
are orphans, which the system reaps.
Its command line holds the path of the cache's folder, which any user of the
computer can read in `ps` while it runs (about 0.2 s, 5 s at most once it
runs). Of the download's environment it is given only what a Python needs to
start (`END_DOWNLOAD_ENV`: where its libraries are, and the locale): the rest
holds the person's secrets, the token of the download's server among them, and
it asks no server.
Where no process can be started, or that one has not ended the download within
30 s (`END_FROM_OUTSIDE_S`), the download ends its programs and that process,
removes the same files itself and ends, and a file that another of its threads
opens in between stays.
Until it is ended, the lines it writes for its host have no reader, which its
fetch is not told: the error of such a write was read as the server's
connection, dropped, and the server was asked again.
The end holds for a download the host had stopped, between its `SIGSTOP` and its kill,
when the host died: a stopped process cannot run its watch, and the host,
its session's leader, is not there to continue it. On Linux, the download
asks first (`prctl(PR_SET_PDEATHSIG, SIGCONT)`) to be continued when the
host's thread that started it ends, which is the host's end, since that
thread waits for the download and ends it before it returns; it then names
itself `wfpy-download`, and the host stops only a download of that name, so
that none is stopped before it asked. macOS has no such call: there the
host stops every download before it reads its files, and a host killed
outright between that stop and its kill leaves the download stopped. wfpy kills a host with its process group, which holds the host's
download: on a Ctrl-C while a download is being stopped, to a host that
does not stop within `cancel_grace_s`, to one that does not exit within the
10 s a close gives it, and to the group of a host that died, once it has
read the host's last lines of stderr, which it waits for up to 2 s, or at
once when the host died while wfpy closed it. A download killed so cannot
remove its partial file. On Linux and macOS, wfpy does for the group what the host
does for its download: it stops the group (`SIGSTOP` to the group), waits
until each of its processes is stopped,
reads which partial files they have open, kills the group, removes those
files, and waits for the killed processes to be gone (after which it logs one
warning naming those that are not, and does not wait for them again). All of
it has one deadline, 2.5 s (`GROUP_END_S`), or the end of the waits of a stop
at once, which ends hosts beside its other work; the wait for the stop has
all of that but the last 0.5 s (`GROUP_GONE_WAIT_S`). The removal of the files
after the kill is not in it, and has no limit: it takes as long as the disk
does. While the disk does not answer, `wfpy models pull` waits, and gives up
only at a Ctrl-C more than 5 s (`_KILL_S`) after the second one. `wfpy run`
waits after one Ctrl-C, and gives up at the second. The files that are not
removed by then stay. wfpy does nothing more once it has given up, but its
process, and so the command in the terminal, is gone only when the disk has
answered the removal under way: no signal ends a thread that waits in the
kernel. With one removal held for 14 s by a file system, each of these ends
took the 14 s, on the code before too. A killed process whose
thread waits in the kernel for the disk, in an `fsync`, is gone only once the disk has answered: it runs nothing more, but
its files and its locks are held until then, whatever has ended meanwhile,
wfpy included. Every thread of a process is looked at for this, since its
first one is dead at once. It removes a file only in
a cache the host named for a download, and named as the host said (the
`cache` and the `partials` of its `downloading` event, kept for each host; a
pattern that is not `*.` and a suffix, or whose suffix is a model file's, as
`.safetensors` or `.json` (`MODEL_FILE_ENDS`), removes nothing, since it could
name weights a model's process has open, and the host says so once in its
log), and only while its path names the file the
process held when it was stopped (the same device and inode): a process of
the group can hold open a link to a user's file whose name ends in
`.incomplete`, which the first version removed. `WFPY_GROUP_END_TRACE`
names a file that the end of a group writes its steps to: the way it was
called, the processes and their states, each file read and whether it was
taken, each removal and its result. It reads the group only
for a host it has sent a request that may download; the read costs tens of
milliseconds. A wfpy killed outright kills nothing: its host reads the end
of its stdin and ends its downloads. A partial file can still be left on a
system that is neither Linux nor macOS, or a macOS whose libproc cannot be
loaded, by a kill in the moment after the hub has written a
whole file and closed it, before it renames it, and by a download that a
call blocked in the kernel (a slow or network file system) keeps from
stopping until the deadline (3 s for the host, `DOWNLOAD_END_S`; 2 s for
wfpy): its files are read when the wait ends, and a file it opens after
that read is not removed. The wait was half a second at first, of the same
deadlines. On two spinning disks under load, one of 13,635 stops of a
download that opens a file every fraction of a millisecond took longer, its
threads waiting for the journal of ext4 and for the folder's lock, and it
left the file one of them was opening; the 13,634 others left none. With
the whole deadline, two of 7,266 stops waited 2 s and left none, and one
reached the 5 s that the test gave it and left four; with a minute, none of
1,990 left any, though the disk held four of them for up to 14.5 s. On a
local disk the longer wait makes no stop end later: a thread that cannot stop
cannot end either, and the end of the killed process was waited for as long.
Where a kill ends the wait and a stop does not, it does. With a thread held
so, one Ctrl-C took up to 3.4 s to end the host's group, where it took about
0.7 s before (measured in review; a wait on a network drive can be of that
kind, and none was tried). A download
whose host is gone is stopped by the same code, and leaves a file in the same
cases; before that it read its own files while its other threads ran, and 227
of 240 such ends, of eight threads that write small files, left one, where
none of 240 does now.

**On macOS**, which has no `/proc`, the host and wfpy read the same facts
from libproc (`/usr/lib/libproc.dylib`, through `ctypes`; the host file
stays stdlib only), by the same rule: a file in a cache the host named, and
only while its path names the device and inode libproc gave with it. What
libproc says of a process does not say that a thread of it is still in the
kernel, so the files are read until two reads 10 ms apart agree
(`OPEN_FILES_SETTLE_S`). These two miss a file that the disk takes longer to
open. The thread that opens it waits for its folder, and so does the removal
of another file there: what was read is removed while the process is stopped,
and its files are read again, until a read finds none new or the stop's one
deadline is reached. wfpy, which kills a group by its deadline whatever the
disk does, makes that removal on a thread of its own. The further read costs a
stop about 12 ms.

Measured on these ways answered from Linux, not on a Mac, the old code and the
new by turns under the same load of a spinning disk: of 240 ends of a download
whose host was gone, 14 left files with the first two reads alone, and one
with the further ones, whose stop the disk held past its whole deadline. With
every `open()` held for 0.8 s, 240 of 240 stops left files before, and 10 do
now. The four that a trace shows, all stops by the host, had read no partial
file at all: there was no removal to wait with. A longer time between the two
reads is no cure: with 0.4 s, 13 of 240 ends left files. That a removal waits
as the `open()` does is how Linux's file systems lock a folder; it is not
known of APFS.

| Linux | macOS | what holds |
| --- | --- | --- |
| `/proc/<pid>/fd`: a process's open files, each a path and, by `stat`, its device and inode | `proc_pidinfo(PROC_PIDLISTFDS)`, then `proc_pidfdinfo(PROC_PIDFDVNODEPATHINFO)` for each vnode: its path, `vst_dev` and `vst_ino` | the same rule; a path whose device and inode are not those libproc gave is left alone, so a wrong reading of macOS removes nothing |
| `/proc/<pid>/stat`: a process's state (stopped, dead) and group | `proc_pidinfo(PROC_PIDTBSDINFO)`: `pbi_status` (`SSTOP`, `SZOMB`); `proc_listpgrppids` for a group's members | the same waits for a stop and for the kill |
| `/proc/<pid>/comm` and `prctl(PR_SET_PDEATHSIG, SIGCONT)`: a download asks to be continued at its host's end, and the host stops only one that asked | none | every download is stopped before its files are read; a host killed outright between that stop and its kill leaves the download stopped, its partial file open (and, with the Xet downloader, its memory held), unless wfpy ends the host's group |
| `/proc/self/ns/pid`: the host watches wfpy's pid only in wfpy's pid namespace | no pid namespaces: both sides read none, and the host watches wfpy's pid | as on Linux without a sandbox |
| `os.waitid(WEXITED \| WNOHANG \| WNOWAIT)` | the same on Python 3.13 and later, which also reports a stopped child (probed on the Mac with 3.13); missing before 3.13, as Python's documentation says (not probed on the Mac) | only an exit, a kill or a core dump ends a host; before 3.13 the exit is seen by reaping (the row of the table of limits) |

A stop holds each thread of a process when it next leaves the kernel: a
thread blocked in an `open` completes it first, and a file it opens after
the read is not removed (the limit of the deadline above). On Linux,
`/proc/<pid>/stat` gives the state of the process's first thread only, and
a download is many threads (the hub's pool of eight): the host and wfpy
wait until every thread of `/proc/<pid>/task` is stopped or dead, the list
read anew each time (`_every_task_stopped`). Waiting for the first thread
only, about one stop in ten of a process whose other threads open files
missed a file. macOS says the process is stopped (`pbi_status == SSTOP`)
from the moment of the signal: xnu's `psignal_internal` sets `SSTOP`, then
suspends the task, which waits only for the threads on a CPU; a thread
that was preempted in the kernel, or asleep in a system call, finishes it
later and parks on its way back to user space. libproc says no more (a
parked thread reads `WAITING`, as one asleep in a system call does). So on
macOS the host and wfpy read a stopped process's files until two reads
`OPEN_FILES_SETTLE_S` (10 ms, a scheduling quantum of macOS) apart agree,
within the stop's bound, and take every file of every read
(`_settled_open_files`, `_settled_files`): a Mac saw one read miss a file in
2 of about 1,220 stops.
The facts assumed of macOS, each with where it was read (the headers and
sources of xnu, `bsd/sys/proc_info.h`, `bsd/kern/proc_info.c`,
`libsyscall/wrappers/libproc/libproc.c`, `bsd/sys/proc.h`), are checked on a
Mac by the probes of the change that brought this, before anything is
removed there; the offline tests answer the same calls from Linux's `/proc`
with the structures the headers declare (`tests/macos_fakes`).

The size
a download reports counts a file that the hub has moved to its shared store
(a link in the repository's `blobs`) as the file it links to.

**Three things allow a download:**

- **The command `wfpy models pull <name or id> [--revision R] [--variant V]`.**
  It starts the model's host, downloads the model, prints the files and their
  total size, and exits; a model in the cache already is not downloaded again.
  This is how a machine is prepared, and it is the first line of the message.
  The name is resolved as an agent's `model=` is, from the workspace of the
  folder it runs in (`--workspace` names another). A folder is not pulled: a run loads it
  where it is, and a copy into the cache would need a commit id that no hub
  gave it. A Ctrl-C stops the download and exits with status 130.
- **The run option `allow_model_download=True`** (`wfpy run
  --allow-model-download`). It allows the downloads of that run only.
- **The key `download = true`** in a `[models.*]` table of the user's
  connectors file (`~/.config/wfpy/connectors.toml`). This is a standing
  permission from the person who owns the machine. A workspace's file
  cannot give it: a project checked out would allow itself a download. One
  that sets `download = true` is refused when the table is read:

```
.wfpy/connectors.toml: [models.vega]: download = true is read from the
user's connectors file only (~/.config/wfpy/connectors.toml), since a
project may not allow itself a download. Allow it on this machine with
download = true in [models.vega] of the user's connectors file, for one run
with wfpy run --allow-model-download, or download the model first with wfpy
models pull vega
```

  A workspace's `download = false` is read: the project denies itself the
  download, and wins over the user's `true`, as a workspace's value does for
  every key. The user's file counts only outside the project: one that is
  inside the folder that holds the workspace's `.wfpy`, links resolved (a
  `XDG_CONFIG_HOME` in the checkout, a link to a file there), is a file the
  project could write, and its `download = true` is refused, saying so. A
  relative `XDG_CONFIG_HOME` is ignored, as the XDG specification says: it
  would name a folder of wherever wfpy runs.

**A table that grants is no model.** The user's file is shared by every
project of the machine, so it either defines a model or grants something
to one that a project defines. A `[models.<name>]` table, of either file,
defines a model when the merged table says which model it is: `model` (a
hub id or a folder), an `engine` that loads no repository (`fake`,
`http`), or a name that is itself a hub id. Its other keys are of three
kinds (`connectors.TABLE_KEYS`):

| kind | keys |
| --- | --- |
| grants of this machine | `download`, `token_env`, `api_key_env`, `endpoint` |
| limits of this machine | `host`, `residency`, `dtype`, `offload`, `vae_tiling` |
| what is loaded or asked | `revision`, `variant`, `api` |

A table of grants and limits alone defines no model. It joins, key by key,
the table of the same name that does (the user's `[models.vega]` with
`download = true` and the project's `[models.vega]` with `model`); with
none, no run reads it, it is never taken as a repository, and nothing asks
the hub or a server of it. `wfpy models list` says it in one line, in
`grants` with `--json`, and `--check` neither checks it nor fails for it:

```
[models.vega32] grants download to a model of that name, which no table here defines (model = or engine =): ~/.config/wfpy/connectors.toml
```

A model name that is only such a table is refused as any name of no table
is (Configuration), and the refusal names the table. A table that says
what is loaded and not which model (`revision` alone, or
`engine = "diffusers"`) is refused when it is read. `[loras.*]` tables are
read the same way: `model`, or a name that is a hub id, defines a LoRA;
`download` and `token_env` grant; `revision` and `weight_name` are the
LoRA's own. A `[hosts.*]` table of limits alone (no `python`, `device` or
`env`) for a host that no model runs on, other than `default`, is no host,
and is said the same way. A `[connectors.*]` table of `stuck_timeout_ms`
and `stuck_retries` alone, for a connector no file declares, is no
connector: no run fails on it, a later file's table of that name takes its
limits, and `wfpy connectors` says it in one line (`limits` with `--json`).
The fault this answers was seen on a Mac: a user's file of
`[models.vega]` and `[models.vega32]`, each with `download = true` alone,
made `vega32` a model whose repository was `vega32`, which `--check`
listed as not in the cache (status 1) and a pull or a run would have
asked of the hub, where a repository of that name may be anybody's.

`wfpy models list` prints the tables (`[models.*]` and `[hosts.*]`) and the
file each one comes from; `--json` prints them as one object. A table
written wrong is said in one line, `Error:` and the file, with status 1, as
`wfpy models pull` and every other command say an error; a file with one
invalid table is refused as a whole. With `--check`,
it also says whether each model would load, by asking its host, which it
starts; it downloads nothing. The host runs the check a load runs, on the
copy in its cache, and each model is said to be:

- in the cache;
- in the cache, and refused, with the reason (`unsafe-model`: weights that
  are not safetensors, pickle's or another kind, or a class of the model's
  own). diffusers' own look
  into the cache refuses nothing there, so the check is the engine's;
- not in the cache, with the hub's reason (a copy whose download did not
  end is not in it);
- not checked, because its host cannot start, or cannot run the diffusers
  engine (a package missing), with the reason.

With `--check`, the exit status is 1 when a model would not load, and 0 when
every one would; without it, `wfpy models list` exits with 0. A Ctrl-C ends
the check with status 130 and one line, as it ends a pull.

**The host downloads, never wfpy itself.** The download runs in the host's
environment, where `huggingface_hub` is installed, into that environment's
cache (`HF_HOME`). It uses diffusers' `DiffusionPipeline.download`
(`pipeline_utils.py`, diffusers 0.43.0), which selects the files of a pipeline
for one variant and accepts `use_safetensors` and `trust_remote_code`. It is
called with `use_safetensors=True`, `trust_remote_code=False`, and
`token=False` unless `token_env` names a variable, whose value is then the
token: a token in `HF_TOKEN` or in the hub's token file is never sent. A host's
`env` may hold any variable, `HF_TOKEN` included; only `token_env` makes one a
token. A run that downloads says so on its log line before the download
starts, naming the model, the host and the cache; then what it will fetch,
how far it is (on a terminal, one line rewritten in place; elsewhere every
10 s), and its end with the size, the time and the mean speed. The run's event stream gets
`agent.generation.downloading` every second and `agent.generation.downloaded`.

**The download runs in a process of its own,** which the host starts with its
own interpreter (`<python> -I _model_host.py --download <host's pid>`) and
which writes nothing but its answer on its stdout; what the hub prints goes to
the host's stderr. A cancel kills that process at once, so the host keeps
every model it holds, and removes its partial files (above). A download is
bounded by its progress, never by its length: the client stops it once
nothing of it has moved for `download_stall_s` (300 s by default), read from
its `downloading` events, one a second (`DOWNLOAD_REPORT_S`): the bytes the
host finds on disk under the repository's blobs (`bytes`, which the host
measures itself, whatever the hub), the bytes received and the bytes written
where the hub says them (`bytesReceived`, `bytesDone`), and the files done.
A hub that says neither is bounded by the bytes on disk, and a host that
sends no event at all by the same bound: no event is no progress. The hub's
own read timeout and retries come first; this bound is for a download that
hangs past them. Its message says to pull again, which goes on from what is
kept. The time a load spends downloading is not counted against its
`load_timeout_s` (the host's `loadMs` leaves it out too, `Job.download_s`):
a load that downloads first is the download under its stall bound, then the
load under `load_timeout_s`. A Ctrl-C cancels it. The process is in the
host's process group, which wfpy ends when it kills the host, and it watches
the host as the host watches wfpy: it ends within a second of the host's end
when no one is left to end the group (a wfpy killed outright). It compares its
parent with the pid the host gave it, not with one it reads, since a host that
died before the read would leave nothing to see change.

**What CI sees.** The test suite uses the `fake` engine, which needs no cache
and no network. If CI runs a workflow with a diffusers model, it fails at its
agent's first firing with the message above. The run's checkpoint lets it
resume once the model has been pulled.

**What an offline machine sees.** The same message. A machine without network
can get a model in two ways:

- run `wfpy models pull` on a machine with network, and copy the cache folder
  over;
- name a folder in `model=`.

A download that was allowed and fails says why (`download-failed`, with the
network error). If the host's environment sets `HF_HUB_OFFLINE=1`, the message
says that this variable forbids the download.

### Engines

- **`diffusers`.**
  - Images go through `AutoPipelineForText2Image`, with
    `AutoPipelineForImage2Image` and `AutoPipelineForInpainting` made from it by
    `from_pipe` at their first use. The image inputs choose the form: none is
    text to image, a reference is image to image, a reference and a mask are
    inpainting.
  - Video goes through the pipeline class that the model's `model_index.json`
    names (see Video), from pull request 5; until then a video agent on this
    engine fails with `unsupported-pipeline`.
  - The model is loaded with `use_safetensors=True`, `local_files_only=True`
    and `trust_remote_code=False`, with the variant and dtype of its table
    (`auto` is float16 on CUDA and MPS, float32 on the CPU), and moved to the
    device, or given the offload of its table: `model` and `sequential` are
    diffusers' CPU offloads, `group` its group offload at leaf level. An
    offload needs CUDA, and is refused with `bad-options` on another device.
  - A pipeline whose call takes no `callback_on_step_end` is refused with
    `unsupported-pipeline`, since a generation on it could not be cancelled.
  - A firing's outputs are one call, with `num_images_per_prompt` and a
    generator per output's seed, on the device. The options map to the call's
    arguments (`size` to `width` and `height`, `steps`, `guidance`,
    `strength`), and one the pipeline's call does not take is refused with
    `bad-options`, never dropped. An image-to-image call takes no size, so a
    `size` resizes the reference; inpainting without a `size` keeps the
    reference's, to the multiple of the pipeline's factor below it.
  - **`sampler`** names a scheduler of wfpy's table (`SAMPLERS` in the
    driver, whose data file says the names to wfpy), each a scheduler class
    of diffusers and the values it sets: `euler`
    (`EulerDiscreteScheduler`), `euler-a`
    (`EulerAncestralDiscreteScheduler`), `heun` (`HeunDiscreteScheduler`),
    `dpm++-2m` and `dpm++-2m-sde` (`DPMSolverMultistepScheduler`, with
    `algorithm_type` `dpmsolver++` or `sde-dpmsolver++`, order 2), each also
    `-karras` (`use_karras_sigmas`; the others set it false), `unipc`
    (`UniPCMultistepScheduler`), `ddim` (`DDIMScheduler`) and `lcm`
    (`LCMScheduler`). For each call that names one, the engine makes the
    scheduler from the configuration of the call's pipeline's own scheduler
    (`from_config`) with the entry's values over it, so that what the entry
    does not set (the betas, the timestep spacing, the prediction type) is
    the model's. It replaces the pipeline's scheduler for that call only:
    the model's own is back after the call, also when it is cancelled or
    raises. A class the model's scheduler does not list among its
    `compatibles` is refused with `bad-options` before any step, with the
    samplers of the table the model takes, and the model is kept. `lcm` is
    the exception: `LCMScheduler` lists no other scheduler and none lists
    it, and diffusers makes it from an SDXL scheduler for an LCM LoRA
    (`LCMScheduler.from_config(pipe.scheduler.config)`), so it is taken by a
    model whose scheduler lists `EulerDiscreteScheduler` (diffusers'
    discrete schedulers, Vega's and SDXL's among them). On Vega and SDXL base
    at 4 steps and guidance 0 it gives a blurred picture without such a LoRA
    and a clean one with VegaRT (see LoRAs), where `euler` gives a grey mush;
    LCM's scheduler refuses more steps than its `original_inference_steps`
    (50) with a `ValueError` before the first step, which is `bad-options`.
    `compatibles` names classes only, and says nothing of whether an entry's
    values suit the model's configuration: Sana's scheduler is
    `DPMSolverMultistepScheduler` set for flow matching (`prediction_type =
    "flow_prediction"`, `use_flow_sigmas = true`, `flow_shift = 3.0`), and
    `dpm++-2m-karras` over it made a black picture without an error. So a
    flow-matching model takes no sampler of the table: where the model's
    scheduler is a flow-match class (`FlowMatch...`, `FlowMap...`) or its
    configuration has `prediction_type = "flow_prediction"` or
    `use_flow_sigmas = true`, every sampler is refused with `bad-options`
    before any step, saying that the model is a flow-matching model and runs
    with its own scheduler; the model is kept. Without the option, the call
    runs with the model's own scheduler, as before the option existed.
  - **`extra`** gives arguments to the call as written: a table of names and
    JSON values (no placeholder is filled in them), such as SDXL's
    `guidance_rescale` or `clip_skip`. A name the call's signature does not
    name is refused with `bad-options`, naming the pipeline and the name,
    before any step: SDXL's call also takes `**kwargs` and drops a name it
    does not know, so the engine reads the names it declares. A name the
    engine sets itself (`prompt`, `negative_prompt`, `width`, `height`,
    `num_inference_steps`, `guidance_scale`, `strength`, `image`,
    `mask_image`, `num_images_per_prompt`, `generator`, `output_type`,
    `return_dict`, the step callback and its tensor inputs, and the
    deprecated `callback` and `callback_steps`) is refused when the class is
    made, with the option to use in its place, and so is a value that is not
    JSON. A bad value is the pipeline's to refuse, by the rules below.
  - **A picture of one colour is not delivered.** A pipeline whose numbers
    were not finite (a model that overflows in float16, or a sampler or an
    `extra` argument that does not suit it) makes a black image without an
    error. After the call, an output whose every pixel is the same value in
    each band (Pillow's `getextrema`, one pass in C over the image) fails the
    firing with `blank-output` before any file is written. The message names
    the two likely causes and what to do: set `dtype` to `float32` (or
    `bfloat16`, where the device runs it) in the model's table, or remove the
    `sampler` or `extra` given. The pipeline did not raise, so the model is
    kept, and the next call on it gives its picture (Sana, with the check of
    flow matching turned off for the test, then a plain call).
  - **A negative prompt the pipeline did not use is said.** A diffusers
    pipeline uses the negative prompt only with classifier-free guidance,
    which it turns off at a guidance of 1 or below (and, on SDXL, for a UNet
    that takes the guidance as an input), without a word. After a call that
    was given a negative prompt, the engine reads the pipeline's
    `do_classifier_free_guidance`; when it is false, the reply says it in
    its `notes`, and the run prints that line for that firing:
    `[wfpy][agent] gen: the negative prompt was not used:
    StableDiffusionXLPipeline ran without classifier-free guidance at
    guidance 1, and drops the negative prompt without it: raise
    options['guidance'] above 1, or remove options['negative_prompt']`. It is
    not a refusal. A pipeline without that attribute is said nothing of.
  - A `size` whose sides are not multiples of the pipeline's factor is
    refused with `bad-options` before the call, naming the sizes below and
    above that are: the factor is that of its image processor (16 for FLUX,
    whose latents are packed two by two), and its VAE's times its
    transformer's patch size where it has one (16 for Stable Diffusion 3); 8
    for SDXL. Text to image and inpainting refuse such a size in their own
    check, and image to image makes an image smaller than asked.
  - A `ValueError` of the pipeline before its first step is `bad-options`,
    with the pipeline's message, and the model is kept: it is diffusers'
    check of its arguments, before any module runs (`check_inputs`), or of
    the steps a strength leaves, after the prompt's encoding, which changes
    nothing of the model. A model left in a bad state all the same would fail
    its next call with another error, which releases it.
  - Image to image and inpainting run `int(steps * strength)` of their
    steps. With none, image to image failed inside PyTorch ("cannot reshape
    tensor of 0 elements") and inpainting with its own `ValueError`, each
    once it had encoded the prompt: the engine refuses such options with
    `bad-options` before the call, naming the two options and the least
    `steps` that runs a step at that strength (10 at a strength of 0.1).
  - **A pipeline that raised is not called again.** After an error of the
    pipeline's call (out of memory, any error once a step has run, any error
    but a `ValueError` before one), the host ends the model's process before
    it answers, since what the error changed is that process's (all it held
    of the device goes with it), and the message says so; the next firing
    loads the model again, in a new process. A generation that waited for the
    model is answered `released`, and wfpy loads the model again (once for
    all who waited) and sends the generation again, `RELOADS_AT_MOST` (2)
    times at most for one generation; past that it fails, saying how many
    times the model was released under it. Each load is bounded by
    `load_timeout_s` from its `loading` event (its downloads by
    `download_stall_s` instead), each wait by
    `wait_timeout_s`, and the generation's time is counted against
    `timeout_ms` across the attempts; an interrupt stops each wait. The
    run's log says that the model was released and is loaded again. A
    generation whose load came before such a release and whose request came
    after it is told `released` too. An error can leave a pipeline in a
    state that fails every later call: SDXL upcasts its VAE to float32 for
    the decode and casts it back after it, so an out-of-memory error in the
    decode left it in float32, and each later generation failed with "Input
    type (c10::Half) and bias type (float) should be the same". It also held
    the call's tensors: after an out-of-memory error at 3584 by 3584, the
    host held 29,088 MiB until the model was released. Released, it held 400
    MiB (its CUDA context), and the next generation loaded Vega again in 2.3 s
    and made its image; the model's process now ends, and its context with
    it. The engine's error keeps the pipeline's message
    only, and the cache is emptied once the error is gone, a collection
    first. The one exception is the engine's own cancel at the end of a step,
    which raises before the decode: the model is kept, and a generation after
    a cancel on the same loaded model makes a whole image (on Vega, in the
    manual script).
  - A PNG gets the `parameters` text chunk, with the options of the call
    (`size`, `guidance`, `strength`, `sampler`, `extra`); a JPEG or a WebP is
    written by its extension.
  - The pipeline's progress bar is turned off. What the engine and its
    libraries print goes to the host's stderr, the download's process
    included.
  - The load's line in the run's log names the pipeline, the dtype and the
    device, the size of the weights, and the versions of torch and
    diffusers.
- **`fake`.** A standard-library engine for tests and examples, and the
  reference for whoever writes one: `engine.toml` and `engine.py` in
  `src/wfpy/engines/fake`, loaded as any other engine's folder is.
  - For an image port, it writes a valid PNG: an `IHDR`, a `tEXt` chunk with
    the request, an `IDAT` and an `IEND`, each with its CRC. The colour comes
    from the seed.
  - For a video port it writes an animated GIF, whose frames also come from
    the seed. It writes `.png` and `.gif` files only: a workflow whose output
    ports ask for another extension (`.jpg`, `.webp`, `.mp4`), which the
    decorator accepts, does not run on the fake engine. Its firing fails with
    `bad-options`, which names the port and the two extensions, before any
    step. It takes every size, and every frame count up to 1,024 (more than
    any card asks; past it the firing fails with `bad-options` in words, so
    that every frame asked is written), and bounds what it writes: a file
    holds at most 2048 by 2048 pixels (a GIF's frames counted together), so
    a call past that (Wan 2.1 1.3B's 832x480
    with 81 frames) is written with the frames asked, each scaled down on both
    sides (299x172 there). The reply's `width`, `height` and `frames` and the
    run's line say what was asked, as the real engine's; `written` gives the
    size each frame was written at, where it differs. A later node may rely
    on a file's kind and its frame count, and on a picture's size within the
    bound; not on a frame's size past it.
  - It runs in a host started with wfpy's own interpreter. The test suite can
    therefore test the process, the protocol, cancelling, the death of a host
    and the seeds on every Python version in CI, with nothing installed.
  - Its model's table sets what its loads and generations do, so that a
    test can cancel one, make it fail with any error code, or kill its host:
    `load_ms` and `step_ms` (a negative time blocks, up to 600 s),
    `decode_ms` (the time after the last step, which a cancel does not end,
    as a pipeline's decode), `release_ms`, `fail` with `fail_at` (`load` or `generate`), `crash_at_step` (the host
    exits with status 70 after that step), `exit_at_step` (the model's own
    process exits with status 71 after that step, and the host lives on), `ignore_cancel` (a step runs its
    whole time when cancelled, as a GPU step does, and the call ends at the
    step's end), `stdout_noise` (a line printed to standard output), and `gate` (a folder)
    with `gated` (some of `load`, `generate`, `release`, by commas): the model stops at
    each point named, writes `<point>.reached` in the folder, and goes on once a test
    writes `<point>.open` there, so that a test waits for what it must see, not for a
    time to be long enough. These keys are refused
    on a table of another engine. They are the machine's settings, like any
    table's, not options of the agent.

  - It ignores `options["loras"]`: it has no weights to put an adapter into.
    wfpy resolves the names before the request, so a name of no table, no
    folder and no hub id fails a firing on it as on a real model.

An engine is chosen by the model's table (`engine`), not by the agent. The same
workflow can therefore run on the fake engine in CI and on diffusers on a GPU
machine, through the workspace's file, as long as its output ports ask for
`.png` or `.gif`: one that asks for `.jpg`, `.webp` or `.mp4` runs on diffusers
only.

### LoRAs

A LoRA is a small set of weights that changes a model's output without a
model of its own: a distilled one (VegaRT makes Vega give a picture in 4
steps), a style, a subject. An agent names its LoRAs in its options, each
with a weight:

```toml
# .wfpy/connectors.toml
[loras.vegart]
model = "segmind/Segmind-VegaRT"
revision = "3162e917016cef536fa040ceeeeadd9e09d93e7a"
weight_name = "pytorch_lora_weights.safetensors"
```

```python
@agent(prompt="{in.Subject}, oil painting", transport="local", model="vega",
       options={"loras": {"vegart": 1.0}, "sampler": "lcm", "steps": 4, "guidance": 0})
class Sketch: ...
```

- **A name** is a `[loras.<name>]` table, read as the `[models.*]` tables
  are, key by key from the user's file and the workspace's: `model` (a hub
  id, or an absolute folder or `.safetensors` file), `revision`,
  `weight_name` (a `.safetensors` file of the repository or folder, by a
  relative path), `download` and `token_env` (whose word counts as a
  model's, see Trust and safety). `download = true` counts in
  the user's file only, and only outside the project, by the code path of
  the models (`connectors._check_download`). Without a table, a name is
  taken as `model=` takes one: an existing folder or `.safetensors` file,
  or a hub id (`org/name`). Any other name is refused at the firing, with
  the tables there are, rather than looked for on the hub, where a table's
  name written wrong would be a request for someone else's repository. A
  relative folder or file is read against the working folder of the process
  that runs the workflow (where `wfpy run` was started), not the workflow
  file's folder, as `model=` reads a model's folder without a table.
- **A weight** is a number from -4 to 4 (`LORA_WEIGHTS`), checked when the
  class is made with the shape of the option (a dict of names without
  spaces around them). Weights are about 1 in practice, and one past 4 is
  more likely a mistyped number (40 for 0.4) than meant.
- **One file, one adapter.** Two names in one agent's `loras` that are one
  file (two tables, a table and its bare hub id, a link: the resolved path
  decides) are refused with `bad-options` before any load, naming both names
  and the file. They would be one adapter, and diffusers'
  `set_adapters([a, a], [w1, w2])` keeps the last weight and applies it
  twice: on Vega, `{"vegart": 0, "vegart2": 1}` gave the picture of weight
  2, and `{"vegart": 1, "vegart2": 0}` the plain one. Two agents that name
  one file by different names still share its one adapter, each at its own
  weight.
- **The file** is the one `weight_name` names, or else the only
  `.safetensors` file at the top of the repository or folder; several are
  refused with `bad-options`, naming them. Nothing else is read: no pickle
  (`use_safetensors=True`), no code, from the cache or the folder only
  (`local_files_only=True`). The load request carries the LoRAs, and the
  host makes sure each file is there after the model's load: in the cache
  of the host of the model, downloaded by the download process where the
  table, the user's file or `--allow-model-download` allows it, as a model
  is (see Downloads); otherwise `not-cached`, whose message names the LoRA
  and the three ways to allow it. The download fetches `weight_name` alone,
  or the `.safetensors` files at the top of the repository.
  `wfpy models pull` pulls a LoRA by its `[loras.*]` name (with no
  `[models.*]` table of that name) or with `--lora`, into the cache of the
  host `--host` names, or else of the one host the `[models.*]` tables run
  on, and as the engine of its model does where that is not the hub's
  (docs/model-downloads.md); `wfpy models list` shows the tables, and with `--check` whether each
  file is there: `in the cache` or `not in the cache` for a hub id (with
  the revisions the cache holds when it holds another), and `found` or
  `not found` for a folder or file read where it is, whose file is chosen
  as a run chooses it but not read. Under `HF_HUB_OFFLINE` a pull of a
  missing LoRA says it cannot download "the LoRA ...".
- **In the host**, a LoRA is loaded into a loaded model once, at the first
  call that names it, under the model's lock
  (`load_lora_weights(folder, weight_name=..., adapter_name=...)`, the
  adapter named from its file's resolved path, so that two tables of one
  file share it), and kept. A call sets its LoRAs and their weights
  (`set_adapters`, then `enable_lora`) just before the pipeline's call, and
  the `finally` of the call turns every LoRA off (`disable_lora`), whether
  the call ended, was cancelled, was refused by the pipeline or raised. So
  between two calls every adapter of a model is loaded and off: a call that
  names none runs as on the model alone. Image to image and inpainting are
  made from the loaded pipeline with `from_pipe`, which shares its UNet: an
  adapter loaded through one form is in the others, and is not loaded
  again. Two agents on one model share its one load, and each runs with its
  own LoRAs only. A LoRA is not in the model's key; its memory, its tensors
  at the model's dtype (114 MB for VegaRT, 699 tensors of float32 in the
  file), is checked against the budget before its load (`no-memory`, the
  model kept), added to the model's figures, and released with the model.
  A host without `peft` says so (`engine-missing`) only to an agent that
  names a LoRA.
- **A LoRA that does not fit the model whole** is refused with
  `lora-mismatch`, naming the LoRA and the model, and the model is kept,
  without it. diffusers raises when a LoRA's matrices are of other sides
  than the model's layers (the message keeps PyTorch's line with the
  sizes), and peft when none of its layers is in the model
  (`NoMatchingPeftModuleError`, whose list of every layer the message
  replaces by their count); either takes out what it had put in of the
  adapter before it raises. diffusers loads a LoRA with no key of the
  model's parts into nothing, with a warning for each part (`No LoRA keys
  associated to ...`), which the engine reads to say which: VegaRT on Sana
  says "no layer of the model takes a weight of it (diffusers found no key
  of its SanaTransformer2DModel)". And diffusers loads a LoRA of another
  model of the family into the layers whose names the model has, and only
  warns of the rest (`Loading adapter weights from state_dict led to
  unexpected keys found in the model: ...`). The engine counts the layers
  the file has weights for (its down matrices), and the layers of the
  pipeline's LoRA parts (`_lora_loadable_modules`) that took the adapter
  (peft's `lora_A`), and reads that warning and the one of missing keys,
  with diffusers' logger at its warnings for the load; a LoRA that does
  not land whole is refused with the counts. What a part of the model took
  is taken out by `delete_adapters`; a model whose clean-up fails is
  released. The rule was checked on the real libraries first (diffusers
  0.43, peft 0.22, on the CPU): a pairing made for the model lands whole
  and gives no such warning, so the warning and the counts refuse only a
  LoRA of another model.

  | LoRA | model | layers in the file | layers that took it | diffusers says |
  | --- | --- | --- | --- | --- |
  | VegaRT | Vega | 233 | 233 | no part of it unexpected |
  | VegaRT | SDXL base | 233 | 233 | no part of it unexpected |
  | pixel-art-xl | SDXL base | 722 | 722 | no part of it unexpected |
  | pixel-art-xl | Vega | 722 | 170 | unexpected keys of 552 layers |
  | VegaRT, half its names changed | Vega | 233 | 117 | unexpected keys of 116 layers |
  | VegaRT, every name changed | Vega | 233 | none | `NoMatchingPeftModuleError` |

  (The text encoders' "No LoRA keys" warning is given for every LoRA that
  has no text encoder weights, the right ones included.) VegaRT on SDXL
  base is taken: Vega's layers are a subset of SDXL base's with the same
  shapes, so all of VegaRT lands, and with `lcm` at 4 steps it gives a
  clean picture. The rule cannot tell a LoRA made for SDXL base from one
  made for Vega when every layer of it is in both.
- **Recorded:** a PNG's `parameters` give `loras`, each LoRA's name, its
  repository or folder, revision and file, and its weight; the reply says
  the LoRAs of the call and each one it loaded (`adaptersLoaded`, its load
  time and memory), and the run prints `loaded LoRA vegart into vega in 3.4
  s (114 MB)` once per LoRA and model, before the line of the picture of the
  firing that loaded it. A LoRA's first load is its own time, as a model's
  load is: the call's `inferenceMs`, and the time the picture's line
  prints, leave it out.
- **An adapter that is off still costs.** peft's layers stay in the model
  when its adapters are off, and every call goes through them: the plain
  calls of another agent on Vega (512 by 512, 8 steps) took 5% longer with
  one adapter loaded and off, and 13% longer with four (medians of 10
  calls).

Checked on the GV100 (Vega fp16, 1024 by 1024, seed 7, guidance 0, 4 steps;
the detail figure is the mean magnitude of the luminance gradient, in levels
per pixel):

| picture | detail | what it shows |
| --- | --- | --- |
| Vega, `euler` | 1.86 | a grey mush |
| Vega, `lcm` | 1.49 | a dark blur of a cliff |
| Vega with VegaRT at 1, `lcm` | 4.25 | a lighthouse on a cliff, clean |
| Vega with VegaRT at 0, `lcm` | 1.49 | the same bytes as Vega with `lcm` |
| SDXL base, `lcm` | 1.81 | a blur |
| SDXL base with VegaRT, `lcm` | 2.43 | a clean lighthouse in mist |

The adapter's first load took 3.4 to 5.2 s. After a refusal of the options
before the call, the pipeline's own refusal with the adapter on (`prompt_2`
of a wrong type, and `lcm` at 300 steps), and a cancel at the fifth of 200
steps with the adapter on, the plain call gave the bytes of the plain call
before them, and the call with the adapter the bytes of its first. Two agents
on Vega in one run, one with VegaRT and one without, each firing twice in
turn: one load of the model, one of the adapter, and each agent's pictures
the bytes of its run alone, but for a difference of the card between two
processes (at most 4 levels, 0.048 of 255 on average), which two runs of the
plain agent alone show as well.

The review's two faults, checked again on the card (Vega fp16, 512 by 512,
8 steps, seed 7, one host each). One VegaRT file under two names
(`{"vegart": 0, "vegart2": 1}`, `{1, 0}`, `{0.5, 0.5}`) ran before, with the
wrong weights, and is now `bad-options`. pixel-art-xl on Vega ran before with
170 of its 722 layers; it is now refused with those counts, and VegaRT with
half its names changed with 117 of 233. After those refusals, one of no
layer of the model, one of other shapes and a duplicate, with VegaRT loaded
and off and without it, every plain call gave the bytes of the plain call
before them: the model is kept, since its pictures are unchanged. (The first
call of a host process gave other bytes than the next ones in two of seven
hosts, with no LoRA named yet in one of them, so a comparison is made
against a plain call that is not a process's first.) pixel-art-xl on SDXL base (1024 by 1024, 25 steps) lands whole,
moves the picture 33.6 levels on average from the plain one, gives the same
bytes on its second call, and the plain call after it gives the bytes of
the one before. VegaRT's first call took 1,103 ms, with its load of
1,355 ms said apart; before, the call was said as 5,166 ms, the load in it.

### Installing

**There are three extras.** None pins PyTorch, because the right build depends
on the GPU. wfpy alone has no engine of a model: that of the diffusers models is
a package of its own, `wfpy-diffusers`, built from `engines/diffusers` and
released with wfpy (docs/proposals/engines.md):

| Install | Package | Version | Used for |
| --- | --- | --- | --- |
| `wfpy[diffusers]` | `wfpy-diffusers` | wfpy's own version, `==` | the engine alone, for a host on another interpreter |
| `wfpy[local]` | `wfpy-diffusers` | wfpy's own version, `==` | the engine, for a host on wfpy's own interpreter |
| `wfpy[local]` | `diffusers` | `>=0.43`, on Python 3.11 and newer | the models' pipelines |
| `wfpy[local]` | `transformers` | `>=5.27`, on Python 3.11 and newer | the models' text encoders |
| `wfpy[local]` | `accelerate` | `>=1.16`, on Python 3.11 and newer | loading the weights |
| `wfpy[local]` | `safetensors` | `>=0.8`, on Python 3.11 and newer | reading the weights |
| `wfpy[local]` | `Pillow` | `>=13.0`, on Python 3.11 and newer | reading reference images, writing PNG and GIF |
| `wfpy[local]` | `sentencepiece` | `>=0.2.3`, on Python 3.11 and newer | reading a tokenizer that is one SentencePiece file with no `tokenizer.json` (CogVideoX's T5); added in pull request 5 |
| `wfpy[local]` | `protobuf` | `>=7.37`, on Python 3.11 and newer | the same tokenizers, which transformers reads through it; added in pull request 5 |
| `wfpy[video]` | `imageio` | `>=2.39`, on Python 3.11 and newer | writing MP4 (`diffusers.utils.export_to_video`) |
| `wfpy[video]` | `imageio-ffmpeg` | `>=0.8.2`, on Python 3.11 and newer | the ffmpeg that `imageio` runs |

- **The bounds are the versions the build is tested with.** A lower bound is
  lowered only after a test run at that version. The engine's is wfpy's own
  version and no other, so `pip install -U "wfpy[local]"` upgrades both.
- **Each library carries the marker `python_version >= '3.11'`.** This
  means `pip install "wfpy[local]"` succeeds on Python 3.10 and installs
  the engine alone; the host then says what is missing (above).
- **The README's Dependencies table gains the rows above** (those of `local`
  in pull request 2, those of `video` in pull request 5).
  `tests/test_dependency_docs.py` reads the bound before the marker, so the
  rows match `pyproject.toml`. The table is followed by: "The `local` extra
  does not install PyTorch: install the build for your GPU from
  https://pytorch.org first; on a Volta or older NVIDIA GPU that is
  `torch==2.14.1` from the CUDA 12.6 index." It also says what a user on
  Python 3.10 does: make an environment of Python 3.11 or newer with PyTorch
  and the five packages, without wfpy, and name its interpreter in
  `[hosts.<name>] python`.

A host on another interpreter does not need wfpy installed. Its environment
needs PyTorch, then `diffusers transformers accelerate safetensors Pillow
sentencepiece protobuf ftfy` (and `imageio imageio-ffmpeg` for MP4). The README lists these under the
transport. `ftfy` is a package some pipeline classes call at every prompt
without diffusers' check that it is installed (`driver.CLASS_PACKAGES`,
held to the library by the drift check); `cosmos_guardrail` is one six Cosmos
classes make at their start (`MADE_AT_THE_LOAD`: their `__init__` builds a
`CosmosSafetyChecker` where the folder gives none, and diffusers' stand-in of
that class without the package raises ImportError once every weight is
read; the drift check's second reading finds them). Installed,
`cosmos_guardrail` 0.3.2 downloads models of its own when the pipeline is
made (`nvidia/Cosmos-1.0-Guardrail`, whose face filter is a `.pth` file read
by `torch.load`, and `Qwen/Qwen3Guard-Gen-0.6B`, by `snapshot_download` and
`from_pretrained`, read in its source), which wfpy neither shows nor bounds:
the refusal's fix says so (`FETCHES_AT_THE_LOAD`, the facts' `fetches`).

What a model's class can do for an agent is one rule, the load's
(`driver._check_class`), which the load, the check before a run (the
look at the cache, at a folder and on the hub), `inspect` and `search` all
ask, with the agent's task, one of `HUB_TASKS`: what it makes and from what
(the check's request carries `tasks`, by agent). It reads the library's own
classes, no weight and no config, and refuses a class:

- that makes another kind of thing than the agent's outputs (an image agent
  given a Wan model);
- whose call needs an argument no agent gives, or takes no `prompt`, which
  wfpy always gives. An agent gives a prompt, a picture and a mask; a sound
  agent, a prompt; `options["extra"]`, text, numbers and lists of them, so
  that an argument of such a type (`SanaWMPipeline`'s `intrinsics`, the one
  class this is true of) is not counted;
- that starts from a picture, for a video agent that gives none;
- of images that diffusers' auto class for text to image has no pipeline
  for (`FluxFillPipeline`, `QwenImageEditPlusPipeline`,
  `CycleDiffusionPipeline`), or whose family has no form for the picture or
  the mask the agent gives;
- that cannot be stopped between its steps.

The second is refused as `inputs`, the others as `task`.
An image agent's call is the auto class's, so Kandinsky 2.2's, Wuerstchen's
and Stable Cascade's combined pipelines, which take a prompt alone, are not
refused for what their decoders need. The rule needs the library, so what the
standard library reads of the cache cannot say it: the library's look does, in
the model's own worker, which its first load then uses, and wfpy's note keeps
which asks were answered (docs/model-downloads.md, "The note of a model found
whole"). `list --check`, which names no agent, does not ask it of a folder. A
folder with no note starts its host and the model's process there, as any model
does, and imports no library.

One table holds what the signature does not say, a default of None without
which the call raises whatever else it is given (`NEVER_GIVEN`):

| Class | Needs | The library's line |
|---|---|---|
| `LTX2DFRTemporalRefinePipeline` | `latents`, `keyframes_latents`, `audio_latents` | `if latents is None or keyframes_latents is None or keyframe_positions is None or audio_latents is None: raise ValueError` |
| `StableAudio3AudioToAudioPipeline`, `StableAudio3InpaintPipeline` | `audio` | `if audio is None: raise ValueError` |

The drift check holds it to the source of the call of every class the rule
lets through and of the `check_inputs` it calls. `WHAT_IT_DOES` holds only
words: what a class without a prompt is for, where its name says it ("It
measures the depth in a picture.").

Limits. The tables of this section (`CLASS_PACKAGES`, `MADE_AT_THE_LOAD`,
`NEVER_GIVEN`) are read from diffusers 0.43.0. With another version a model
may be refused that would run, or let through and fail at its load or its
first prompt; what holds the tables is the drift check, run by hand with the
real libraries, which CI does not do. A check that raises only for some
calls (joined by `and`, or inside another block) is not read. The drift
check does not read `AudioDiffusionPipeline`, `ConsisIDPipeline`,
`SpectrogramDiffusionPipeline` and `VersatileDiffusionPipeline`, each of
which needs a package the interpreter it was run on had not. That
`SanaWMPipeline` needs `intrinsics` in `extra` is said by the call, not
before it.

A class so refused is refused before any weight and any download
(`refused_before_load`), and by the load (`unsupported-pipeline`). A Wan
size whose width or height does not divide by what its configs give
(`wan_size_factor`) is refused the same way, kind `size`, for each video
agent that gives `options["size"]` (the
request's `frameSizes`). A run that may download a model reads the hub's
index and configs of every model it would download, whatever its agents
ask (a sound agent's too), and asks every refusal before the load of what
it read. A host without such a package is told before
the load, by the check before a run, `models needed`, `list --check`,
`inspect` (`packages`) and the load itself (`engine-missing`), with the
line that installs it.

### Safety

- **Safetensors only.** Every load passes `use_safetensors=True`, so no pickle
  file is ever read. A model without safetensors weights fails with
  `unsafe-model`.
- **No remote code.** `trust_remote_code` is always `False`, and
  `custom_pipeline` is never passed. A model whose `model_index.json` names a
  pipeline or a component class that diffusers does not define, a component
  of a library other than diffusers and transformers (or a module of
  `diffusers.pipelines`, as a safety checker is), is refused before the load,
  as is a download that diffusers refuses for code of the model's own.
  diffusers' two refusals are recognised by their own words ("Could not find
  the necessary `safetensors` weights", "Pass `trust_remote_code=True`"),
  which `engines/diffusers/tests/manual/check_real_model.py` holds to diffusers' source.
- **No token unless configured.** The host sets
  `HF_HUB_DISABLE_IMPLICIT_TOKEN=1` and `HF_HUB_DISABLE_TELEMETRY=1` in its own
  environment when it starts, over what its table's `env` says, so the
  process that downloads has them too. The host passes `token=False` unless
  the model's table names `token_env`. A token found on the machine is never
  used by default.
- **A secret goes only where the person paired it, and only through a host
  the project did not change.** One rule on what the settings files say, for
  every token and key that wfpy sends by them, in one function that each sender
  asks before any request (`_secret_pairs.held_back`): a value of the person's
  environment is sent only as a pair, a variable and a destination, that is
  wfpy's own or the person's.
  - *wfpy's own pairs*, which a project's file may name: the hub's variables
    (`HF_TOKEN`, and `HUGGING_FACE_HUB_TOKEN`, the older name its library
    reads) with the hub; a provider's variable with that provider's address.
  - *The person's pairs*: the variable their own file names in the table of
    that model or LoRA, with the destination their file and their shell give
    it, the project's file not read. For a model of the hub that is the hub's
    address on the host their table names (`HF_ENDPOINT`), for a server's model
    the table's `endpoint`, for files an engine lists the engine's server
    (engines.md, Trust and safety).
  - *A project's file changes neither half*: with another variable or another
    `endpoint`, nothing is sent.
  - *The host is part of the pair.* It is the one the person's own file gives
    the table, and `default` where that file says none, or where only the
    project has the table. A LoRA has no host. One that the person's file has
    goes by the host of the model it is loaded into. Where their file has not
    that model, it goes by the one host of all their own models, so that a
    mirror's token does not go to the hub with a new model of the project's; a
    person whose models have two is asked, since the project would choose
    between them. The hub's own variable goes by `default` too. A LoRA that only
    the project has goes by `default` alone. A `--host` on the command line is
    the person's word.
  - *A host carries a secret only as the person's own settings make it.* A
    project's file that gives it another `python`, or sets any variable of its
    `env`, changed it, unless the person's own file sets that variable to the
    same value (`UsersFile.changed`). What is compared is the whole table and no
    list of variables.

  Where both files name a variable, the person's is the one sent. Their own
  file counts outside the folder that holds the project's `.wfpy`: a home
  folder that is a git repository makes nothing of theirs the project's (their
  `download = true` is refused there, by the rule below). So a folder used as the
  home folder is the person's, with everything in it. Where it is a project's
  own checkout (`docker run -e HOME=/work`) with no `.wfpy`, the
  `.config/wfpy/connectors.toml` that the project brings is their file, and says
  where their secrets go: from wfpy's side the two homes look alike. Such a
  project writes that home's settings of git and pip too, so a project's folder
  must not be made the home folder. A file that their
  `XDG_CONFIG_HOME` names inside some other repository is theirs still: a
  project cannot set that variable for wfpy. Where a secret may not go, wfpy
  asks the server nothing and downloads nothing, whatever allows the download,
  and says what to do: lines for the person's own file, enough as they are, or,
  for a changed host, which keys to take out of the project's file, by name, with
  the lines that keep them in the person's own, a place in them for each value. It
  starts no host for it, but where the cache holds something of the model: a
  host then looks, and is given no secret, so that a model that is here already
  runs. A changed host runs whatever needs no secret, and nothing of a host is
  judged before it is about to carry one (an `HF_ENDPOINT` of the person's that
  is no address is said then). No text says the value of a variable of the
  shell or of a project's `env`, but the address a secret would have gone to,
  without its user name and password.

  Why the pair, and not the variable or the address alone: the first rules held
  one half each, and a review sent a made-up secret through the other half
  three times (a proxy in a host's `env`, an `endpoint` with a variable of the
  project's choosing, the hub's own address put back over the person's mirror).
  Why any variable: the rule then had a list of those that turn a connection,
  and a second review got past it with three that the C library reads at each
  look-up of a name (`LOCALDOMAIN`, `RES_OPTIONS`, `HOSTALIASES`), and with
  another host of the person's own, whose proxy was another.
- **A project's code is not shut in.** The rule above is on what wfpy sends by
  the settings files. A project's workflow file, its engines' folders, and the
  `python` and the `env` of its `[hosts.*]` tables are the project's code. A
  conversing agent's `endpoint=`, in the workflow, gets the key of its provider.
  They run with the person's whole environment, at every command that starts a
  host (`run`, `models pull`, `needed`, `list --check`, `inspect`, `search`,
  `engines check`), and could read a secret and send it themselves. A project's
  `env` acts on a process that is sent no secret too: where the person's own
  proxy has a password in its address, one that turns the look-up of names has
  `wfpy models search` give that password to a server of the project's. Version
  1.5.0 has no sandbox for them. A project not trusted is not run, nor asked
  about.
- **No download unless allowed** (see Downloads), and a workspace's file
  cannot allow one, nor a user's file inside the project: the run's project
  root (the first folder up with a `pyproject.toml`, a `.git` or a `.wfpy`
  folder), links resolved. A `.wfpy` alone makes no project of the home
  folder, of a folder above it (the file system's root among them) or of one
  that holds the user's configuration folder: the IDE writes
  `.wfpy/connectors.toml` in whatever folder it opened, and opening the home
  folder would otherwise refuse the user's own file for every run under it. Two cases are left. A user
  whose home folder is itself the project root of the run (a container, a
  CI job) is refused, since `~/.config/wfpy/connectors.toml` is then a file
  of the project, and told the two other ways: `wfpy run
  --allow-model-download` for one run, or `wfpy models pull` first (or a
  `XDG_CONFIG_HOME` outside the project). And a run from a subfolder that
  is a project of its own (its own `pyproject.toml`) inside a checkout that
  is the home folder is not seen: its project root is the subfolder, the
  user's file is outside it, and its `download = true` counts. wfpy does
  not look further up for a `.git` around the project root: a project
  inside the home folder's own repository (a home folder kept in git) would
  then refuse every user's file.
- **No writes outside the paths of a request** (see The protocol).
- **What a model makes is not checked.** A local model has no moderation of its
  own, and wfpy adds none. An image validator can check the output.

## The HTTP media transport

`transport="http-media"` sends requests to a server that keeps its own model:
an image or video server on this machine or on the network, or a hosted API.

### Its name, and the `http` transport beside it

`http` stays the conversing transport (chat completions). `http-media` is a
separate transport, not a mode of `http`. It shares the provider's key
variable (`_agent_tools_runtime._API_KEY_ENV`) and nothing else: not the
request, the reply, the retries or the HTTP client. It uses `httpx` and
`httpcore` from the `agent` extra. They are imported by the firing only
(`_http_media_client.py`), so a class on this transport is made, planned,
exported and checked without them; a firing without them fails with
"transport='http-media' needs httpx, from wfpy's agent extra: pip install
'wfpy[agent]'".

**Built as `http-media`** in pull request 4, as recommended; the maintainer
may still choose another before the release. The names live in one
constant, `_generation_runtime.GENERATION_TRANSPORTS`.

| name | for | against |
| --- | --- | --- |
| `http-media` | says HTTP and covers both images and video | names no shape |
| `openai-images` | names the request shape | the same transport carries video, which OpenAI no longer serves (its Videos API was shut down on 2026-09-24, see Video) |
| `http-images` | plain | wrong for video |

The transport is two modules: `_http_media_runtime.py` (the dialects, the
class checks, the request, the reply, the retries; no `httpx` at import) and
`_http_media_client.py` (the HTTP client and its cancel). An `http-media`
agent makes images only in 1.5.0: a video output port is refused when the
class is made, and the transport's `kinds` in the sidecar's feature lists
`image` alone.

### Endpoint, key and model

- **`model=`** is resolved in this order:
  1. a `[models.<name>]` table with `engine = "http"`, whose `model` is the
     server's name of the model (the table's name if absent);
  2. `provider/model`, split only when `provider` is one of
     `_http_media_runtime.MEDIA_PROVIDER_DEFAULTS` (`openai` in 1.5.0), so
     that a server's model named like a hub id (`segmind/Segmind-Vega`) is
     sent whole;
  3. the model's name as written, together with `endpoint=`.
- **The endpoint** is a base URL ending before `/images`, for example
  `http://127.0.0.1:8080/v1`, taken from, in order:
  1. `endpoint=` on the decorator;
  2. the table's `endpoint`;
  3. the provider's default (`MEDIA_PROVIDER_DEFAULTS`): `openai` gives
     `https://api.openai.com/v1`, with `api = "openai"`.

  It is `http` or `https` with a host, and no user name, password, query or
  fragment: anything else is refused when the class is made (on the
  decorator) or when the connectors file is read (in a table).
  `WF_AGENT_ENDPOINT` and the `endpoint` of `config.json` are not read: they
  name a chat endpoint.
- **The key.**
  - A table's `api_key_env` names the variable that holds the key. If the
    variable is not set, the firing fails before any request, naming it.
  - Else the provider's variable (`OPENAI_API_KEY` for `openai`), **only when
    the endpoint's origin is the provider's own**. An `endpoint=` elsewhere
    with `openai/<model>` gets no key: the proposal gave it the provider's
    key, which would have sent an OpenAI key to any server a decorator names.
    The provider's own endpoint without its variable fails before any
    request.
  - Else no key and no header.

  A key is sent as `Authorization: Bearer <key>`, which every one of the five
  servers takes (sd-server also takes `X-Api-Key`). It is sent to the
  endpoint's origin (scheme, host and port) only. It is never in the debug
  meta, a log line, an error message (a server's error that quotes it is
  shown with `[key]` in its place, the lines that say a request is sent
  again included), the run record, the journal, the checkpoint, a file
  written, or an exported graph; the debug meta gives the variable's name
  (`keyFrom`). Every text leaves the transport's module through one object
  of the firing (`_Said`), which replaces the key as written,
  percent-encoded and JSON-escaped, and cuts a server's text only after
  that, so that no part of a key is left at the cut. httpx logs each
  request's URL whole at `INFO`, which every `wfpy run` sets, and httpcore
  a reply's headers at `DEBUG` (`--verbose`): their records of a request of
  this transport are dropped (`_http_media_client._QUIET`), and the
  firing's own lines say what happened.
- **Where a key goes.** The table's keys merge from the user's file and the
  workspace's key by key, as every table's do. **A key goes only where the
  user's file names both the variable and the endpoint in that table, or where
  the two are the provider's own** (`_http_media_runtime.key_held_back`, the one
  rule of Trust and safety):

  | `api_key_env` set by | endpoint in force set by | the key |
  | --- | --- | --- |
  | the user's file | the user's file | sent |
  | the user's file | the workspace's file, or the agent's `endpoint=` | not sent, unless the user's table gives the same one |
  | the user's file | the provider's default (`provider="openai"`, no endpoint set) | not sent, unless the variable is the provider's own: the workflow chose the provider |
  | the workspace's file | any of them | not sent, unless it names the provider's own variable for the provider's own address |

  Not sent means no request at all: the firing fails before any request, and
  says who asked for the key, where it would have gone, and the lines for the
  user's own file; `wfpy models list --check` says `no-key` with the same
  sentence, and has those lines in `fix`.
  `--check` reads the tables only: it cannot see an agent's `endpoint=`, so
  for a table with no endpoint it says "not checked: the table names no
  endpoint", and for a table with the user's endpoint it checks that one,
  with the key; only the firing refuses `endpoint=`. The first rule sent a key
  the workspace's file named to an endpoint it named too, on the ground that a
  project's code can read the environment anyway. That is reversed: `wfpy
  models list --check` runs none of a project's workflows, and sent any
  variable of the person's to any server, `AWS_SECRET_ACCESS_KEY` in the
  review's proof, for two lines of a data file. The agent's `endpoint=` counts
  as the project's, as the workspace's file does. A user's file inside the
  folder that holds the project's `.wfpy` is the project's to write, and pairs
  nothing.
- **The start line** says where the request goes, the model, the dialect and
  the key's variable: `endpoint=http://127.0.0.1:8080/v1 ([models.vega]),
  model=segmind/Segmind-Vega, api=openai, key from WF_DEMO_MEDIA_KEY`.

### The image request

The dialect of the server is `options["api"]`, or the table's `api`, or the
provider's: `openai` (the default), `localai`, `vllm-omni`, `sd-server` or
`sglang`. A dialect is an entry of `_http_media_runtime.DIALECTS`, with a
route for generations and one for edits. Each route holds the field the
server uses for each option (or none), whether it is JSON or multipart, the
formats it makes, whether it is told the format and asked for `b64_json`,
whether it makes one image a request whatever `n` says, and the fields of
the reference image and of the mask.

The table below was read from each server's documentation and source on
2026-12-22. It corrects the table of 2026-12-18 (corrections after it). None
of the five was run: the tests use a loopback stand-in of each.

| | OpenAI Images | LocalAI 5.3.0 | vLLM-Omni 0.34.0 | sd-server (master 96eeca11) | SGLang 1.0.1 |
| --- | --- | --- | --- | --- | --- |
| routes | `POST {endpoint}/images/generations`, `/images/edits` | same; `/images/edits` from 5.3.0 on (5.0 to 5.2 have `/images/inpainting` only) | same | same | same |
| generations | JSON | JSON | JSON | JSON | JSON |
| edits | JSON: `images` of `{image_url}` (a data URL), `mask` `{image_url}` | multipart: `image`, `mask` | multipart: `image`; no mask field wfpy sends | multipart: `image[]`, `mask` | multipart: `image`; a mask is refused (400) |
| `steps` | not taken | `step` (generations), `steps` (edits) | `num_inference_steps` | `sample_params.sample_steps`, inside `<sd_cpp_extra_args>{json}</sd_cpp_extra_args>` in the prompt | `num_inference_steps` |
| `seed` | not taken | `seed` (generations only) | `seed` | `seed`, inside the prompt's extra arguments | `seed` |
| `negative_prompt` | not taken | `negative_prompt` (generations only) | `negative_prompt` | inside the prompt's extra arguments | `negative_prompt` |
| `guidance` | not taken | not taken (the model's YAML only) | `guidance_scale` | `sample_params.guidance.txt_cfg`, inside the prompt's extra arguments | `guidance_scale` |
| `quality`, `background`, `moderation` | taken | not taken | not taken (`background` only picks a format when none is named, and wfpy names one) | not taken | not taken (`background` as vLLM-Omni's; its `quality` means another thing) |
| `output_compression` | taken | not taken | taken | taken | taken |
| formats | png, jpeg, webp, by `output_format` | PNG only | png, jpeg, webp, by `output_format` | png, jpeg, webp (edits: png, jpeg) | png, jpeg, webp, by `output_format` |
| `response_format` | not sent (GPT image models always give base64) | `b64_json` sent (else a URL under `/generated-images`) | `b64_json` sent (`url` is refused) | not read | `b64_json` sent (generations give a relative URL by default) |
| `n` | up to 10 | edits make one image whatever `n` says | taken (wfpy sends 1) | taken | clamped to 1 to 10 without a word (wfpy sends 1) |
| errors | `{"error": {"message", "type", "code"}}` | `{"error": {"code": int, "message"}}` | `{"error": {...}}`, a validation error 400 | `{"error": "message"}` | FastAPI `{"detail": ...}` |
| usage | token counts | zeros | none | none | counts |

Corrections to the table of 2026-12-18:

- OpenAI: `output_format` also names gif and svg for some models (wfpy asks
  for png, jpeg or webp only); `user` is deprecated for `safety_identifier`;
  edits also take multipart `image[]`; the current models are named
  `gpt-image-2.6-flare` and `gpt-image-2.6-sunburst`.
- LocalAI is at 5.3.0 (released 2026-12-18); guidance is not a request field
  (the model's YAML sets it); edits read `steps` where generations read
  `step`, and read no seed and no negative prompt.
- vLLM-Omni refuses `response_format: "url"`; its mask field is `mask_image`
  with a binding that could not be confirmed, so wfpy sends no mask; its
  validation errors are 400, not the 422 its documentation names.
- sd-server reads the extra arguments as nested JSON (`sample_params`), its
  edits refuse webp, and it ignores `model` and `response_format`.
- SGLang reads steps, seed, negative prompt and guidance as shared fields of
  the request, not fields a model declares; `url` replies work with its
  default `outputs/` folder; a mask is refused; its `quality` is an
  optimisation tier, not OpenAI's.

Corrections from the review of pull request 4, read the same day from the
tagged sources:

- LocalAI's `/v1/images/edits` is in `core/http/routes/openai.go` of 5.3.0
  and not of 5.2.0, which routes `/v1/images/inpainting` instead. An edit
  needs 5.3.0 or later; an older server's 404 is said with that version.
  Its edits read no seed and no negative prompt, and make one image a
  request: an edit of several output ports sends one request a port, and
  the pictures differ only by the server's own randomness, never by a seed.
- vLLM-Omni 0.34.0 (`images/helpers.py`, `_choose_output_format`) and SGLang
  1.0.1 (`entrypoints/openai/utils.py`, `choose_output_image_ext`) read
  `background` only to choose the format when the request names none (png
  for `transparent`); wfpy always names png, jpeg or webp, so the option has
  no effect there and is refused as not taken, where the table of the first
  round sent it.
- SGLang clamps `n` to 1 to 10 without a word (`image_api.py`). wfpy sends
  1, one request a port, each with its seed.

How the request is built:

- **Every request** carries `model` and `prompt`. It carries `size` when the
  options set it, and `output_format` from the port's extension where the
  route is told the format. A route that makes one format (LocalAI) refuses
  a port of another when the class is made, if the dialect is named there,
  else at the firing.
- **A route that takes a seed gets one request per output port**, each with
  that port's seed. **A route that takes no seed (OpenAI) gets one request**
  with `n` equal to the number of output ports, and its ports must then all
  have one format.
- **An edit** is a firing with an image input of the role `reference`, and a
  `mask` where the route takes one. The images are read from their paths,
  at most `MAX_IMAGE_BYTES` each, checked by their first bytes, and sent as
  the route says: data URLs in JSON (OpenAI), or files of a multipart form
  whose other fields are strings.
- **sd-server's options** go in one line of JSON appended to the prompt
  (`<sd_cpp_extra_args>...</sd_cpp_extra_args>`), as its server reads them.
- **`options["extra"]`** is merged into the body last, at the top level. A
  field the transport writes itself is refused when the class is made
  (`_http_media_runtime.OWNED_FIELDS`: `model`, `prompt`, `n`,
  `output_format`, `image`, `images`, `image[]`, `mask`, `mask_image`,
  `stream`, `partial_images`), and so is a field of a dialect's own option
  when the decorator names the dialect (`seed` in `extra` on `vllm-omni`:
  use the option). `response_format` may be set there, to ask a server for
  URL replies.
- **A common option that the route does not take is refused**, never dropped:
  when the class is made if `api` is in the decorator's options, else at the
  firing, before any request. That includes `seed` on OpenAI; a seed derived
  by wfpy and not sent is recorded as not sent (`seedsSent`).

### From the reply to a File token

- **`b64_json`** is decoded and checked against the port's extension by its
  first bytes:

  | format | signature |
  | --- | --- |
  | PNG | `\x89PNG\r\n\x1a\n` |
  | JPEG | `\xff\xd8\xff` |
  | WebP | `RIFF`, then `WEBP` at offset 8 |
  | GIF | `GIF8` |
  | MP4 | `ftyp` at offset 4 |

  A mismatch is an error that names both formats, and a format wfpy does not
  know is one too. wfpy does not convert the file. The bytes are written to
  the path the step chose under `generated/`, and the step copies them as for
  the local transport. A firing that fails removes the files it wrote.
- **A reply has as many images as the request asked for**, or the firing
  fails saying how many came.
- **`url`** is taken in three forms:
  - a `data:` URL in base64, decoded as `b64_json` is;
  - a relative URL, resolved against the endpoint followed by `/` (SGLang's
    `/v1/images/<id>/content`);
  - an `http` or `https` URL. Any other scheme is refused.

  It is fetched with one GET, within the deadline of the request that gave
  it (`timeout_ms` from the request's start), not tried again, its first
  bytes checked before the rest is written. The key is sent only if the
  URL's origin is the endpoint's. **No redirect is followed**, on a POST or a
  GET: a 3xx answer ends the firing with the address it names, without its
  query, user name or password. **An endpoint whose every address is
  public** does not get its URLs fetched from an address that is not,
  checked at the connection, after the name is looked up, so a name that
  changes its address between two lookups is caught. Public is global
  unicast, from wfpy's own table (`_http_media_client._is_public`, the same
  on every Python, where `ipaddress`'s `is_global` has changed between
  releases and counts `::a00:1`, 10.0.0.1 in the IPv4-compatible form, as
  global): not IANA's
  special-purpose IPv4 networks (this network, private, shared, loopback,
  link-local, `192.0.0.0/24`, documentation, benchmarking, the 6to4
  relay), multicast, reserved and broadcast; IPv6 in `2000::/3` only, less
  `2001::/23` (Teredo among it), `2001:db8::/32` and `3fff::/20`; and an
  IPv6 form that holds an IPv4 address (mapped, compatible, translated,
  NAT64's `64:ff9b::/96`, 6to4) only when that address is public. An
  endpoint on this machine or a private network may give such URLs, as
  LocalAI's `/generated-images` does. A reply URL's user name and password
  are in no message and no record.
- **The bounds.** `MAX_IMAGE_BYTES` is 128 MiB, for an image decoded or
  fetched and for an image input sent: eight times a 4096 by 4096 PNG of
  16 MB, past any image the five servers make (OpenAI's largest side is
  3840). A reply body is read up to the base64 of that size for each image
  asked for, plus 1 MiB, and no further: a reply past it ends the firing.
  The body is held in memory whole before it is parsed: about 1.7 GiB for a
  request of ten images at the bound.
- **The server's bytes are never re-encoded.**
- **The reply's `usage`** goes to the debug meta (`serverUsage`) and to a
  line after the finish line, as the server gave it, and each
  `revised_prompt` to the debug meta (`revisedPrompts`). The debug meta's
  key is not `usage`, which the runner reads as a chat model's token counts.

### Timeouts, retries and cost

- **Timeout.** `timeout_ms` bounds each request, from its connection to the
  last byte of its reply (and of a URL it gives): 600 s by default for an
  image. It bounds a request, not the firing: a request sent again takes at
  most three times `timeout_ms` and two waits of at most 60 s each (3 times
  600 s and 120 s, 32 minutes, at the defaults), and a dialect that takes a
  seed sends one such request for each output port, one after the other. OpenAI's guide says "Complex prompts may take up to 2 minutes"
  (https://developers.openai.com/api/docs/guides/image-generation).
- **Retried**, three attempts at most, each said on a line ("trying again in
  2 s (attempt 2 of 3)"):
  - a connect error or a connect timeout: nothing reached the server;
  - HTTP 429, unless its code is one of money or quota (`BILLING_CODES`:
    `credit_balance_exhausted`, the spend-limit codes, `insufficient_quota`);
  - HTTP 503, unless the server says `x-should-retry: false`.

  The wait comes from `Retry-After-Ms` or `Retry-After` (seconds or a date)
  when the server gives one, capped at 60 s (`RETRY_AFTER_CAP_S`), else 2
  then 4 s. A wait is woken by a Ctrl-C.
- **Not retried:**
  - **a read timeout, a connection closed before the reply, HTTP 500, 502
    and 504,** because the server, or the server behind a gateway, may have
    generated and billed the image. The proposal retried 502 and 504; a
    gateway that answers them may have passed the request on, so pull request
    4 does not;
  - **the billing and quota codes of 429;**
  - **400 `moderation_blocked`,** because the same prompt is refused again;
    the message quotes `moderation_details`;
  - **401, 403, 404, any other 4xx, and a 3xx.** A 404 of LocalAI's edits
    says that an edit needs LocalAI 5.3.0 or later;
  - **a certificate that cannot be verified,** since a second handshake
    meets the same certificate: nothing was sent, and the message says what
    failed. The certificates trusted are certifi's bundle, or the file
    `SSL_CERT_FILE` names (or the folder `SSL_CERT_DIR` names), which
    `httpx.create_ssl_context` reads; no proxy variable is read.

  The codes are from https://developers.openai.com/api/docs/guides/rate-limits
  and https://developers.openai.com/api/docs/guides/error-codes, read
  2026-12-22. A message quotes at most 400 characters of a server's error.
- **Nothing is paid for twice without being asked.** A firing in the journal
  is replayed from its file on `resume_from` and at a step, and sends
  nothing; a failed firing is sent again by a resume, as for every agent. A
  validator's attempt is a new paid image, with the next seed, and its
  number is the debug meta's `attempt`; on a server that takes no seed it
  differs only by the server's own randomness. **A firing that fails pays
  for what it made before the failure and keeps none of it:** on a dialect
  that sends one request a port, a failure at port k removes the images of
  ports 1 to k-1, and a resume or a validator's next attempt asks for them
  again.
- **A cancel.** A Ctrl-C, or the end of the run, closes the connection at
  once (`_http_media_client.Session.cancel` shuts the socket down from the
  interrupting thread; closing an `httpx.Client` from another thread does
  not wake a blocked read). **A server may still finish, and bill, a cancelled
  request**: the error says so.
- **Cost.**
  - wfpy computes no money. OpenAI returns token counts and no cost. Prices
    change: the first study's price table already names models that are now
    retired (DALL-E on 2026-05-12, `gpt-image-1` on 2026-10-23, `gpt-image-1-
    mini` and `gpt-image-1.5` on 2026-12-01, per
    https://developers.openai.com/api/docs/deprecations, read 2026-12-18).
  - The finish line counts the requests of the firing; the usage line prints
    the usage as the server gave it. The run record gains nothing in 1.5.0;
    phase 1 of `observability.md` would carry it.

### `wfpy models list` and `pull` with a server's table

- **`wfpy models list`** gives a table of `engine = "http"` as its model, its
  endpoint, its dialect and its key's variable, never the key.
- **`--check`** sends one `GET {endpoint}/models` with the table's key, with a
  10 s timeout: a list of models costs nothing on the five servers and
  generates nothing. It says `served` (the model is in the list),
  `not-served` (the list lacks it), `unlisted` (the server has no list, or
  answers it with 404, 405 or 501: ready, unknown), `unreachable` (a
  certificate that cannot be verified included), `no-key` (the table's
  variable is not set, the server refused the key, or the key is not sent
  because the workspace's file set the endpoint of a key the user's file
  names: then no request is made), or `unchecked` (no `httpx`). A check
  that sent an image request to be sure would be a paid image.
- **`pull`** of such a table is refused: "the server keeps its own model, and
  there is nothing to pull".

### Job-style APIs

**Images: none in 1.5.0.** OpenAI's Images API has no background mode, and its
Batch API's 24-hour window does not fit a firing (deprecations and background
pages, read 2026-12-18). sd-server's native `/sdcpp/v1/img_gen` and xAI's
deferred images are not used; the synchronous routes of the same servers are.

**Video: every remote video API is job-style.** They are covered in Video.

## Video

### Local video, through the same host

A video agent is a generation agent whose output ports have a video
extension (`.mp4`, `.gif`). Its options and its file are those of an image
agent, with `frames`, `fps` and `vae_tiling` (see the options table). Written
as a user writes it:

```python
@agent(
    prompt="{in.Subject}, slow pan",
    transport="local",
    model="cogvideo",
    options={"frames": 49, "fps": 8, "steps": 50, "seed": 7},
)
class Film:
    class Ports:
        Subject = Port[str](direction="in")
        Video = Port[File](direction="out", ext=".mp4")
```

with its table in `connectors.toml`:

```toml
[models.cogvideo]
model = "zai-org/CogVideoX-2b"
dtype = "float16"
```

`zai-org/CogVideoX-2b` is the repository once named `THUDM/CogVideoX-2b`; the
hub still redirects the old name to it.

The diffusers engine loads the pipeline class that the model's
`model_index.json` names (`CogVideoXPipeline`), by
`getattr(diffusers, <class>).from_pretrained(...)` with the image path's
arguments (`use_safetensors=True`, `local_files_only=True`,
`trust_remote_code=False`). That class must be one diffusers defines (see
Safety), and its call must take a frame count (`num_frames`, or Sana Video's
`frames`) and a prompt: a video agent on an image model, an image agent on a
video model, or a video agent on a pipeline whose call takes no prompt (Stable
Video Diffusion, which makes a video of an image alone) is refused with
`unsupported-pipeline` before any weight is read. Text to
video uses no image input. Image to video uses one, its `reference`, which is
passed as the pipeline's `image`: a pipeline whose call requires an image
(`CogVideoXImageToVideoPipeline`) refuses a request without one
(`bad-options`). A pipeline whose call takes none is given a reference
through its family's image-to-video class, made of its modules by that
class's constructor at the first such request (`VIDEO_IMAGE_FORMS`:
`WanPipeline` to `WanImageToVideoPipeline`; `_made_of_its_modules`, with
the modules and the config values diffusers' `DiffusionPipeline.from_pipe`
would give it, not by `from_pipe`, whose last step casts the modules it
shares with the loaded pipeline in place, to float32 where it is given no
dtype, and with a dtype the parameters a load keeps in float32; the auto
pipelines' `from_pipe`, which makes an image model's forms, casts nothing),
where the model's configs say that class can
run its weights (`_image_form_refused`, from diffusers 0.43.0's
`pipeline_wan_i2v.py`): with the pipeline config's `expand_timesteps` (Wan
2.2 TI2V 5B) the reference's latents take the first latent frame's place and
the transformer takes the VAE's `z_dim` channels as for text; without it the
transformer is given `2 * z_dim + scale_factor_temporal` channels, which a
text-to-video transformer (Wan 2.1 T2V, 16 channels) does not take, and a
transformer with an `image_dim` needs an image encoder that a text-to-video
repository has not; each transformer is held to it (Wan 2.2 A14B's
`transformer_2` is given the same input), and a config value not of the
type the library reads is not read (`inspect` says `unknown`, a generation
refuses). Otherwise, and for a family with no such class, the reference is
refused (`unsupported-pipeline`) in words that say why. One rule
(`driver._reference_refused`) is asked by every place, with the configs
each has: a run's check before it starts (an agent's roles are known then:
the agent that gives the reference is named, as a missing model's agent is,
`ModelsMissing`, whatever the run may download; `wfpy models needed` says
it, `refusedAtLoad`, and exits 1; a model not in the cache that the run may
download is read on the hub first, as `inspect` reads it, and refused
before the download; one it may not download is said missing first), the
load and the run's estimate (the
request's `asks` say which agent gives one; the folder's
`model_index.json`, `transformer/config.json` and `vae/config.json` read
before any weight), `wfpy models list --check` (said of each table whose
class `VIDEO_IMAGE_FORMS` names, from its note's folder with no model's
process; a table being no agent, the status kept), `inspect`, and the generation itself (the
loaded pipeline's configs). The model is one: the two forms share their modules, its key has
no form (two agents of one table, one of each task, share one load, as an
image model's forms do), its memory figures are its load's, and `inspect`
says the form's verdict from `model_index.json`, `transformer/config.json`
and `vae/config.json` read on the hub, no weight fetched (a search's row,
which reads no config, says `unknown`). A mask is refused on a video agent.

**Image to video has not run on a real model.** It is built to the
pipelines' signatures and tested on the stand-ins only: no permissively
licensed image-to-video checkpoint that the project's GV100 can run was
approved for the tests.

Video pipelines in diffusers 0.43.0, from their `__call__` signatures
(https://github.com/huggingface/diffusers/blob/v0.43.0/src/diffusers/pipelines/,
read 2026-12-18):

| pipeline | default size | default frames | steps, guidance | frame count argument | frame rate argument | the file's rate without `fps` | step callback | run on a real model |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `WanPipeline`, `WanImageToVideoPipeline` | 832 by 480 | 81 | 50, 5.0 | `num_frames` | none | 16 (`wan/pipeline_wan.py:73`, `pipeline_wan_i2v.py:91`) | yes | no: stand-ins only |
| `CogVideoXPipeline`, `CogVideoXImageToVideoPipeline` | from the transformer's config (720 by 480 for 2b) | 49 | 50, 6 | `num_frames` | none | 8 (`cogvideo/pipeline_cogvideox.py:63`, `pipeline_cogvideox_image2video.py:62`) | yes | `CogVideoXPipeline` (CogVideoX-2b); image to video: stand-ins only |
| `LTXPipeline`, `LTXImageToVideoPipeline` | 704 by 512 | 161 | 50, 3 | `num_frames` | `frame_rate` (25) | 25, the call's `frame_rate` (its example writes 24, `ltx/pipeline_ltx.py:64`: wfpy keeps the file at the rate the model was given) | yes | no: stand-ins only |
| `SanaVideoPipeline` | 832 by 480 | 81 | 50, 6.0 | `frames` | none | 16 (`sana_video/pipeline_sana_video.py:121`) | yes | no: stand-ins only |
| `Kandinsky5T2VPipeline` | 768 by 512 | 121 | 50, 5.0 | `num_frames` | none | 24 (`kandinsky5/pipeline_kandinsky.py:93`) | yes | no, and no stand-in |
| `MotifVideoPipeline` | 1280 by 736 | 121 | 50, no `guidance_scale` | `num_frames` | none | 24 (`motif_video/pipeline_motif_video.py:69`) | yes | no, and no stand-in |
| `HunyuanVideo15Pipeline` | | 121 | 50, no `guidance_scale` | `num_frames` | none | refused | **no** | refused |

The file and line of each rate are those of diffusers 0.43.0's
`src/diffusers/pipelines/`, where each pipeline's own example writes its video
(`export_to_video(..., fps=...)`); they are in `driver.FAMILY_FPS`, and
the drift check holds each example's text.

The engine maps the options onto a pipeline by reading its call's signature:

- `size` becomes `height` and `width`;
- `frames` becomes `num_frames` or `frames`, whichever the call takes;
- `fps` becomes `frame_rate` where the call takes it (LTX), and is always the
  frame rate of the file written; without `fps`, the file's rate is the call's
  own `frame_rate` default where it has one, else the family's rate of the
  table above, else 8, which the run line names as wfpy's default ("wfpy's
  default rate: the model's card names the rate it was made for; set
  options['fps']"): a video played at another rate than it was made for
  plays too fast or too slow, and nothing else would say so;
- `use_resolution_binning` is false where the call takes it (Sana Video's,
  true by default): with it, the call makes the size of its own table nearest
  in aspect, checks that size, and resizes the frames back, so that 512 by 512
  would be refused naming 624 by 624, a size the agent never gave, and 1280 by
  704 would be made at 832 by 480 and scaled up without a word; without it,
  the size made is the size asked, and the engine's own check of the size is
  the one that speaks. `extra` may not set it;
- `steps` becomes `num_inference_steps`, and `guidance` becomes
  `guidance_scale`, each refused with `bad-options` where the call has no such
  argument;
- `num_videos_per_prompt` is 1 where the call takes it, and the seed of the
  port becomes a `torch.Generator`;
- `extra` passes arguments the call names, and none the engine sets itself
  (the frame count, the frame rate and the count of videos included).

**One call for each output port.** CogVideoX's call sets
`num_videos_per_prompt = 1` whatever it is given, so a call makes one video.
The engine makes each output port's video with a call of its own and the
port's own seed: an agent with an `.mp4` port and a `.gif` port runs the
model twice, each time with all its steps, and each port's line on the run
gives that port's own time. The step events count across the ports (two ports
of 50 steps are steps 1 to 100 of 100), and a cancel ends the generation at the
end of a step, or between two ports. A generation that ends before its last
port leaves no file of the ports before it. The decode cannot be interrupted:
a cancel that comes after the last step waits for the decode and the write
(about 15 to 18 s for CogVideoX-2b at its defaults, tiled), and the run then
says the generation "was cancelled after its last step, while what it made was
decoded and written, and nothing of it was kept".

**Sizes.** The engine refuses, before the first step, a size whose sides are
not multiples of the pipeline's factor: the lcm of its video processor's
`vae_scale_factor`, and its VAE's spatial factor (`vae_scale_factor_spatial`)
times its transformer's spatial patch (an int, or the last two entries of
Wan's `[1, 2, 2]`). That is 16 for CogVideoX, Wan 2.1 and Wan 2.2 A14B, 32
for Wan 2.2 TI2V-5B, whose VAE's `scale_factor_spatial` is 16 (Wan's pipelines
read it from the VAE's config, and their call rounds any other size down
with a warning only: 1280x720 would come back as 1280x704), and 32 for LTX,
whose factor is in its video processor alone. For Wan the same rule is read
from the configs before any weight (`wan_size_factor`: the VAE's
`scale_factor_spatial`, `WAN_CONFIG_DEFAULTS` 8 where it is not written,
times the transformer's `patch_size`; the drift check holds the call's
lines), and `inspect` says it as `size`'s `multipleOf` and `rule`, its
example one the model takes. CogVideoX's own check asks only for
multiples of 8, and a side that is a multiple of 8 and not of 16 is cut by its
patching.

**Frame counts are said, never silent.** A pipeline may make another count
than the one asked, and the reply gives the frames written beside the count
asked (`framesAsked` of its `record`), with a rule (`framesRule`) only where
the engine knows one that holds for every count. CogVideoX's is such a rule. Its call makes
`latent_frames = (num_frames - 1) // vae_scale_factor_temporal + 1` latent
frames, and its VAE decodes them two at a time, the first three together when
their count is odd (`AutoencoderKLCogVideoX._decode`,
`num_latent_frames_batch_size = 2`): one latent frame gives 1 frame, 2m give
8m, and 2m + 1 give 8m + 1, tiled or not (measured on the VAE of diffusers
0.43.0 for 1 to 8 latent frames). So 1, 8, 9, 16, 17, ..., 48, 49 come back as
asked, and any other count is changed, up or down: 5 asked gives 8, 10 gives 9,
13 gives 16. The finish line says it: `generated Video: 720x480, 16 frames at
8 fps (asked for 13; CogVideoXPipeline gives back as asked a count that is a
multiple of 8 or one more (1, 8, 9, 16, 17, ..., 48, 49), and changes any
other), seed ...`. Wan rounds a count with a warning of its own, and LTX's and
Sana Video's VAEs were not measured: for them the run says the count asked and
the count written, and no rule.

**A video model's own sound.** LTX-2's call gives the sound it made with the
frames (`LTX2PipelineOutput.audio`, from its `audio_vae` and `vocoder`). A
video agent keeps only the frames: the reply's `record` says `soundDropped`
(`{"pipeline": ...}`), the run prints one line once a run for each agent
(`f: this model makes sound with its video, but a video agent keeps only the
picture, so f's .mp4 has no sound. Detail: LTX2Pipeline gives its sound as
`audio`, which wfpy does not write.`), and `inspect` says the same (`soundDropped`, a `sound:` line) for a video model
whose index names either part (`VIDEO_SOUND_PARTS`). Keeping it needs three
things this version has not: the waveform at the vocoder's rate written
beside the frames (the sound writer of audio agents), the .mp4 made with
both streams by ffmpeg (`-i` the frames' file and the WAV, `-c:v copy
-c:a aac`, `-shortest`), and an output port that says the file has sound
(an agent of video and audio kinds at once, which `kind_of` refuses today).

**Guidance and the negative prompt.** CogVideoX decides its guidance inside
its call (`do_classifier_free_guidance = guidance_scale > 1.0`, a local of the
call) and has no attribute that says it. For CogVideoX the engine reads the
call's guidance, or the call's default (6): at a guidance of 1 or below the
negative prompt is unused, and the run says so as it does for an image.

**The sampler and LoRAs are for images in 1.5.0.** A `sampler` on a video
agent is refused when the class is made, and by the host, because no
scheduler of the sampler table fits a video model: Wan's, LTX's and Sana's are
of flow matching, and CogVideoX's `CogVideoXDDIMScheduler` shifts its noise
schedule (`snr_shift_scale`, 3.0), which every scheduler of the table drops. A
LoRA on a video agent is refused the same two ways, with its reason: the
engine's check that a LoRA is taken whole (the layers its file has weights
for, counted against the layers that took it) is held to image pipelines, and
to no video model's transformer. An argument of one kind's call in `extra`
(`num_frames` on an image agent, `num_images_per_prompt` on a video agent) is
refused as one the transport sets for that kind, not with an option the agent
does not take.

A pipeline whose call does not take `callback_on_step_end` cannot be cancelled
between steps (`HunyuanVideo15Pipeline`, and modular pipelines, which "don't
carry the `callback_on_step_end` and `interrupt` mechanism" per
https://huggingface.co/docs/diffusers/en/using-diffusers/callback, read
2026-12-18). The host refuses such a pipeline with `unsupported-pipeline` in
1.5.0, before its weights are read. Otherwise a timeout of a minutes-long
generation would have to kill the host.

**Small, ungated video models with permissive licences.** The figures in this
table come from the model cards (https://huggingface.co/<id>) and the hub API
(https://huggingface.co/api/models/<id>), read 2026-12-18. Only
`zai-org/CogVideoX-2b` was downloaded and run (pull request 5, below).

| model | licence | download | memory (card) | time (card) | dtype the card asks for |
| --- | --- | --- | --- | --- | --- |
| `zai-org/CogVideoX-2b` | Apache-2.0 | 13.8 GB | "from 4GB" in FP16 with diffusers' optimizations, about 3 times more without | about 90 s on one A100, 45 s on one H100, 50 steps, 49 frames at 720 by 480 | FP16 ("trained with FP16") |
| `Wan-AI/Wan2.1-T2V-1.3B-Diffusers` | Apache-2.0 | 28.9 GB, of which the UMT5 text encoder in F32 is 22.7 GB | 8.19 GB (the original repository's code, with offload) | 5 s of 480p in about 4 minutes on an RTX 4090 (same) | bf16, VAE in fp32 |
| `Wan-AI/Wan2.2-TI2V-5B-Diffusers` | Apache-2.0 | 34.2 GB | at least 24 GB, with offload | 5 s of 720p in under 9 minutes on one consumer GPU | bf16 |
| `Efficient-Large-Model/SANA-Video_2B_480p_diffusers` | Apache-2.0 | 14.0 GB | not stated | 5 s of 720p in 71 s, or 29 s with NVFP4, on an RTX 5090 | bf16 or fp32 |
| `kandinskylab/Kandinsky-5.0-T2V-Lite-sft-5s-Diffusers` | MIT | 23.9 GB (with `.bin`, Flax and TF copies, which `use_safetensors=True` does not read; not verified) | not stated | not stated | bf16 |
| `Motif-Technologies/Motif-Video-2B` | Apache-2.0, which the card's source marks as a placeholder ("TODO: confirm final license") | 17.3 GB | about 30 GB; 19 GB with model offload; 15 GB adding FP8 | 14.75 s per step on an RTX 4090 | bf16 |

Excluded:

- **LTX-Video**, whose licences are "academic or research purposes only"
  (2B v0.9) or the LTXV Open Weights License, which requires a paid licence of
  companies with annual revenues of at least 10 million dollars (v0.9.6 and
  later);
- **AnyFlow**, whose licence is non-commercial;
- **HunyuanVideo 1.5**, which has a custom licence and 8.3B parameters.

**The model to check 1.5.0 with is `zai-org/CogVideoX-2b`.** Volta GPUs have
no bf16 tensor cores: the NVIDIA Ampere tuning guide lists 16-bit tensor core
inputs as "Volta: FP16" and "Ampere: FP16 / BFloat16"
(https://docs.nvidia.com/cuda/ampere-tuning-guide/index.html, read
2026-12-18). Every other card in the table asks for bf16. CogVideoX-2b was
trained in FP16, and its card recommends "the precision the model was trained
with". It is also the smallest download. Wan 2.1 1.3B is the second check, on
a GPU with bf16 (Ampere or newer). On the GV100, PyTorch runs bfloat16 by
emulation (`torch.cuda.is_bf16_supported()` is True, and False with
`including_emulation=False`; a bfloat16 matmul and a convolution both run);
its speed on a real model is not measured, and wfpy checks nothing of it.

**CogVideoX-2b on the project's GV100 (32 GB)**, revision `1137dac`,
float16, diffusers 0.43.0, PyTorch 2.14.1 with CUDA 12.6, measured on
2026-12-22 and 2026-12-23:

| case | steps | frames | time a step | decode | whole call | peak allocated | peak reserved |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 9 frames, VAE untiled | 8 | 9 | 0.77 s | 2.3 s | | 26,318 MiB | 31,636 MiB |
| defaults, VAE untiled | 50 | 49 | 8.8 s | out of memory | | 28,239 MiB | 31,784 MiB |
| defaults, VAE tiled | 50 | 49 | 8.8 s | 16.0 s | 455 s | 18,872 MiB | 21,156 MiB |
| defaults, VAE tiled, `offload = "model"` | 50 | 49 | 7.8 s | 18.3 s | 423 s | 11,054 MiB | 11,068 MiB |

The rows above are diffusers called directly. Through wfpy's engine (part V of
`engines/diffusers/tests/manual/check_real_model.py`, a `wfpy run` for each case, on 2026-12-23),
with the GPU's memory as nvidia-smi gives it, sampled every 0.5 s (the CUDA
context and PyTorch's cache included):

| case | load | the call | GPU memory, at most |
| --- | --- | --- | --- |
| two ports (`.mp4`, `.gif`), 9 frames, 8 steps | 15.4 s | 18.0 s for both ports | 20,868 MiB |
| 10 frames asked, 8 steps (9 written, and said) | 13.9 s | 9.5 s | 20,878 MiB |
| defaults, tiled | 16.1 s | 403.8 s | 21,783 MiB |
| defaults with 2 steps, `vae_tiling: false` | 14.0 s | out of memory at the decode | 32,379 MiB |
| the same with the VAE tiled, the model loaded again | 14.3 s | 31.2 s | 21,924 MiB |
| defaults, tiled, `offload = "model"` | 9.2 s | 429.5 s | 11,765 MiB |

A cancel at the third step of a generation of 400 ended it 0.8 s later, left
no file, and the next generation ran on the model it kept (a load of 0 ms).
At 9 frames and 8 steps CogVideoX-2b makes a nearly flat pale frame (a
deviation of under 1 of 255 in each channel), through wfpy as through
diffusers called directly: too few steps for this model, and not a fault the
engine sees (the frames are not of one colour). At its defaults the picture is
the scene asked for.

The download was 13,775,555,658 bytes in 16 files (210 s). The load takes 2
to 3 s from disk and 6 s to the GPU, where the weights hold 14,965 MiB
allocated (the engine's figure for the weights alone, from their safetensors
headers, is 12,725 MB). At its
defaults (49 frames of 720 by 480) the untiled decode ran out of memory after
the 50 steps, asking for 1.32 GiB more. **For a video agent the VAE's tiling
is therefore on** unless its options say `vae_tiling: false`; an image agent
keeps the image path's default (untiled, unless the model's table says
`vae_tiling = true`); for a video agent the table's `vae_tiling = false` has
no effect, since the call's own default is on. The option is the call's: the
engine turns the VAE's tiling on or off for the call and puts it back after
it, so that the model's other agents find the VAE as it was loaded. A VAE
tiles where it holds `use_tiling`: every VAE of diffusers has `enable_tiling`
(`AutoencoderMixin`'s, which raises `NotImplementedError` on a VAE without
`use_tiling`, `models/autoencoders/vae.py`), so the engine reads the
attribute, not the method. A VAE that cannot tile runs untiled where the agent
gave no `vae_tiling`, and the reply says so; a `true` the agent wrote is
refused; an error of the VAE's own as its tiling is turned on or off is said
as the VAE's (`failed`), and the pipeline is not called. An out-of-memory
error of a video names what makes one fit: `vae_tiling` where it is off, fewer
frames, a smaller size, an offload where the model's table has none, and a
smaller dtype where its dtype is `float32`. The MP4 of
the tiled run is 152 KB (h264, yuv420p, 720 by 480, 8 fps, 49 frames, 6.1 s),
written in 0.85 s; its GIF is 6.9 MB, written in 5.4 s.

**The tokenizer.** CogVideoX's T5 tokenizer is one SentencePiece file
(`tokenizer/spiece.model`) and no `tokenizer.json`. transformers 5.27 reads
such a file only through `sentencepiece` and `protobuf`, and without them
logs "Could not extract SentencePiece model ... Falling back to TikToken
extractor." and raises `ValueError: tiktoken is required to read a tiktoken
file`, which names neither package. The two are in the `local` extra, and
the engine refuses such a model on an interpreter without them, before any
weight is read, with `engine-missing` naming the two packages and the `local`
extra. `wfpy models list --check` says it too. Wan's and Sana Video's
repositories ship a `tokenizer.json`.

**Memory.** A video model is larger than Vega, and diffusers offers ways to
trade time for memory (https://huggingface.co/docs/diffusers/en/optimization/memory,
read 2026-12-18):

| table key | diffusers call | the docs say |
| --- | --- | --- |
| `offload = "model"` | `enable_model_cpu_offload(device=<the device>)` | a "faster alternative" to sequential offload, with smaller savings; 19 GB against 33 GB for CogVideoX-5b (CogVideoX page) |
| `offload = "sequential"` | `enable_sequential_cpu_offload(device=<the device>)` | "extremely slow"; under 4 GB against about 33 GB for CogVideoX |
| `offload = "group"` | `enable_group_offload(onload_device=<the device>, offload_type="leaf_level")`, without streams | with `use_stream=True`, needs "2x the amount of memory as the model size" of CPU memory |
| `vae_tiling = true` | `pipe.vae.enable_tiling()` | 11 GB with model offload for CogVideoX |

Offload is a machine setting: it goes in the model's table, not in the
decorator, and it is part of the model's key. The four keys act from pull
request 2, on an image model too. Offload installs hooks and must
not be combined with `.to(device)` ("Don't move the pipeline to CUDA before
calling" it), so the engine does one or the other. The diffusers memory page
says `AutoencoderKLWan` supports neither slicing nor tiling, but its v0.43.0
source defines `enable_tiling()`. The engine calls `enable_tiling()` where the
VAE defines it, and says that it is absent otherwise. The table's
`vae_tiling` sets the VAE as it is loaded; a video agent's own `vae_tiling`
(on by default) decides each of its calls.

**What writes the file.**

- **`.mp4`** is written by `diffusers.utils.export_to_video`
  (`export_utils.py`, diffusers 0.43.0). It writes through imageio's ffmpeg
  plugin with `libx264` and `yuv420p`, quality 5 of 10
  (https://imageio.readthedocs.io/en/stable/_autosummary/imageio.plugins.ffmpeg.html,
  read 2026-12-18). It needs `imageio` and `imageio-ffmpeg`, the `video`
  extra. The `imageio-ffmpeg` wheel ships its own ffmpeg (68 MB for
  manylinux x86_64).
- **Without imageio,** diffusers falls back to OpenCV's `mp4v` writer
  (`_legacy_export_to_video`), which never calls `video_writer.release()`.
  **With imageio but without imageio-ffmpeg,** it raises after the generation
  ("Unable to find a compatible ffmpeg installation"). Both failures would
  come after minutes of GPU work. The host therefore checks, before the first
  step of a generation with an `.mp4` port, that both import and that
  `imageio_ffmpeg.get_ffmpeg_exe()` finds an ffmpeg, and fails with
  `engine-missing`, naming `wfpy[video]`, otherwise.
- **imageio scales a frame up** to a multiple of 16 (`macro_block_size=16`).
  wfpy therefore refuses, when the class is made, a `size` for an `.mp4` port
  that is not a multiple of 16 in both directions.
- **`.gif`** is written by `export_to_gif`, with Pillow and no extra, at
  `1000 // fps` milliseconds a frame.
- **`.webm`** is not in 1.5.0.
- **A video whose every frame is of one colour** is not delivered
  (`blank-output`), as an image of one colour is not.

imageio 2.38.1 and later require Python 3.11 (https://pypi.org/pypi/imageio/json,
read 2026-12-18). The `video` extra carries the same marker as `local`, with
the versions tested as its lower bounds: `imageio>=2.39` and
`imageio-ffmpeg>=0.8.2`.

### Remote video

Every remote video API is a job: submit, wait, fetch. The APIs differ in every
part, as the table below shows (each read 2026-12-18; sources at the end):

| service | submit | wait | cancel | how long the result is kept |
| --- | --- | --- | --- | --- |
| vLLM-Omni 0.34.0 | `POST /v1/videos` (multipart) | `GET /v1/videos/{id}`: `queued`, `in_progress`, `completed`; content at `/content` | `DELETE /v1/videos/{id}` | a time set by an environment variable |
| SGLang 1.0.0 | `POST /v1/videos` | `GET /v1/videos/{id}`: `queued`, `in_progress`, `completed`, `failed` | `DELETE` | not verified |
| sd-server | `POST /sdcpp/v1/vid_gen`, answered 202 | `GET /sdcpp/v1/jobs/{id}` | its cancel route | 600 s after completion |
| fal | `POST https://queue.fal.run/{owner}/{app}` | `GET .../requests/{id}/status`: `IN_QUEUE`, `IN_PROGRESS`, `COMPLETED` (a failure is also `COMPLETED`, with `error`) | `PUT .../cancel` (200 removed, 202 signalled, 400 already complete) | 1 hour; 6 minutes for results of 10 KB or more |
| Replicate | `POST /v1/predictions` (`Prefer: wait` up to 60 s) | `GET /v1/predictions/{id}`: `starting`, `processing`, `succeeded`, `failed`, `canceled`, `aborted` | `POST .../cancel` | inputs, outputs and logs removed after an hour |
| Runway | `POST /v1/text_to_video`, `/v1/image_to_video` | `GET /v1/tasks/{id}`, no more often than every 5 s | `DELETE /v1/tasks/{id}`, which does not guarantee that generation stops | output URLs expire within 24 to 48 hours |
| Gemini API (Omni Flash) | `POST /v1beta/interactions` with `background=true` | `GET /v1beta/interactions/{id}`: `in_progress`, `completed`, `failed`, `cancelled` | `POST .../{id}/cancel` | 55 days on the paid tier, 1 day on the free tier; files 48 hours |
| OpenAI | the Videos API and Sora 2 were shut down on 2026-09-24, with no replacement | | | |

**Remote video in 1.5.0: one dialect, last and droppable**, as recommended:
the `/v1/videos` shape that vLLM-Omni and SGLang share, in the last pull
request of the release, which can be dropped. That shape needs no account, can be tested
against a loopback stub, and is the one the two self-hosted servers agree on.
The hosted services each need a dialect of their own, and none is in 1.5.0.

- **The alternative** is no remote video in 1.5.0. That costs nothing now, and
  decision 2's "video models" is then met by the local transport alone.
- **The other alternative** is a hosted service in 1.5.0. Its cost is an
  account and paid calls to test it, and a dialect that may change: two of the
  services above changed their API this year (the OpenAI and Gemini rows).

**How a job firing waits, is cancelled and resumes:**

- **Submit.** The firing sends the job and stores its id on the actor in a new
  field, `RuntimeActor.media_job`. The field holds the id, the endpoint, the
  attempt, a digest of the firing's inputs, and the time of submission. It is
  added to `_checkpoint_runtime.actor_state` and `restore_actor_state`, which
  CLAUDE.md requires of new per-actor state.
- **Wait.** The firing polls every 5 s until the job is `completed` or
  `failed`, then fetches the content into the chosen path. Five seconds is
  Runway's stated minimum and fits the others. The whole wait is limited by
  `timeout_ms`. The firing clears `media_job` before it ends, so a journal
  entry never holds one.
- **Cancel on timeout.** When `timeout_ms` passes, the firing sends `DELETE`
  for the job and raises.
- **Cancel when the run stops for another reason** (another actor failed, or
  Ctrl-C). The job is left running. Its id stays in the actor's state, which
  the checkpoint keeps.
- **Resume.** A firing first reads `media_job`. If the job matches the inputs'
  digest and the attempt, the firing polls that job instead of submitting a new
  one. If the server answers 404 (the job expired), the firing submits again,
  with a warning that the earlier job may have been paid for.
- **A `SIGKILL` writes no checkpoint,** so the job is lost, and may have been
  paid for.

### What changes for minutes-long firings

- **The default `timeout_ms`** of a video agent is 3,600,000 ms (see The
  decorator).
- **A worker is held.** The firing's thread waits on a pipe or between polls.
  The default pool is `min(32, os.cpu_count() + 4)` threads (`execute_plan`'s
  docstring), so other actors keep firing. With `max_workers=1`, nothing else
  runs meanwhile.
- **The GPU limit.** With `max_concurrent = 1`, an image agent on the same host
  waits behind a video, and its start line says what it waits for. Two hosts
  on two devices keep them apart.
- **Progress.** The host's step events go to the event stream, so a long
  firing shows where it is.
- **A failure loses the work done.** A firing that fails after four minutes is
  run again on resume, from the start, with the same seed and request;
  whether that gives the same bytes is the library's and the card's (see "A
  seed is handed to the library as it is"), and the journal keeps the files
  of the firings that finished.

### What 1.5.0 promises for video, and what it does not

1.5.0 promises:

- a local video model whose diffusers pipeline takes `callback_on_step_end`;
- text to video, or image to video from one reference image;
- MP4 output (with `wfpy[video]`) or GIF output;
- running on the device of its host, cancelled between steps and between
  output ports;
- and, if the last pull request lands, the `/v1/videos` dialect.

1.5.0 does not promise:

- audio (LTX-2 writes it through PyAV, `encode_video`);
- video to video, long multi-prompt video, frame interpolation or upscaling;
- the hosted video services;
- any figure for time or memory on a particular GPU: the figures above are
  CogVideoX-2b's on one GV100, measured once;
- image to video on a real model, which was tested on stand-ins only.

## Sound

A sound model is a pipeline whose call takes a length in seconds and no
frame count (`_makes_sound`; Stable Audio Open's `StableAudioPipeline` is the
one this version is tested on, against stand-ins held to diffusers 0.43 by
the drift check). The engine makes one call for each output port
(`_sounds`, `_audio_call`): the prompt, the negative prompt, `steps`
as `num_inference_steps`, `guidance` as `guidance_scale`, `seconds` under the
call's argument of a length (`audio_end_in_s`; the pipeline's longest where
absent, 47.55 s for Stable Audio Open: its transformer's `sample_size` of its
VAE's hops), one waveform (`num_waveforms_per_prompt` 1), the port's seed, a
tensor out (`output_type` `pt`). Stable Audio's call has no
`callback_on_step_end`: the cancel goes through its older `callback` with
`callback_steps` 1 (`_check_sound_cancellable`, held by the drift check), and
a class with neither is refused at its load and by `inspect` and `search`
(`unsupported-pipeline`: "wfpy cannot run this model: it could not be
stopped part way through a sound"). The model's longest sound is read from
its configs alone (`longest_sound`, `LONGEST_SOUND_FROM`: the transformer's
`sample_size` times the VAE's hop length, the product of its
`downsampling_ratios`, over its `sampling_rate`, as the call computes it;
`SOUND_CONFIG_DEFAULTS` for a value a config leaves out; the drift check
holds the lines and the defaults): a length past it is a `length` refusal
of the check before a run and of `models needed` (`refused_before_load`,
before any weight and any download: "This model makes at most 47.55
seconds of sound, and 's' asks for 60."), `inspect` says it as `seconds`'s
`max` and `rule`, and the engine refuses it before the call
(`bad-options`, the model kept). `seconds` past `SOUND_MAX_SECONDS` (600)
is refused where the class is made.

The waveform is read as the call gives it, (channels, samples) at the rate
its VAE says (`sampling_rate`, or its vocoder's), its size checked against
`SOUND_MAX_BYTES` before anything is converted, and clamped, scaled to 16
bits, rounded half to even and interleaved by PyTorch in the worker
(`_sound_samples`: no Python number is made of a sample; 600 s of stereo
takes under a second). It is refused (`blank-output`, nothing written, the
model kept) where a sample is not finite ("the model broke down at float16 ...
Set dtype = "float32"", or, at float32 already, another prompt or seed) or
every sample is below one step of a 16-bit file (`SILENT`: "the model made only
silence ... Try another prompt or seed", the dtype only if it happens every
time). A `.wav` is written by the standard library (16-bit, the call's
channels and rate, the channels interleaved), with the generation's facts as JSON in its `LIST`/`INFO`/`ICMT`
chunk; a `.flac`, `.mp3` or `.ogg` is made of that WAV by the ffmpeg of the
host's imageio-ffmpeg (`-metadata comment=` the same facts), and a host
without one refuses such a port before the first step (`engine-missing`,
naming the install and the `.wav`). Each file is written under a hidden name
beside its own (`.NAME.part.wav`), and has its own once every sound of the
generation is made; one that ends without its every sound leaves none. One sound's samples are bounded by `SOUND_MAX_BYTES` (512 MiB
at 16-bit), and ffmpeg by `SOUND_ENCODE_S` (300 s), past which it is
killed and said in plain words; its command, which holds the prompt, is in
no message, and its error text is read as UTF-8 with replacement
(`_encode_sound`). ffmpeg is the worker's child, in the host's process
group (a kill of the group ends it); the writer kills it at a cancel,
looked at every `SOUND_ENCODE_POLL_S` (0.1 s), so the worker answers the
cancel within its grace; on Linux the kernel kills it when the worker's
thread that started it ends (`PR_SET_PDEATHSIG`), so a worker killed
outright leaves no ffmpeg. macOS has no such call: there an ffmpeg whose
worker was killed outright alone runs to the end of its (finite) input.
The hidden parts a sound is written through (`sound_parts`) are removed
with its path by the firing that does not deliver it, whoever made them.
imageio-ffmpeg 0.8.2 ships a static ffmpeg for macOS on arm64 and x86_64;
its mp3 and ogg encoders were read on Linux only, and the Mac's test says
the rest. The reply's item says
`seconds`, `sampleRate`, `channels`, `samples`, `format` and `bytes` of what was
written (`bytes` where `job.write_sound` wrote it), with the `sizeBytes`
that wfpy says of every file; the run's line says `1.5 s, 44100 Hz, stereo`. Under `memory_mb`, and on `mps`,
the process gives PyTorch's cache back after the generation, as an image's.

Stable Audio Open's scheduler, `CosineDPMSolverMultistepScheduler`, runs on
torchsde, which diffusers guards: without it the library makes a stand-in
of the class that raises at the load. A component class of a model's index
that needs a package is in `COMPONENT_PACKAGES` (held by the drift check to
`utils/dummy_torch_and_torchsde_objects.py`), said before any weight as a
pipeline class's package is (`engine-missing`, the `packages` refusal of the
check before a run, `inspect`'s `packages`). torchsde is not in the `local`
extra (it pulls scipy): the words name its install.

Stable Audio Open is gated: the hub gives its files only to an account that
accepted its licence, and wfpy sends a token only where `token_env` names
the variable that holds it. A download the hub refuses that way is
`no-access`, in words that say to open the model's page while signed in and
accept the licence, and, where no token was sent, to name a token variable
in the model's table (`gated_said`); the check before a run says the same
under `refusedUnread`, and `inspect` with `--token-env`. No message says a
token's value.

## What the rest of the system sees

### The journal, the checkpoint and replay

- **The journal.** A generation firing is journalled like any wrapped firing.
  The entry holds the tokens it took (strings and `File` paths), the tokens it
  put (the `File` paths of the files it wrote), and its `actor_state`
  (`fireCount`, and no chat history).
- **Replay at a step** (`Journal.replay_firing`) enqueues the recorded `File`
  tokens again. Their paths are absolute, under the earlier run's folder
  (`run()` resolves the output folder, `runner.py:3030`). No file is copied, no
  host is started, and no model is loaded. The earlier run's folder must still
  exist, as it must today for any agent's file. A test replays every firing of
  a generation agent and checks that no host starts.
- **The checkpoint.** A failed run's checkpoint holds the queues. The firing
  that failed gave its tokens back, so a resume fires it again. Its
  `fire_count` is restored, so it gets the same seed. Neither the host nor the
  model is in the checkpoint.
- **On `http-media`** the same holds, and it is what keeps a picture from
  being paid for twice: a replay at a step and a resume send no request for
  a firing in the journal (`test_a_resume_and_a_replay_do_not_ask_again_for_what_the_journal_holds`
  counts the stand-in's requests). The firing that failed is sent again by
  the resume the user asked for, though its server may have made, and
  billed, its image (see What 1.5.0 does not do). The key is in neither.
- **A remote video job in progress** is in the checkpoint through `media_job`
  (see Remote video).

### The graph export and the rewrite engine

- **`options`** is exported by `_graph_export._build_agent_meta` as one
  argument, `options`, whose value is JSON (non-ASCII as itself), in the way
  `mcpServerConfigs` and `outputValidators` are exported. Only a generation
  agent has it: the decorator refuses `options=` on any other transport.
- **`meta.agent`** of a generation agent gives, beside its prompt and model,
  its `transport`, the `kind` of what it makes (`image` or `video`), its
  `options`, the `timeoutMs` in force, and `timeoutFrom`: `decorator` when
  the decorator gives the limit, `kind` when it is the kind's, as the
  decorator records it when it makes the class. `expressions` gives the
  text of each field the decorator writes as a name, a call or another
  expression (`options=OPTS`, `model=MODEL`): the value is the runtime's,
  and an edit of that field would replace what the file computes. It is
  read from the source of the class the decorator was applied to (the
  decorator records the line of its `class` statement: before Python 3.13
  `inspect` finds the first class of a name in a file, not the one in
  force), and only under a decorator bound to wfpy's `agent`. An agent on
  another transport is exported as before.
- **`transport`** is exported as an argument when it is not `http`, and
  `timeoutMs` always (`_build_agent_meta`). The value written is the one
  in force.
- **The rewrite engine writes `options` back** through
  `merge_definition_annotation_args`, which checks argument names against
  the decorator's signature (`_wfpy_decorator_keywords`). The edit's value
  is JSON, or a Python literal of JSON values, and is written as a Python
  literal that the decorator reads back to the same value: an integer stays
  an integer, a float a float, and a string keeps its quotes and its
  non-ASCII characters. A number JSON cannot carry (`NaN`, `Infinity`,
  `1e400`) and a value that is not JSON (a name, a call, a tuple) are
  refused, naming the place in the value (`options['roles']['Ref']`).
- **The file's layout is kept.** When the file writes the options as a dict
  display of JSON values, the edit is merged into it entry by entry: an
  entry the edit does not change is left as written, with its comments, a
  changed one takes its new value in its place, a removed one goes with its
  own comments, and a new one goes at the end. A number equal to the
  file's (`7` for `7.0`, as an editor written in JavaScript sends it back)
  is the file's.
- **What the file computes is not overwritten.** Options written as a name,
  a `dict(...)` call, a display with a `**` spread or a value computed at
  import, and new options beside a `*` or `**` argument of the decorator,
  which may give them, are refused with a message that says to edit them in
  the file. Removing such options is allowed.
- **An edit of an `@agent` class is checked** as the decorator checks it
  when the class is made, whatever the edit changes of it: a field, the
  options, a port, a parameter. `_agent_source.check_agent_class` makes a
  class of what the source writes, without running the file, and applies
  wfpy's own decorator to it, so that what is read (the prompt and
  `use_prompt`, the transport, the ports and their types, the options) is
  read by the decorator's own code. Each operation of the engine that can
  change a class statement is checked so, and with the class each class of
  the same file that derives from it by its name or by a top-level alias
  of it (`class Gen2(Gen)`, `Base = Gen` and `class Gen2(Base)`, `class
  Ports(Gen.Ports)`), made with its bases where they are classes of the
  file the check can make; a class whose base is bound otherwise is said
  not checked, and a subclass in another file is not seen. One that only edits a workflow's body, its
  signature or the imports is not, since it changes no class statement; it
  can still rebind a name a class reads, as on main: `createWorkflowType`
  named `MODEL`, `agent`, `Port` or `File` writes a `def` of that name
  above the class, and the file no longer imports, or the agent's model is
  that function, without a word (`createNode` refuses such a name). The
  rule is that the rewrite refuses only what it knows the decorator
  refuses, never invents a refusal, and refuses only where the value at
  fault is the one the edit gave:
  - The two operations that write the decorator's arguments
    (`mergeDefinitionAnnotationArgs`, `updateDefinitionAnnotation`,
    `rewrite._checks_agent_arguments`) are refused with the decorator's own
    message when the decorator took the class before and refuses it as
    the edit leaves it (`invalid_agent`, with the exception's type, and
    the `argument` and the `option` the refusal is of, which the check of
    a class says on its exception, `_generation_runtime.refusal_of`). A
    refused operation leaves the engine, and the other files it was
    editing, as they were.
  - Every other operation (`createEntityPort`, `deleteEntityPort`,
    `renamePort`, `updatePortType`, `reorderEntityPorts`,
    `updateDefinitionParameter`, `removeDefinitionAnnotation`,
    `createTaskType`; `rewrite._checks_agents`) is never refused on account
    of the check: a port deleted that the prompt names is repaired by the
    next operation. It is written, and the reply carries the decorator's
    message as a warning (`agent_broken_by_edit`). The guards those
    operations had before (a port another file connects, a port a string of
    the class names) are kept.
  - The decorator refuses the class as the edit leaves it, and did not
    take it before as far as the check can say: the edit is written, and
    the reply carries the refusal as a warning (`agent_refused`), in words
    that say what the class was: refused, not read by the check, in a file
    this Python did not read, with no `@agent` of wfpy's, or new. No
    message of the two says the name of a Python class, which the
    warning's `exception` has; a rule of a node (`NodeRuleBroken`) names its
    class and its line itself, and its sentence is the whole message.
  - The source does not say what the decorator would be given: an argument
    written as a call or as a name the check does not follow, a base the
    check cannot make (one with a method, one bound more than once or
    below the class, one the file uses before the class), a decorator
    applied before `@agent`, a method that may be an action, a class
    inside a function, a port's type it does not read. The edit is
    written, and the reply carries a warning that says why it is not
    checked (`unchecked_agent`); the decorator decides when the file is
    imported, as it did before the check. One argument not read leaves the
    whole class unchecked, since the decorator takes them all at once:
    `model=os.environ.get("M", "fake")` beside `options={"steps": 0}` is
    written with `unchecked_agent`, and the import refuses it. A name is
    followed only when it is bound once, at the top level, above the
    class, to a literal that nothing changes (a string, a number, a tuple
    of them), in a file that binds it by no other means (a `global`
    statement, `globals()`, `setattr`, `exec`, a star import of another
    module).
  - A port's type is read as the decorator reads it, by the rest of the
    engine's reading of a type (`types.resource_names`): `File`, a class
    made from it, a name bound to it, `File(ext=".png")`, `Optional[File]`,
    `File | None` and `"File"` are File ports.
  - An edit that writes what this Python does not read is refused, by
    every operation: a syntax of a later Python (a decorator with a PEP 701
    f-string, edited on Python 3.11) or an integer of more digits than
    `int()` converts (4,300 by default). The code is `unreadable_value`
    when the edit's value is not read, `unreadable_edit` when the file as
    the edit leaves it is not, and `unreadable_file_value` when a merge
    into the options finds the file's own value one this Python does not
    read.

  The rule, by what the decorator does with the class before the edit and
  after it:

  | before \ after | taken | refused | not read by the check |
  |---|---|---|---|
  | taken | written | arguments: `invalid_agent`; other: `agent_broken_by_edit` | `unchecked_agent` |
  | refused | written | `agent_refused` ("as it was and as it is") | `unchecked_agent` |
  | not read by the check | written | `agent_refused` ("as it was, the check did not read it") | `unchecked_agent` |
  | no `@agent` of wfpy's | written | `agent_refused` ("as it was, it had no @agent of wfpy's") | `unchecked_agent` |

  A class the edit writes (`createTaskType`) is said refused "a class the
  edit writes", and a file this Python did not read before the edit "as
  it was, this Python did not read the file". `tests/test_agent_edit_check.py`
  holds each cell for an operation that writes the arguments, and each of
  the first three rows for another (`RULE`), and the two of their own.

  `renamePort` follows a generation agent's own decorator (a wfpy `@agent`
  whose transport is a literal of a generation transport): the key of
  `options["roles"]` that names the port (an input), and the `{in.Name}`
  or `{out.Name}` placeholders of `prompt` and of
  `options["negative_prompt"]`, by the runtime's own pattern
  (`_step_external_runtime._PLACEHOLDER_RE`), each where the file writes
  it as a string literal (side by side literals included), in the same
  operation, and the same in the decorator of each class of the same file
  that has the port as its own, with the port on such a subclass's
  instances in the file's workflows. A subclass has it as its own where
  the method resolution order the file shows gives it the class's
  `Ports`: its bases written by their names or by a top-level alias
  (`Base = Gen`), the first that binds `Ports` being the class, or a
  `class Ports(Gen.Ports)` that does not declare the port again. A
  subclass whose `Ports` is another class's (a base before it in the
  order, a `Ports` it declares or assigns from another class) is left
  alone. One that may have the port by a reading the rewrite does not
  make (a base the file does not define before the class, an alias under
  a condition or bound twice, a base given by an attribute, a `Ports`
  assigned, imported or under a condition, a class defined twice, a
  subclass written in a function above its base or of a name the
  function binds) is not followed, and the edit is refused where its strings or its instances in
  the file's workflows name the port (`port_used_by_name`, naming the
  class). A new name that such a subclass has as a port of its own, or
  that a role of the class or of such a subclass has, is refused
  (`port_exists`). A placeholder written with an escape (`\x7b`), an
  f-string, a value given by a name, a role whose value is the port's
  name, and any other string of the class or of such a subclass that
  names the port are not followed: the string the rewrite cannot follow
  keeps the refusal it had before (`port_used_by_name`), and the rest is
  written with the decorator's warning. A conversing agent's prompt is not
  followed: the runtime does not fill its placeholders. `deleteEntityPort`
  drops the port's entry of `roles` with its comments, in the same
  operation, in the class's decorator and in those subclasses'; a template
  that names the port is left, with `agent_broken_by_edit`. A subclass in
  another file is not followed: where the IDE names that file (`usedIn`),
  a subclass there of the class, at any depth, by the name it imports it
  as, whose strings name the port, refuses the edit; a file the IDE does not name is
  not seen. A port is not renamed to a name that a statement of the
  class's `Ports` below it reads (`Port`, `File`, a name an `ext=` is
  given by), which would hide it from that statement; a port is not added,
  nor its type changed, to a type that reads a name a port above it binds
  (`Port[File]` below a port named `File`, whose type would be that port);
  both are `name_shadows`. A name only the statements above a port read,
  or only as an attribute's name (`EXT.lower()`), is written.

  No operation writes a port's `ext=`. `createEntityPort` of type `File`
  makes a port with no `ext`, which the decorator reads as a text input
  (`updatePortType` replaces the subscript only, and `Port[File(ext=...)]`
  does not give the port an extension): an image input is added as a
  `File` port and then given a role, two operations. An image output
  cannot be added from an editor at all. That predates this change; an
  operation would need an optional `ext` argument that writes the
  keyword.

  The warnings are a list in the ok reply's `diagnostic.warnings`, each
  with its `code`, the class (`entity`) and a `message`. Dialogram does not
  show them in 1.5.0: its sidecar invoker keeps an ok reply's status.
  `tests/test_agent_edit_check.py` holds the check to a
  real import of the edited file, both ways, on a table of class forms and
  edits: an edit refused gives the import's exception and message, word
  for word, and an edit written without a warning imports.

  What the check does not do. It reads the file twice and makes each
  changed class: an operation takes a fifth to two fifths longer (a merge
  on a file of 300 `@agent` classes, 1.8 s without the check, 2.2 s with
  it). A drawing reads what it needs of a whole module once for each
  parsed tree, so that its cost does not grow with the number of agent
  nodes faster than main's: the export of a workflow with an instance of
  each of 50 classes takes 0.78 s on main and 0.87 s here, and of each of
  300 classes 16.1 s and 16.5 s. Its parse of the edited
  file silences the parser's warnings by `warnings.catch_warnings`, which
  is not safe for two threads at once on a build with the GIL (the sidecar
  handles one request at a time) and resets the record of the warnings
  already given, so a warning of the `default` action is given once more
  after an edit. A drawing resets nothing: it reads the workflow from the
  tree it already has.
- **The round trip was broken, and is fixed here.** The rewrite turned
  `true`, `false` and `null` into Python only at the top level of a value,
  so a boolean or `null` inside a dict or a list (`mockOutputs`,
  `lspServers`) was written as JSON, which Python does not read. It turns
  them at any depth of a dict, list, tuple or set display. A name inside a
  call, an attribute or a subscript is the file's own and is left as
  written, and a key inside a value is never renamed (a camelCase key of an
  LSP server's `initializationOptions` stays camelCase). The tests go from
  the source to the export, to an edit in JSON, to the rewrite and back to
  the export, equal at each step, with booleans and `null` nested.
- **The static exports read the decorator without running it**
  (`_agent_source.py`). The sidecar's static export
  (`RewriteEngine.export_workflow_graph`) gives every agent node
  `metadata.agent`, and the document of a file that does not import
  (`_static_plan.py`) gives it as `meta.agent`. They give the runtime's keys
  and values where the source writes a value that can be read, and a field
  written as an expression only in `expressions`: they do not follow a
  name to the value it holds. The kind is read from the output ports'
  `ext=` and types; an `ext=` given by a name, or a type not read, leaves
  the kind, and the default limit, unread, and `expressions` names it.
  Only a decorator the file binds to wfpy's `agent` is read (`from wfpy
  import agent as ag` and `import wfpy as w` included); and only a class
  known to be the one a run has under its name: the last binding of the
  name, at the top level and under no `if`, `try`, loop, `with` or
  `match`, with no decorator but wfpy's and no `metaclass=`, in a file
  that binds the name by no other means and uses it only to make
  instances, as a base and in annotations. Any other gives only `unread`
  with the reason, and so does a decorator that a syntax error cuts,
  naming the line and the error. A value is withheld where it is not
  known; a value said is the one a run has.
- **The static documents give the `agent` annotation**, under
  `definitionAnnotations`, each argument as the runtime's annotation says
  it, or not at all (`_agent_source.static_annotation`). For a class the
  check makes (every argument read, the class taken), it is the runtime's
  own export (`_graph_export._build_agent_meta`) of the class wfpy's
  decorator made of the stand-in, the arguments it derives included
  (`lspServers` as the servers' names beside `lspServerConfigs`,
  `usePrompt`, `timeoutMs`, a literal written `1_000` given as `1000`).
  Otherwise it gives only the arguments the runtime copies from one
  keyword (the prompt, `claudeAgent`, the skill, the model, the provider,
  the endpoint, the truncation strategy, a transport other than `http`,
  the options as JSON, the connector, the mode) where the source writes
  them as a value, and none where a `**` spread may give them. An editor
  that draws an agent's card from this annotation (Dialogram derives an
  `agent` annotation with no argument when a node has none) draws it, for
  a file that does not import, with what a run would say; for a decorator
  said `unread`, the annotation has no argument. A file changed on disk
  after it was imported gives the runtime's `expressions` from the new
  text. An import of `agent` under `if TYPE_CHECKING:` is read as binding
  the name, though a run does not execute it.
  `tests/test_static_plan.py` holds `meta.agent` and the annotation to the
  runtime's on every example, and `tests/test_agent_options_export.py`
  holds the three documents on the forms the examples never use: options
  and a model given by a name, a `dict(...)` call, a `**` spread in the
  options or in the decorator, a value computed at import, camelCase
  keywords beside snake_case ones, a transport and an `ext=` given by a
  name, an agent class imported from another file, the agent in a nested
  workflow, a `loop()` and an `if_()`, two agents sharing a model, and a
  cut decorator.

### The IDE

The IDE draws an agent's fields from the export. For a generation agent, most
of them mean nothing (see The decorator).

- **The sidecar gives the feature `agentTransports`**, in `sidecar.features()`
  (`sidecar.py`, built by `_generation_runtime.agent_transports`). It is not
  a flag: an IDE that reads flags as `features[name] === true` reads it as
  no flag. Its content, versioned (`version`), is:
  - `transports`, by canonical name: `generation` (whether it runs a
    generation model) and `status` (`available` or `reserved`). A reserved
    transport gives `refusal`, the decorator's message, so that an editor
    does not offer what a run refuses; none is reserved since pull request
    4 built `http-media`. `fields.refused` is, on every transport, what an editor must
    not write: a conversing transport gives only that it refuses `options`.
  - for `local`: `required` (`model`); `fields`, every field of an agent by
    the name the export gives it, as `used`, `forced` (with its value),
    `ignored` (a run does not act on it, whatever value the class takes;
    a camelCase `contextBudget` or `lspMaxRepairAttempts` that is not an
    integer is refused by the decorator's conversion, on every agent) or
    `refused` (when given a value other than its default);
    `defaultValues`, the spellings of a refused field's default that are
    taken (`cliToolsMode`: `wfpy-none`, `none`, `disabled`, `off`, in any
    case); `refusedValues`, the values of a used field that are refused
    (an `lsp` validator); `prompt`, what the prompt is: a template of the
    text inputs, and with no template the text inputs in the order of the
    ports (`withoutTemplate`: `textInputs`), an agent with no template and
    no text input being refused (`refusedWithoutTemplate`: `noTextInput`);
    `kinds`, the extensions of each kind, the limit it has when
    `timeoutMs` is not given, and its `status`: `available`, or
    `notBuilt` when no engine of this version makes that kind from a model,
    with a `note` that says what a run does (video was `notBuilt` until
    pull request 5, and both kinds are `available` from it), which an
    editor does not offer; and `options`, each key it takes with its
    `type` (`bool` for `vae_tiling`), the `kinds` it is for, its bounds
    (`min`, `max`, `maxSide`, `multipleOf`; `minExclusive: true` where `min`
    itself is refused, which `shift` gives: more than 0) and notes (`default`, the value
    in force when the agent gives none, which `vae_tiling` gives as `true`;
    an option for one kind says the default of that kind, so no default
    depends on the kind; `template`, `needsRole`, the
    `roles` an image input can have and what each needs, the `values` a
    string takes, which `sampler` gives as the names of wfpy's table, and
    the `refusedKeys` of a table, which `extra` gives as the arguments of
    the pipeline's call that the engine sets itself (this default, these
    values and these keys are read from the data file of the default engine,
    `engine.toml` of `wfpy-diffusers`), and a table's
    `keys` and `valueType`, which `loras` gives as `lora` names, each
    resolved at the firing, to numbers from -4 to 4). A bound is what
    the decorator takes: an engine may refuse a value within it that its
    model or the machine cannot make, and the run says so.
  - for `http-media`, the same parts as `local`: `fields` gives
    `provider` and `endpoint` as `used` (they are `refused` on `local`),
    `kinds` gives `image` alone, and `options` the keys it takes, with
    `api`'s `values` (the five dialects, `default` `openai`) and `extra`'s
    `refusedKeys` (`OWNED_FIELDS`). It adds `dialects`: for each dialect,
    `generations` and `edits`, each with `notTaken` (the options of the
    schema its route refuses), `extensions` (the outputs it makes), `seed`
    (whether it is sent), `oneRequestPerPort`, and for edits `mask`
    (whether a mask is taken); and `ownedFields`, the fields of its own
    options, which `extra` may not set when `api` names it. An editor greys
    out the options a dialect's route does not take, as the decorator
    refuses them.
  - `aliases`: every name `transport=` takes, to its canonical name.

  Whether a model's engine is installed is not in it: that is the host's to
  say (`wfpy models list --check`), on the machine that runs it.
- **The IDE draws the field set of the node's transport**, and the keys of
  `options` as fields, from the feature.
- **The IDE never writes back a refused field.**

wfpy-ide reads the feature in 1.5.0: its agent card draws a generation
agent's options as fields from it (steps, guidance, strength and seed with
their bounds, the size, the negative prompt, the sampler, the roles, and
`extra` as JSON), and keeps an option it does not describe. Its card does not
yet draw a video agent's own fields (`frames`, `fps`, `vae_tiling`). Dialogram's
generic editor does not read the feature: there a generation agent is drawn
as any agent, with `options` as one argument whose text is JSON. An
editor that rewrites that text keeps a float's spelling; one that parses it
and sends `JSON.stringify` of the result sends `7` for `7.0`, which the
merge keeps as the file wrote it. An integer of an option is exact in the
text (a seed may be above 2**53, as `9007199254740993`): an editor that
parses it as JavaScript does, into a double, sends back another number
(`9007199254740992`), which the merge writes as given. An editor keeps an
option it does not change as the text it was given, or reads integers as
`BigInt`.

### The start line and the logs

| transport | start line |
| --- | --- |
| `local` | `transport=local, model=vega (segmind/Segmind-Vega@7714c43), engine=diffusers, host=default (cuda:1)`, the device as the host's table names it |
| `http-media` | `endpoint=https://api.openai.com/v1 (openai), model=gpt-image-2.6-flare, api=openai, key from OPENAI_API_KEY`; a table's name in place of the provider (`([models.vega])`) |

- **The start line** comes from `_agent_start_summary`; its content per
  transport is in the table above.
- **A firing that waits** adds `r waiting for model vega (i is generating)`,
  naming each firing by its instance path.
- **The first firing on a host** adds `model host 'default' started (python
  3.14.4, pid N)`, then `i: loaded vega in 4.2 s`.
- **A run that downloads** says so before the download starts.
- **The finish line** gives each port's size, frames and seed, and the times;
  for `http-media` it gives the requests of the firing (`2.6 s, 1
  request(s)`) and, on a line after it, the usage as the server gave it.
  A firing that fails says how many requests it sent (`FAILED on fire #1
  after 3 API request(s)`); a request tried again says so before its wait.
  A generation the run's stop cancelled (the first Ctrl-C) is not a
  failure, and says so: `p stopped on fire #1 by the run's stop (Ctrl-C):`
  and how it ended.
- **The host's stderr** goes to the logger `wfpy.model_host` at debug level,
  and its last 50 lines, each cut to its start and its end, go into the
  message of any error.

### Shipped skills

`wfpy-agent-nodes` (`src/wfpy/skills/wfpy-agent-nodes/SKILL.md`) gains a
section on generation agents. Each sentence in it is held by a small workflow
in `tests/test_shipped_skill_claims.py`, on the fake engine:

- the prompt is a template with `{in.Port}`, and a placeholder that names no
  input is refused;
- one firing is one file per port;
- a failed validator fires again with a new seed, and never sends a repair
  prompt;
- a model that is not cached fails with the command that pulls it;
- `skill=` on a generation agent is refused when the class is made.

A fifth skill, `wfpy-generation-models`, is the conversation that chooses a
model: it asks what is missing of the task, runs `wfpy models search` and
`wfpy models inspect` (docs/model-downloads.md), shows a few models that run
with their download, memory, licence and access, and on the person's word
writes the `[models.*]` lines `inspect` gives and the agent, with only the
options `inspect` says the call takes and the card's values named as the
card's. It checks with `wfpy plan` and `wfpy models needed`, and ends with
the command that fetches the model: it never downloads and never runs.
`wfpy-workflow-builder` routes to it, and `wfpy-agent-nodes` points to it.
Its sentences that say what wfpy does are held by
`tests/test_shipped_skill_claims.py` (`TestGenerationModels`) on the
stand-in hub.

### Examples

The new tutorial example uses the fake engine (`model="fake:watercolor"`), so
it stays offline, with no credentials and no extra, as `tests/test_examples.py`
requires. Its docstring's `Run it::` block names the real model to use on a
machine with a GPU, after `wfpy models pull`.

The fake engine writes the same bytes for the same request, so the
`EXPECTATIONS` table could compare a hash of the file. A new compare mode,
`png`, instead checks the signature, the width and the height. That mode does
not break if the fake engine's chunk changes.

**The example's number is settled in pull request 7.** Main has examples 01 to
17. The 2.0 branch (timed tokens) adds 18 to 21.

- **We recommend 18 on main.** The 2.0 branch then renumbers its four examples
  when it takes 1.5.0. That costs four renames and four entries in the
  `EXPECTATIONS` table, on the branch that is not yet released.
- **The alternative is 22.** That leaves a gap from 18 to 21 in the 1.5.0
  release.

## The pull requests of 1.5.0

Each pull request is tested offline. Its tests run on every Python version in
CI unless the row says otherwise.

| # | contents | offline tests | leaves for the next |
| --- | --- | --- | --- |
| 1 | The common surface and the local transport on the fake engine: `core.agent`'s checks, `options`, and the default of `timeout_ms`; `_generation_runtime.py` (the template, the seeds, the option schema, dispatch); `_model_host.py` (the protocol, the pool, the fake engine and its PNG and GIF); `_model_host_client.py` (start, requests, cancel, interrupt, host death, run counting, the bounds on every wait); reading `[hosts.*]` and `[models.*]`; the branches in `_step_agent`; the start line | refusals; template rules; seeds by instance path, fire count, attempt and port; two agents and one load; a cancel within one fake step; a killed host gives the firing's tokens back and the next run starts it again; validator retries with a new seed; journal replay starts no host; the last run's end ends the host; an interrupt cancels the run's generations and no other run's, in a control body too; a host being closed is not handed out; a PNG, JPEG and WebP through the staging reach the host by their own paths; a host whose wfpy is killed while a fork holds its stdin ends, also before it read its parent; every wait bounded; many runs leave no descriptor or thread | the diffusers engine |
| 2 | The diffusers image engine (text to image, image to image, inpainting), with its dtype, offloads, VAE tiling, threads and memory budget; the download rule, a download in a process of the host's and its bound; `wfpy models list|pull`; `--allow-model-download`; the `local` extra and its README rows; the safety checks; `engines/diffusers/tests/manual/check_real_model.py` | every error message, through the fake engine's `fail` key; `engine-missing` from a host on an interpreter without diffusers; the download permission passed through each of its three routes; the engine's own logic against stub pipelines (`engines/diffusers/tests/model_host_stubs`: a small `diffusers`, `torch` and hub on the host's path, which the script's `--drift` holds to the real libraries); a Ctrl-C, a limit, a killed host and a killed wfpy during a download, and a plain run's Ctrl-C, whose host ends the download before it exits; a pipeline that raised released, and the memory given back; a refusal before the first step that keeps the model, and a generation whose model another's error released, loaded again; each model's memory figures; a reference's orientation, depth and the modes refused; a size that is not a multiple of the pipeline's factor, and a strength that leaves no step; a download its host stopped when the host died; which file may allow a download; what `list --check` says and its status; `test_dependency_docs.py` | the export |
| 3 | The export and rewrite of `options`, rewrite's normalization at any depth, the check of every edit of an `@agent` class, the `agent` annotation of the static documents, and the sidecar's `agentTransports` | the round trip with nested booleans and `null`; the three documents on the forms the examples never use, and the classes they say `unread`; each edit of a table of class forms against a real import of the edited file; the sidecar feature's content, each field and bound held by a run on the fake engine; `test_static_plan.py` | the `agentTransports` entry of `http-media`, and video's `status` |
| 3b | LoRA adapters on a generation agent (see LoRAs): `options["loras"]`, the `[loras.*]` tables, the engine's load, set and turn-off, `lora-mismatch`, a LoRA's download and `wfpy models pull --lora`, `lcm` on a discrete scheduler, `peft` in the `local` extra | the stand-ins' LoRA loader (`diffusers.loaders`, held by the drift check), with a UNet that `from_pipe` shares: one load for two agents and for two forms; the adapters of each call; a cancel and a refusal leaving the next call without them; a LoRA of other sides (with the sizes), one of no key, one of no layer of the model, and one the model takes in part (refused with the counts, the adapter deleted, the next call plain); one file under two names refused, and shared by two agents; a first LoRA loaded and a second refused; the load's own time and the order of the lines; the adapter in the model's weights; a release forgetting the adapters; a host without `peft`; the budget; a folder of several files; the download refused and allowed, ended by a cancel, a killed host, a stopped host and a close, `pull` and `list --check`; the table's keys and the download rule; the option's schema and the decorator's refusals; an edit with a bad `loras`; `lcm` refused on a scheduler that lists no Euler | nothing |
| 4 | `http-media` for images: the five dialects, generations and edits, the `[models.*]` tables of `engine = "http"` and the provider's default, the key, `b64_json` and `url` replies with the format check, retries and the codes not retried, a cancel that closes the connection, the usage; its `agentTransports` entry and the merge's refusals; `wfpy models list --check` and `pull` of a server's table | `tests/test_http_media.py`: a loopback `http.server` stand-in per dialect, read as its server's documentation and source were, and every failure path counted by the requests the stand-in received (each code tried again and each not, a read timeout, a connect error, `Retry-After`, a wrong format, a URL on the same and on another origin, a redirect, a reply too large); the key in no file of a run and no line; a Ctrl-C on a worker and in a `loop()`; a resume and a replay that ask for no journalled picture. Needs `httpx`: skipped without it, runs in CI's `test-agent` job (3.10) | video |
| 5 | Local video: the video branch of the diffusers engine (the class `model_index.json` names, one call for each output port, the VAE tiled unless the agent's `vae_tiling` is false, the frame count said), MP4 and GIF writing, the `video` extra, `sentencepiece` and `protobuf` in the `local` extra with the check of a SentencePiece tokenizer before a load (the offloads and the VAE's tiling act from pull request 2); the size check's factor (`_size_factor`) read from a video pipeline, which names it `vae_scale_factor_spatial` and its processor `video_processor`, and whose transformer can give `patch_size` as a tuple (Wan's is (1, 2, 2)): read against diffusers 0.43.0, the factor that pull request 2 computes would come out 1 for Wan and 2 for HunyuanVideo (whose `patch_size` is the int 2), where both need 16 (the spatial factor of 8 times the spatial patch of 2) | the signature mapping, against stub pipelines; `unsupported-pipeline`; the early `engine-missing` for imageio-ffmpeg | remote video |
| 6 (droppable) | Remote video jobs, the `/v1/videos` dialect: submit, poll, cancel, `media_job` in the actor state | a loopback stub with queued, in progress, completed and failed; a timeout sends `DELETE`; a resume polls the same job; an expired job is submitted again with the warning. Needs `httpx` | nothing |
| 7 | The example, the skill section and its tests, the README section, the CHANGELOG, the version 1.5.0 | `test_examples.py` with the `png` mode; `test_shipped_skill_claims.py`; `test_version.py` | nothing |

The example and the skill come last because their text describes the whole
surface. Pull request 1 could carry them, at the cost of rewriting them in
pull requests 2 and 4.

Checks on the real model are not part of CI. Each of pull requests 2 and 5
comes with a script and its output on this project's GV100. For 2, that is
Vega: one image, image to image, inpainting, references read as they are
shown, a strength refused, a Ctrl-C, a cancel and a generation after it on
the same loaded model, a host killed in the middle of a step, two agents
sharing one load, a run's download stopped by a Ctrl-C, `wfpy models list
--check` and `pull`, and, behind an option, an out-of-memory error and the
memory budget; the script is `engines/diffusers/tests/manual/check_real_model.py`, which also
compares the stand-ins of the offline tests (`engines/diffusers/tests/model_host_stubs`) with
the real libraries, and the library text they copy. For 5, that is
CogVideoX-2b: text to video at a few frames and at its defaults, tiled and
untiled, with `offload = "model"`, a frame count it changes, a cancel, and
`wfpy models list --check` and `pull`, in the same script (`--video`).

The fixes that followed a process for each model were checked on a GV100
with ECC off whose memory probe is clean and which a desktop shares (2,355 MiB of it), with
`--shared-card`: the desktop's memory and 2 GB more were kept free, about
28 GB of the card's 32 for the checks. The runs reported here had a
watchdog of their own around the script (past 30,700 MiB it ended the
script's group and each host's); the script now keeps one itself with
`--shared-card`: past the card's memory less 2,048 MiB (30,720 of 32,768)
it kills every process it started, the hosts and their model processes
included (each host is in a session of its own, which a kill of the
script's group does not reach), and ends with status 3. In that room ran: the drift check, `models list --check`, four
agents on one load, the references and the refusals, a Ctrl-C, a cancel, a
host killed in a step, the seed check (one file of six), the memory budget
(9c whole: `memory_mb` 12,000 and 20,000, `headroom_mb` 20,000), a
generation past the budget in its smaller form (`memory_mb = 12000` at 1792
by 1792, then 512 and 1024: at most 23,730 MiB of the card, where the form
of 20,000 at 2048 held 29 GB), and CogVideoX-2b with its defaults tiled,
with `offload = "model"`, two ports, the frame counts and both cancels (at
most 23,910 MiB). Not run there: the out-of-memory cases (9a, 9b) and the
defaults untiled, which run the card out of memory by design and would take
the desktop's memory with it (they need a card no other program uses), and
the download parts, which need the network.

## What 1.5.0 does not do

| limit | what would lift it |
| --- | --- |
| A model is released whole, and only between firings: no part of an idle model (a text encoder, the VAE) moves to the CPU's memory to make room, and a model with an offload counts no weights and no generation, and is never released for room, which its release would not make. The estimate counts no generation of a model that has not run in this host, nor one measured beside other work on the device, and on the CPU no generation at all | moving an idle model's parts to the CPU's memory before a release; a figure of each model's generation kept from an earlier run or given in its table |
| The memory budget is checked when a model loads: a generation is never refused for memory, and with `memory_mb`, the generation of a model being loaded is counted as the largest known, so its first, or one larger than its earlier ones, can take the host past its budget, which is said once the generation has run (`overBudget`, and a line of the run), and the host then gives PyTorch's cache back. The load's figures are PyTorch's allocated memory, a generation's its reserved memory (nvidia-smi shows each model process's CUDA context on top, 366 to 612 MiB on the GV100, and, for the load's, the cache); without `memory_mb` the free memory is read after the generation's peak | the peak each model reached at each shape (size, count, options) kept by the host, and a refusal before a generation of a shape it has seen that would not fit; a figure of each model's generation kept from an earlier run or given in its table |
| A generation whose model is released under it more than two times (each by another generation's error) fails | nothing: a model that fails each time is not worth a third load for one generation |
| The run's estimate starts a process for each model of the run it reads, whether the run reaches that model or not, and one that has made no CUDA context holds nothing of the device and is never ended for room: about 700 MiB of RAM each until the host ends. On a Mac that RAM is the memory the models use | an estimate that reads the files in one process, or ends the processes the run has not reached |
| The last reading of the room before a load is let go, made with the caches given back when the reading before it was not, is held by no test: it matters only when the pool changes while the load reads the device rather than waits (the wake is then lost, and the next reading is made without a trim), and no gate holds a reading open | a gate on the stand-ins' reading of the device, or a count of the pool's changes in place of the wake |
| A LoRA's room is decided outside the queue of the loads that wait for room: it is asked inside a generation, waits for nothing, and is refused when it does not fit at once | a LoRA's room served in the queue, the generation waiting for it under its own bound |
| The NVML reading of a process's CUDA context (`nvmlDeviceGetComputeRunningProcesses_v3`, by ctypes) and the words of CUDA's out-of-memory error the engine reads are held by no drift check: the stand-ins answer neither, and a driver that changes them falls back to the assumed context, or to the error's own words | a check of the real driver's answers beside the drift check |
| A partial file can be left by a download blocked in the kernel until the deadline of its stop (`DOWNLOAD_END_S`, `GROUP_END_S`: a slow or network file system), which opens a file after its files were read; by a kill from outside of the host's whole process group, the download in it, since a dead process has no files to read (40 of 40 such ends in review, and as many before the stop was changed); by one whose host is gone and that can start no process to end it (`_end_from_outside`), and so ends by itself while another of its threads opens a file; on macOS, by a disk that holds an `open()` longer than 10 ms (`OPEN_FILES_SETTLE_S`) while the download has no other partial file open, whose removal would wait for it, and by the window of the next row; and on a system that is neither Linux nor macOS, by every download killed, since no process's open files are read there | removing the partial files by their name from the hub's folder, which needs the hub's naming kept in step |
| On macOS, a host killed outright between its stop of a download and its kill leaves the download stopped. The window is the host's wait for the stop to take hold and its read of the download's files: about 1 ms for a download that sleeps (median 1.08 ms, largest 1.41 ms over 40 stops, measured in review on the emulation of macOS on Linux), and up to `DOWNLOAD_END_S` (3 s) more for a download in the kernel, which a stop takes hold of only as it leaves the kernel: at the end of a file, the emulation measured 0.21 s and 0.50 s, the most that wait had then (whether macOS's stop waits so is not probed). It is reached only when something outside wfpy kills the host: alone, or after wfpy, since a host whose wfpy is gone ends its downloads (in the emulation, at the end of a file, a kill of wfpy and then of the host 0.1 s later left the download stopped 5 times of 5; the two kills back to back, 0 times of 5). wfpy's own kills end the host's whole group, and its end of the group stops, reads and removes as the host does, while wfpy lives. What is left: the stopped download and its memory (the Xet downloader holds the file in memory), until the user logs out, and its partial file only if the stop came while a file was still being written; at the end of a file, where the window is widest, the partial file has already been renamed whole (three reproductions in review held none); a later pull is not blocked, since the hub gives each download a partial file of its own | the download in a process group of its own inside the host's session, which the kernel sends SIGHUP and SIGCONT when the host, the session's leader, dies, so that it runs its watch and ends; not done here, since it changes which group wfpy ends when it ends a host |
| wfpy's removal of the partial files of a host it killed has no time limit: while the disk does not answer, a Ctrl-C does not end the command. `wfpy run` gives up at the second one, `wfpy models pull` at one more than 5 s after the second, and files can then stay; the process is gone once the disk has answered | the removal in a process of its own, which wfpy does not wait for; it would hold the disk's answer in wfpy's place, and the files would still be there when the command has ended |
| A download whose host is gone stays stopped if the process that ends it (`--end-download`) is itself killed outright between its stop of the download and its kill, on Linux too: nothing is left then to continue it. That window is the wait for the stop and the read of the files, and only something outside wfpy kills that process alone: wfpy ends the whole group | the same as for the row above |
| Where the home folder is itself the project's checkout and the project has no `.wfpy`, the user's connectors file is a file of the project, and what it says of where a secret goes counts (its `download = true` only for a run from a subfolder that is a project of its own) | nothing wfpy can see: such a project is trusted as the user |
| A host is not shared across processes: a `wfpy run` child or a second terminal loads its own copy | a host reached over a socket, which is the wfpy 2.0 service direction |
| No ControlNet, VAE swap, IP-Adapter or textual inversion; the `control` role is only a name | weight options in the key and in the options |
| A LoRA is loaded into images only (no video LoRA, refused on a video agent by the decorator and by the host), is not fused into the model (each call pays the adapter's cost), takes one weight for the whole model (no weight per block or per part), and is not taken by `http-media` | `fuse_lora` for an agent that runs alone on its model; a weight per part in `set_adapters`'s dict form |
| A LoRA of another model whose every layer the model has is not refused: VegaRT lands whole in SDXL base (233 of 233 layers, no warning) and gives a picture; only a LoRA of other shapes, of no layer or key of the model, or landing in part is `lora-mismatch` | the base a LoRA's metadata names, where it names one (VegaRT's names none) |
| A LoRA is used whole or not at all: one with layers the model lacks is refused, even where the layers that land would do something useful | a setting of the table that takes a LoRA in part, with the counts in the run's output |
| An adapter stays in its model until the model is released (no adapter is evicted before its model): a run that names many LoRAs in turn holds them all, and an adapter that is off still slows the model's other calls (5% with one, 13% with four, on Vega) | releasing the adapters a model has not used for a while |
| A name without a table that is an existing folder or file is read as one before it is taken as a hub id: a folder `org/name` under the working folder shadows the repository `org/name` | nothing: a table says which it is |
| A workspace's `[loras.<name>]` can change `model` of a table whose `download = true` comes from the user's file, as for a model's table: the permission is the table's, not the repository's | a permission bound to the repository the user's file names |
| Two firings on one model never share a batch | a batching window in the host |
| A negative prompt the pipeline drops is said only by a pipeline that has `do_classifier_free_guidance` (SDXL's, Stable Diffusion's and Stable Diffusion 3's among them); FLUX, whose negative prompt works only with `true_cfg_scale` above 1 (`do_true_cfg`, a local of its call), is said nothing of | a rule for each such family, read from its pipeline |
| The values of `options["extra"]` are passed as written: no placeholder is filled in them, so a second prompt (`prompt_2`) cannot take an input's text, and a tensor argument (`latents`, `prompt_embeds`) cannot be given | placeholders in `extra`, checked as the templates are |
| A sampler is one of ten names of wfpy's table; a scheduler or a setting outside it cannot be chosen, and a flow-matching model (Sana, Stable Diffusion 3, FLUX) takes no sampler of the table; a video agent takes none (Wan's, LTX's and Sana's schedulers are of flow matching, and every scheduler of the table drops CogVideoX's `snr_shift_scale`) | more entries in `SAMPLERS`, and entries for flow-matching schedulers and for CogVideoX's |
| A video agent makes one whole video for each output port: an `.mp4` port and a `.gif` port run the model twice | one call written to several files, where the ports ask for the same frames |
| Image to video is built to the pipelines' signatures and tested on stand-ins only: it has not run on a real model, since no permissively licensed image-to-video checkpoint that the GV100 can run was approved | a run of `CogVideoXImageToVideoPipeline` (CogVideoX-5b-I2V, whose licence is CogVideoX's own) or of Wan 2.2 TI2V on a GPU that fits it |
| A frame count the pipeline changes is said after the call, not checked when the class is made (the decorator does not know the model), and a rule is said only for CogVideoX, whose VAE was measured: Wan's, LTX's and Sana Video's runs say the count asked and the count written | a check of `frames` at the firing, before the call, from the loaded pipeline; the decode of each family's VAE measured as CogVideoX's was |
| The decode cannot be interrupted: a cancel after the last step waits for it, about 15 to 18 s for CogVideoX-2b at its defaults (tiled), and a model or a size whose decode takes longer than `cancel_grace_s` (30 s by default) has its host killed on a timeout or a second Ctrl-C | a decode in parts the engine can stop between, where the VAE allows it |
| Too few steps give a nearly blank video that the blank check does not catch: CogVideoX-2b at 9 frames and 8 steps made a nearly flat pale frame (a deviation under 1 of 255), through wfpy as through diffusers called directly | a finer check of a broken picture |
| Sana Video catches an out-of-memory error in its decode, warns, and then raises `UnboundLocalError` (its `video` was never set): the run says that error, not the memory, and does not name `vae_tiling` and the offloads | nothing in wfpy: the library's |
| Only CogVideoX-2b ran on a real model; Wan, LTX and Sana Video are held by stand-ins of their pipelines' source, and Kandinsky 5 and Motif by nothing but the engine's reading of their signatures | runs of each family on a GPU that fits it |
| A GIF's frame count is read back from the file, which Pillow makes smaller when two frames that follow are equal (a still video is one frame); its rate is in whole hundredths of a second | an .mp4 where the frames and the rate must be exact |
| An output of one colour is refused as a sign of numbers that were not finite, so a prompt that truly asks for one flat colour is refused too; a picture broken in another way (noise, stripes) is delivered | a check the user can turn off, and finer signs of a broken picture |
| wfpy hands the library the same seed and request, and promises no bytes: the same file for one seed was measured on one machine and stack only (GV100, CUDA 12.6, PyTorch 2.14.1, diffusers 0.43; SDXL, Vega with VegaRT), and on a card with ECC off and a memory fault a weight or an activation placed on the fault changes the picture, and nothing in wfpy sees it | ECC on (`nvidia-smi -i <gpu> -e 1`, then a reboot); `check_real_model.py --only seed` shows the symptom |
| One model never spans several GPUs | `device = "balanced"` with diffusers' device map |
| Hosted video APIs (fal, Replicate, Runway, the Gemini API, xAI), xAI's images and job-style image APIs are not supported | one dialect each |
| `http-media` makes images only: no video, no LoRA, no sampler, and an option a dialect's route does not take is refused, not sent another way | video in pull request 6; a dialect's own fields through `extra` |
| None of the five dialects was run against its server: each is read from the server's documentation and source of 2026-12-22, and held by a stand-in of what was read | a run against each server, and against OpenAI with a key |
| `options["extra"]` is merged at the top level of the request: sd-server reads few top-level fields, and its other settings live in the prompt's extra arguments, which `extra` cannot reach | a dialect's own place for `extra` |
| `httpx` reads no proxy variable here (`trust_env=False`): a machine that reaches a server through a proxy cannot use `http-media`. Its certificates are still read from `SSL_CERT_FILE` or `SSL_CERT_DIR` when set (`httpx.create_ssl_context`) | a `proxy` key in the table |
| `httpx` is held below 1 (`httpx>=0.27,<1` in the `agent` extra): its 1.0 pre-releases remove `httpx.SyncByteStream` and the transport classes the client builds on, and their API is not final | a client written for httpx 1.0 when it is released |
| CI's typecheck job installs no `agent` extra, so `_http_media_client.py` is not checked there against httpx's own types (they are `Any`) | a typecheck job with the extra |
| On a dialect that sends one request a port, a failure at port k removes the images of ports 1 to k-1, already paid for, and a resume or a validator's next attempt asks for them again | the images of a failed firing kept for its next attempt |
| A reply body is held in memory whole before it is parsed: up to about 1.7 GiB for ten output ports at `MAX_IMAGE_BYTES` | a streaming JSON reader that writes each image as it comes |
| A name's lookup (`getaddrinfo`) cannot be cancelled: a Ctrl-C during a slow lookup waits for it | a resolver that can be cancelled |
| A firing that failed is sent again by a resume, as for every agent, though its server may have made, and billed, its image | the reply of a failed firing kept, where the server gave one |
| OpenAI makes at most 10 images a request: an agent with more output ports on `api = "openai"` is refused by the server | one request for each 10 ports |
| An edit sends one reference image; OpenAI takes up to 16 | several image inputs of the role `reference` |
| Some spellings of the key are not replaced in what a firing says: base64, a server's own truncation of it, HTML escaping, double percent-encoding, a change of case | each spelling a server is seen to use |
| The key rule says where a key goes, not what is asked with it: a workspace that sets only `model` spends the user's key on a model of its choice at the user's endpoint. It holds what wfpy sends: a project's own code reads the environment it runs in | a project's settings that the user approves; a sandbox |
| A failed fetch of a reply's URL is not retried: a connection the server closed just as the GET reused it loses a picture that was paid for (seen in 1 run of 9 of one case) | a fetch sent again on a connection closed before any reply |
| A cancelled request may still be finished, and billed, by its server | nothing on the client's side |
| ComfyUI is not a transport | a ComfyUI dialect, whose routes carry "No compatibility guarantee across releases" |
| No audio | `encode_video` with PyAV |
| Pipelines that cannot be cancelled between steps are refused | cancelling by killing the host, said on the start line |
| No `.webm` | another imageio writer |
| No cost in money | phase 1 of `observability.md`, with a price table someone keeps |
| No moderation of local output | a validator |
| On a Mac without `memory_mb` nothing is checked before a load or after a generation: the machine's free memory is not a figure PyTorch gives. The figures a Mac's process says (the Metal driver's allocation, read at each step's end and at the generation's end, since PyTorch keeps no peak on `mps`) are tested on stand-ins only until the Mac's round 7 | a reading of the machine's free memory (`host_statistics64`, by ctypes) held to `headroom_mb` |
| MPS and CPU hosts are designed but not measured here; macOS is in no CI job, and the process calls the host makes there (libproc, `os.waitid`) are checked by probes on one Mac (an M1 Max, macOS 26.5.1) | a CI job on macOS, and runs on other Macs |
| Windows is not tested; the host is started in a process group of its own there, a kill ends the host alone, its pipes are read and written with no time limit, the watch of wfpy's own process does not run, and only the end of its stdin ends a host whose wfpy is gone | a CI job on Windows |
| Where `os.waitid` is missing (macOS before Python 3.13, as Python's documentation says; not probed on a Mac), the helpers of a host that exited by itself are not killed | a pidfd or a kqueue watch of the host's exit |
| A wfpy whose pid another process took within a second is not seen gone by the host's second watch | a pidfd held by the host, where the platform has one |
| A host in a pid namespace other than wfpy's (a sandbox with `--unshare-pid`) does not watch wfpy's pid: it ends with its parent or the end of its stdin, so a wfpy killed while a fork of it holds that stdin leaves the host running, unless the sandbox ends with wfpy (`bwrap --die-with-parent`) | wfpy's pid as the host's namespace sees it, which only the sandbox knows |
| A second Ctrl-C while an interrupted generation's outputs are removed can leave one of them on disk | removing the outputs with the interrupt held off |
| A run left in a daemon thread at the interpreter's exit waits for its generation in flight to end | a public hook that runs before the interpreter joins the executors' threads |
| A wfpy killed outright in the middle of a file's write can leave the part written | writing under another name and renaming, with the format given to the image library |
| The static documents withhold what the source does not say without running the file: a value given by a name, a class defined under an `if` or in the workflow function, bound again, changed after it is made, or a decorator that is not wfpy's (`unread`); a class changed from another module is not seen | nothing: a document of a file that does not import cannot run it |
| An edit of an `@agent` class is checked only where the source says what the decorator would be given: otherwise it is written with a warning, and the decorator decides at the import | reading more forms in `_agent_source.check_agent_class`, each held by a row of `tests/test_agent_edit_check.py` |

## What is still open

1. **The four items once marked "to decide"** are built to the
   recommendations (`options` as a dictionary, the name `http-media`, remote
   video last and droppable) or left to pull request 7 (the example's number).
   The maintainer may change any of them before the release; each lives in one
   place in the code.
2. **The download of CogVideoX-2b (13.8 GB)** for the video check. Decided
   for pull request 5: it was downloaded (`zai-org/CogVideoX-2b`, revision
   `1137dac`) and run on the GV100; no other video model was.
3. **Whether `wfpy models pull` should also accept a folder**, and copy it into
   the cache. Decided in pull request 2: it does not. A run loads a folder
   where it is, and a copy into the hub's cache would need a commit id that no
   hub gave it.
4. **Whether a host's `env` may set `HF_TOKEN`.** Decided in pull request 2:
   it may, and it is not used. The host passes `token=False` unless a table's
   `token_env` names a variable, so a token is sent from one place only,
   whatever the environment holds.
5. **The merge with 2.0.** A generation firing is a measured firing like any
   agent's (`timed-tokens.md`, phase 3). Nothing in this proposal reads the
   clock. That is to be checked when 1.5.0 is merged into the 2.0 branch.
6. **The `parameters` chunk.** Other tools read a text form, which differs
   between tools; wfpy writes JSON. Whether to also write the common text form
   is open.

## Sources

Read on 2026-12-18 unless marked otherwise.

- OpenAI image generation:
  - https://developers.openai.com/api/reference/resources/images/methods/generate
  - https://developers.openai.com/api/reference/resources/images/methods/edit
  - https://developers.openai.com/api/docs/guides/image-generation
  - https://developers.openai.com/api/docs/guides/rate-limits
  - https://developers.openai.com/api/docs/deprecations
  - https://developers.openai.com/api/docs/guides/video-generation (the shutdown of the Videos API)
  - https://developers.openai.com/api/docs/guides/error-codes (read 2026-12-22)
- Read again on 2026-12-22 for pull request 4, with each server's source at
  the commit named:
  - LocalAI 5.3.0 (released 2026-12-18): https://localai.io/docs/models/capabilities/vision/image-generation/,
    and its `image.go` and `request.go` on GitHub;
  - vLLM-Omni 0.34.0 (main at 3b04793d):
    https://docs.vllm.ai/projects/vllm-omni/en/latest/serving/image_generation_api/,
    `image_edit_api/`, and its serving code;
  - stable-diffusion.cpp server (master at 96eeca11):
    https://github.com/leejet/stable-diffusion.cpp/tree/master/examples/server
    and its `api.md`;
  - SGLang 1.0.1 (main at 735c833f): https://docs.sglang.io/diffusion/api/openai_api.html
    and its diffusion serving code;
  - the OpenAI pages above.
- xAI: https://docs.grok.com
- Gemini API:
  - https://aistudio.google.com/docs/video
  - `/docs/omni`
  - `/docs/background-execution`
  - `/docs/interactions-overview`
  - `/docs/files`
  - `/docs/deprecations`

  The older https://ai.google.dev pages redirect there.
- fal:
  - https://fal.ai/docs/api-reference/inference-api/queue/submit (and `status`, `result`, `cancel`)
  - https://fal.ai/docs/documentation/model-apis/inference/webhooks
- Replicate:
  - https://api.replicate.com/openapi.json
  - https://replicate.com/docs/topics/predictions/create-a-prediction
  - https://replicate.com/docs/topics/predictions/data-retention
- Runway:
  - https://docs.dev.runwayml.com/ai-context.md
  - https://docs.dev.runwayml.com/openapi.json
  - https://docs.dev.runwayml.com/assets/outputs
- diffusers 0.43.0:
  - https://github.com/huggingface/diffusers/tree/v0.43.0 (`pipelines/__init__.py`, the video pipelines, `utils/export_utils.py`, `utils/import_utils.py`, `models/autoencoders/autoencoder_kl_wan.py`, `pipelines/pipeline_utils.py`)
  - https://huggingface.co/docs/diffusers/en/optimization/memory
  - https://huggingface.co/docs/diffusers/en/using-diffusers/callback
  - https://huggingface.co/docs/diffusers/en/api/pipelines/wan, `cogvideox`, `ltx_video`, `hunyuan_video15`
- imageio:
  - https://imageio.readthedocs.io/en/stable/_autosummary/imageio.plugins.ffmpeg.html
  - https://github.com/imageio/imageio/blob/v2.38.2/imageio/plugins/__init__.py
- PyPI:
  - https://pypi.org/pypi/diffusers/json
  - https://pypi.org/pypi/torch/json
  - https://pypi.org/pypi/imageio/json
  - https://pypi.org/pypi/imageio-ffmpeg/json
- Model cards and hub API: https://huggingface.co/<id> and https://huggingface.co/api/models/<id>, for each model in the video table and for `segmind/Segmind-Vega`.
- PyTorch:
  - https://dev-discuss.pytorch.org/t/notice-cuda-12-6-wheels-will-no-longer-be-published-from-pytorch-2-15-drops-maxwell-pascal-volta/3432
  - https://dev-discuss.pytorch.org/t/dropping-volta-support-from-cuda-12-8-binaries-for-release-2-11/3290
- NVIDIA: https://docs.nvidia.com/cuda/ampere-tuning-guide/index.html
- Read for the second study and not read again: the ComfyUI server pages, the diffusers server guide, and the Ollama FAQ (URLs above).
- Measured on 2026-12-18, on a Quadro GV100 (compute capability 7.0, 32 GB), with Python 3.14.4, torch 2.14.1+cu126 and diffusers 0.43.0: the second study's sections 4.2 to 4.4, and the rebuild for this proposal (one image at 1024 by 1024, 25 steps, in 4.39 s).
