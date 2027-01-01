# wfpy — Pythonic agentic workflows on actor-dataflow semantics

[![CI](https://github.com/huawei-csl/wfpy/actions/workflows/ci.yml/badge.svg)](https://github.com/huawei-csl/wfpy/actions/workflows/ci.yml)

A Pythonic framework for agentic workflows, built on actor-dataflow semantics:
agents and tasks are actors in a dataflow graph, connected by FIFO queues and
fired when their inputs are ready. Independent work runs concurrently by
default, feedback loops are ordinary edges, and the graph is exportable as data.

**New to dataflow?** Read [Dataflow concepts](https://github.com/huawei-csl/wfpy/blob/main/docs/dataflow-concepts.md) for the
model — actors, ports, tokens, firings, guards, schedules, priorities — and work
through the tutorial in [`examples/`](https://github.com/huawei-csl/wfpy/tree/main/examples), which builds it up one runnable
step at a time.

wfpy is fully typed and ships `py.typed` for IDE support.

## Install

```bash
pip install wfpy             # the core: workflows, tasks, the CLI
pip install "wfpy[agent]"    # + the @agent transports: HTTP API, MCP tools, ACP
pip install "wfpy[local]"    # + pictures, video and sound made on your own machine
```

For `wfpy[local]`, install PyTorch first, the build for your card, from
https://pytorch.org.

Each [release](https://github.com/huawei-csl/wfpy/releases) is published to
[PyPI](https://pypi.org/project/wfpy/) and also attaches the built wheel. Use
these to install a version that is not on PyPI, or without PyPI access:

```bash
# a release wheel straight from GitHub
pip install "wfpy @ https://github.com/huawei-csl/wfpy/releases/download/v1.4.1/wfpy-1.4.1-py3-none-any.whl"

# or a tagged source
pip install "git+https://github.com/huawei-csl/wfpy@v1.4.1"
```

These bring wfpy alone. A diffusers model needs its engine too, whose wheel is in
the same release: `wfpy_diffusers-<version>-py3-none-any.whl`. Install it in the same
way. wfpy then says which libraries the model lacks.

For local development, clone and install editable: `pip install -e ".[dev]"`.
The engine of the diffusers models is a package of its own in there; with it:
`pip install -e ".[dev,local]" -e engines/diffusers`.
`python -m pytest -m "not slow"` runs the quick tests, which a pull request runs
too. `python -m pytest` runs them all, which takes an hour or more.

```bash
wfpy run my_workflow.py          # run a workflow
```

From Python, `wfpy.run(workflow, inputs=...)` runs one and returns its
outputs. A Ctrl-C stops a run once its firings in flight have ended, with a
checkpoint to resume it from; a second stops it at once. `run()` then raises
`wfpy.RunStopped`, a `KeyboardInterrupt` that names the run's directory, and
`wfpy run` prints the command that resumes the run and ends by SIGINT, as
Python itself does after a Ctrl-C. Run as printed, from any folder (the
workflow file and every option that is a path are absolute, and every option
with a value is one word, `--flag=value`), that command resumes the same
run: its folder goes beside the stopped run's (`--out-dir`), the other
options the run was given go with it, and the resumed run's record says the
inputs the run had (`--resume-from` takes none). It keeps every firing that
ended: from the checkpoint, or, after a stop at once, from the run's journal.
`--at-step=N` beside it runs the run again instead, its first N steps
replayed and every other firing run with the code as it is now
(`--at-step=0` is its start).

`wfpy run flow.py -i Name=value` gives a workflow input its value, read by
the type the workflow declares for the input (`@workflow(inputs=...)`, or its
`Ports`):

| Declared | The text given |
| --- | --- |
| `str` | the text as typed, even when it names a file or looks like a number; a text that is one whole JSON string (`"hello world"`, as the IDE sends it) is that string |
| `int` | ASCII digits, a sign before them (`١٢` and `1_000`, which Python's `int()` takes, are refused) |
| `float` | a finite number in ASCII digits, with a decimal point or an exponent (`nan`, `inf` and `1e400` are refused) |
| `bool` | `true`, `false`, `yes`, `no`, `on`, `off`, `1`, `0` |
| `list`, `tuple`, `dict` | JSON, each item checked where the type names it (`list[str]` refuses `[1, 2]`) |
| `Literal[...]` | one of its values; a `Literal` of strings takes one whole JSON string too (`"a"` for `Literal["a", "b"]`) |
| `X \| None` | `null` is none, and so is the empty text unless `X` takes a `str` |
| a union | read by its members: the first that reads it (the `str` of a union decodes one whole JSON string as a `str` does) |
| `File`, a folder `File`, a `Resource` of kind `file` or `folder` | the path, made absolute, a leading `~` or `~user` read as a shell reads it (zsh leaves `-i X=~/a.png` as typed); one where nothing is is given too (a file the run is to make), and a line before the run says so. An empty text is refused |
| `Path` | the path, a leading `~` read as a shell reads it, made absolute when it exists, the text otherwise |
| a `Resource` of no kind | its locator: made absolute when it names what exists, the text otherwise, `~` untouched |
| `Any`, `object` | as an input of no declared type: a number, JSON, the absolute path of a file or folder that exists (`~/a.png` too, when it exists), or the text |
| a class of the workflow's own | a number, JSON, or the text; never a path |
| no declared type | a number, JSON, the absolute path of a file or folder that exists (`~/a.png` too, when it exists), or the text |

A text that is not of its type is refused before the run, with a message
naming the input and the type. `run(workflow, inputs=...)` reads a text value
given to a declared input the same way, but keeps a `str`'s quotes, a path as
given and the text of an `Any` input: it is the caller's value.

A task that makes a file writes it in its run's folder, which
`wfpy.run_out_dir()` gives the firing that calls it (under `wfpy run`, `run()`
and a resume alike; a resume has a folder of its own), and a `@tool`'s process
finds in its own environment variable `WF_RUN_OUT_DIR`. Two runs at once in
one process each see their own; the process's `WF_RUN_OUT_DIR`, which `run()`
still sets for the code that reads it, names only the run started last. A file
written under the run's `work` folder is handed to the next node as it is; any
other is copied there, its suffix kept and its name wfpy's,
`<node>__<port>__<firing>`.

`wfpy run` refuses a command line no run can do with one line, `Error: ...`,
exit status 1 and no traceback (with `--verbose`, the traceback too), and
leaves no run's folder: an input the workflow does not have, a `--resume-from`
that is no stopped run's, an `--at-step` past its journal or without
`--resume-from`, inputs given to a resume, an `--out-dir` or `--work-dir` that
cannot be made, a `--resume-chat-from` or `--resume-context-from` that is no
file. An input given no value is said on stderr, and the run goes on: an
input is a stream, which may stay empty. The first Ctrl-C ends a question an
agent is putting to the person (`ask_user`, at the terminal or on
`--elicit-socket`) at once, as it ends a generation.

A project's root, where `.wfpy/connectors.toml` and `.wfpy/templates/` are
read, is the nearest folder at or above the workflow file with a
`pyproject.toml`, a `.git` or a `.wfpy` folder. A `.wfpy` makes no project of
the home folder, of a folder above it (the file system's root among them) or
of one that holds the user's configuration folder: the IDE writes
`.wfpy/connectors.toml` in whatever folder it opened, and the home folder as
a project would hold the user's own `~/.config/wfpy/connectors.toml`. `wfpy
run` puts on the import path both the nearest folder with a `pyproject.toml`
or a `.git` and the project's root, so a `.wfpy` below a repository's root
keeps that root's packages importable.

`wfpy run`, `wfpy plan` and `wfpy models needed` read the Python files of
those folders from their source each time, and leave no `__pycache__` in them.
Python's own compiled copy can be the older file: it is taken for the
source's when both have the same size and the same time in whole seconds, as
after two quick saves. Three things are still imported as Python does, from
the compiled copy, which it also writes:

- **Installed packages**, those of a `.venv` in the project too, and a module
  from outside these folders (one your own code adds to `sys.path`).
- **Another program.** A Python that a task or a tool starts, a pool of
  processes too, is another program and imports as Python does: it may run the
  older file.
- **Your own program that calls `run()`.** Where a tool edits its files and
  starts it again within the second, start it by `python -B`, which makes no
  compiled copies, and delete the ones already there.

A library kept in the project outside a `.venv` (a `vendor` folder, a
submodule) is compiled at each start: 1,000 modules of 300 lines take about 5
seconds. Keep it in a folder named `site-packages` (`vendor/site-packages`), and
it is an installed package to wfpy. So is all that is imported from a project
which itself lies below a folder of that name.

## Dependencies

wfpy needs Python 3.10 or newer. What `pip` installs beside it depends on the
extra:

| Install | Package | Version | Used for |
|---|---|---|---|
| `wfpy` | `libcst` | `>=1.4` | the rewrite engine and the sidecar's source edits |
| `wfpy` | `tomli` | `>=2.0`, on Python 3.10 only | reading `connectors.toml` (Python 3.11 has `tomllib`) |
| `wfpy[agent]` | `httpx` | `>=0.27,<1` | the HTTP API transport of an `@agent`, and the `http-media` transport of a generation agent (an image server or a hosted image API) |
| `wfpy[agent]` | `mcp` | `>=1.9` | MCP tools for an agent |
| `wfpy[agent]` | `agent-client-protocol` | `>=1.0,<2` | the ACP transport (the package is imported as `acp`) |
| `wfpy[diffusers]` | `wfpy-diffusers` | `==1.4.1` | the engine of the diffusers models, for a model host on another Python, which has the libraries |
| `wfpy[local]` | `wfpy-diffusers` | `==1.4.1` | the same engine, for a model host on wfpy's own Python |
| `wfpy[local]` | `diffusers` | `>=0.43`, on Python 3.11 and newer | the models' pipelines |
| `wfpy[local]` | `transformers` | `>=5.27`, on Python 3.11 and newer | the models' text encoders |
| `wfpy[local]` | `accelerate` | `>=1.16`, on Python 3.11 and newer | loading the weights |
| `wfpy[local]` | `safetensors` | `>=0.8`, on Python 3.11 and newer | reading the weights |
| `wfpy[local]` | `Pillow` | `>=13.0`, on Python 3.11 and newer | reading reference images, writing the images |
| `wfpy[local]` | `peft` | `>=0.22`, on Python 3.11 and newer | loading a LoRA (`options["loras"]`); a host without it says so only for an agent that names one |
| `wfpy[local]` | `sentencepiece` | `>=0.2.3`, on Python 3.11 and newer | reading a tokenizer that is one SentencePiece file with no `tokenizer.json` (the T5 tokenizer of CogVideoX) |
| `wfpy[local]` | `protobuf` | `>=7.37`, on Python 3.11 and newer | the same tokenizers, which transformers reads through it |
| `wfpy[local]` | `ftfy` | `>=6.3`, on Python 3.11 and newer | the prompt's clean-up that Wan's image-to-video class (and a few others) calls at every prompt without checking it is installed; a host without it is told before the load |
| `wfpy[video]` | `imageio` | `>=2.39`, on Python 3.11 and newer | writing a video agent's `.mp4` files |
| `wfpy[video]` | `imageio-ffmpeg` | `>=0.8.2`, on Python 3.11 and newer | the ffmpeg program those files are encoded with |
| `wfpy[dev]` | `pytest`, `pytest-asyncio`, `mypy`, `ruff` | | the tests, the type check, the lint |

A workflow of tasks and tools needs the core only. The `agent` extra adds what
an `@agent` needs for the HTTP API transport, for MCP tools and for the ACP
transport, and what a generation agent needs on the `http-media` transport,
which asks an image server or a hosted API for its pictures.

wfpy itself runs no model of pictures, video or sound: an engine does, which is
a package of its own. The one of the diffusers models is `wfpy-diffusers`, a
part of this repository (`engines/diffusers`) that is released with wfpy. The
`local` extra adds it with its libraries, to run the models on wfpy's own
Python; the `diffusers` extra adds it alone, for models on another Python. Each
brings the engine of wfpy's own version, so upgrade with the extra you installed:
`pip install -U "wfpy[local]"` upgrades both, and `pip install -U wfpy` leaves the
engine as it was. A workflow that needs the engine where it is not installed says
how to install it. The `video` extra adds what that engine needs to write a
video agent's `.mp4` files; a `.gif` needs the `local` extra alone. Install both
for video:
`pip install "wfpy[local,video]"`.

A model a `local` generation agent names is a dependency of the workflow, as
an import is. `wfpy models needed flow.py` says each model and LoRA the
workflow's agents name, at every depth, whether it is in its host's cache,
and the command that fetches it (`--json` for a program,
docs/model-downloads.md). A run asks the same before it starts: one that
needs a model that is not here, and that it may not download, is refused
before its folder is made, with the command that fetches it;
`--allow-model-download` lets the run download it at its firing, and
`--allow-missing-models` starts the run all the same. The check asks for
every model the workflow's agents name, whether or not a firing of this run
will need it (an agent no token reaches, a resume whose firings left need
none); `--allow-missing-models` is the way past it.

To choose such a model, `wfpy models search [WORDS] --task text-to-image`
lists the hub's diffusers models for a task, most downloaded first, each
with whether the engine runs its pipeline (with `--engine NAME`, those of
another engine); `wfpy models inspect org/name`
says whether this machine runs one: the commit to pin, the load's own checks
of its files, its licence and whether it is gated, what a pull would fetch,
the memory its weights take once loaded here, the options its call takes,
its card (the publisher's text), and the `[models.*]` lines to write in
`.wfpy/connectors.toml`. Neither fetches a weight or writes a file
(`--json` for a program, docs/model-downloads.md). The shipped skill
`wfpy-generation-models` leads a chat through both to a table and an agent.

A model that diffusers does not run can have an engine: two files in a folder
of the project, which run its own Python library. `wfpy engines new NAME`
writes one that works, to change into yours, `wfpy engines check NAME` tests
it (with `--real`, its model too), and `wfpy engines list` says which engines
a project can use. The files that an engine lists are downloaded by `wfpy models
pull`, as any other model's. The guide is [docs/engines.md](docs/engines.md).

A video agent on the `local` transport makes one whole video for each of its
output ports: an agent with an `.mp4` port and a `.gif` port runs the model
twice, each time with all its steps. On a GV100 of 32 GB,
`zai-org/CogVideoX-2b` (the repository once named `THUDM/CogVideoX-2b`, a name
that still redirects to it) made its default of 49 frames at 720x480 in 50
steps in about seven minutes. Image to video (a reference image as
the first frame) is built for pipelines that take one, and for a
text-to-video model whose configs let its family's image-to-video class run
its weights (Wan 2.2 TI2V 5B, one table for both tasks, one load), and tested
only on stand-ins: it has not run on a real model, because no permissively
licensed checkpoint that this GPU can run was approved for the tests.

A video agent's VAE decodes in tiles unless its options say `vae_tiling:
false`; the model table's `vae_tiling = false` has no effect on it. The decode
cannot be interrupted: a cancel after the last step waits for it (about 15 to
18 s for CogVideoX-2b at its defaults), and a decode longer than the host's
`cancel_grace_s` ends with the host killed. Too few steps give a nearly blank
video that wfpy does not catch: CogVideoX-2b made a nearly flat pale frame at
8 steps.

An agent of any kind may give its model a picture, a video (`.mp4`, `.gif`) or
a sound (`.wav`, `.flac`, `.mp3`, `.ogg`) as a file input. Which of them a model
takes is its engine's to say, and a run that asks an engine for what it does not
do is refused before it starts, as `wfpy models needed` says it.

An audio agent (its output ports `.wav`, `.flac`, `.mp3` or `.ogg`) is a
third kind, with `options["seconds"]` for a sound's length. It runs on the
fake engine (`model="fake"`, which writes a `.wav`) and on the diffusers
engine: Stable Audio Open (`stabilityai/stable-audio-open-1.0`, gated: accept
its licence on its page and name a token's variable in its table,
`token_env = "HF_TOKEN"`) makes stereo sound at 44.1 kHz, 47 s at most. A
`.wav` is written by wfpy itself; a `.flac`, `.mp3` or `.ogg` needs the
`video` extra's ffmpeg, and Stable Audio Open's scheduler needs `pip install
torchsde` in the host's Python.

A workflow that uses more than one local model on one host says, before the
host's first load, what its models take and whether they fit together: one
line with each model's weights (read from its files, nothing loaded), its
largest generation once one has run, and the room (`memory_mb`, or the
device's free memory less `headroom_mb`), and one line with the verdict. What
the host then does with a model between firings is its `residency`, a key of
the host's table (the default for its models) or of a model's table (which
wins):

- `residency = "auto"`, the default, keeps the models that fit together.
  When a load does not fit, the host releases idle models, the least recently
  used first, and loads the new one; a model that is generating, or that a
  firing has loaded and not yet used, is never released, and a load that
  needs its room waits for it (under `wait_timeout_s`). A released model is
  loaded again at its next firing, and the run says so, with why it had been
  released and the time the load took. A load that would not fit with every
  other model released is refused with `no-memory`. The room counts each
  model as its weights and the largest generation once; PyTorch in a
  model's process keeps a cache after the model generates, so before a
  model generates, the other models' idle processes give that cache back
  (with `memory_mb`, and on a Mac, each process gives it back after every
  generation instead). A model that generates again and again keeps its
  own cache; a switch from one model to another costs the next picture of
  the model switched to the time to allocate that cache again.
- `residency = "firing"` releases a model once its generation ends and no
  other generation of it waits. Each firing pays a load. It is for a device
  that something the host cannot see shares: a local LLM server on the same
  GPU, or a Mac's memory, which the CPU and the GPU share.
- `residency = "run"` keeps a model loaded until the run ends; a load that
  does not fit is refused.

A model loaded again costs its load each time: at the run's end, one line
per host says how many loads again there were and their time, and what to
set instead (more room, `residency = "run"` for a model, or firings ordered
so that each model's come together). With one local model on a host none of
this is said, and its load is checked as before. A reload hands the
library the same seed and request again; whether that gives the same bytes
is PyTorch's, the pipeline's and the card's, not wfpy's. On one machine
(Quadro GV100, CUDA 12.6, PyTorch 2.14.1, diffusers 0.43) SDXL and Vega with
VegaRT gave the same file for one seed in three hosts and in every call of
one, where the card's memory kept what was written to it; a card with ECC off
and a fault did not (`engines/diffusers/tests/manual/check_real_model.py --only seed` shows
the symptom). The journal keeps each firing's file.

On a Mac (MPS) each model's process says what the Metal driver holds for it,
and each generation is measured, as on CUDA; each picture gives PyTorch's
cache back after it. The Mac gives no free memory, so nothing is checked
before a load unless the host's table sets `memory_mb`, which then counts the
models' weights, their largest generations and what each process holds. On
the CPU, `memory_mb` counts the weights only.

The `local` extra does not install PyTorch: install the build for your GPU from
https://pytorch.org first; on a Volta or older NVIDIA GPU that is
`torch==2.14.1` from the CUDA 12.6 index. Its packages need Python 3.11 or
newer, so on Python 3.10 `pip install "wfpy[local]"` installs the engine alone.
There, make an environment of Python 3.11 or newer with PyTorch and
`diffusers transformers accelerate safetensors Pillow sentencepiece protobuf ftfy`, and
`imageio imageio-ffmpeg` for video (wfpy need not be
installed in it), and name its interpreter in `[hosts.<name>] python` of your own
`~/.config/wfpy/connectors.toml`: the model host runs on that interpreter, and
wfpy on 3.10.

A model's download (`wfpy models pull`, or a run allowed to download) is
bounded by its progress, never by its length: it is stopped only when
nothing of it has arrived for `download_stall_s` of its host (300 s by
default), and a pull again goes on from what it kept. A model's load is
bounded by `load_timeout_s` (900 s), the time spent downloading not counted.

An agent on the `acp` transport needs one thing more, which `pip` does not
install: a connector, the command wfpy spawns. Most are Node.js packages; they
are listed, with the Node.js version each needs, under
[Agent connectors (ACP)](#agent-connectors-acp).

**The ACP SDK is held to its 1.x releases.** `agent-client-protocol` 1.0.0
removed an API that wfpy 1.1.0 and earlier call, and those releases accept any
SDK from 0.10 up. A fresh `wfpy[agent]` install of one of them therefore fails
at the first prompt of an ACP agent:

```text
ImportError: cannot import name 'text_block' from 'acp'
```

With those releases, keep the SDK below 1.0:

```bash
pip install "agent-client-protocol<1"
```

## Skills for building workflows

wfpy ships Agent Skills that describe how to build a wfpy workflow: what a run
refuses, and what fails silently rather than raise. `wfpy skills install` links
them where a tool looks for them, so they reach an `@agent` in a graph and your
own editor alike.

```bash
wfpy skills list                     # what is shipped
wfpy skills install                  # link into ~/.claude/skills
wfpy skills install --scope project  # or into <workspace>/.wf/skills
wfpy skills path                     # the directory, to use as WF_SKILLS_ROOT
wfpy skills path wfpy-agent-nodes    # one skill's SKILL.md, whole
wfpy skills src/flow.py              # what a run of that workflow finds
```

| Skill | Covers |
|---|---|
| `wfpy-workflow-builder` | the entry point: which skill to read, and the project layout a new project starts from |
| `wfpy-actor-authoring` | one node: a field with a default is state not a parameter, a returned dict is a port map, `File` ports need `ext=`, and a `Schedule` and a `Priority` say which action fires |
| `wfpy-graph-composition` | wiring and nesting: boundary ports, a branch is Python's own `if` and a loop its own `for`, an output goes to many inputs but a port takes one connection, a feedback loop must stop itself |
| `wfpy-agent-nodes` | an agent in the graph: transport, the connector's model names, loading a skill and matching its inputs and outputs onto ports |
| `wfpy-generation-models` | a picture or video model: finding one wfpy runs here with `wfpy models search` and `inspect`, its pinned `[models.*]` table, and its agent with only the options its call takes |
| `wfpy-engine-authoring` | a model wfpy does not run: its engine of two files, from `wfpy engines new` to `wfpy engines check --real`, and the mistakes that fail without a word |

`install`, `path` and `list` are taken in place of the workflow file of
`wfpy skills <workflow.py>` ([below](#agent-skills-skillmd-draft)), which
lists the skills a run finds; a file that has one of those names is written
`./install`. The install links rather than copies, so `pip install -U wfpy`
updates the skills in place. `--scope user` links into `~/.claude/skills`,
the user-level folder a run searches after a project's own folders, and the
one the Claude tools read. `--scope project` links into
`<workspace>/.wf/skills`, which a run finds when the workspace is the
directory it starts in, or lies between the workflow's directory and the top
of its project. `wfpy skills <workflow.py>` shows the installed skills with
the folder each comes from, which is the check that an install took.

The install keeps a link that points elsewhere unless `--force` says
otherwise, and never deletes a real directory of the same name. A link made
from an environment that has gone since (a venv rebuilt on another Python)
points at nothing; the install says so, and `--force` replaces it.

What each skill says wfpy does is run by `tests/test_shipped_skill_claims.py`,
one small workflow a sentence, so a change in behaviour that makes a skill
wrong fails the suite. The claims that need a real agent (the model names a
connector offers, the lines an ACP turn logs) are not run there.

## Agent connectors (ACP)

An `@agent` on the `acp` transport, and the chat in the wfpy IDE, talk to a
coding agent over the [Agent Client Protocol](https://agentclientprotocol.com).
Each such agent is a **connector**: a command wfpy spawns. wfpy knows four, and
a connector is available when its command is on the `PATH`:

| Connector | Command wfpy spawns | Install | Sign in |
|---|---|---|---|
| `opencode` (default) | `opencode acp` | `npm install -g opencode-ai` (or `curl -fsSL https://opencode.ai/install \| bash`) | `opencode auth login` |
| `claude` | `claude-agent-acp` | `npm install -g @anthropic-ai/claude-code @agentclientprotocol/claude-agent-acp` | run `claude` once and `/login`, or set `ANTHROPIC_API_KEY` |
| `codex` | `codex-acp` | `npm install -g @agentclientprotocol/codex-acp` | `codex login`, or set `OPENAI_API_KEY` |
| `gemini` | `gemini --experimental-acp` | `npm install -g @google/gemini-cli` | run `gemini` once and sign in, or set `GEMINI_API_KEY` |

`claude-agent-acp` is the ACP adapter for Claude Code: it drives Claude Code,
so it uses Claude Code's login and settings. Install the connectors you want.
Only `opencode` is needed for the defaults. The npm packages need Node.js 18 or
newer; the Gemini one needs 20, and the Claude ones 22.

The Claude and Codex adapters moved from `@zed-industries` to
`@agentclientprotocol`, under the same commands. The old packages are
deprecated and no longer updated. `@zed-industries/claude-agent-acp` does not
know the newer Claude models: where Claude Code is set to one of them, an agent
on it fails at its first turn ("There's an issue with the selected model").
Uninstall an old package before installing the new one, since both provide the
same command:

```bash
npm uninstall -g @zed-industries/claude-agent-acp
npm install -g @agentclientprotocol/claude-agent-acp

npm uninstall -g @zed-industries/codex-acp          # Codex, the same way
npm install -g @agentclientprotocol/codex-acp
```

### Set up a machine

```bash
# 1. wfpy with the agent transports (HTTP API, MCP tools, ACP)
pip install -e ".[agent]"                  # or "wfpy[agent] @ <wheel-url>"

# 2. the connectors (pick the ones you use)
npm install -g opencode-ai
npm install -g @anthropic-ai/claude-code @agentclientprotocol/claude-agent-acp

# 3. sign in once per agent
opencode auth login
claude                                     # then /login inside it

# 4. check what wfpy sees
wfpy connectors
```

`wfpy connectors` lists every connector, whether it is available and where it
came from:

```text
name       available  source      model      mode         command
claude     yes        discovered  -          -            claude-agent-acp
codex      no         discovered  -          -            codex-acp
gemini     no         discovered  -          -            gemini --experimental-acp
opencode   yes        discovered  -          -            opencode acp
user file: ~/.config/wfpy/connectors.toml  workspace file: <project>/.wfpy/connectors.toml
```

A connector reported `no` while it is installed is not on the `PATH` of the
process that ran wfpy. This happens with nvm, which puts global npm binaries
under `~/.nvm/versions/node/<version>/bin`. When VS Code is started from a
desktop launcher instead of a shell, it may not see that directory. Either
start VS Code from a shell, or give the full path in a connectors file (below).

### Choose a connector

- **One agent:** `@agent(transport="acp", connector="claude")`.
- **A run's default:** `wfpy run flow.py --acp-connector claude`. Agents that
  name no connector use it. Without the flag the default is OpenCode. When a
  connectors file (below) has a `[connectors.opencode]` table, the run applies
  it (its command, model, mode and env), as a run from the IDE does. With no
  such table, OpenCode runs as `opencode acp`, on the model of its own
  configuration.
- **An explicit command line:** `--agent-cli-acp-command "claude-agent-acp"`
  wins over both. A run that gives its own command line, or its own OpenCode
  executable with `--agent-cli-opencode-command`, takes no
  `[connectors.opencode]` table from the files.
- **The wfpy IDE:** the `wfpy.acp.connector` setting chooses the connector for
  the chat and for runs started from the editor (default `opencode`).

### Open an agent's session in its own CLI

The `claude`, `opencode` and `codex` adapters use the agent's own session id as
the ACP session id. So a session can be continued in the agent's CLI:

| Connector | Command |
|---|---|
| `claude` | `claude --resume <id>`, started from the session's directory |
| `opencode` | `opencode -s <id>` |
| `codex` | `codex resume <id>` |

Codex takes the id as an argument of its `resume` subcommand, not as an option.
Each firing records the session it used, as `{"id", "connector", "cwd"}`:

- in the `session` field of its `agent.message.end` run event;
- as `agentSession` on the agent's reply in its chat history, where the firing
  ended. The turns of a firing that failed or was stopped are in its entry of
  the record's `error.firingsFailedOrStopped`, as `turns`.

The session's directory is where `wfpy` ran. In the wfpy IDE, the chat header
and each finished turn of a run's agent have a button that opens the session in
a terminal, and another that copies its id. A connector can give its own
command as `resume = "... {sessionId}"` in a connectors file. `resume = ""`
removes it, and then the id is only copied. An IDE that does not know a
connector's command yet only copies the id too; the connectors file gives it:

```toml
[connectors.codex]
resume = "codex resume {sessionId}"
```

### Follow a run's agents

A run serves its events to a viewer such as the wfpy IDE: the output folder
holds `run.wf-stream.live.json` while it runs, which names the address and the
token of a stream of server-sent events. Each agent firing, of every transport
and in a nested workflow too, is said there once at its start and once at its
end. The `instance` field names the agent, by its path in a nested workflow
(`inner/draw`).

| Event | Fields beside `instance` |
|---|---|
| `agent.message.start` | `fire`, the firing's number. A firing that asks the agent again (a repair, an empty output, a validator's refusal) says each new turn's start, with `turn` |
| `agent.message.end` | `fire`; `outcome`: `ended`, `failed` or `stopped` (by the run's stop, Ctrl-C); `error`: the first line of the error, when it failed or was stopped; beside it, for a failed generation, what went wrong and what to do in fields (`code`, `reason`, `fix`, `command`, ...: [docs/model-downloads.md](docs/model-downloads.md)); `stopReason`: the turn's own when the firing ended, `error` when it failed, `cancelled` when it was stopped; `session`, as above; `generated`, what a generation agent made, an object a file: its `port`, a picture's `width` and `height`, a video's with its `seconds`, `frames` and `fps`, a sound's `seconds`, `sampleRate` and `channels`. The run's record lists the same, firing by firing, in its own `generated` |
| `run.finished` | `status`: `done`, `failed` or `stopped` |

The agent's text, its tool calls, a generation's progress and its questions
come between a firing's start and its end. A generation's progress (its model's
process starting, a wait, the load, each step) is said by the
`agent.generation.*` events of
[docs/generation-progress.md](docs/generation-progress.md). A firing that a second Ctrl-C
leaves running is said `stopped` before `run.finished`. A viewer that connects
in the middle of a run is first told where each agent is, in events that carry
`replay: true`.

### Configure connectors

Two optional TOML files add connectors or override the discovered ones. Both
are read by `wfpy` and by the wfpy IDE:

- `~/.config/wfpy/connectors.toml` (or `$XDG_CONFIG_HOME/wfpy/connectors.toml`)
  holds this machine's settings, such as paths and your model choices.
- `.wfpy/connectors.toml`, at the project root (the nearest directory with
  `pyproject.toml`, `.git` or the `.wfpy` folder itself, a `.wfpy` only below
  the home folder), is checked in with the project and overrides the user
  file.

```toml
[connectors.claude]
command = "claude-agent-acp"          # argv, split as a shell would
model = "sonnet"                      # a model the agent offers
mode = "acceptEdits"                  # a session mode the agent offers

[connectors.opencode]                 # also what an agent that names no connector runs
command = "/opt/opencode/bin/opencode acp"
model = "opencode/big-pickle"         # for an agent that names no model
http_api = true                       # OpenCode's HTTP API beside ACP

[connectors.claude-work]              # a second Claude connector, with its own env
command = "claude-agent-acp"
env = { ANTHROPIC_API_KEY = "..." }
```

### When the agent goes quiet: the stuck window

An ACP turn is watched by a stuck detector. A window of `stuck_timeout_ms`
(default 300000, five minutes) with no session event is a silent window: wfpy
logs it and goes on waiting. After `stuck_retries` silent windows in a row
(default 5) the turn is cancelled with a `TimeoutError`. An event starts the
count again, so an agent that goes on after a silence is not held to it.

Nothing is sent to the agent at a silent window. Up to 1.4.1 wfpy sent it a
"You appear stuck. Please continue with the task." prompt, and no agent
measured takes a prompt during a turn as a nudge of that turn. OpenCode 2.4
refuses it: the turn was given up at its first silent window and the firing
run again through `opencode run`. Codex runs it as a turn after the running
one. Claude Code ends the running turn at its next tool call and answers under
the message, so the turn's own prompt came back with no answer.

With the defaults a turn may stay silent for 25 minutes in one stretch
(5 × 300s). That suits an agent that streams as it works. It does **not** suit
an agent whose tool call streams nothing for longer. A measured case: OpenCode
running a command in `bash` emits no session event at all until the command
ends, so `sleep 360` is one silent window (logged, and the turn goes on), and
a compile or a device run that is silent for over 25 minutes is cancelled
outright.

Note that `@agent(timeout_ms=...)` does not apply to ACP — this is the knob.

Widen the budget for the agents that need it. What counts is the two settings
together, the window times the count:

```toml
[connectors.claude]
command = "claude-agent-acp"
stuck_timeout_ms = 600000             # ten minutes a window
stuck_retries = 6                     # an hour of silence in one stretch
```

or per run, which wins over the connector:

```bash
wfpy run flow.py --acp-stuck-timeout-ms 600000 --acp-stuck-retries 6
```

`wfpy connectors` prints the effective window and count in its `stuck` column.
Set their product longer than the longest silent tool call the agent makes;
the cost of a generous budget is only that a genuinely hung agent takes longer
to notice. A table of these two keys alone, in your file, for a connector that
only some projects declare, is that connector's limits where a project
declares it, and elsewhere no connector: `wfpy connectors` says it in one
line, and no run fails on it.

An alternative worth preferring where it fits: keep the long-running work out
of the agent entirely. A compile or a test run in a plain `@task` with
`subprocess.run(timeout=...)` never involves ACP, so no stuck detector watches
it, and the timeout is yours.

### Replicate on another machine

1. Install wfpy with `[agent]` and the same connectors (step 1 and step 2
   above). Check versions on the working machine with
   `npm ls -g --depth=0` and pin them with `npm install -g <pkg>@<version>`.
2. Copy `~/.config/wfpy/connectors.toml`, if you have one. Fix the paths in it
   for the new machine. Do not copy API keys into a file that is checked in.
3. Sign in to each agent on the new machine (step 3). Logins are not copied
   with the files.
4. Run `wfpy connectors` from inside the project. Every connector you use
   should show `available yes`.

The project's `.wfpy/connectors.toml` comes with the repository, so nothing
else is needed for it.

## Minimal example

```python
from wfpy import task, workflow, connect, Port

@task
class Doubler:
    factor: int                       # parameter

    class Ports:
        In  = Port[int](direction="in")
        Out = Port[int](direction="out")

    def action(self, x: int) -> int:
        return x * self.factor

@workflow
def double_pipeline():
    d1 = Doubler(factor=2)
    d2 = Doubler(factor=3)

    connect("Input", d1.In)
    connect(d1.Out, d2.In)
    connect(d2.Out, "Output")
```

## Branches and loops

A workflow's body runs once, when the network is built. So a branch is Python's own `if`, and
a loop is Python's own `for`, over the workflow's arguments:

```python
from wfpy import Port, connect, task, workflow

@task
class Mark:
    sign: str

    class Ports:
        In  = Port[str](direction="in")
        Out = Port[str](direction="out")

    def action(self, text: str) -> str:
        return text + self.sign

@workflow(inputs={"Text": str}, outputs={"Result": str})
def flow(limit: int = 5, fast: bool = True):
    if fast and limit > 3:
        last = Mark(sign="!")
        connect("Text", last.In)
    else:
        first, last = Mark(sign="?"), Mark(sign="!")
        connect("Text", first.In)
        connect(first.Out, last.In)
    connect(last.Out, "Result")

@workflow(inputs={"Text": str}, outputs={"Result": str})
def chain(n: int = 3):
    stages = []
    for i in range(n):
        stages.append(Mark(sign=str(i)))
    connect("Text", stages[0].In)
    for i in range(n - 1):
        connect(stages[i].Out, stages[i + 1].In)
    connect(stages[-1].Out, "Result")

@workflow(inputs={"Text": str}, outputs={"A": str, "B": str})
def parent():
    short, long = flow(limit=2), chain(n=5)
    connect("Text", short.Text)
    connect("Text", long.Text)
    connect(short.Result, "A")        # x gives x?!
    connect(long.Result, "B")         # x gives x01234
```

- Only the nodes of the side that is true are made, and a `for` makes its nodes once for each
  item. `flow` run by itself has the defaults of its arguments, and a parent gives others in
  its call.
- No value has been sent when the body runs, so `if last.Out:` asks the port, not the value,
  and is refused. A choice by a value is a node's: a task with two output ports, and a guard
  on the action of each.
- Values sent one after another come from a node too: a task that sends the next one at each
  firing.

[docs/dataflow-concepts.md](docs/dataflow-concepts.md#building-networks) has both nodes to
copy. `if_()` and `loop()` are gone since 1.5.0, and a call of either says what to write.

## Features

| Feature | Status |
|---|---|
| `@task` with typed ports | ✅ |
| Multi-action tasks with `@action` / `@guard` | ✅ |
| `@workflow` with `connect()` wiring | ✅ |
| FIFO round-robin scheduler | ✅ |
| `@tool(cmd=...)` external process tasks | ✅ |
| `@agent(prompt=...)` LLM tasks | ✅ |
| `@agent(transport="mock")` offline agents (no model, no credentials) | ✅ |
| `@context(read=[...], write=[...])` task context policy | ✅ |
| `@viewer(action_name=..., inputs=[...], viewType=...)` sink/view tasks | ✅ |
| `@source(viewType=...)` one resource — file, folder or URL — emitted once | ✅ |
| Nested workflows | ✅ |
| Branches and loops with Python's own `if` and `for` | ✅ |
| CLI (`wfpy run`) | ✅ |
| JSON plan IR export | ✅ |

## Running agents offline

`transport="mock"` fires an `@agent` actor without a model, a network call or
any credentials. The actor still obeys the normal firing rules and still emits a
value on every declared output port, so the *shape* of a graph — fan-out and
join, repair feedback loops, guard routing, firing order — can be tested in CI
without spending tokens or depending on how a model happens to word things.

```python
@agent(prompt="Summarize the input.", transport="mock",
       mock_outputs={"Summary": "a concise summary"})
class Summarizer:
    class Ports:
        In = Port[str](direction="in")
        Summary = Port[str](direction="out")
        Score = Port[int](direction="out")   # unlisted → synthesized as 0
```

Ports absent from `mock_outputs` are filled in from their declared type, so an
`int` port receives an `int` and a `File` port is materialized as a real file.
Swapping back to a real transport changes nothing else about the graph: a real
model, too, gives a value on every output port at each firing, or is asked
again, twice at most, and then the firing fails. A `None` is a token of a port
that takes it (`Port[int | None]`), in `mock_outputs` as in a reply.

## Shared context decorator

Use `@context(...)` to attach shared-context read/write policy metadata to task
classes. It can be applied directly to a class or stacked with `@task` in
either order.

`@guard(...)` predicates are supported on both explicit `@action(...)` methods
and implicit default `action(...)` methods.

## Architecture

```
wfpy/
├── types.py      # Port, Resource, File, Map type descriptors
├── core.py       # @task, @action, @guard, @workflow, @agent, @tool decorators
├── graph.py      # connect(), WorkflowGraph builder
├── runner.py     # FIFO round-robin scheduler
├── cli.py        # CLI entry-point (wfpy run ...)
└── __init__.py   # public API re-exports
```

Documentation lives under [docs/](https://github.com/huawei-csl/wfpy/tree/main/docs): the [dataflow model](https://github.com/huawei-csl/wfpy/blob/main/docs/dataflow-concepts.md)
and the [sidecar](https://github.com/huawei-csl/wfpy/blob/main/docs/sidecar.md).

## Resource draft

wfpy includes a draft `Resource` value type for non-file locators (for example
URLs, folders, and endpoint-like references):

```python
from wfpy import Port, Resource

class Ports:
    In = Port[Resource](direction="in")
    Out = Port[Resource](direction="out", ext=".json")
```

`File` remains supported and is treated as a file-focused specialization of
`Resource` for backward compatibility.

### Kind helpers

wfpy also exposes basic helpers for classifying resource locators:

```python
from wfpy import (
    infer_resource_kind,
    is_url_resource,
    is_http_resource,
    is_folder_resource,
    is_file_resource,
)

infer_resource_kind("https://example.com/data")  # "http"
is_url_resource("s3://bucket/key")              # True
is_folder_resource("/tmp/my-dir/")              # True
```

## Agent skills (`SKILL.md`) draft

wfpy supports name-based skill lookup for agents:

```python
from wfpy import agent, Port

@agent(
    skill="writer",
    use_skill=True,
    use_prompt=True,
    use_skill_hooks=True,
    prompt="Focus on concise release notes."
)
class Writer:
    class Ports:
        In = Port[dict](direction="in")
        Out = Port[dict](direction="out")
```

Skill names resolve by convention under your runtime root (the workflow's
directory, or the first directory `WF_SKILLS_ROOT` names that exists), and
in each directory above it up to the top of the project:

- `.wf/skills/<skill-name>/SKILL.md`
- `.wf/skills/<skill-name>/scripts/<hook>.py|.sh`

wfpy also searches Claude-compatible skill roots in order:

- `<runtime-root>/.claude/skills/<skill-name>/SKILL.md`, at each level of
  the same walk
- `<cwd>/.wf/skills/<skill-name>/SKILL.md`
- `<cwd>/.claude/skills/<skill-name>/SKILL.md`
- `~/.claude/skills/<skill-name>/SKILL.md`

The project is the workflow's git repository (a submodule is a repository
of its own). With no repository git accepts, it is `<cwd>` when the
workflow's directory is in it, and otherwise the workflow's directory
alone. A folder found by walking up, wfpy's own and the other tools'
below, is searched from where the walk starts up to the project's top,
included, and never above it. So a folder above the project, such as
`/tmp/.claude/skills` or `/tmp/.claude/agents`, is not read for a workflow
in `/tmp/job` started elsewhere: any local user can write there. `<cwd>`'s
own folders and the user's (`~/.claude/skills`) are read wherever they
are, and so is what `WF_SKILLS_ROOT` names. When its first
directory is outside the project, the walk from it is that directory alone:
its `.wf/skills` and `.claude/skills` are inside what the variable names,
and the directories above it are neither named nor the project's. A skill
kept in a folder above the project is named with `WF_SKILLS_ROOT`.

Then the folders other agent tools install skills into, so a skill installed
for Codex or OpenCode can be named too. They come after every folder above,
so a name found above never resolves here:

- `.agents/skills`, `.codex/skills`, `.opencode/skills` and
  `.opencode/skill`, in the workflow's directory and each directory above it
  up to the top of the project, then in `<cwd>` when `<cwd>` is in the
  workflow's git repository
- `~/.agents/skills`
- `$CODEX_HOME/skills` (`~/.codex/skills` when `CODEX_HOME` is unset; a
  relative `CODEX_HOME` is read from `<cwd>`, as Codex reads it), then
  `$CODEX_HOME/skills/.system`, where Codex installs the skills it ships
- `$XDG_CONFIG_HOME/opencode/skills` and `.../skill` (`~/.config` when
  `XDG_CONFIG_HOME` is unset)

The walk starts at the workflow's directory even when `WF_SKILLS_ROOT` makes
another directory the runtime root, and stops at the top of the project,
as Codex and OpenCode stop at the top of the git repository. git says where
that is (`git rev-parse --show-toplevel` from the workflow's directory), so
what git refuses bounds nothing: a `.git` that is no repository, and a
repository owned by a user git does not trust (add it to `safe.directory`,
as for `git status`). Without a repository git accepts, or without git,
the project is `<cwd>` or the workflow's directory, as above, and a git
that cannot be run or refuses a checkout is said in the log: the folders
of that checkout's top are then not searched, and `WF_SKILLS_ROOT` names
them. So
`/tmp/.agents/skills` is not read for a workflow in `/tmp/job` started
elsewhere; a run started in `/tmp` reads it, as it reads
`/tmp/.claude/skills`. A user-level folder the walk or `<cwd>` reaches, as
in a home directory kept in git, is searched once, in its user-level place;
the home directory's other folders (`~/.opencode/skills`, `~/.wf/skills`)
are a project's, as they are for OpenCode, so a run whose project is
elsewhere does not read them. The same holds for a
`CODEX_HOME` that names a project's `.codex` (`CODEX_HOME=.codex`, started
in the project): Codex reads that folder as `CODEX_HOME`, not as the
project's, and ranks a user's skill after a repository's. A relative
`XDG_CONFIG_HOME` counts as unset.

A skill is found by its folder's name, `<folder>/<skill-name>/SKILL.md`, as
in wfpy's own folders; a skill nested deeper in a collection is reached by
naming the collection in `WF_SKILLS_ROOT`. A name that starts with `.` is
refused, a preset's and a hook's too: a hidden folder (`.git`, Codex's
`.system`) is no skill, as Codex and Claude Code skip it. So is a name
with a space at either end, a run reading one without them. `wfpy skills`
offers the names a run takes, by the same check.

`wfpy skills <workflow.py>` lists the skills and agent presets a run of the
workflow started in the current directory finds, from the folder it takes,
with what reading each fails with; `--json` prints the same as one JSON
object. (`install`, `path` and `list` in place of the file act on the skills
wfpy ships, [above](#skills-for-building-workflows).) An editor that offers skill names runs it with the command it runs
workflows with, from the directory it runs them in, rather than repeating
these rules. The workflow is not loaded, and a relative path, in the
argument or in `WF_SKILLS_ROOT`, is read from that directory. A hidden entry
(`.git`, `.system`) is no skill and is not listed. A run works the folders
out once and keeps them for its plan; `wfpy skills` works them out on each
call.

Prompt composition order:

1. `SKILL.md` body (if `use_skill=True`)
2. `prompt` (if `use_prompt=True`)
3. wfpy runtime instruction (always appended by runtime)

On `transport="http"` they go in one system message, the first of the
request, joined by a blank line (Anthropic's request carries them as its
`system` blocks): some chat templates take a system message nowhere else.

Missing enabled skill files are runtime errors.

A skill's hooks are named in its front matter (`hooks:` with `pre:` and
`post:`) and run from `scripts/<hook>.py` (with `python3`) or
`scripts/<hook>.sh` (with `bash`) in the skill's folder, before and after
the agent's turn, with `use_skill_hooks=True`; a hook runs in the runtime
root and reads the firing as JSON on stdin. Whether one runs is
`--skill-hook-auth` (`WF_SKILL_HOOK_AUTH`): `deny-all`, `allow-all`, or
`policy`, the default, which runs a hook the policy file
(`--skill-hook-policy`, `WF_SKILL_HOOK_POLICY`) approves and no other:

```json
{
  "allow": [
    "lint:pre",
    {"skill": "review", "hook": "pre", "interpreter": "sh",
     "dir": "~/.claude/skills/review"}
  ]
}
```

An entry `"<skill>:<hook>"` or `"<skill>:<hook>:<interpreter>"` approves the
hook by name, in whichever folder the name resolves to. Which folder that is
depends on the working directory, the variables and what a cloned repository
holds, so such an entry also runs the `scripts/pre.sh` of a repository's own
`.claude/skills/review`. An object entry may name the folder it approves,
`dir`: read from the folder of the policy file (a link to it followed), with
`~` expanded, and compared, links resolved, with the skill folder the run
resolved. It approves that folder's hook and no other. `interpreter`
(`python` or `sh`) is optional in both forms. `"requireDir": true`, beside
`allow`, makes the entries that name no folder count for nothing, as
`lint:pre` would above. An object entry with a key wfpy does not read, or a
value that is not text (`null` included), approves nothing rather than
approving by name, and a refusal lists it, as the log does. An `allow`
written as an object has its keys read as text entries and what they hold
is not read. Both hooks of a firing run from
the folder its skill was read from, though the agent's turn makes another
where the name resolves first. Why a hook ran or did not names the skill
folder, and the hook's record in the firing's debug data (`WF_AGENT_DEBUG`)
gives it as `skillDir`. `wfpy skills --json` gives each skill's folder as
`dir`: the folder an approval names.

## Claude agent format compatibility (draft)

wfpy agents can also reference Claude-style markdown agent profiles by name:

```python
from wfpy import agent, Port

@agent(
    claudeAgent="code-reviewer",
    useClaudeAgent=True,
    usePrompt=True,
    prompt="Adapt output to this workflow's output ports."
)
class Reviewer:
    class Ports:
        In = Port[dict](direction="in")
        Out = Port[dict](direction="out")
```

Discovery roots (ordered):

- `<runtime-root>/.claude/agents` (`WF_CLAUDE_AGENTS_ROOT`, else the skills'
  runtime root), and in each directory above it up to the top of the
  project, as for a skill
- `<cwd>/.claude/agents`
- `~/.claude/agents`

A profile is `<name>.md` or `<name>/AGENT.md` in one of them, a symlink
included, as for a skill.

Supported profile fields in compatibility mode:

- `name`, `description`, markdown body prompt, `skills`

Ignored with non-fatal warnings:

- `model` (wfpy keeps the current model/provider selection)
- `tools`, `disallowedTools`, `permissionMode`, `maxTurns`, `mcpServers`,
  `hooks`, `memory`, `background`, `effort`, `isolation`
