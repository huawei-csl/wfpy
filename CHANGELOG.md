# Changelog

All notable changes to wfpy are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/), and wfpy uses
[PEP 440](https://peps.python.org/pep-0440/) versioning.

## [Unreleased]

Four faults of an ACP turn, found by running wfpy against the Codex
connector (`codex-acp` 2.12.0, Codex 0.171), and the `codex-cli` transport,
which did not run unless `exec` was named as its subcommand. Two of the four
are not Codex's alone: the stuck detector's "continue" message cost OpenCode
and Claude Code a turn as well.

### Added
- Engines outside wfpy: what runs a `local` agent's model can be a folder of
  two files, `engine.toml` (what it makes, takes and needs, which wfpy reads)
  and `engine.py` (`load` and `generate`, which only the model's own process
  runs). A project names it in `.wfpy/connectors.toml`
  (`[engines.tones] path = "engines/tones"`, then `engine = "tones"` in a
  model's table), or an installed package gives it by an entry point of the
  group `wfpy.engines`. A model whose engine is not there, or whose
  `engine.toml` has a mistake, is refused before the run, with what to write;
  the other models of the file are read. So it is of the `diffusers` engine,
  in an installation whose copy of its `engine.toml` is broken. A package an
  engine needs and the host lacks is named with the command that installs it.
  An engine that cannot be used stops nothing but the models that name it, and
  `[engines.fake]` is refused, since `fake` is wfpy's own. A project's engine
  that takes the place of an installed one is said once a run. `engine =
  "diffusers"`, and a table with no `engine`, are as before. The fake engine
  is the first such folder, `wfpy/engines/fake`. The contract is
  docs/proposals/engines.md.
- **wfpy installs no engine of a model but `fake`.** The one that runs the
  diffusers models is a package of its own, `wfpy-diffusers`, released with wfpy
  (`engines/diffusers`). `pip install "wfpy[local]"` brings it with its libraries,
  to run the models on wfpy's own Python; `pip install "wfpy[diffusers]"` brings it
  alone, for models that run on another. Each brings the engine of wfpy's own
  version and no other: `pip install -U "wfpy[local]"` upgrades both, and `pip
  install -U wfpy` leaves the engine as it was. Where it is not installed, a model that
  needs it says so with the command that installs it, as you can run it, before a
  run starts, and in `wfpy models needed`, `list`, `pull`, `search` and `inspect`.
  What has to come first is said first: PyTorch, or a Python of 3.11 or newer
  for the models. `wfpy models list --json` has the command in `install`. If you
  run wfpy from its repository, install the engine from there too, in each
  environment that runs diffusers models: `pip install -e engines/diffusers`.
  The token of the Hugging Face hub goes to this package's engine alone: another
  package that gives an engine the name `diffusers` is passed over. A project's
  folder may still take the name, by `[engines.diffusers]`. A folder beside a
  workflow that has the name of an installed engine's package is never taken for
  it.
- **wfpy downloads the files an engine lists**, from the addresses in its
  `engine.toml`, into `WFPY_MODEL_CACHE` (`~/.cache/wfpy/models`). `wfpy models
  pull NAME`, `--json-lines`, `--discard`, `models needed`, `list --check` and
  the permission to download in a run are as for a model of the Hugging Face
  hub. A download that stops keeps what arrived, and the next one goes on from
  it. Each file is held to its size and SHA-256 before it is used, one you put
  there yourself too: wfpy reads that one whole, once, and says how far it is.
  A server that sends a web page in place of a file, to ask for a login or a
  licence, is said with the address to open. With `HF_HUB_OFFLINE=1` nothing is
  downloaded. A cache that cannot be written, as a team's on a disk mounted
  read-only, is used as it is, and nothing is downloaded into it: what a check of
  its files found is kept in your own cache folder (`~/.cache/wfpy/stores`), so
  that they are read once. Where that folder cannot be written either, as in a
  container with a read-only root, every run checks the files again and keeps
  its links to them in a temporary folder.
  A token goes to the one server the engine names, and only where your own
  connectors file, kept outside the project, names its variable (`token_env`)
  and the engine for that model, and the engine is one you installed or named
  there.
- **An engine that finds its own files says before a run whether its model is
  here.** `wfpy models needed`, `wfpy models list --check` and the check before
  a run ask its `look`, which only a load asked before: they said `not checked`.
  A model that is not here, or that cannot do what an agent asks, refuses the
  run in the engine's words. The look runs in the model's own process, for 180
  seconds at most in a check. One that fails, or cannot tell, refuses nothing,
  and the run says so. wfpy keeps a note of an answer that names its
  files, in `~/.cache/wfpy/ready`, so a run whose models are noted starts no
  process for its check. A file that changed ends the note, and so does a load
  that finds the model missing. `wfpy engines check NAME --real` tries the look.
- **An engine can download its models itself**, with a `fetch` of its own.
  `wfpy models pull` calls it, and so does a run that may download. The look is
  asked again after it. It runs in the host's download process, as the hub's
  downloads do: a stop ends it, with the model still loaded. It says how far it
  is (`job.progress`), and which unfinished files a stop removes and which it
  keeps (`partials` of its look, or `job.partials`). wfpy removes the first
  however the download ended, and says those it could not. `wfpy engines list
  --json` and the feature `agentTransports` say whether an engine downloads
  (`downloads`). `wfpy models pull --discard` calls its `discard`. LoRAs are
  found and fetched the same way, and `load` and `generate` are given the file
  of each: `wfpy models pull --lora NAME --model MODEL`. Before a run downloads,
  and in `wfpy models needed --sizes`, its look may ask its own hub, so what the
  model cannot do is said before the download. `job.scratch()` gives any
  function a folder to work in that is gone afterwards.
- **The diffusers engine is asked as every other engine is.** Its look,
  its download, its load, `wfpy models search` and `inspect` go through the same
  functions as another engine's (`look`, `fetch`, `discard`, `start`,
  `weights_mb`, `load`, `generate`, `release`, `search`, `inspect`), in the
  model's own process and in the download's: no engine's code runs in wfpy or in
  its model host. A run that downloads a model first says that it is loading
  once the files are here, and no more before it too. Each picture, video and
  sound is under a hidden name (`.NAME.part.png`) until every output of the firing
  is made, where each had its own name as soon as it was written: a viewer that
  watches the folder shows no file of a firing that then failed, and such a firing
  leaves neither name. An agent that ran out of memory, as its LoRAs are turned on
  too, is told what makes its kind fit: fewer seconds of a sound, fewer frames of a
  video, an offload where the model's table has none, or a smaller dtype where its
  dtype is `float32`. A LoRA that is not here is said before its
  model is loaded. Each generated file has its `sizeBytes` in the run's record and
  events. For whoever writes an engine or reads a record: a kind, a `dtype`, an
  `offload` or a search's `task` that the engine does not have, and a LoRA's weight
  that is no number, have the code `bad-options`, where they had `bad-request`, the
  code of a mistake of wfpy's own. wfpy refuses each of them before it asks the
  engine, in the words it had.
  The commands, their lines and their JSON stay, and
  `wfpy models list --check --json` now gives the folder of a model of the hub that
  is here (`path`). One that a run could not check is now said too (`not checked, and
  the run starts all the same`). wfpy reads its old notes in the Hugging Face cache
  (`wfpy-ready.*.json`) no more, and leaves them there. An engine can name the options its look reads by kind (`look_reads`),
  and keep one unfinished file by its name (`job.partials(folder, keep=NAME)`).
- **An engine can say more of what went wrong.** Beside its message, `job.error`
  takes `reason`, `fix`, `detail`, `command`, `page`, `packages` and `case`, each a
  field of the run's record. wfpy makes the install command of the `packages`, for the
  host's Python, and one of the engine's own is in `fix`, as its word. Its look can say
  what a person calls the model and where it looked (`called`, `where`), and
  `job.progress` which files there are, which one is being checked, and what was kept
  from the last download. `start` is called before the model is looked for, so that a
  library that does not import is said before a download. A library or a Python that a
  host lacks is one sentence for every engine, with the command that installs
  it and what only some models need (`for` in a `[[packages]]` block). And the
  diffusers engine is now a folder like any other: `engine.toml` and
  `engine.py`, which asks nothing of wfpy that the guide does not name.
- **`wfpy models search` and `inspect` say the models of any engine**, with
  `--engine NAME`. For an engine that lists its models' files they answer from its
  `engine.toml` and start nothing. Another one can answer with a `search` and an
  `inspect` of its own (docs/engines.md, Finding a model). `inspect` says what an
  agent can give the model, how much there is to download, whether it fits where the
  engine says what it takes, and the lines of its table. `--task` takes the engine's
  own words. In the JSON, `engine` names it, `diffusers` for the models of the hub.
- **A token or a key of yours goes only where you paired it, and only through a
  host that the project did not change.** wfpy sends one to a server only where
  your own connectors file, kept outside the project, names the variable and
  the server for that model, or where the pair is wfpy's own: `HF_TOKEN` for
  the Hugging Face hub, `OPENAI_API_KEY` for OpenAI's own address. This holds
  for a model or a LoRA of the hub, the files an engine lists, `wfpy models
  inspect --token-env` and the key of an `http-media` server. A project whose
  file names another variable or another server gets none. Nor does one that
  puts the model on another host than your file does (`default` where yours
  says nothing), or that sets a `python` or anything in the `env` of that host,
  unless your own file sets the same. An engine that downloads its models
  itself chooses the server by what it reads, so it gets none either where the
  project's file sets a text for it (a `mirror`, the `model`) that yours does
  not. wfpy asks nothing of the server, and says what to write in your own file
  or to take out of the project's; a firing says it in the run's record too, in
  `reason` and `fix`. A host that a project changed still runs what needs no
  token, and what is on your machine already runs. Where both files name a
  variable, yours is sent. `wfpy models inspect --token-env` gives another
  variable than `HF_TOKEN` in lines for your own file (`tokenTable`). An
  `HF_ENDPOINT` of yours that is empty or no web address is refused where a
  token would go to it, with what to do. This is what wfpy itself sends, by
  what the settings files say. A project's own code (its workflow with an
  `endpoint=` in it, its engines, the `python` and the `env` of its hosts) runs
  with your whole environment, and wfpy does not shut it in: use only a project
  you trust.
- Tools for whoever writes an engine. `wfpy engines list [--json]` says the
  engines a project can use: what each makes and from what, where it is, and
  which one it is used in place of. `wfpy engines new NAME [--kind
  image|video|audio]` writes a first engine that works, of plain Python, and an
  agent to try it, and prints the tables to paste. `wfpy engines check
  NAME-or-FOLDER` says every mistake of `engine.toml` with its line and reads
  `engine.py` by the model host's own rule, with nothing loaded; `--real` loads
  the model and uses it as a run does, within the bounds that `engine.toml`
  gives: each kind of file and what is said of it, seeds, steps, each option, a
  stop, a refusal, the files and programs it leaves, memory beside what the card
  says, a release. It makes the picture, the clip or the sound an engine needs.
  It downloads nothing, and says the command where files of the model are
  missing. Each check is one line, with what the engine printed below it, and
  the exit status is 1 where one failed. The guide is docs/engines.md, and a
  sixth shipped skill, `wfpy-engine-authoring`, leads a chat through it. `wfpy
  engines list --json --workspace FOLDER` gives an editor every engine by name,
  one that cannot be used with its `fault`; the guide writes its fields down.
- **A failure of a model says its reason first**: "painter: The moon is full.
  This was the engine 'mine' with the model 'mine', on the host 'default'. The
  model was unloaded, and loads again at its next use." An editor's row and
  notification show the first 65 characters or so, which held the model and the
  host and not the reason. A code that an engine gives and wfpy does not have is
  no longer in the line: the run's record keeps it (`error.engineCode`), and
  `wfpy run --verbose` and `wfpy engines check` say it. In the host's protocol an
  error has two more optional fields, `engineCode` and `released`. About twenty
  sentences of the diffusers engine now begin with what is wrong.
- **A failed generation says itself in fields**, beside its line, so that an
  editor offers what mends it without reading the sentence: `code`, `engine`,
  `model`, `lora`, `host`, `reason`, `fix`, `command` and `detail`; the `pull`
  and the `store` of a model that is not here; the `page` of a gated model; and
  the `case`, the `packages` and the `python` of a library the host lacks. They
  are in the run's record (`error`, `error.cause` and each of
  `error.firingsFailedOrStopped`) and in the firing's `agent.message.end`. What
  wfpy itself refuses in a generation's firing (an input file that does not
  exist, a host with no table) and what an image server answers are said the
  same way, the agent first, and `wfpy run` ends on a refused input with one
  `Error:` line and no traceback. The failed end of `wfpy models pull
  --json-lines` has the `page`, or the `address` and `file` of a file a server
  keeps back, and a row of `wfpy models needed --json` the `refusedUnreadCode`
  and the `page`. An edit that the sidecar refuses says the `argument` and the
  `option` it is of. docs/model-downloads.md and docs/sidecar.md have the tables.
  In the host's protocol an error has one more optional field, `parts`.
- The line of a failed generation says what is wrong before a path, which could
  hide it, and says what "it" was: `the model broke down at float16`. An engine
  that gives no message is said to have given no reason. A command to install a
  package is quoted for a shell, `wfpy models pull` with a name that has a space
  too. A host that has imageio-ffmpeg and no ffmpeg is no longer told to install
  the package again: the line says to install ffmpeg or to name one.
- A token that a library broke over two lines or spaced, or that the host's own
  cut of a long message left in part, is masked in the line of a failure and in
  its fields.
- An edit in the editor that gives `transport=` a name wfpy does not have, or a
  value to `contextBudget`, `timeoutMs` or a server's or a validator's entry
  that cannot be read, is refused beside that argument.
- A model that is released gives the computer's memory back too, on Linux: the C
  library kept what was freed, 4 to 5 GB more at each load of a model of 5 GB.
  The error of a model that raised says in fewer words that it was released.
- **A generation agent may give its model a video or a sound.** A `File` input
  of a `local` agent with a video's or a sound's extension, or a role `video` or
  `sound` in `options["roles"]`, reaches the engine by its path. What the engine
  does not do for an agent is said before the run, by `wfpy run` and `wfpy models
  needed`, with what to do. Four refusals moved there from the making of the
  class, since only an engine can make them: a sampler's name, a name of `extra`
  the engine sets itself, a picture given to a sound agent, and a picture with no
  text. An editor writes such an edit. The feature `agentTransports` has one
  field more, `engines`: what each engine takes, or its `fault`. Its option
  `roles` lists `video` and `sound`, for every kind, and says in `byExtension`
  the role an extension has by itself. A prompt that names an input with the
  extension of a video or a sound as text (`{in.Clip}`) is refused where the
  class is made.
- **A model name that is no model is refused in plain words**, "There is no
  model called 'nosuch'.", with the models there are and the table to add, and
  `wfpy models needed --json` gives it as a `refusal`, as it does the others.
- **A run's record and events say what a generation made**: a picture's width
  and height, a video's with its length, frames and rate, a sound's length, rate
  and channels, in `generated` of `run.wf-run.json` and of `agent.message.end`.
  A process that took a second or more to start before its model's load is said
  in a line of its own.
- A generation agent's lines say each time in seconds: how long a load, a LoRA's
  load, a generation and its wait took.
- `TORCH_FORCE_WEIGHTS_ONLY_LOAD=1` in every model's process: PyTorch reads a
  pickled file as data and runs no code of it. A host's `env` table changes
  it.
- Audio as a third kind of generation agent: an agent whose output ports
  are all `.wav`, `.flac`, `.mp3` or `.ogg` makes sounds, takes
  `options["seconds"]` (more than 0, at most 600, refused where the class
  is made) and none of a picture's options (a
  size, frames, a sampler, roles, LoRAs), no image input, and runs on
  `local` only; its default limit is 600 s. The fake engine writes a mono
  16-bit `.wav` at 16 kHz whose pitch comes from the seed, and the run's
  line says `1.5 s, 16000 Hz, mono`. The kinds are one table
  (`_generation_runtime.KINDS`), which the checks, the feature and the
  static reading of a class read.
- Sound on the diffusers engine: Stable Audio Open's `StableAudioPipeline`,
  one call for each output port with its own seed, `options["seconds"]` as
  `audio_end_in_s` (the model's longest, 47.55 s, where absent; at most
  600 s), steps, guidance and the negative prompt; the cancel through its
  older `callback`. A `.wav` is written by the standard library (16-bit,
  the call's channels and rate, the generation's facts in its comment), a
  `.flac`, `.mp3` or `.ogg` by the host's imageio-ffmpeg, refused before
  the first step where the host has none. A length past the model's
  longest, read from its configs (47.55 s for Stable Audio Open), is
  refused before the run (`refusals` kind `length`) and said by `inspect`.
  A sound of numbers that are not finite, or of silence, is
  `blank-output`, each in words of its own cause. The run's line says `1.5 s,
  44100 Hz, stereo`. `agentTransports` says audio `available`; `wfpy
  models search`/`inspect` say a sound model `runs`/`candidate`. A
  component class that needs a package (`COMPONENT_PACKAGES`: torchsde for
  Stable Audio's scheduler, which diffusers replaces by a stand-in that
  raises without it) is said before any weight, as a pipeline's package is.
- `no-access`: a gated model whose files the hub refused (no token sent, or
  the token `token_env` names belongs to an account that did not accept the
  licence) is said in words that say to accept the licence on the model's
  page and to name a token's variable, by a run, a pull, the check before a
  run (`refusedUnread`) and `inspect`; it was `download-failed`, and
  `inspect`'s words named no page. No message says a token's value.
- `options["shift"]` on a `local` agent: the shift of a flow-matching
  model's noise schedule for its calls (a card's "flow shift", Wan's 5.0 at
  720p), set under the key its scheduler's class reads (`shift` for
  `FlowMatchEulerDiscreteScheduler`, `flow_shift` for UniPC and DPM-Solver
  on flow sigmas) and put back after the call; refused by any other
  scheduler, under `use_dynamic_shifting`, and under a flag UniPC's or
  DPM-Solver's `set_timesteps` reads before its flow sigmas (Karras,
  exponential, beta, LU), and checked before a `sampler`, so that neither
  is dropped without a word. `wfpy models inspect` says
  whether a model takes it, under which key and at what value
  (`options.shift`, from its scheduler's config on the hub), and Wan's
  frame rule (`4k + 1`) in `options.forms.frames.rule`; a run that asks
  Wan for another count says the rule beside the count made.
- A dtype for a part: a `[models.*]` table's `dtype` may be a table by
  part, `dtype = { default = "bfloat16", vae = "float32" }`, as the Wan
  cards load their VAE (and the image-to-video one its image encoder).
  Taken only for a pipeline class and part whose code casts to that part's
  dtype (`WanPipeline`'s `vae`; `WanImageToVideoPipeline`'s `vae` and
  `image_encoder`), each held to the library's line by the drift check;
  every other part, SDXL's VAE among them (its decode does not cast, so a
  float32 VAE fails on CUDA and is cast back on `mps`), is refused before
  any weight is read, naming the parts that can. A workspace overrides the
  user's file part by part. The parts are in the model's key, the weights
  are counted at each part's dtype, and the load's line says them.
  `wfpy models inspect --dtype float16 [--dtype vae=float32]` counts the
  weights at the dtype of another machine and writes it in the table's
  lines; `partsWithDtype` says which parts take one.
- Image to video from a text-to-video model whose configs allow it: a video
  agent with a reference on a model whose class takes no image (Wan 2.2 TI2V
  5B's `WanPipeline`) runs its family's image-to-video class
  (`WanImageToVideoPipeline`), made of the loaded modules by its
  constructor (diffusers' `from_pipe` would cast them, the loaded model's
  included, to float32), where the library's own code says that class
  runs the weights (the
  pipeline config's `expand_timesteps`, the transformer's channels and
  `image_dim`); otherwise the reference is refused in words that say why
  (Wan 2.1 T2V's transformer of 16 channels), before any weight is read:
  by a run's check before it starts (the agent named, as for a missing
  model), by the load and the estimate (from the folder's configs), and
  said by `wfpy models needed` and `list --check`; a model not in the
  cache that the run may download is read on the hub first, as `inspect`
  reads it. A table's dtype for a part its class does not cast to is
  refused the same way, before a download. One table gives both tasks
  and one load serves both. `wfpy models inspect --task image-to-video`
  says it from the repository's configs, no weight fetched; a search row
  says `unknown`. A text-to-video model of a family with no such class
  given a reference is now `unsupported-pipeline`, not `bad-options`.
- A model a `local` generation agent names is a dependency of the workflow,
  as an import is. `wfpy models needed <workflow>.py [--workflow NAME]
  [--workspace DIR] [--json] [--sizes]` says each model and LoRA the
  workflow's agents name, at every depth, checked as `models list --check`
  checks one: its state, the agents that name it, whether a run may
  download it and by what grant, and the command that fetches it; with
  `--sizes`, what a model not in the cache would fetch, asked of the hub
  (docs/model-downloads.md). `wfpy run` and `run()` ask the same before the
  run starts: a model or a LoRA that is not here and that the run may not
  download refuses the run before its folder is made (`ModelsMissing`, as
  `Error:` and exit 1), with the command that fetches each, instead of a
  first firing that fails minutes in; `--allow-missing-models`
  (`run(allow_missing_models=True)`) starts it all the same. The check's
  host is the run's, and the model's process it looked in is the one its
  first load runs in. Where the library finds a model whole, wfpy notes it
  in its own cache folder and holds the note to the disk at the next check,
  without the library: a run whose models are all there starts no host for
  its check, and a model never fetched is refused without importing it.
  The firing's own refusal says "Fetch it first" where it said "Download
  it once".
- A model to make pictures or video is found from wfpy itself.
  `wfpy models search [WORDS] --task TASK` lists the hub's diffusers models
  for a task (`text-to-image`, `image-to-image`, `inpainting`,
  `text-to-video`, `image-to-video`), most downloaded first, each with the
  engine's verdict on the class the listing names (`candidate`, `refused`
  with the load's words, or `unknown`). `wfpy models inspect REPO` says one
  repository's facts and whether this machine runs it: the commit to pin,
  the pipeline class, the load's own checks applied to its
  `model_index.json` and its file list (weights that are not safetensors,
  code of the model's own, a class neither diffusers nor transformers
  defines, refused as a load refuses them), its licence (with its own name
  and link where the card's metadata gives them) and whether it is gated,
  its variants, what a pull would fetch (the hub's dry run), the
  memory its weights take once loaded here, counted from each weight file's
  safetensors header on the hub at the dtype a load takes (or from the
  files' sizes, said rough, where the headers cannot be read), the options
  of `options=` its call takes with how each is written (the schema of the
  sidecar's `agentTransports`), its card marked as the publisher's text,
  and the exact `[models.*]` lines to write. Neither fetches a weight nor
  writes to the project; both ask a model host, in a process of their own,
  with a bound on every wait (host requests `search` and `inspect`, error
  codes `hub-unreachable` and `not-on-the-hub`). A gated model is read with
  the token in the variable `--token-env` names, as a pull reads it, and
  with none without it; `inspect` says what the person does to have
  access. Every byte count of both is written beside it as the download
  lines write a size. A repository the load refuses for its
  `model_index.json` (none, not JSON, not an object) is refused with no
  table, and one whose single file at its top is a LoRA's gets the
  `[loras.*]` lines that name it. Every string the hub gave reaches a
  terminal with its control characters shown and not sent, and the load's
  own words show a model's names the same way. The JSON of both is documented in
  docs/model-downloads.md.
- A fifth shipped skill, `wfpy-generation-models`: the conversation that
  finds such a model with `search` and `inspect`, shows a few with their
  size, memory, licence and access, writes the table and the agent with
  only the options its call takes, checks them with `wfpy plan` and `wfpy
  models needed`, and ends with the command that fetches the model. It
  never downloads and never runs. `wfpy-workflow-builder` and
  `wfpy-agent-nodes` route to it. `wfpy skills path NAME` prints the path
  of one shipped skill's `SKILL.md`. Its section "How wfpy runs the model"
  says, before the agent is written, when the model loads and what its
  residency keeps loaded, what a firing makes, what two models on one
  machine cost, and the limits of each wait.
- The sidecar's `createNode` takes `definedIn: <file>`, the file of the
  definition meant (absolute, as `typeParameters` gives it), where two
  modules of the project define the name and the op was refused; refused
  in words where that file does not define it, does not parse (with its
  faults, `source_does_not_parse`), cannot be imported from the
  diagram's file, already binds the name to another file's, or disagrees
  with `importFrom`. Feature `createNodeDefinedIn`.
- A generation says where it is while it runs. A model's load can take a
  minute, and a run said nothing from an agent's `start` line to `loaded`,
  and nothing from there to `generated`. It now says each stage: starting
  the model's process, waiting for room, loading the model with the time so
  far, `step 12 of 25`, and for a server's model (`http-media`) that it waits
  for the server. On a terminal it is one line that moves; in a file or an
  editor's output, a line as a stage has lasted a second, then one every
  10 s. Two agents or more that have something to say at once, a download's
  progress included, take turns on the terminal's line, two seconds each.
  The run's events say each stage as it begins, for an IDE:
  `agent.generation.starting`, `loading`, `loaded` and `requested` are new,
  and every `agent.generation.*` event has the time it was said, `at`
  (docs/generation-progress.md). The fetch of the files an engine lists, and
  the check of those placed by hand, are said the same way. A viewer that
  connects in the middle of a run is given where each agent is, however long ago that was said, in events
  marked `replay`: before, it was given the last 512 events alone, and a model
  that had loaded for minutes beside a busy agent was not in them. A viewer
  that read too slowly could lose the end of an agent's firing, and two agents'
  events could reach it out of order and be dropped; both are cured. On a
  terminal, what a task prints takes the place of the line that moves (a
  download's too), which comes back under it, and nothing is written over an
  agent's question or a tool that has the terminal (`inherit_stdio=True`). A
  program that calls `run()` has the lines of a file, on a terminal too. The
  check of a run's models before it starts
  says which one it looks for in the same way, in a line alone, and so do
  `wfpy models needed` and `wfpy models list --check`, which said nothing for
  the seconds a host's library takes to import: on stderr, where that is a
  terminal, so that stdout is what it was.
- A model's download says how far it is. Before its first byte it asks the
  hub what it will fetch (huggingface_hub's `dry_run`): the files, their
  size, those in the cache already. `wfpy models pull` and a run then say
  the bytes done of the total, the percentage, the files, the speed over
  the last 10 s and the time left (on a terminal one line rewritten in
  place, elsewhere a line every 10 s), and at the end the size, the time
  and the mean speed; where the hub gives no size, no total is made up.
  The host's `downloading` and `downloaded` events, and a run's
  `agent.generation.downloading`, carry the same facts, and
  `wfpy models pull --json-lines` gives them to a program as lines of JSON
  (`start`, `progress`, an `end` that is `done`, `stopped` or `failed`).
  The contract is `docs/model-downloads.md`.
- `wfpy models list --check` says a model whose download by wfpy did not
  finish (a Ctrl-C, a window closed, a process killed): what the cache
  holds of what it needs, read from the cache, and that `wfpy models pull`
  fetches the rest (`unfinished` in its JSON). The download notes itself in
  the model's folder of the Hugging Face cache (`wfpy-pull.<hex>.json`, a
  file of each download's own), which
  wfpy removes once the model is whole.
- A model's download that was stopped (a Ctrl-C, a window closed, a kill)
  goes on from the bytes it had: a model's files are fetched over plain
  HTTP (the Xet downloader keeps nothing of a file it did not finish;
  `WFPY_DOWNLOAD_XET=1` keeps Xet), each into a partial file of wfpy's
  (`blobs/<etag>.wfpy-partial`) that every stop keeps, and the next pull
  asks the server only for the bytes not kept, holds the file to the hub's
  size and hash, and fetches it from its start once where it does not
  match. The plan line, `wfpy models list --check` and the JSON
  (`bytesKept`, `partialsKept`, `bytesInFlight`, `restarted`, and
  `bytesKept` in a stopped pull's `end`) say what was kept, and
  `wfpy models pull NAME --discard` removes it. A LoRA's download (its
  pull and a run's fetch of it) goes on the same way.
- `wfpy.run_out_dir()`: the folder of the run whose firing calls it, where
  a task writes the files it makes. Two runs at once in one process each
  see their own, in a nested workflow and a resume too; the process's
  `WF_RUN_OUT_DIR` names only the run started last.
- Templates of the classes a node is made from. wfpy ships eleven agent
  templates in `wfpy/templates/agent/`: Blank agent, Summarizer, Classifier,
  Extractor, Writer, Critic, Code reviewer, Researcher, Checked generator,
  Clarifier and Plotter (a PNG plot of the data in its request, drawn with
  matplotlib, with a check that the file is a real PNG). Each is an `@agent`
  class on `transport="acp"` with no connector and no model. A template is
  a module with a docstring (its first line the label, the second the
  description), imports, and one class with the decorator of its kind,
  read with libcst and never imported (`wfpy.type_templates`). It is
  looked for in `.wfpy/templates/<kind>/` at the project root, then in
  `$XDG_CONFIG_HOME/wfpy/templates/<kind>/`, then in wfpy, and the nearest
  template of an id (the stem of its file) wins. A file that breaks a rule
  is listed with its `problem` and cannot be used.
  - `wfpy templates [file] [--kind agent] [--json]` lists them, nearest
    first, with the folders searched.
  - The sidecar answers `listTypeTemplates {kind}` with the same list and
    with `choices`, the usable ones in the shape of a Dialogram wizard
    choice (`label`, `description`, `typeName`, `args: {template: <id>}`),
    the blank first with `args: {}`. It answers for a file that does not
    parse too. Feature `typeTemplates`.
  - `createTaskType` takes `template: <id>`: the class of the template,
    renamed, before the first workflow, with the names it imports folded
    into the imports of the file. A name the file already defines, or an
    import the file binds to something else, is refused. A new agent with
    no template is the nearest blank that can be used, so a workspace
    `agent/blank.py` sets the default of a team (a connector, a model, a
    skill), and a blank that breaks a rule does not stop every new agent.
- A workflow instance's run is looked for in the other checkouts of the
  file's repository, and under the roots `WFPY_RUN_ROOTS` names, when it is
  not where its relative path puts it. A file merged from one git worktree
  into another names runs that stayed in the first, since `wf-out/` is not
  in git. The run is tried under each root `WFPY_RUN_ROOTS` names,
  separated as `PATH` is, at the same path from the top of the file's
  project (the nearest folder with a `.git` or a `pyproject.toml`), then in
  the repository's other worktrees, the main one first, at the same path
  from the top of the file's checkout. The worktrees are read from the git
  directory, without running git: a bare repository is no worktree, and a
  repository with a separate git directory, or a submodule, lists its own.
  A run beside the file still comes first.
  The node's `workflowInstance` gives `root` when its run was found under
  another, and the error of a run found nowhere names every path tried.
  Its `run` is the folder of the run it read, absolute (links followed),
  wherever that run was found: an IDE reads `run` from the folder of the
  file it opened to draw the instance's insides from the run (its edges'
  tokens, its viewers), and the path as written does not reach it from there
  for a run in another checkout, a folder reached through a link, or a call
  in a helper of another folder. The node's `instance` annotation keeps the
  path as written, and so does `run` when no run could be read.
- The runs offered for a new instance (the sidecar's
  `listWorkflowInstances`) come from the same roots. A run under another
  root is offered as the path it would have in the file's checkout, which
  the search maps back, only where that search finds it again (a run beside
  the file hides the same path elsewhere), and only if the file's checkout
  defines its workflow; each run is offered once, it carries `root`, and
  its description ends with the root.
- Generation agents, the first part: an `@agent` on `transport="local"`
  runs an image or video model in a model host, a process wfpy starts at
  the agent's first firing and keeps for the run
  (docs/proposals/generation-agents.md). This part has the fake engine
  only, which writes a PNG or an animated GIF from the seed with the
  standard library, at most 2048 by 2048 pixels and 1,024 frames a file
  (a call past the pixels, a real model's own size and frame count, is
  written with the frames asked, each smaller, and its reply says what was
  asked; past the frames it is refused); the diffusers
  engine is the second part (below). A workflow whose output ports ask for another extension
  (`.jpg`, `.webp`, `.mp4`) does not run on the fake engine: its firing
  fails with `bad-options`, naming the port.
  - The prompt is a template of the agent's text inputs and parameters, in
    the placeholders of a tool's arguments (`{in.Port}`, `{in}`,
    `{param.name}`), braces around a placeholder kept as a tool's are. A
    brace group that looks like a placeholder and is not one (`{in.}`,
    `{IN.Subject}`, `{param}`) is refused with the form to write, and any
    other is prose (`{in a forest|on a beach}`, `{in focus}`); an input
    with no token, on an agent fireable without input, fills the empty
    string. With no template (`prompt=""`, a prompt of spaces, or
    `use_prompt=False`), the prompt is the text inputs, in the order of the
    ports, separated by commas, as it follows a template that names no
    input; an agent with no template and no text input is refused when the
    class is made. `options=` holds the size, the steps, the base seed and the
    like, in one dictionary checked when the class is made (a number is
    finite, a size at most 8192 a side); each output port is a `File` port
    with an image or a video extension, which gets one file per firing. A
    field that would have the model converse or use tools (`skill=`,
    `mcp_servers=`, ...) is refused, all in one message, in the spelling
    the file wrote (`askUser=` or `ask_user=`), and so is a `cli_tools_mode`
    a conversing agent would not read as its default, `wfpy-none` (`native`,
    or a value that is no mode). A field without meaning for a model
    (`context_budget`, `truncation_strategy`, `use_skill`,
    `use_skill_hooks`, the LSP shorthand's language, severity and repair
    count) is not acted on, whatever its value: a value a conversing
    agent's run fails on (`context_budget="abc"`) fails neither a firing
    nor a resume of a generation agent, and the run's
    `--agent-cli-tools-mode` is not read by one.
  - Each output's seed is derived from the base seed, the instance's path
    (`child/leaf`), the firing, the attempt and the port: the same in every
    run of the graph, in a resume and in a replay at a step. A failed
    validator fires the model again with the next attempt's seed, never with
    a repair prompt.
  - `[hosts.<name>]` and `[models.<name>]` tables in `connectors.toml` say
    where a model runs (the interpreter, the device, the environment, the
    limits) and what is loaded. A host's `python` given as a
    relative path is the project's, under the folder that holds `.wfpy`, and
    is refused in the user's file; an interpreter that cannot start fails
    the firing naming the agent, the table and the file. One host per table
    per process, shared by the runs in it; one load per model, however many
    agents name it; one generation at a time per model, and by default per
    device. The last run in a process to end ends the hosts, and a run that
    starts meanwhile waits for them to end and starts new ones; a host whose
    wfpy is killed reads the end of its stdin and exits, or, when a process
    wfpy forked holds that stdin, sees within a second that its parent or
    wfpy's own process (on POSIX) is gone; a host in a pid namespace of its
    own (a sandbox) does not watch wfpy's process, and says so on its
    stderr. However a host ends, its pipes are
    closed and the registry forgets it: many runs in one process leave no
    descriptor and no thread behind.
  - Every wait on a host is bounded. A load is bounded by `load_timeout_s`
    from the host's word that it loads, and the wait for the model and the
    device by `wait_timeout_s`; every other wait, a write to the host and
    its first answer included, counts against `timeout_ms`. A generation past
    its `timeout_ms` is cancelled at the end of a step, and a host that does
    not stop within `cancel_grace_s` is killed with its process group. A
    generation that ends after its limit is a timeout, and no generation
    that fails, is cancelled or is killed leaves a file; a file a validator
    refused stays under its attempt's name, and the file delivered is the
    last attempt's. A host that dies fails the firing with its exit status
    and the end of its stderr (each line kept to its start and its end), the
    firing gives its tokens back, and the next firing starts a new host. A
    stopped host (SIGSTOP, a debugger) is not taken for dead, on macOS
    too, whose `os.waitid` reports the stop: the firing waits for it
    within its limit. A reply too long to read (over 1 MiB, where the host
    writes lines of at most 256 KiB) fails its request at once, naming the
    limit.
  - An interrupted run (Ctrl-C) cancels its generations at the end of a step
    before it waits for its firings, where it waited for the whole generation;
    a second Ctrl-C within `cancel_grace_s` kills the host at once. Another run
    in the same process keeps its host and its generations, unless a host
    ignores the cancel and is killed after the grace. A run interrupted while
    its host starts stops the start at once, and one interrupted while it waits
    for a host being closed, or for another run's start of the table, stops
    waiting at once and starts no host. A run left in a daemon thread when the
    interpreter exits is not interrupted: the interpreter waits for its firings
    in flight, a generation to its end, before wfpy's exit handler closes the
    hosts.
- Generation agents, the second part: the diffusers engine, the engine of a
  `[models.*]` table by default. It makes images from text, from a
  reference image (`strength`), and by inpainting a reference under a mask,
  with the table's `dtype`, `offload` (`model`, `sequential` or `group`, on
  CUDA) and `vae_tiling`, and the host's `threads`. `wfpy models list`
  prints the `[models.*]` and `[hosts.*]` tables and the file of each, and
  `wfpy models pull <name>` downloads a model. What would otherwise
  surprise:
  - `pip install "wfpy[local]"` installs the engine, diffusers, transformers,
    accelerate, safetensors and Pillow, and no PyTorch: install the build
    for the GPU first. On Python 3.10 it installs the engine alone, since
    diffusers needs 3.11 or newer: the host then runs on an interpreter of
    Python 3.11 or newer, named in `[hosts.<name>] python`, which needs no
    wfpy. A host whose interpreter lacks a package fails the firing with
    `engine-missing`, naming the interpreter and the way out.
  - A model is loaded from the Hugging Face cache of the host's interpreter
    (its `HF_HOME`, which a host's `env` may set), and a download goes
    there. A run downloads no model unless one of three things allows it:
    `wfpy models pull <name>` beforehand, `wfpy run --allow-model-download`
    (`run(allow_model_download=True)`) for that run, or `download = true`
    in the model's table of the user's connectors file. A workspace's
    `.wfpy/connectors.toml` that sets `download = true` is refused when its
    table is read, since a project may not allow itself a download; one
    that sets `download = false` denies the project the download, over the
    user's `true`. The user's file counts only outside the project: one
    inside the folder that holds the workspace's `.wfpy` (a link to a file
    there included) is refused as the project's would be, and a relative
    `XDG_CONFIG_HOME` is ignored, as the XDG specification says. Where the
    home folder is itself the checkout and the project has no `.wfpy`, wfpy
    cannot tell the two apart. A model not in the cache fails the firing
    with `not-cached` and the three ways.
  - A download, `wfpy models pull` included, counts within the host's
    `load_timeout_s` (900 s by default). It runs in a process of the
    host's, which a cancel or a Ctrl-C kills; the files it completed stay,
    and the next download fetches the rest. Every 10 s it prints the
    megabytes of the model on disk; the hub's Xet downloader can hold a
    file in memory until the file is whole, so the figure can stay low and
    then jump, and the first line says so. A Ctrl-C during a run's load
    stops the run at once: a download is cancelled, and a load from the
    cache, which the library cannot stop, ends in the host, which keeps the
    model for a later firing when another run keeps the host, and ends with
    the host otherwise.
  - The partial file of a stopped download (a name that ends in
    `.incomplete`, which huggingface_hub never takes up again) is removed:
    by the host when it stops the download, and when the host ends by the
    end of its stdin or its parent gone (a wfpy killed outright included),
    within 3 s; and when the host is gone without ending the download (a
    host killed or crashed, one that had stopped the download to read its
    files included: on Linux the host's end continues it), by a process that
    the download starts within a second. When wfpy kills a host with its
    process group (a Ctrl-C while a download is being stopped, a host that
    does not stop within `cancel_grace_s`, one that does not exit within the
    10 s a close gives it, one that died), it stops the group first, reads
    the partial files its processes hold open, kills it, removes them, and
    waits for the killed processes to be gone, 2.5 s at most in all. The
    open files are read from
    `/proc` on Linux and from libproc on macOS; elsewhere none is read, and
    a download's partial file is left. Only a file in a Hugging Face cache
    that the host named for its download is removed, and only while its
    path names the file the process holds (the same device and inode): a
    link to a user's file is never followed. One can still be left when the
    download is killed in the moment after the hub has finished a file and
    before it renames it, and when a download blocked in the kernel for
    more than half a second (a slow or network file system) opens a file
    after its files were read. On macOS, which has no call by which the
    host's end could continue a download, a host killed outright between
    its stop of a download and its kill (a window of about a millisecond,
    up to half a second for a download in the kernel at the end of a file)
    leaves that download stopped and its memory held (and its partial file
    open, when the stop came while a file was still being written), unless
    wfpy ends the host's group.
  - A token on the machine (`HF_TOKEN`, the hub's login file) is not sent:
    the host passes `token=False` unless the model's table names a variable
    in `token_env`, whose value is the token then.
  - Only models whose every part has safetensors weights, and that bring
    no code of their own (a pipeline or a component class that diffusers
    and transformers do not define), are loaded; others are refused with
    `unsafe-model`, at the load and at a download. `wfpy models list
    --check` says of each model whether its host would load it: in the
    cache, in the cache and refused (with the reason), not in the cache, or
    not checked because its host cannot start or cannot run the engine; the
    exit status is then 1 when one would not load.
  - On CUDA, the memory budget is checked when a model loads, and only
    then: a load that does not fit is refused with `no-memory`, which gives
    the figures, and a generation is never refused for memory. Without
    `memory_mb`, the free memory of the device, and what the host's PyTorch
    holds unused, less `headroom_mb` (2048 by default), must hold the
    model's weights; with `memory_mb`, what is left of it once the loaded
    models' weights and their largest generations so far are counted. A
    generation larger than the model's earlier ones (a first one, or a
    larger size) can take the host past its budget, measured by the memory
    PyTorch in the host held at the generation's peak, its cache included:
    it still generates, its reply says so with the figures (`overBudget`),
    and the run prints one line naming the host, the setting, the file
    that set it, and by how much. The host then gives PyTorch's cache
    back, and the line says what it holds after that: a later generation
    is said only if its own peak goes past the budget. The load's figures
    are PyTorch's allocated memory, a generation's its reserved memory;
    nvidia-smi shows the CUDA context of the host's process on top (400
    to 612 MiB on a Volta GPU), and, beside the load's, PyTorch's cache.
    The figure of a generation that ran beside another on the same device
    is approximate, since the peak PyTorch reports is the process's.
  - A model whose pipeline raised an error during a generation (out of
    memory, any error once a step has run, any error but a `ValueError`
    before one) is released before the firing fails, and its next firing
    loads it again: such an error can leave the pipeline in a state the
    next call fails in, and its memory held. The message says so. A
    `ValueError` before the first step is the pipeline's check of its
    options: `bad-options`, and the model kept. A generation that waited
    for the model while another's error released it does not fail for that
    error: wfpy loads the model again and sends it again, two times at most
    for one generation, and the log says so. A cancel at the end of a step
    keeps the model. A size whose sides are not multiples of the pipeline's
    factor (8 for SDXL), and an image to image or inpainting whose
    `strength` times `steps` is below 1, which runs no step, are refused
    with `bad-options` before the call, naming the sizes or the least
    `steps` that work.
  - A reference image is read as it is shown: its EXIF orientation is
    applied, and a 16-bit greyscale image (Pillow's `I;16` modes, or mode
    `I` with values from 0 to 65535) is scaled from 0..65535 to 8 bits. An
    image of 32-bit integers beyond that range, or of floating-point values
    (mode `F`), is refused with `bad-input`: wfpy cannot know which of its
    values is white.
  - A PNG carries a `parameters` text chunk, in JSON: the model (its hub id
    and revision, or the path of its folder), the form, the prompt and the
    negative prompt, the seed, the steps, the port, the size, guidance,
    strength, sampler and extra arguments given, the instance, the firing
    and the attempt. A file that is shared carries them. A JPEG or a WebP
    carries none.
  - A negative prompt can take its text from an input port
    (`negative_prompt = "{in.Avoid}"`): an input it names is used, and a
    prompt that names some inputs must leave none that neither names. With
    a prompt that names no input, only the inputs the negative prompt does
    not name follow it. A class whose prompt names some inputs was refused
    as leaving the negative prompt's input unused. A class whose prompt
    names no input was accepted, and the inputs its negative prompt names
    were added to the prompt as well; they no longer are.
  - A negative prompt the pipeline did not use is said: at a guidance of 1
    or below, diffusers turns classifier-free guidance off and drops the
    negative prompt without a word. Read from the pipeline after the call
    (`do_classifier_free_guidance`), it is one of the reply's `notes`, and
    the run prints that line, which names the agent and the guidance, and
    what to do. Not a refusal.
  - `options["sampler"]` on `local`: one of ten samplers of wfpy's table
    (`euler`, `euler-a`, `heun`, `dpm++-2m` and `dpm++-2m-sde`, each also
    `-karras`, `unipc`, `ddim`, `lcm`), made from the model's own scheduler's
    configuration for one call; the model's own is back after it. One the
    model's scheduler does not list as compatible is refused with
    `bad-options` before any step, naming those it takes. A flow-matching
    model (its scheduler a flow-match class, or configured with
    `prediction_type = "flow_prediction"` or `use_flow_sigmas`, as Sana's
    is) takes none of them: on Sana, `dpm++-2m-karras` made a black picture.
  - An output of one colour, every pixel the same value, is not delivered:
    the firing fails with the new code `blank-output`, which names the
    likely causes (numbers that were not finite at the model's dtype, or a
    sampler or `extra` argument that does not suit the model) and what to
    do. The model is kept.
  - `options["extra"]` on `local`: arguments given to the pipeline's call as
    written (`guidance_rescale`, `clip_skip`). A name the call does not
    declare is refused with `bad-options` before any step; one wfpy sets
    itself, or a value that is not JSON, when the class is made.
- Generation agents, the third part: what the graph exports say of a
  generation agent, the rewrite of its `options`, and the sidecar's feature
  `agentTransports`.
  - The runtime's graph (`wfpy plan --format graph`) gives a generation
    agent's `meta.agent` its `transport`, the `kind` of what it makes
    (`image` or `video`), its `options`, the `timeoutMs` in force and
    `timeoutFrom` (`decorator` or `kind`), and in `expressions` the text of
    each field the file writes as a name, a call or another expression,
    which an edit would replace, read from the class the decorator was
    applied to. Its `definitionAnnotations` gain an `options` argument
    whose value is JSON. An agent on another transport is exported as
    before.
  - The sidecar's static export (`exportWorkflowGraph`) gives every agent
    node `metadata.agent`, read from the source without running it, and
    the document of a file that does not import (`plan --best-effort`)
    gives it as `meta.agent`: the runtime's keys and values where the
    source writes a value that can be read, and a field written as an
    expression only in `expressions`. Only a decorator bound to wfpy's
    `agent` is read (`from wfpy import agent as ag` included), on a class
    known to be the one a run has under its name; a decorator that is not
    wfpy's, a class defined under an `if` or inside the workflow function,
    bound again, or changed after it is made, and a decorator that a
    syntax error cuts, give `unread` with the reason. Both give the `agent`
    annotation, so that an editor draws an agent's card for a file that
    does not import: each argument as the runtime's annotation says it, or
    not at all. For a class the check makes it is the runtime's annotation
    of it; otherwise it holds only the arguments copied from one keyword
    (the prompt, the model, the transport and the options as JSON among
    them).
    `tests/test_static_plan.py` holds `meta.agent` and the annotation to
    the runtime's on every example.
  - The rewrite writes `options` as a Python literal that the decorator
    reads back to the same value. An edit gives JSON, or a Python literal
    of JSON values; a number JSON cannot carry (`NaN`, `Infinity`,
    `1e400`) and a value that is not JSON are refused, naming the place in
    the value. A dict display in the file is merged in place: an entry the
    edit does not change is kept as written, with its comments, and a
    number equal to the file's (`7` for `7.0`, as an editor written in
    JavaScript sends it) is the file's. Options the file computes (a name,
    a `dict(...)` call, a `**` spread, a value computed at import), and new
    options beside a `**` spread in the decorator's call, are refused with
    a message that says to edit them in the file. An integer is written
    exactly, a seed above 2**53 included.
  - Every edit of an `@agent` class (a field, the options, a port, a
    parameter) is checked by applying wfpy's decorator to a class made of
    what the source writes. An edit of the decorator's arguments is refused
    with the decorator's own message when the decorator took the class
    before and refuses it after. Any other edit (a port renamed, deleted,
    added, reordered or retyped, a parameter, another decorator, a new
    class) is written, and the reply says the decorator's message as a
    warning, since the repair may be the next edit. A subclass in the same
    file of a class the edit changed, by its name or a top-level alias of
    it, is checked with it, made with its base. A
    class it refused before as after is written, with the refusal as a
    warning, and so is one whose source does not say what the decorator
    would be given (a value given by a call, a base with a method, a port's
    type that is not read), with a warning that says why it is not checked:
    the decorator decides when the file is imported. An edit that writes
    what the running Python does not read (a later Python's syntax, an
    integer of more than 4,300 digits) is refused.
  - A port renamed on a generation agent takes its `roles` key and the
    `{in.Name}`/`{out.Name}` placeholders of the `prompt` and the
    `negative_prompt` with it, where the file writes them as literals; a
    port deleted takes its `roles` entry with it. Both do the same in the
    decorator of a subclass in the same file that has the port as its own
    by the method resolution order the file shows (`class Gen2(Gen)`,
    `Base = Gen` and `class Gen2(Base)`, `class Ports(Gen.Ports)`), and
    leave alone one whose `Ports` is another class's. A subclass that may
    have the port by a reading the rewrite does not make (a base the file
    does not define before the class, an alias under a condition, a
    `Ports` assigned), or one in a file the IDE names, refuses the edit
    where it names the port; a new name that a subclass has as a port is
    refused. A port is not renamed to a name a port below it reads
    (`Port`, `File`), nor added or retyped to a type that reads a port
    above it (`Port[File]` below a port named `File`).
  - The sidecar's feature `agentTransports` is not a flag. It gives, per
    transport, whether it is a generation transport and whether it is
    available or reserved (`http-media`, with the decorator's refusal);
    for `local`, the field it requires (`model`), every field of an agent
    as used, forced, ignored (a run does not act on it) or refused, the
    spellings of a refused field's default that are taken, the values of a
    field it takes that are refused, what the prompt is with a template and
    without one, the extensions, the default limit and the status of each
    kind (video is `notBuilt`: no engine of this version makes one from a
    model), and the option schema (type, kinds, bounds, notes, the names
    `sampler` takes and the arguments `extra` may not set); and every name
    `transport=` takes. Whether a model's engine is installed is not in it:
    that is the host's to say.
- Generation agents, LoRA adapters: `options={"loras": {"<name>": <weight>}}`
  on `local`, for an image.
  - A name is a `[loras.<name>]` table of the connectors files (`model`, a
    hub id or a folder; `revision`; `weight_name`, a `.safetensors` file of
    it by a relative path; `download`; `token_env`), read as the
    `[models.*]` tables are: `download = true` counts in the user's file
    only, and only outside the project. Without a table, a folder or a
    `.safetensors` file on the machine, or a hub id, as `model=` takes them;
    any other name is refused at the firing, with the tables there are.
    Each weight is a number from -4 to 4, checked when the class is made.
  - The engine loads a LoRA into a loaded model once, at the first call that
    names it, and keeps it: safetensors only, from the cache or the folder,
    no code. A call turns its LoRAs on at their weights, under the model's
    lock, and turns them off after it, also when it is cancelled, refused
    or raises: two agents on one model never load it again and never see
    each other's LoRAs, also across text to image and image to image, which
    share the model's modules. A LoRA's memory counts in the host's budget
    and goes with its model. A LoRA's file is downloaded with the
    permission a model has (`--allow-model-download` included), at the
    firing or by `wfpy models pull` (a
    `[loras.*]` name, or `--lora`), into the cache of the host of the
    model; `wfpy models list` shows the tables, and with `--check` whether
    each file is there.
  - A LoRA is used whole or not at all. One diffusers refuses (matrices of
    other sides, or no layer of the model), loads into no part of the model
    (a LoRA of another kind of model), or loads in part (a LoRA of another
    model of the family, some of whose layers the model lacks) fails the
    firing with the new code `lora-mismatch`, naming both, with the counts
    of a partial load; what was loaded is taken out and the model is kept,
    without it.
  - One file under two names of one agent's `loras` is refused with
    `bad-options` before any load: it would be one adapter, given the last
    weight twice. Two agents that name one file share its adapter.
  - A LoRA's first load is its own time, said on its own line before the
    picture's, and left out of the call's time.
  - A host without `peft` says so only to an agent that names a LoRA. The
    `local` extra gains `peft>=0.22`.
  - `lcm` is taken by a model whose scheduler is one of diffusers' discrete
    schedulers (it lists `EulerDiscreteScheduler` as compatible), as an LCM
    LoRA needs; it was refused there. A flow-matching model still takes no
    sampler.
  - A PNG's `parameters` give the LoRAs and their weights; the option
    schema of `agentTransports` describes `loras` (a `table` whose `keys`
    are LoRA names and whose `valueType` is a number with the weight's
    bounds), and an edit with a bad `loras` is refused by the decorator's
    check.
- Generation agents on an image server: `transport="http-media"` asks a
  server that keeps its own model for an image (docs/proposals/
  generation-agents.md, The HTTP media transport). It is a generation agent
  as `local` is: the same template, seeds, output files, validator attempts,
  journal, resume and replay; only where the image is made differs. Images
  only in this part: a video output is refused when the class is made. It
  needs `httpx` from the `agent` extra, imported by the firing only, so the
  class is made, planned and exported without it; a firing without it names
  the extra. The extra now holds `httpx` below 1 (`httpx>=0.27,<1`): the
  1.0 pre-releases remove the transport classes the client builds on.
  An image input's staging line says that the file is read and sent to the
  server.
  - The server is a `[models.<name>]` table with `engine = "http"`
    (`model`, `endpoint`, `api`, `api_key_env`, and no other key), or
    `model="openai/<model>"` on OpenAI's own endpoint, or the model's name
    with `endpoint=`. Its dialect, `api`, is one of `openai` (the default),
    `localai`, `vllm-omni`, `sd-server` and `sglang`, each read from its
    server's documentation and source on 2026-12-22, none run against its
    server. A text-only agent is a generations request, an agent with an
    image input of the role `reference` an edit, with a `mask` where the
    dialect takes one; a dialect that takes a seed gets one request per
    output port, each with its seed, and OpenAI, which takes none, one
    request with `n`. An option the dialect does not take (`steps` or `seed`
    on OpenAI) is refused, when the class is made if `options["api"]` names
    the dialect, else at the firing, before any request. New options:
    `quality`, `background`, `moderation`, `output_compression`, `api`;
    `extra` is sent at the top level of the request, without the fields the
    transport writes.
  - The key is read from the variable the table's `api_key_env` names, or
    from `OPENAI_API_KEY` for OpenAI's own endpoint only, and sent as
    `Authorization: Bearer` to the endpoint's origin only: never on a
    redirect (none is followed), never to a URL of the reply on another
    origin, and never written to a log line, an error, the debug meta, the
    run's files or an exported graph, whatever a server echoes, the lines
    that say a request is sent again included. The variable and the endpoint
    are both the user's connectors file's to give, in the same table: where
    the workspace's file names another variable, or it or the agent's
    `endpoint=` gives another endpoint, no key is sent and no request is
    made, and the firing says which lines the user adds; `wfpy models list
    --check` says it too of the tables (`--check` does not read an agent's
    `endpoint=`). `OPENAI_API_KEY` for OpenAI's own endpoint needs no such
    line. A reply URL's user name and password are left
    out of every message and record, and httpx's and httpcore's own log
    records of the transport's requests, which give a URL whole, are
    dropped.
  - A reply's image, `b64_json` or `url`, is checked by its first bytes
    against the port's extension and written as the server gave it, never
    converted. A URL is `http`, `https`, `data:` or relative to the
    endpoint, fetched once within the request's `timeout_ms`, at most 128
    MiB; a public endpoint's URL to an address that is not the
    internet's global unicast (this machine, a private, shared, reserved or
    documentation network, multicast, or an IPv6 form that holds such an
    IPv4 address) is not fetched.
  - A request is tried again only when it did not reach the server (a
    connect error) or the server refused it before any work (429 that is no
    billing or quota limit, 503), three attempts at most, after the
    server's `Retry-After` (at most 60 s) or 2 and 4 s. A read timeout, a
    broken connection, 500, 502 and 504 end the firing, since the server
    may have made, and billed, the image; so do 400, 401, 403 and 404, and
    a moderation refusal quotes its details. A certificate that cannot be
    verified ends the firing at once, with what failed. `timeout_ms`
    bounds each request and the fetch of its images, not the firing: each
    request of a firing (one per output port where the dialect takes a
    seed) takes at most three times `timeout_ms` and two waits of at most
    60 s. A Ctrl-C closes the connection at once; a server may still finish,
    and bill, a cancelled request.
  - The finish line counts the firing's requests and gives the server's
    usage on a line of its own; the debug meta gives the endpoint, the
    dialect, the key's variable, the requests, the usage (`serverUsage`)
    and any revised prompt. `agentTransports` gives `http-media` as
    available, with `provider` and `endpoint` used, `api`'s values, and
    `dialects`, the options each dialect's routes do not take; the
    sidecar's merge refuses what the decorator refuses. `wfpy models list`
    shows a server's table with its endpoint and its key's variable;
    `--check` asks the server's `/models` list, which costs nothing; `pull`
    of such a table is refused.
- Generation agents, local video: an agent whose output ports are `.mp4` or
  `.gif` makes a video on `transport="local"`, through the pipeline class
  its model's `model_index.json` names (checked on `zai-org/CogVideoX-2b`).
  Text to video, and image to video from a `reference` input where the
  pipeline takes an image (tested on stand-ins only). `frames` and `fps` go
  to the arguments the pipeline's call takes; a frame count the model does
  not make is said beside the count written. Without `fps`, a video plays
  at the rate its family's diffusers example uses, or at 8, which the run
  says is wfpy's default. Each output port is a call of its own, with its
  own seed. The VAE tiles a video's frames unless
  `options={"vae_tiling": False}`; the model table's `vae_tiling = false`
  has no effect on a video agent. An out-of-memory error names
  what makes a video fit: `vae_tiling` where it is off, fewer frames, a
  smaller size, an offload or a smaller `dtype`. A `sampler` or a LoRA on a video agent is
  refused. A new extra, `wfpy[video]` (`imageio`, `imageio-ffmpeg`), writes
  `.mp4`; without it the host says so before the first step. The `local`
  extra gains `sentencepiece` and `protobuf`, which CogVideoX's tokenizer
  needs; a host without them says so before the load.
- Generation agents, more than one local model on a host
  (docs/proposals/generation-agents.md, Residency).
  - A run tells each model host the models it can ask for (its `local` agents,
    in nested workflows too) before the host's first load, with a new request,
    `estimate`. The host answers without loading anything: each model's weights
    as the load's check estimates them, from its files, its largest generation
    and its load's time once it has run, the room, and whether they fit
    together. The run prints it in two lines, once per host; a host with one
    model of the run is not asked, and nothing is said. A model not in the
    cache is said as such, and one with an offload as counting no weights on
    the device.
  - `residency`, a key of a `[hosts.*]` table (the default for its models)
    and of a `[models.*]` table (which wins): `auto` (the default) releases
    idle models, the least recently used first, when a load does not fit,
    and waits for a model in use, a load and a release under way (the
    `waiting` event, `for` `room`, with `holders` saying what each holds,
    under `wait_timeout_s`); `firing` releases a model once its generation ends
    and no other waits for it; `run` keeps it until the run ends, and a load
    that does not fit is refused, as before. A value other than these three
    is refused, naming the file and the table.
  - A model released for room keeps its figures: its next load makes room
    for its largest generation, which refuses no load into a host where
    nothing else takes room (beside a model whose weights are on the device
    and that stays, it is counted; an offloaded model takes none), and
    the run says that it was loaded again, why it had been released, and the
    time. At the run's end, one line for each host a model was loaded again
    on gives the number of loads again, their time, and what can be set
    instead. A LoRA is loaded into it again at its next call that names it.
  - A generation's figure is its model's own, in the model's own process
    (below), whatever ran beside it. A model with an offload is not
    measured, and is never released for room. On a Mac, a release gives PyTorch's MPS cache back
    (`torch.mps.empty_cache`).
  - An agent's `options["residency"]` is refused with a message that points
    at the tables.
  - Between a firing's load and its generation the model is kept for that
    firing (`firing` in both requests, 30 s at most), and a load that waits
    for room is served in turn: two models that do not fit together, fired
    in parallel, take turns, and none waits for ever. A load that would fit
    waits behind the first load that waits for room (first come, first
    served). A load's `load_timeout_s` counts its own loading only: each of
    its waits for room, one load can have two, is bounded by
    `wait_timeout_s`.

- Generation agents, each local model in a process of its own
  (docs/proposals/generation-agents.md, Each model in a process of its
  own). The model host is now a supervisor that imports no engine, and each
  model key runs in a process the host starts with the host's interpreter
  (`_model_host.py --worker`), in the host's process group.
  - Two models load at the same time, and a generation runs while another
    model loads. In one process, diffusers' and torch's state for the whole
    process made two builds at once fail ("Cannot copy out of meta tensor")
    and made Vega's LCM pictures grey while SDXL loaded beside it.
  - A model's process that dies (an out-of-memory error that kills it, a
    driver fault, a signal) fails its own generation, with its pid and how
    it ended; the host and its other models go on, and a generation that
    waited for the model loads it again. A load cancelled inside the
    library's build (a timeout, a Ctrl-C), a generation that does not stop
    at its cancel, and a pipeline that raised end that model's process, not
    the host: a load past `load_timeout_s` now says "the model's process was
    stopped, and the host kept", and a pipeline that raised "its process was
    ended, and all it held of the device with it".
  - A release drops the model inside its process, which stays, empty and
    warm, for the model's next load; a load that needs room ends empty
    processes first, the least recently used first, and only then releases
    idle models. The run says it in one line: "ended the process of <model>,
    which held no model, to make room for <model> (<N> MB of the device: its
    CUDA context and what PyTorch kept in it; idle <S> s)".
  - The room counts each process's CUDA context (measured by NVML after a
    first operation on the device; 366 MB on a GV100), and has each process
    give PyTorch's cache back when a load first reads its room, when the
    pool changes while it waits, and before it is let go. A load refused
    for the contexts says their figures apart from the weights.
  - The host watches a model's process while it works for it: a process
    that dies while its load waits for room, or in its download, has its
    load answered at once (nothing released for it, the download ended
    with its partial files), and one that dies just after its load never
    enters the pool. No call from the host to a process waits without a
    bound: a release or an estimate that gets no answer within its bound
    (`WORKER_RELEASE_S` 10 s, `WORKER_START_S` 300 s) kills the process,
    as one that died, naming the bound; a look at a loaded model's LoRAs
    past `WORKER_LOOK_S` (10 s) fails the load that asked and leaves the
    process, whose model may be generating; a process that does not say what it holds of the device within
    5 s is left out of the room's reading, once, and the load's reply
    (`leftOut`) and the run say so.
  - New fields: in a load's reply `pid`, `startMs`, `contextMb`,
    `contextFrom`, `endedEmpty` and `leftOut`; in a release's reply `memoryNow` ("PyTorch
    in the model's process holds <N> MB of <device> now", which a
    `releasedAfter` and a `madeRoom` say too); in an estimate's reply
    `contextMb`; in `overBudget`, `othersMb`; in `hello`, `cancelGraceS`. The
    estimate's and a generation's `overlapped` are gone.
  - What it costs and saves, on a GV100 (the proposal has the table): each
    model's process starts in 4.6 to 5.1 s and takes about 700 MiB of RAM
    and a CUDA context of 366 MiB. A firing of `residency = "firing"` after
    the first takes 4.2 to 4.4 s, as before (the model loads again in its
    warm process). The run's estimate of four models takes 14.6 s where one
    process took 7.1 s, and keeps their four processes (3,274 MiB of RAM in all)
    for their first loads, which then cost what a load again costs. SDXL
    and Sana fired together passed 20 runs of 20 in 31 s each, where with
    every model in one process 12 of 20 failed and the others took 37 s. `wfpy models list --check`
    takes the same time. With `memory_mb`, each process's context counts
    against it: SDXL and Sana need 15,990 MB together, where they needed
    15,258.
  - On a Mac (`mps`) the host counts what each model's process holds, as on
    CUDA, where it counted only the weights: the Metal driver's allocation
    for the process (`torch.mps.driver_allocated_memory`, PyTorch's cache
    in it), and the tensors' (`current_allocated_memory`). A generation is
    measured (PyTorch keeps no peak on `mps`: the driver's figure is read at
    each step's end and at the generation's end), its figure counted in a
    load's room under `memory_mb`, and one past `memory_mb` said, as on
    CUDA. Each picture or video gives PyTorch's cache back after it: the
    Mac's round 6 saw an idle process of Vega hold about 12 GB
    (`footprint`) against 3,141 MB of weights. An empty process is counted
    by what the driver holds for it, and ended for room as on CUDA. A Mac's
    process answers the host's `device` request with no figure, and gives
    no cache back for it. Tested on the stand-ins, whose MPS allocator now
    gives its cached blocks back past a low watermark, as PyTorch's
    describes its own; the Mac's figures and the time of the next picture
    are its round 7's.
  - Under `memory_mb`, a model's process gives PyTorch's cache back after
    every generation, within the budget too: the budget counts an idle
    model as its weights and its context, and with a process for each model
    each kept the cache of its last generation. Three models of Vega at
    1024 by 1024 under `memory_mb = 20000` passed 29 GB of a GV100 (about
    6 GB of cache each). Without `memory_mb` the cache stays for the
    model's next generation, and a generation is given its room as a load
    is: before a model generates on CUDA, the idle processes of the other
    models that kept their last generation's cache give it back, through
    the room's own reading and its bound (a process that does not answer is
    left out, and the generation goes on); the generating process keeps its
    own, and a busy one is not asked. Before, the room counted each model as
    its weights and its largest generation once and saw no idle cache: three
    models that fit a card each generated, and the next generation ran out
    of memory, its process killed. On a GV100, Vega at 1024 by 1024, four
    pictures of one model in a row beside a second took 2,531 ms against
    2,536 before; four alternating between the two 2,568 against 2,510
    (about 58 ms a switch); the card held at most 15,770 MiB against 21,426.
  - The room's reading has each model's process give its cache back and
    read the device's free memory in turn, and takes the last reading,
    made once every process asked before it had given its cache back: the
    lowest, which it took before, counted a later process's cache as used
    (896 MB read free on the stand-ins where 1,396 were) and released a
    model for nothing.
  - A run refuses, before anything fires, a `local` agent whose model is
    no table that defines one, no folder and no hub id (a name written
    wrong, or one that only a grant names), in any workflow it holds,
    nested ones and agents no token reaches included: `wfpy run` prints
    one line for each such agent, named by its instance path
    (`nested/paint`), with the name and the connectors files read
    (`connectors.Refusal`, a `SettingRefused`, said by the one rule of
    `told_to_the_person`), and makes nothing: no run folder, no record, no
    line in `run-log.jsonl`, the same for a library caller. Before, the
    agent's firing failed, after other agents had fired, with a traceback.
  - What says a table that only grants says what was asked: `wfpy models
    pull --lora` names itself, not `options['loras']`; a table of
    `download = false` alone "turns download off" (its JSON row has `off`),
    it grants nothing; a run of `transport="http-media"` that names a
    user's table of `endpoint` and `api_key_env` alone is told that the
    table only grants, beside how to name a server, in one line: what
    `resolve_server` refuses (no server, an endpoint, an api, a key) is a
    `SettingRefused`, which the firing's error keeps, so `wfpy run` prints
    it as `Error: <it>` and no traceback. A `[loras."org/style"]`
    of `download = true` alone stays the LoRA its hub id names.
  - A load that waits for room is said in the run's event stream
    (`agent.generation.waiting`), as a generation's wait already was: an
    observer saw a firing that started and then nothing while it waited.
    The fake engine's `exit_at_step` (its model's own process exits, the
    host lives on) is a key of its table, as `crash_at_step` is.
  - A load's `loadMs`, and its line's time, leave out the download of its
    files, which the download's own line says: a firing on the Mac that
    downloaded for 7.0 s said "loaded tiny in 8.5 s".
  - wfpy hands the library the same seed and request; whether they give
    the same bytes is PyTorch's, the pipeline's and the card's, and the
    documents now say so instead of promising it. The differences measured
    before (two processes of one seed, a model loaded again, the first call
    after a LoRA's load, two models resident; SDXL gave five files of six
    through the host) came from one of this machine's cards, a card with
    a memory fault, which runs with ECC off and has 128 bytes that read
    zero: two places of 64 bytes, each
    scattered over about 17 KB in two byte lanes (offsets ending in 3 and b)
    that repeat. Each load of SDXL put 64 zeros into one of its UNet's
    tensors. With those places held back, SDXL gave one file in three hosts
    and in every call, and Vega with VegaRT one file in every host and call;
    on the other card, a Quadro GV100 with ECC off whose memory probe is
    clean, with nothing held back, one file of six, the same. That is one
    machine and stack (GV100, CUDA 12.6, PyTorch 2.14.1, diffusers 0.43);
    `mps`, the CPU, other pipelines, offload, video and other drivers were
    not measured. `engines/diffusers/tests/manual/check_real_model.py
    --only seed` makes one seed three times in three hosts and three times in
    one host, and
    compares the files. Nothing in wfpy changes for it; the setting asked
    for (PyTorch's deterministic algorithms) did not make the files equal
    on that card.
  - A table of grants and limits alone is no model: a `[models.*]` table
    defines one by `model`, by `engine = "fake"` or `"http"`, or by a name
    that is a hub id (`connectors.TABLE_KEYS` says which keys grant, which
    limit and which define). The Mac's user file of `[models.vega]` and
    `[models.vega32]`, each with `download = true` alone, made `vega32` a
    model whose repository was its name: `wfpy models list --check` listed
    it as not in the cache and exited 1, and a pull or a run would have
    asked the hub for a repository `vega32`. Now such a table joins a
    project's table of its name, and with none it is read by no run and said
    by `wfpy models list` in one line (`grants` with `--json`). A model name
    of no table, folder or hub id is refused before any host is asked of
    it, as a LoRA's was. `[loras.*]` tables are read the same way; a
    `[hosts.*]` table of limits alone for a host no model runs on is no
    host; a user's `[models.*]` table with only `api_key_env` or `endpoint`
    no longer fails every run that reads the tables; and a
    `[connectors.*]` table of `stuck_timeout_ms` or `stuck_retries` alone,
    for a connector no file declares, no longer fails every ACP run: it is
    said by `wfpy connectors`, and a later file's table of that name takes
    its limits.
- **An editor can write and change the `if` and the `for` of a workflow's body.**
  The sidecar takes `createScope` (a new `if` or `for`, empty) and `updateScope` (the
  condition, or what a `for` goes over), and `createNode` and `moveNode` put a node in
  the part that `scope` names. A condition is a Python expression of the workflow's
  arguments: a port in one is refused, as is a name nothing gives a value. A new block
  goes below those that are there, whose ids stay, and the reply to one made inside
  another says the new ids (`renamedScopes`). A name that only the other arms of
  an `if` have is free in this one, and `listInstanceNames` has the names of every
  block. `connect` refuses a second connection into a port wherever every run with the
  new line has both, in an arm too. Where only some runs have both, it writes the line
  and says which runs are refused. A node moved into such a place is moved with the
  run's words as a warning. A connection written with a name
  (`connect(previous, stage.In)`) is not deleted, with its line. The feature
  `blockFrames` says to an editor that it can ask for all this.
- **An editor can add an `elif` or an `else` to an `if`, and delete one.** Each frame of
  the drawing says what can be done to it (`edits`), and the sidecar's `editScope`
  does it. A part is deleted with all that is in it, and the connections to its nodes
  with them. Where a line below then finds no node in some runs, the reply says the
  line.
- **A drawing says which text of each file it shows**, and an edit made on it is
  refused where the file has changed since. The graph of `wfpy plan --format graph`
  and of the sidecar has the words in `meta.sourceRevisions`, and an edit gives its
  file's back as `expectedRevision`. Without it, an edit sent just after the file was
  changed by hand could go to another block, since a block's id is its number. The
  refusal says what to do: `The file has changed since this diagram was drawn. Wait
  for the new drawing, then try again.` All of a drawing is of that one text of each
  file, also where a file is saved while it is drawn: a node that had just been moved
  into an `else` could be drawn there and at its old place.
- **An edit can say which node it means.** Two arms of an `if` may each make a node of
  one name, and a `for` makes several by one line. `deleteNode`, `renameNode`,
  `updateNodeParameter` and `moveNode` take the node's `nodeId`, `nodeScope` and
  `nodeSource` from the drawing and edit the line that made it. An edit of one node of a
  loop changes the line that made them all, and the reply says so. Every other op takes
  the three fields too. Where the line is not in the part that the request names, or that
  part no longer makes the node, the edit is refused and no other node of the name is
  changed. A node that a helper makes is edited at the body's own line of it.
- **The drawing shows the `if` and the `for` of a workflow's body as frames.**
  `wfpy plan --format graph` gives each block as an entry of `subgraphs`, whose
  title is the line as the file writes it (`if fast and limit > 3`). An `if` has
  one frame in it for each arm, and a `for` holds the nodes of all its turns,
  with what it was given beside the title (`n = 3`). An arm that was not built
  says so, and why where wfpy knows it: `not built: the condition is true`. The
  names and the ids of the nodes do not change, and a run that stopped is
  resumed as before. The fields are in docs/sidecar.md.
- **A file that does not run is drawn with its `if`s and `for`s.** The sidecar's
  drawing, and the plan of a file that does not import (`--best-effort`), showed
  nothing of what an `if` or a `for` makes, and said so in a warning. They now read
  both: every arm of an `if` with its nodes and connections, and the body of a `for`
  once, in the same frames as a run's. A name that two arms bind (`model`) is a node
  in each, and a `connect()` below the `if` is drawn to both. A `while`, a `try` and
  a `match` are not read, as before, and the drawing says so.
- **`wfpy plan FILE --format graph --unbuilt`** also gives the nodes and the
  connections of each part that was not built, as the file writes them, so that an
  editor can show the other side of an `if` and the body of a `for` that made no
  turn. Each says `inactive`. Without the option the document is as it was.
- A node that a helper function makes says the line of the workflow's body that calls
  the helper as its `location` in these two drawings too, as in a run's. The line in
  the helper is in a field beside it, `madeAt`, in the sidecar's drawing, and in
  `meta.source` in the plan.

### Changed
- **The nodes that a loop makes are numbered in the order they are made.** A
  statement in a `for` or a `while` of a workflow's body makes a node each time it
  runs, and these nodes have the name it binds: `stage = Stage()`, run three times,
  makes `stage`, `stage_1` and `stage_2`. Before, the last one was `stage`, and the
  others had the name of their class with a number. A name that another node of the
  workflow has is passed over. A statement that makes one node names it as before,
  and so does one that binds no single name (`stages.append(Stage())`). A nested
  workflow made in a loop has these names too, and they are in the paths of its
  nodes (`child_1/step`). A stopped or failed run of such a workflow that an earlier
  wfpy made is not resumed: the resume says that another wfpy made it, and to run
  the workflow again from its start.
- **A workflow under a decorator of your own is drawn as its function writes it.**
  Where `@workflow` stands above a decorator that uses `functools.wraps`, a node had
  the name of its class, and its line in a run's drawing was the one where the
  decorator calls the function, so that an editor could not change it. It now has the
  name that the function gives it, and its line there. As above, a stopped or failed
  run of such a workflow that an earlier wfpy made is not resumed.
- **The sidecar draws a workflow of many nodes in less time.** It read the
  workflow's file again for each node, and the file the node's task is imported from:
  100 nodes whose tasks are in a file of 1,200 lines took 27 s, and take 1 s.
- **A run's trace and its live file cost less.** Both were made anew from the
  whole graph at every firing. For a chain of 100 nodes and 100 values, a run took
  65 s and 890 MB of memory, and takes 30 s and 62 MB.
  - `run.wf-queues.json` says what it said: every queue at every step. The run now
    keeps of a step only the queues that changed, and makes the file from that as
    it writes it, a step a line. The file is about a third smaller, since a step is
    no longer indented. Its size still grows with the number of queues times the
    number of steps.
  - `run.wf-viewer.live.json` is written by a thread of its own, where something
    changed, four times a second at most, and once more as the run ends. No node
    waits for it, which on a slow disk was most of a run's time. A firing that
    begins and ends between two writes is not in its `active`: a reader that looks
    every 400 ms seldom saw one before either. The values it sent are on their
    edges at the next write.
- **A node that breaks a rule of the model stops the run.** Each of these ran
  with a wrong result, and with one line, one warning or no word; each is now an
  error that says what is wrong, the line, and what to write. `wfpy run` prints
  it as `Error: ...` with exit 1, and `run()` raises it, a `TypeError`. The run's
  record and the firing's `agent.message.end` have the place whole in
  `location` (`file`, `line`). What the class alone tells is refused before
  anything runs, and the sidecar's graph and `wfpy plan --best-effort` say the
  same words on the node as an error (codes `node_rule` and `action_key`), or as
  a warning where a run may not make the node. A firing that fails gives its
  tokens back and sends nothing, and a resume fires it again. What it wrote in
  the fields of its node before it failed stays, as when an action raises. A
  run of an earlier wfpy that left a port without a value can be resumed, and
  the resume says which node and port: the value is not there, and
  `--at-step=0` runs the whole again.
  - An action sends a value on every port of its `produces`, at every firing. A
    dict without one of the ports, or a tuple of another length, fails the
    firing: the node waiting for that value waited for ever. For a source that has
    no more to send, give the action a guard (`@guard(lambda self: self.sent <
    self.n)`), or use `@source`. For an outcome with two exits, write an action
    for each, with a guard, as `examples/12_repair_loop.py` and
    `17_writer_critic.py` now do. So must a node of a loop whose one action has
    the ports of a round and the last one in its `produces`, and returns the one
    or the other: where only its own work says which, let that action keep the
    outcome in a field and send nothing, and send it from two more.
  - `None` is a value, and never says that nothing is sent. An action that returns
    `None` for a port sends a token whose value is `None`, which fires the node
    that waits for it, where the port's type takes one (`Port[str | None]`,
    `Port[object]`, `Port[Any]`). It sent nothing. A port of any other type
    refuses `None`, and the error says what to declare if `None` is meant. An
    action that comes to its end returned `None` too, so one whose code returns
    nothing at all, for a port that takes no `None`, is refused before the run. A
    source that ended by returning `None` does not end by it now, and on a port
    that takes `None` sends one at every firing: give it a guard that turns
    `False` after its last value (`@guard(lambda self: self.sent < self.n)`). One
    `None` returned for several ports goes to each, as any one value does. On a
    workflow's output of files a `None` stays `None` in the run's outputs, where
    a file named `None` was looked for.
  - An action that reads no port has a guard, or a schedule that leaves the state
    it fires in. With neither it would fire for ever, and is refused before the
    run. One that sets a field and returns nothing fired once if its class had an
    output port, and for ever if it had none. A source that is to go on until
    Ctrl-C needs a guard now, `@guard(lambda self: True)`. So does one that ends
    by what it calls, `next(self.items)` or a helper that raises: only a `raise`,
    an `assert` or an `exit` in the action's own code is seen.
  - An action returns no value that it has no port for: one with no `produces=`
    that returns a value, a method named `action` with no return type, a dict with
    a key that is none of the ports it sends on. With no `produces=` the value went
    out on every output port.
  - A value is of the type its port declares: text on a `Port[int]`, or 42 on a
    `Port[File]`, fails the firing. An `int` may go on a `Port[float]`, and a
    `bool` is no number. The items of a list are not looked at. A type wfpy
    cannot read is not checked, nor one in quotes (`Port["str"]`) in a class made
    inside a function, which may bind the name itself, nor a Python value given
    to `run(inputs=...)`.
  - An agent's reply is held to the types too. The model is told what did not
    fit and asked again, twice at most, as for a reply that does not parse, and
    then the firing fails; a wrong value in `mock_outputs` fails it at once. The
    prompt now tells the model the type of a port that takes no text (`Score
    (type: int)`), and a reply is read by it: `42` and `"42"` are a number, a
    list in a code fence is a list, and an object given for a `File(ext=".json")`
    is the file, one like `{"a": 1}` too.
  - An agent's output port of a class of your own (`Port[Article]`) is refused
    before the run, since no reply can be one: declare `dict`, and build the
    `Article` in a task.
  - A guard answers `True` or `False`. Any other answer (`None`, a list, a text)
    fails the run; it was read as Python's `if` reads it.
  - A guard that raises fails the run with that error and its traceback. It
    counted as false, so a mistake in a guard gave a run that ended with nothing.
  - A guard changes nothing: one that gives a field of its node another value
    fails the run. A change inside a list or a dict is not caught.
  - An action writes no parameter (`self.k = 3`): a parameter keeps the value the
    node is made with. One written from the workflow's body is not caught.
  - `consumes` and `produces` name ports of the node's class, on their own side.
    A key that names none was a warning.
  - A count in `consumes` is a whole number from 1, and one in `produces` is 1.
  - A schedule's `initial` is a state that a transition starts from.
  - A `@viewer` has no output port.
  - A `@task` with ports has an action. The sidecar's `createTaskType` writes one
    that hands on what it is given.
  - Two things are as they were: a `@tool`'s output port is given the path of
    the file the command wrote, whatever its type says (`Port[int]`); and a key of
    `mock_outputs` that names no port is not refused on an agent with one output
    port.
  - An agent fills every output port at each firing, one that nothing reads
    too. A reply that leaves a port out, or gives `null` to a port whose type
    takes no `None`, is sent back to the model, twice at most, and then the
    firing fails, naming the agent and the port: `Error: r.Note has no value in
    the agent's reply.` An agent left a port without a value by a `null`, and a
    `File` port by an empty text, which the prompt told the model to send. Now a
    `null` is a token, sent like any value, on a port that takes `None`
    (`Port[int | None]`, `Port[Any]`, `Port[object]`, a port of no type), the
    prompt says `null allowed` beside such a port, and an empty text is an empty
    file. The prompt says to give every port a value. A `None` in
    `mock_outputs` is sent where the port takes it and fails the firing where
    it does not. A generation agent (`local`, `http-media`) gave a file for
    every port already, and still does. A reply that names no port, or names
    one the agent has not, fails the same way. An agent of one port that takes
    a text still takes a plain reply whole, but never the wrapper
    `{"outputs": {}}` as its text, nor one that names its port beside one it has
    not, and a bare `null` is `None` there. An empty text of an agent of
    several ports is never replaced by another file of the run's folder, and
    for such an agent the `opencode-cli` transport does not ask again for a
    file a reply left empty. An agent of one port is as it was in both: a
    source file of the run's folder may stand for a reply that is no code, and
    `opencode-cli` asks again for an empty file.
  - An `@agent` class with an `@action`, a `@guard`, a method named `action`, a
    `Schedule` or a `Priority`, its own or a base's, is refused where the class
    is made, since an agent's firing is its model's reply and runs none of them;
    an action put on the class after it is made is refused as its node joins a
    workflow. Put that work in a `@task` before or after the agent. The sidecar's graph
    and `wfpy plan --best-effort` say the same words on the node, and an edit
    of such a class says them as the check of its decorator (`agent_refused`,
    exception `NodeRuleBroken`).
- **A value that cannot be copied stops the run where it is sent on a port**: a
  generator, an open file, a lock, a socket, a database connection, or an
  object that holds one. Each node has its own copy of a token now (see Fixed),
  and these have none. Before, one object went to every consumer: of two nodes
  that read one generator, each got a part of it, and nothing said so. The
  error names the node, the port and what to send instead: `Error: A generator
  cannot go on a port (reader.Lines): wfpy gives each node its own copy of a
  token, and this has none. Send a list of its items.` The firing that sent it
  does not happen, so a resume fires it again, with your correction. An input
  given to `run()` is refused the same way, before the run starts. A port that
  nothing reads takes any value, as before.
  - A picture that Pillow opened from a file of several frames or sizes (an
    animated GIF, an icon) is refused too, since it reads each from its
    file: send its path, a `File`. Any other is copied whole, with a PNG's
    `text` or a TIFF's tags.
- A token is a copy of what was sent, and no longer the same object: a node that
  finds the end of a stream by `value is DONE` finds it where `DONE` is `None`,
  an enum member or a bare `object()`, and not where it is an instance of your
  own class. `value == DONE` does not find one either, unless its class has an
  `__eq__`, as a dataclass has. A class copies itself by `__deepcopy__`, and one that returns
  `self` there is not copied. A large list, array or picture costs the time and
  the memory of a copy as it is sent and of one for each task that reads it;
  text, `bytes`, numbers, dates and a `File` cost nothing.
- A value that waits on a guard is copied for the guard only if the guard's code
  reads it, or may. `lambda self, image: len(self._pictures) < self._count` never
  looks at `image`: it is given the value itself, so a large picture that waits
  its turn there costs no copy each time another node fires. Two ways to the
  value do not show in a guard's code, and a change made by one is read by the
  action and the other nodes: a function the guard calls that looks into the
  guard's variables (`sys._getframe`), and `locals`, `eval` or the like under
  another name, reached through an object, a module, a dict, a list or a
  `partial`, or set during the run.
- **A port used as a value in a workflow's body is refused before the run**:
  `p.Out is a port, not the value it sends. See line 12 of flow.py.`, with what
  to write. `p.Out == "PASS"` compared the port, so it was false for every
  value `p` sent, and `not p.Out`, `p.Out and q.Out` and `if p.Out:` were
  constants too, without a word. A port in `==`, `!=`, `<`, `<=`, `>`, `>=` or
  `in`, one that is tested (`not`, `and`, `or`, `bool()`, `if`, `while`,
  `assert`) and one that is computed with are errors. So is one that a `for` goes
  over (`for x in p.Out:`) or that is taken apart (`a, b = p.Out`, `p.Out[0]`), which
  stopped the run with an error of Python's that named no port. The drawings show the same
  words (code `port_not_a_value`), and no edit of the sidecar writes such an
  expression. A helper that may be given no port asks `if port is not None:`,
  not `if port:` or `if port != None:`, and one that asks whether two ports are
  the same compares their texts, `str(a) == str(b)`, which now differ for an
  input and an output of one name too. Outside a body, as in a test, a port
  compares as before.
- `p.Out is True` runs, since Python asks an object nothing for `is`, and is
  false for every value: the drawings warn of it (code `port_never_the_same`),
  and of `is` between two ports.
- A run stopped at once is continued from its journal: `wfpy run
  --resume-from <run>` with no `--at-step` (`run(resume_from=<run folder>)`)
  of a run with no checkpoint keeps every firing whose journal line is
  whole, at any depth, as a checkpoint keeps what ended, and runs only the
  firings the stop cut. Before, the line printed `--at-step` at the record's
  step, which fired again every firing that had ended inside a nested
  workflow the stop cut (it is one step, at the end of its own firing): a nested workflow of five agent turns
  stopped in the fifth lost the five. A continuation keeps an edited node's
  old firings, as a checkpoint does; to run the edit, run again at a step.
  `error.resumeBy` says the continuation, one of `checkpoint`, `journal`,
  `resumedFromCheckpoint` (a run resumed from a checkpoint that kept no
  journal) or `none`; `step` and `start` are gone. `resumableAtStep` is the
  last step a run again at a step takes, said where the journal holds the
  run's inputs and no resumable checkpoint is written, and beside it
  `error.firingsEndedPastTheStep` names the firings the continuation keeps
  that a run again at that step fires again (`instance`,
  `entityInstanceName`, `entityInstancePath`, `fire`, `outcome`,
  `journalSeq`). A run continued from a journal says `resumedFromJournal` and
  `resumedFromRunFolder`; a run resumed from a checkpoint and then stopped at
  once is continued from that checkpoint and its own journal. `--at-step=N`
  is a run again at step N for every N and every run: what the trace's
  first N steps hold is replayed, every other firing runs, edits included,
  and 0 is the start.
- The record of a run that did not finish says the outputs it had given in
  `outputs` (the tokens on its output queues, a `File` as the path its
  token names: where the firing wrote it, in the run's folder or in its
  `work/`), where it said `{}`; the trace's `leftovers` leave those queues
  out, so a reader of the files found an output given only in the journal.
- The ledger's line (`run-log.jsonl`) is the run's entry in the list of
  runs: which run, its folder, its times, how it ended. It says each output
  port's count of tokens in `outputTokens`, where it said the values in
  `outputs`, for a run that finished and one that did not: the values are
  the record's, and a stop at once appends the line within its bound
  whatever the outputs' size (two outputs of 300 KB made a line of 601 KB).
- A stop at once's bounds are one deadline: every wait of the stop (for a
  record the run's thread is writing, `RECORD_WAIT_S`, now 0.5 s; for the
  firings closing at its look, `CLOSING_WAIT_S`; its writes; the end of the
  processes, `TERM_WAIT_S`) ends `STOP_WAITS_S` (1.5 s) after the second
  Ctrl-C, and the main thread returns `END_S` (0.5 s) after that, in place
  of `HARD_STOP_S` (1.8 s), so that what follows the waits (the live files,
  the writes given up, the ledger's line, the line saying so) is done before
  the process ends; once it has begun, the main thread gives it `LATE_S`
  (1 s) more at most, since a run's threads busy with the interpreter's lock
  can slow it. `RECORD_WRITE_S` is gone: the line of writes given up
  names `STOP_WAITS_S`.
- A stop at once of a run whose tokens are tens of MB keeps its bound and
  its line. Two tokens of 30 MB ended the process at its bound with no
  ledger line, its live files and a `.tmp` left: one call into C escaped
  each text whole and held the interpreter's lock (0.2 s for 30 MB), the
  live file's removal waited for a firing's write of it, and the stop's
  reads of the journal and the trace parsed every token. The run's files
  and the journal's lines now escape a long text a part at a time (the text
  written is the same), a write given up stops encoding at its next part
  (the stop's own past its deadline, a live file's once its writer ended),
  a live file is removed first and without waiting for a write in flight
  (which gives itself up), the stop reads only each journal
  line's start and end and the trace's step positions, and the processes
  are ended on a thread of their own beside the writes. Under `wfpy run`,
  whose process ends after it, the stop also shortens the interpreter's
  switch interval. Measured: 300 KB ends 0.2 s after the second Ctrl-C with
  its record; 30 MB ends 2.1 to 2.5 s after it with the ledger's line, the
  line of the writes given up, no live file and nothing half written.
- **A port takes one connection. A workflow that connects two outputs into one
  port does not start.** An output can go to any number of inputs, and each
  gets its own copy of every token. An input has exactly one connection into
  it. Before, wfpy ran such a workflow: a node read the first output and never
  the second, a viewer could leave what came on the second unshown, a
  `@streamblocks(facade="instance")` node took one of each and used the last,
  and an output of the workflow got the tokens of both, mixed as they came. Now
  `wfpy run` and `wfpy plan` say it in one line, before anything runs: `Error:
  b.Out cannot go into n.In: a.Out is already connected to it. See lines 20 and
  21 of flow.py. ...` (`run()` raises it as a `ValueError`). The rule is the
  same for every node, a viewer included, and for an output of the workflow, in
  a nested workflow too. The drawing shows the error on the node and on the
  second connection (code `second_producer`), and an editor's `connect` refuses
  to write that connection. A stopped or failed run of such a workflow is not
  resumed: the resume says the same line. What to write instead:
  - Give the node an input port for each output. A viewer with two input ports
    shows what comes on either.
  - Give the workflow an output for each.
- **A connection is held to the two ports it joins. A workflow with one that
  breaks a rule below does not start.** Before, a run checked none of them: the
  value was lost, or came as another type, and the run ended as if it had
  worked. Now `wfpy run` and `wfpy plan` say the first such connection in one
  line, before anything runs (`Error: t.Text cannot go into n.Count: it gives
  str, and n.Count takes int. See line 24 of flow.py. ...`; `run()` raises it as
  a `ValueError`), in a nested workflow too. The drawing shows the error, with
  the code given here, on the node and on the connection, and an editor's
  `connect` and `checkConnection` refuse the connection in the same words,
  however they are given its ends.
  - From an output to an input (`invalid_source_direction`,
    `invalid_target_direction`). A port that says `direction="inout"` may stand
    on either side. One that says no direction stands on the side its name gives
    and on no other; the message says the `direction=` to write.
  - Only ports the workflow declares (`port_not_declared`): `connect("Nope",
    a.In)` in a workflow whose `inputs=` has no `Nope`, and the same of its
    outputs. A workflow that declares no input, or no output, still gets those
    it connects.
  - Two ports of types that go together (`type_mismatch`). A `str` does not go
    into an `int`, nor a `list[str]` into a `list[int]`, nor a `bool` into a
    number. An `int` goes into a `float`, a class into its base and back, and
    `File` and `Path` into each other and into a `str`. A `str` goes into no
    `File`: declare the port that gives the path as a `File` too. Where either
    type is not said, or is `Any` or `object`, nothing is refused.
  - A file whose name ends as the input says (`type_mismatch`), where both ports
    declare an extension: a `.png` does not go into a `.json`. A `.report.json`
    does, and a `.json` does not go into a `.report.json`. Capitals and a missing
    first dot (`ext="json"`) do not count, and `.yml` is not `.yaml`.
  - Once (`duplicate_connection`): the same `connect()` written twice was one
    connection with a warning, and is an error at the second.
- A diagram says a `connect()` that is not given a source and a target
  (`connect(a.Out, to=b.In)`), in the words of the run that refuses it: an error
  at its line and on the nodes it names, code `wrong_arguments`. It drew that one
  as a connection, and said nothing of one with too few ends or too many. A
  `connect` by another name (`wfpy.connect`, `from wfpy import connect as link`)
  is held to the same where the file shows that it is wfpy's. The diagram of a
  file that does not import no longer calls a node given for its port a
  `SyntaxError`.
- A diagram draws a connection by whatever name the file has for wfpy's
  `connect`: `wfpy.connect(a.Out, b.In)`, `from wfpy import connect as link`, an
  import in the workflow's body, and wherever a line makes it: `c =
  connect(...)`, `return connect(...)`, two in a tuple, a comprehension over a
  list that is written out. The sidecar left each out without a word, though a
  run makes it. These are held to the same rules, and an editor deletes them and
  refuses to write them twice as it does a plain one. Where only a run can say
  whether a line connects (`many and connect(...)`, a comprehension over a
  name), the diagram says that it may lack a connection, code `block_not_read`.
- The sidecar's drawing of a large workflow is much faster: it read the workflow
  again for each connection. A chain of 50 nodes took 10.7 s of processor time
  and takes 0.5 s.
- A nested workflow's output port has no queue in the plan (see Fixed):
  `run.wf-queues.json`, `run.wf-journal.jsonl` and `run.wf-checkpoint.json`
  name no `b.Out-->WF.Out` inside the child, and the journal entry of the
  child's producer names the parent's queue it put the token on by that
  queue's plan, `:` and its id (`[":i.Out-->c.In", [...]]` for a queue of
  the top level, `["m:i.Out-->c.In", [...]]` for one inside `m`; a queue of
  the producer's own plan keeps its bare id), so that a queue of the child
  and one of the parent with the same id stay two. The graph's
  fingerprint hashes the child's edges into its output ports with the
  queues each puts on, so moving which inner node feeds an output port is
  a changed graph. The fingerprint of a workflow with a nested workflow
  changes with them; that of any other is as it was. The checkpoint and
  the journal's header of every run record `graphScheme` (2) beside
  `wfpyVersion`. A checkpoint or journal of an earlier wfpy, or of a build
  of this version from before the change (it records no `graphScheme`),
  for a workflow with a nested workflow, is refused as read by another
  wfpy ("the workflow's graph is not the run's ... The run was made by
  another build of wfpy 1.5.0 ... and gives a nested workflow's output
  port no queue of its own"), never as a changed wiring, with no
  migration; run it again from its start. A run resumed at a step hands on
  the `File` a replayed child firing copied in the stopped run's folder,
  where before it copied it again into its own, and so replays the firings
  after it rather than running them again. The overlay
  (`run.wf-viewer.json`) still has the token on the child's boundary edge
  and on the parent's.
- `leftovers` in `run.wf-queues.json` lists the queues of sub-workflows too,
  at any depth: `{"queueId": "child/inner:copy.Out-->two.A", "count": 1,
  "instancePath": ["child", "inner"]}`, the path being the one the firing
  journal names the instance's nodes by. An entry of the top-level graph is
  as it was. `wfpy run --verbose` names them in its leftover lines too.
- The `wfpy-graph-composition` skill says that a sub-workflow fires only
  when every connected boundary input holds a token, and takes one from
  each: a stream on one input beside one token on another is read once,
  and the rest waits in the parent's queue; its outputs stream out before
  it is done.
- Two local models on CUDA whose weights fit together but not with the
  largest generation of a loaded model now take turns, each released for
  the other's load, where before both stayed loaded.
- On the CPU and MPS, a host's `memory_mb` now checks each load by the
  weights read from the model's files, where before it checked nothing
  there.
- Without `memory_mb`, `max_concurrent` above 1 now counts that many
  largest generations of the loaded models in a load's check.
- A LoRA's load inside a generation is checked with the generations of the
  loaded models counted, and can release an idle model for its room.
- A load that does not fit is no longer refused at once by default: see
  `residency`. A load's `no-memory` message says which models were released
  for it, which are kept for the run, and whether it would fit with every
  other model released. One local model on a host is checked as before.
- `run()` called on the main thread runs the plan on a thread of its own
  (`wfpy-run`) and waits for it: a Ctrl-C is a request to stop, never an
  exception raised inside the run. The first stops the run once the
  firings in flight have ended: it cancels the run's `local` and
  `http-media` generations, submits nothing more, and says in one line which
  firings it waits for; the run then writes its record, its trace and its
  checkpoint as before, and `--resume-from` carries it on. A firing that
  fails meanwhile is kept in the record as the stop's cause
  (`error.cause`). The second stops it at once: the run's generations are
  cancelled, the record and the trace are written as they stand (no
  checkpoint; `--at-step` resumes it), and `run()` raises `RunStopped`,
  which names the firings it left running. `run()` keeps its signature and
  its return, raises `RunStopped` (a `KeyboardInterrupt`, exported as
  `wfpy.RunStopped`) for a run a Ctrl-C stopped, with the outputs of a run
  that had finished when the stop came, and gives any other exception of
  the run as the very object raised. Called off the main thread, `run()`
  runs as before.
  - For the time `run()` waits, its own SIGINT handler takes the place of
    any Python handler (a program's own, asyncio's) and the one that was
    there is put back after; `SIG_IGN` and `SIG_DFL` are left as they are.
    A program's own handler that does not raise no longer keeps its run
    going while `run()` waits: the Ctrl-C stops the run.
  - A stop at once signals no process from a program that calls `run()`:
    its own children, another run's processes and the model hosts are left
    as they are (a host ends with the last run of the process, or at the
    end of `cancel_grace_s` when its generation ignores the cancel). Under
    `wfpy run`, where the process is the run, the model hosts are killed
    and, side by side with them, every other process wfpy started that is
    still its descendant gets a SIGTERM, then a SIGKILL (found by parent,
    in `/proc` on Linux and by `ps` elsewhere; with neither, one line says
    that nothing was ended).
  - `wfpy run` interrupted prints two lines (a third where a firing fails
    while the first stop waits for it), the second a command that resumes
    the run as a shell runs it (its paths quoted, its `--workflow` kept),
    without a traceback (with `--verbose`, the traceback too); during the
    import of the workflow file, one line. It then ends by SIGINT, as
    Python does after a Ctrl-C, so that a shell loop or a `make` that runs
    it stops too (a shell shows status 130); on Windows it exits with 130.
    `wfpy models pull` and `wfpy models list --check` interrupted end the
    same way, after their line, where they exited with 130.
  - A generation the first Ctrl-C cancels is said stopped, not failed:
    `[wfpy][agent] p stopped on fire #0 by the run's stop (Ctrl-C): ...`,
    with how it ended and no count of API requests, where it printed
    `FAILED on fire #0 after N API request(s)`. A firing that fails for
    another reason while the stop waits still says `FAILED` with its
    reason; a conversing agent's request is not cancelled by the first
    stop and ends as it would have. The run's error and its record are as
    before.
  - A SIGTERM to `wfpy run` does as before.
  - What remains: a Ctrl-C before `run()` has put its handler in place is
    the previous handler's, raised before anything ran; after a stop at
    once in a program that calls `run()`, the run's thread and the firings
    it left end later, on their own; a second Ctrl-C while a run that has
    finished copies a large output leaves it without a record (`--at-step`
    at its last step recovers it); a process an action started to outlive
    the run is ended by the second Ctrl-C under `wfpy run`; a pid reused
    between the listing and the signal is caught by its parent and its
    start time, to the second off Linux; `wfpy.cli.main()` called inside
    another program and interrupted leaves its `sys.excepthook` (and, for
    `run`, its SIGINT handler) in place, since it ends the process.
- A `File` input that is not text reaches an agent by its path, and is no
  longer read into its payload. An image, audio, video, an archive or a PDF
  was read as text with replacement characters, and its first 200,000
  characters were sent as `fileInputs.<port>.content` on every transport,
  and kept in the conversation of a stateful agent: a 1 MiB PNG made a
  payload of about 794 kB. On `claude-cli` and `codex-cli`, which give the
  prompt as one argument of the command line, a 64 KiB image made that
  argument too long for Linux ("Argument list too long"), and the agent did
  not start; `opencode-cli` fell back to sending the prompt in a file. The
  `fileInputs` entry of a binary file now has no `content`: it gives
  `path`, `sizeBytes`, `binary: true`, `mediaType` and a `note` that the
  file was not read, and the payload of a 1 MiB PNG is about 750 bytes. On
  `acp` and the CLI transports `path` is the copy staged under the run's
  `work/agent-inputs/`; on `http` and `mock` it is the file's own path.
  Under the defaults an agent knows the file's path, size and media type,
  and nothing of its content. It can read the file only with a tool that
  reads files: `cli_tools_mode="native"` on `acp` and the CLI transports,
  or a file tool given to an `http` agent and allowed by
  `--agent-tool-auth`. wfpy does not enforce a prompt for it: in `native`
  mode an agent may open the path unprompted, and wfpy's own instruction
  tells it to use only the JSON payload, which the workflow's prompt has to
  override. A file is binary when its first 8000 bytes start with the
  signature of an image, audio, video, archive, PDF or model format that
  wfpy recognises, or hold a NUL byte and are not all UTF-8. A bitmap, a
  netpbm or PAM image, an `ar` or tar archive, a safetensors file and a
  GGUF file are taken only with the header that follows their signature,
  and a binary netpbm image only when the raster it declares ends the file
  (or the next image of a stream follows it), so a table whose first row
  reads "P5 12 7 3" is text. Text with a UTF-16 or UTF-32 byte order mark,
  and UTF-8 with NUL bytes in it (a log behind a run of NUL bytes, a
  `find -print0` list), gives the payload it gave, byte for byte. Some text
  that was read before is now given by path: text with a NUL byte whose
  first 8000 bytes are not all UTF-8 (a legacy encoding, most UTF-16 with
  characters past ASCII and no byte order mark, a UTF-8 log with one stray
  byte of another encoding), and text that begins with a printable
  signature such as `GIF89a` or `%PDF-`. A binary file of a format wfpy
  does not recognise (PFM, cpio, raw camera images, DDS, a bitmap with the
  16-byte OS/2 header), whose first 8000 bytes are UTF-8 or hold no NUL
  byte, is read as text, as before. The line the run prints for the input
  names the media type and says the file was given by path. An HTTP model
  is not sent the image as an image: it is given the path only.
- `@agent`'s `timeout_ms` is resolved when the class is made, by what the
  agent is: 120,000 ms on a conversing transport, as before, and for a
  generation agent 600,000 ms (images) or 3,600,000 ms (video). An agent
  on an existing transport gets the same `AgentSpec` and the same graph
  export as before. An explicit `timeout_ms=None` resolves as an omitted
  one; it exported no `timeoutMs` and failed at run time on `None / 1000`.
- A `[connectors]` table of `connectors.toml` with an entry that is not a
  table (`opencode = 3`) raises `ValueError` naming the file, as one that is
  not a table at all does; it raised `TypeError` with no file.
- A plain `wfpy run` applies `[connectors.opencode]` as the IDE does. An
  `acp` agent that names no connector, in a run that names none
  (`--acp-connector`), runs OpenCode. When the user's connectors file
  (`$XDG_CONFIG_HOME/wfpy/connectors.toml`) or the workspace's
  (`.wfpy/connectors.toml`) has a `[connectors.opencode]` table, the run now
  applies it, its `model` above all, by the resolution a run that names
  `opencode` goes through. The IDE names `opencode` by default, so an agent
  with no model ran on that `model` from the IDE and on the default model of
  OpenCode's own configuration from a terminal. With no connectors file, or
  no such table in it, nothing changes. A run that gives the agent's command
  line itself (`--agent-cli-acp-command`, `--agent-cli-opencode-command`)
  takes no table from the files, as before. Such a run now reads the
  connectors files, as a run from the IDE does: a file that does not parse
  fails the agent's firing, and the error now names the file (it gave the
  line alone).
- The OpenCode CLI that an ACP firing falls back to is the OpenCode of the
  connector spawned: its command line without `acp`, unless the run names
  an OpenCode command of its own (`--agent-cli-opencode-command`), with the
  connector's `env` over the workflow's. It was `opencode` from the `PATH`
  without the connector's environment, beside an ACP agent the connector
  started from another path, with its API key, say.
- `@agent` now keeps conversation context across firings of the same instance
  by default. Existing workflows that depend on each request starting fresh
  should set `stateful=False` on those agents. The examples whose agents read
  unrelated items, one ticket, text or task folder a firing (`triage.py`,
  09 to 16, `advanced/authoring.py`), say `stateful=False`; the writer and
  the critic of 17, and the reviser of `advanced/05`, keep the default.
- An agent that is not stateful keeps at most `context_budget` messages of
  its history, the newest kept. That history is only shown, but the run
  record, the checkpoint and every entry of the firing journal carry it,
  and it grew without bound: the journal with the square of the firings.
- `agent-debug/<agent>__chat_history__<n>.json` holds the messages that
  firing `<n>` added to the conversation, no longer the whole conversation
  at every firing, which made the folder grow with the square of the
  firings. Read in order, the files give the conversation.
- A `File` or `Resource` port type reads as a file writes it, from the
  source and at runtime alike: `File(ext=".html")`, double quotes, only the
  fields that are not the default (`Resource(kind="folder")`, `File()`).
  The runtime gave `File(ext='.html')` (`repr`'s quotes) and the source's
  reading gave the text as written, so the two drawings of one file
  disagreed, and the connection check refused two ports of one type
  written with other quotes as a type mismatch. `type_text` reads the
  source's text to the same, through the file's own names for the types
  (`from wfpy import File as F`, an import under `try:` or `if
  TYPE_CHECKING:` too) and the classes it makes from them (`class
  Html(File)`, its literal fields read from its body; one made in another
  module goes by its text); a type with a path is drawn as a type,
  `File(path="out.md")`, not as the path. Anything that matched the old
  single-quoted text must match the new one; wfpy and Dialogram hold none
  (a recorded run is matched to the source by its ports' names).
- The stuck detector sends the agent nothing. At a silent window it sent a
  "You appear stuck. Please continue with the task." prompt, and none of the
  three agents measured takes a prompt during a turn as a nudge of that
  turn. OpenCode 2.4 refuses it ("Session already has an active ACP
  prompt"): the turn was given up at its first silent window, and the firing
  run again from the start through `opencode run`. Codex keeps it and runs it
  as a turn after the running one, so wfpy waited for a second answer, and
  for ever when the first turn was hung. Claude Code ends the running turn at
  its next tool call and answers under the message, so the turn's own prompt
  came back with no answer. A silent window is now logged and counted, and
  the turn goes on.
- `stuck_retries` counts silent windows in a row. It counted them over the
  whole turn, so a turn of five tool calls, each silent for a little more
  than one window, was cancelled at the fifth though the agent had worked
  between them. An event now starts the count again. A turn that stays silent
  is given up after `stuck_retries` windows of `stuck_timeout_ms`: what has
  to outlast an agent's longest silent tool call is the two together, not the
  window alone. The README's example and the two options' help say so.
- The `codex-cli` transport runs `codex exec <prompt>`. It ran
  `codex <prompt>`, which is Codex's interactive command and ends with
  "stdin is not a terminal" under wfpy, unless
  `--agent-cli-codex-subcommand exec` was given. `exec` is now the default.
  It is not added to a command line that names it already
  (`--agent-cli-codex-command "codex exec"`, or args that start with `exec`),
  and `--agent-cli-codex-subcommand ""` (`agent_cli_codex_subcommand=""`)
  gives the command without a subcommand. Outside a git repository Codex
  refuses to run ("Not inside a trusted directory") unless
  `--agent-cli-codex-args=--skip-git-repo-check` is given (with the `=`: the
  argument parser does not take a value that starts with `--` after a space).
- A nested workflow instance whose run cannot be read is drawn, with why,
  and only a run refuses it. A missing run record, a run that failed, a
  run of another workflow, or a record that is not one (valid JSON of
  another shape, which raised `AttributeError`) made `child(instance=...)`
  raise while the parent
  was built, so `wfpy plan --format graph`, with or without `--hierarchy`,
  had no graph for the whole file, and an IDE could not open it, though
  nothing in its source was wrong: a run made in another checkout is not
  in this one. The parent now elaborates around the node, which keeps its
  workflow's ports; its `workflowInstance` carries `error` beside `run`,
  and its `diagnostics` the same text as an error. `run()`, `wfpy run` and
  `wfpy plan`'s run plan refuse it as before, with the same exception and
  message. A child with inputs is still refused at once: that error is the
  source's.
- A new agent class (the sidecar's `createTaskType` with `kind="agent"`, the
  IDE's "Create new agent task") runs as written. It reads
  `@agent(prompt="Do what the request you are given asks.",
  transport="acp")` with `Port[str]` ports. It was `prompt="TODO"`, which
  was the prompt the model got, with no transport, so it ran on `http` and
  needed an API key, and with `Port[Any]` ports, which the payload gives
  the model as `typing.Any`. ACP with no connector and no model runs on the
  connector of the run (the one the IDE has chosen, or `--acp-connector`,
  else OpenCode when it is installed, with the `[connectors.opencode]` table
  of a connectors file when one has it) and its model. Task, tool and viewer
  classes keep `Port[Any]`.
- What the IDE and `wfpy plan --format graph --best-effort` do with a
  workflow file that holds a string literal Python refuses depends on the
  libcst installed. libcst 1.10.0 reads Python with Ruff's parser and
  refuses such a literal as Python does: an unknown or malformed `\N{...}`
  name, a cut `\x`, `\u` or `\U` escape, a bytes literal next to a text
  literal. The file is then one with a syntax fault. An edit from the IDE
  is refused and the file is not written, and the diagram and the plan are
  drawn without the statement, with Python's error at its line. libcst
  1.9.0 parsed the escapes, so an edit went through and the diagram showed
  the literal's text as a port name (`\N{NO SUCH NAME}`). It refused a
  bytes literal next to a text literal with an error that neither the
  export nor the plan handled: the diagram was lost and the plan ended on a
  traceback. libcst 1.10.0 also refuses two forms that Python runs: a line
  that holds only a backslash before a statement, and, on Python 3.10 and
  3.11, a generator without parentheses in an f-string's field
  (`f"{x for x in y}"`). The IDE draws no node of such a file and gives
  libcst's error; `wfpy run` and `wfpy plan` run and draw it as before.
- A run in which no node fired writes its `run.wf-queues.json` too, with a
  `stepCount` of 0 and its `leftovers`. It was left out, so nothing said what
  waited on the queues of a run given part of its inputs, of one whose first
  firing failed, or of one continued from a checkpoint with nothing left to
  fire. No file now means that the queue trace was off, or that the run ended
  before it could write it. Run again at a step (`--at-step 1`), such a run is
  refused because it completed no step, and not because it "kept no queue
  trace".
- An input called `Out`, `Output`, `Result`, `Report` or `Summary` gives no value
  of a class whose `action` wfpy infers. The action gives its value to the output
  ports alone, and such a port is now an input, as it declares (see "The direction
  a port declares is its side", under Fixed). For this class,

  ```python
  @task
  class Read:
      class Ports:
          In = Port[str](direction="in")
          Report = Port[str](direction="in")
          Out = Port[str](direction="out")

      def action(self, In) -> str:
          return In + "!"
  ```

  `connect(r.Report, "Said")` gave `Said` the value `a!`, and is refused now, as
  every connection out of an input is: write `connect(r.Out, "Said")`. The action
  takes its parameters from the inputs in the order they are declared, so with
  `Report` written above `In` its `In` is given the value of `Report`. wfpy warns
  of an `action` that has fewer parameters than its class has inputs, with the
  input that each parameter takes and those it never reads, and the sidecar's
  graph has the same words on the node (code `inferred_action_reads_less`). Such
  a class still runs.

### Removed
- **`if_()` and `loop()` are gone. A workflow's branch is Python's own `if`, and
  its loop is Python's own `for`.** This breaks with 1.4.1 for a workflow that
  calls either one. The two permitted a workflow to choose and to repeat while it
  ran, by the tokens that arrived. However, a workflow is a network, and its body
  runs when the network is built. Thus the branches and the loops of the network
  are written there, in Python, over the arguments of the workflow:

  ```python
  @workflow(inputs={"Text": str}, outputs={"Result": str})
  def flow(limit: int = 5, fast: bool = True):
      if fast and limit > 3:
          step = Shorten()
      else:
          step = Praise()
      connect("Text", step.In)
      connect(step.Out, "Result")
  ```

  - Only the nodes and the connections of the side that is true are made, and a
    `for` makes its nodes once for each item. A parent gives the arguments in its
    call (`flow(limit=2)`).
  - A call of either one is refused before the run, at its line, with what to
    write: `if_() is gone from wfpy: write Python's own "if". See line 12 of
    flow.py. ...`
  - Values that are sent one after another come from a node, i.e. a task that
    reads no port and has a guard that says there is one more. Write such a
    task in place of `loop([1, 2, 3])`.
  - A choice by a value that arrives as a token is the guard of an action. A task
    with two output ports sends each value one way or the other, and a node with a
    port and an action for each way joins the results. The results come as they are
    made, which need not be the order of the values.

  `docs/dataflow-concepts.md` has each of these nodes in full.
- **The sidecar's ops for `if_()` and `loop()` are refused**, with the code
  `construct_gone` and the file as it was: `createIf`, `createLoop`, `wrapInIf`,
  `wrapInLoop` and `unwrapControl`, and a `moveNode` with a `target_control`.
- **A run folder made with `if_()` or `loop()` cannot be resumed**, at any step:
  `This run was made with if_() or loop(), which wfpy no longer has. Start the
  workflow again.`
- **`>>` between two ports connects nothing any more.** Write
  `connect(a.Out, b.In)` for `a.Out >> b.In`, and one `connect()` for each
  arrow of a chain. A workflow that still has one is refused before the run, at
  its line: `">>" connects no ports. See line 12 of flow.py. Write
  connect(a.Out, b.In).` The sidecar's drawing never showed such a connection,
  and no edit could take it out. `b.In << a.Out`, which never connected, says the
  same. The drawings show the error (code `port_not_a_value`), and an edit of the
  sidecar refuses such an expression, where the source shows the port. Outside a
  workflow's body it is Python's own `TypeError`.

### Fixed
- **A `print` in a workflow's file no longer breaks its drawing.** `wfpy plan` wrote
  the printed line on stdout before the JSON, and an editor could not read it. What
  the file prints, at its top, in the workflow's body or through a program it starts,
  goes to stderr now, and so it does for `wfpy models needed --json`. `wfpy run`, and
  a plan written to a file with `--output`, print as before.
- **An end given as the name alone of a workflow's port is written as the port.** The
  sidecar's `connect` with the source `Text` wrote `connect(Text, a.In)`, and the file
  failed with a `NameError`. It writes `connect("Text", a.In)` now, and refuses a name
  that is no port of the workflow and that nothing binds.
- **An edit of a node made in an `if` or a `for` edits that node.**
  - With `model = A()` under `if` and `model = B()` under `else`, a changed parameter was
    written to the first arm, also where the other one was drawn. Deleting the node took
    out both, with all their connections and no word. Each now goes to the node that is
    drawn, and a connection below the `if` stays, with a warning where some runs have no
    node for it.
  - `deleteNode` left a line that uses the node in another way (`previous = stage.Out`,
    `nodes = [a, b]`) and answered `ok`, in a loop and outside one, and the file no
    longer ran. It is refused now and names that line.
  - A connection to a node of one arm is written in that arm. It was written below the
    `if`, where it failed in every run that took the other arm.
  - A connection drawn from the first of the nodes a loop makes joined the last one, since
    Python's `x` is that one below the loop. It is refused now and names the node that can
    be connected there. The last one can be connected by the name the diagram gives it
    (`x_2`), where it was an unknown node. `deleteEdge` reads these names too. Where the
    number of nodes rests on the default of an argument (`range(n)`), the reply says so.
  - Another line may give a node the name that a loop gives its own: one above the loop,
    below it, or in the other arm of the `if` the loop is in. `connect` and `deleteEdge`
    went to another node of that name with a bare `ok`. Each goes to the node that the
    diagram calls so now, or is refused and names the one that can be connected.
    `updateNodeParameter`, `deleteNode` and `moveNode` go to it too when they are given
    the name alone.
  - The first line that an edit puts where a `pass` stands keeps the comments above that
    `pass` and beside it. They were deleted with it.
  - Where both arms write one connection, `deleteEdge` takes out the one of the arm that
    the default arguments build, and says which line is gone and which one stays.
- **A value for an input that the run does not read is refused in words that are
  true.** A workflow that connects its input `Text` under an `if` whose condition is
  false was refused with `workflow 'flow' has no input 'Text'; it has no inputs`. It
  says now that nothing reads `Text` with these arguments, though the workflow
  declares it, the line of the `if` or the `for` that connects it, and what to do.
- **A diagram's node says where it is written, and its warnings are listed there.**
  The warnings and errors of a node of `wfpy plan --format graph` were at line 1 of
  the file in an editor's list of problems, since the node had no `location`. Each
  node has it now (`file` and `line`): a task, an agent or a nested workflow at the
  line of the workflow's body that makes it, a workflow's own port where it is
  declared. A node that a helper makes is at the line that calls the helper, and the
  nodes that a `for` makes have one line. `meta.source` stays what it was, the line
  that makes the node, in the helper too. A warning that is about another line than
  its node's is listed at the line of its node.
- **The warning of an edit that leaves an `@agent` class refused says its
  sentence alone.** It ended with the name of a Python class, which is now
  its `exception` field. The drawings also refuse an agent's `@action` or
  `@guard` that is a `@staticmethod` or a `@classmethod` too, as a run does.
- **The drawing of a workflow that a run refuses gives its parameters their
  defaults** (`wfpy plan --format graph --best-effort`). It said that the name
  of a parameter was not defined, which no run says. It also marks a wrong
  `connect()` below a line with a port used as a value, where it left it out.
- **A stateful agent no longer reads its own failed attempt after a resume.**
  A firing that failed, or that the first Ctrl-C stopped, gives its turns
  back with its token, so the checkpoint, the run's record and
  `--resume-chat-from` have the history before it. An agent whose session was
  open before that firing (`opencode-cli`, and `acp` with a connector that can
  load a session) keeps the turns on the session's own side, and still reads
  them. What the agent said in such a firing is in the run's record: the
  firing's entry of `error.firingsFailedOrStopped` has its messages as `turns`,
  the secrets of its environment masked. No resume reads them.
- The error of an agent's reply that its port refuses shows no value that the
  `env` of its connector gives it, as it showed none of its environment's.
- A `null` that the repair of an agent's reply gives a `File | None` port is
  sent, where the port's validators failed the firing for the file of the
  reply before it.
- An agent of several ports of numbers or truth values whose reply was `0`,
  `0.0` or `true` for each was refused as a copy of wfpy's example, and a mock
  of two number ports at every firing. A reply is the example only where a
  port holds one of its placeholders, and the error says so, at the agent's
  class.
- **The sidecar draws the connections a helper function writes.** For
  `def wire(x, y): connect(x.Out, y.In)`, called `wire(a, b)` and
  `wire(c, d)`, the graph had one edge between `x` and `y`, on no node. A
  helper whose parameters have the names of the workflow's nodes gave wrong
  edges, and a false "a second time" (`duplicate_connection`) for each
  further call. Each call is read with what it gives now: by position, by
  keyword, by default, through another helper, a method, or a function of
  another file of the project.
  - `wfpy.connect` or another name of it in a helper, a helper that is given
    `connect`, and a helper called in a `print(...)`, a tuple or a list
    (`[wire(a, x) for x in (b, c)]`) are read too.
  - A call the sidecar cannot read (`wire(*pair)`, a helper that calls
    itself, one under a decorator that may change it, a context manager, a
    lambda, a constructor that connects, a function imported in the body)
    draws no edge, and the graph says so at the line of the call: "This
    drawing may lack the connections of `wire(...)` at line 20".
  - A name bound again by the statement that gives it to the helper
    (`cur = then(cur)`) gives the helper the node it held before.
  - A helper that may return early (`if n < 1: return None`) or that has a
    decorator still has the node it makes in the drawing, with its type.
  - A warning of a line in another file names that file.
  - A connection of a helper that a run refuses (a second one into a port, a
    pair connected twice, two types that do not go together) is an error of
    the drawing too, at the line of the body's call, in the run's words.
  - `connect` refuses a pair that a helper joins already
    (`duplicate_connection`), where it wrote a second connection.
    `deleteEdge` of such an edge says which call writes it
    (`connection_elsewhere`), where it said "Edge not found".
  - An end on what an object holds (`n.x.In`) is no longer drawn as a port
    named `x.In` of `n`, which gave a false second producer where `n.x` was
    set to another node between two connections. It is left out and said
    (`end_not_read`).
- **What one node does to a value no longer changes what another reads.** One
  output connected to two nodes gave both the same list: where one appended to
  it, the other read the longer list or not, as they happened to fire. A task
  that went on filling a list it had sent changed the tokens still waiting:
  `[1]`, `[1, 2]` and `[1, 2, 3]` all came out as `[1, 2, 3]`. So it was for a
  value of `run(inputs=...)`, whose caller found their own list changed, for
  what a nested workflow hands on, and for the outputs
  `run()` returns. A value is copied as it is sent, and again for each task that
  reads it.
- **A failed run is resumed with the value that was sent.** An action that
  changed its input and then raised left the changed one in the checkpoint: sent
  `[1]`, it was given `[1, 'added']` at the resume, and gave `[1, 'added',
  'added']`.
- **A run again at a step (`--at-step`) goes past an action that changes its
  input.** The journal recorded what the action had made of the input, so the
  replay stopped there, with `its inputs differ from the original run's`, and
  every firing after it was done again.
- A guard that changes the value it reads changes nothing. The action, the
  node's other guards and the other nodes read the value as it was sent; before,
  each time the guard was asked changed it further, and could make it true.
- **`wfpy run` and `wfpy plan` no longer run an older copy of a file.** A
  workflow, or a module it imports from the project, saved twice within a
  second with the same size (a digit changed, a name for another of its
  length), with a `wfpy plan` between the two, ran as it was at the first
  save, at every run until the next edit, and nothing said so: Python takes
  its compiled copy (`__pycache__`) for the source's when their time in whole
  seconds and their size agree. An editor that draws each edit does just that.
  `wfpy run`, `wfpy plan` and `wfpy models needed` now read the project's
  Python files from their source, a port's validator too, and leave no
  `__pycache__` in the project; the ones there are not read, and can be
  deleted. Installed packages are imported compiled as before. It costs the
  compiling at each start, about 0.3 s for 150 files of 100 lines, and a
  `SyntaxWarning` in a module is shown at each run, not at the first alone. A
  library kept in the project outside a `.venv` is compiled each time too,
  unless its folder is named `site-packages`. A program that calls `run()`
  imports its modules itself, as Python does, and so does a Python that a
  task or a tool starts, a pool of processes too: it is another program.
- A workflow with an input and an output of one name (an image in, an image
  out), used as a node of another workflow, left the IDE's diagram blank. The
  exported graph gave the two ports one `id`, and an editor refuses such a
  graph. Each of the two has an id of its own now, in `wfpy plan --format
  graph`, in the sidecar's `exportGraph` and in the drawing of a file that
  does not import. It was so since the first release.
  - Only a name on both sides of a node has a new id, which says the side:
    `port:in:<node id>:Image` and `port:out:<node id>:Image` in the plan's
    graph, `n:<node>:in:p:Image` and `n:<node>:out:p:Image` in the
    sidecar's, and `wf:in:Image` and `wf:out:Image` for the workflow's own
    two. The ids of its edges follow. Every other id is as it was.
  - The names of a run's queues do not change, so a checkpoint or a journal
    of an earlier run resumes as before.
  - Each of the two ports says its own extension and line. Both said those
    of one of them.
  - `connect` and `checkConnection` take these ids and refuse one at the
    wrong end (an input's as the source), and do not write the other port. An
    end is read from the port that has the id, so a name that holds `:p:` or
    `in:` is taken for no other port.
  - `renameNode` of such a name of the workflow's own is refused
    (`ambiguous_port`): the request does not say which port, and both were
    renamed. `deletePort` of one of the two is refused only while that one is
    connected where the workflow is used, not while the other is.
- Two inputs of a class with one `name=`, or two outputs, are refused where the
  class is made, in words that name both attributes and the line:
  `Two.Ports.A and Two.Ports.B are two inputs named 'X' (line 8). Give each a
  name of its own: ...`. Such a class was made without a word. wfpy finds a
  port by its name, so the node read one of the two and ignored the other, or
  never fired. The sidecar's graph and the drawing of a file that does not
  import say the same words on the node (`port_name_shared`). An input and an
  output may still share a name, and two attributes of one port (`Input = In`)
  are still that port, drawn once now.
- An edit of a port that has a `name=` writes the attribute. The sidecar's
  `connect` given the name a diagram shows wrote `b.X` for `A =
  Port[str](name="X")`, which no run could read. `connect`,
  `checkConnection` and `deleteEdge` write and find `b.A`.
  - A connection to a word that is no port of the node's class is refused
    (`port_not_found`), and a name of a class the sidecar cannot read, as one
    of an installed package, is refused unless the workflow's connections
    already write it (`port_not_read`). Both were written.
  - A node made in an `if`, a loop, a `try` or a `match`, by `x := Make()`, by
    another name of it or by a helper has its port written by the attribute too:
    the class is read from the lines that make the node. Where they do not say
    it, as in `x, y = pair()`, where the class may have more ports than its source
    shows, or where two classes write the port with different words, it is written
    with the word given, as before, and the reply warns of it and says what to
    write (`port_not_read` in `diagnostic.warnings`).
  - `checkConnection` answers what `connect` would do. Given `from_expr` and
    `to_expr` it answered ok to anything. A nested workflow's input is refused
    as a source, and its output as a target; both were written, and such a
    connection carried nothing.
  - `renamePort` and `deleteEntityPort` of a port drawn by its `name=` say
    which attribute it is written as (`named_port`), where they said there was
    no such port. `updatePortType` takes the name. No edit gives a port a
    name another port of its side has (`port_exists`).
  - `renamePort`, `deleteEntityPort` and `reorderEntityPorts` refuse to leave
    a line of `Ports` that reads a port (`Input = In`) without it.
- A port of a workflow whose name holds a dot (`inputs={"a.b": str}`) is drawn
  with its connections. The sidecar's graph and the drawing of a file that
  does not import read `connect("a.b", up.In)` as the port `b` of a node `a`,
  and `connect` refused it (`unknown node: "a`).
- `connect(getattr(a, "Out"), b.In)` is drawn from `a.Out` by the sidecar and
  in the drawing of a file that does not import, as by a run. They drew the
  text `getattr(a, "Out")` as an input of the workflow. An end that only a run
  can say (`getattr(a, NAME)`, `ends["x"]`, an f-string, a variable) was drawn
  as a port of the workflow too: the connection is left out now, and a warning
  on the graph and on its nodes says so (`end_not_read`).
  - `connect`, `deleteEdge` and `deleteNode` find a connection written with
    `getattr`.
- An action whose `consumes` names a port by its attribute fires:
  `consumes={"A": 1}` for `A = Port[str](direction="in", name="X")`. Only the
  name `X` was read, and with `A` the action never fired, without a word. The
  same holds for `produces` and for the keys of a dict the action returns.
  - `deleteEntityPort` and `renamePort` find the port an action's key names by
    the same rule.
- `deleteEdge` takes the ends of a connection as `connect` does: by the ids of
  the graph (`sourceId`, `targetId`, or an id in `from_expr` and `to_expr`)
  and as ports (`from_port`, `to_port`), besides an expression. An id was
  refused as `edge_not_found`, or with an internal error. An id that says a side
  its port does not have (`wf:out:Go` of an input `Go`) names no connection.
- `deleteEdge` takes out the one `connect(...)`. It removed the whole line: of
  `a = Up(); connect("Go", a.In)` the node went too, and the file failed with a
  `NameError`. `deleteNode` and `deletePort` of a workflow leave no `;` behind
  at the end of such a line.
- `connect` and `checkConnection` refuse an end given as a port (`from_port`,
  `to_port`) that is declared on the other side, as they refuse one given by an
  id (`invalid_source_direction`, `invalid_target_direction`). `connect` wrote
  such a connection, which carried nothing. A string that names an output of the
  workflow as the source, or an input as the target, is refused too.
  - A port declared `direction="inout"` is accepted on either side in every
    form. By an id or an expression it was held to the side its name gives.
- `{input_<port>}` in the `args` of an agent's `output_validators` may be the
  attribute of an input with a name of its own, as well as the name. The
  attribute stayed in the command as text.
- A `@streamblocks` design whose output has a name of its own says that name in
  the graph's `viewer` annotation. So do the `inputs=` of a design and of a
  `@viewer`, whichever word of the port they are written with. The graph said the
  attribute, which an editor finds no port of the node by.
- `deleteEntityPort` takes the port out of its agent's `mock_outputs`, out of the
  `ports` of its `output_validators` and `lsp_servers`, and out of the `inputs` of
  a `@viewer` or a `@streamblocks`, by its name or its attribute. It answered `ok`
  and left them, and the next run of a mock agent failed on the output that was
  gone. Where the port's word stays, in a tool's command, in the `args` of a check
  or in a part the file computes, the port is deleted and the reply has a warning
  for each place (`deleted_port_named`), with its line and what to change.
- `renamePort` of a port of a `@tool` renames `{in.<port>}` and `{out.<port>}` in
  the tool's `cmd` and `args`, those of a subclass of the same file with a
  `@tool` of its own among them. It answered `ok` and left them, so that the
  tool was given the text `{in.<old>}` for a path. Where the file computes a part
  of the command, its value is followed through the project's files, and the
  rename is refused at the line that names the port, or where wfpy cannot tell
  whether it does. `{input_<port>}` in the `args` of an agent's
  `output_validators` is renamed, or refused, in the same way, and so is a port
  in the `inputs` of a `@viewer` or a `@streamblocks`. A list written out refused
  the rename before, and one the file computes kept the old word.
- `renamePort` and `deleteEntityPort` follow the port on every node of its class.
  Both answered `ok` and left the old word for a node that the workflow does not
  make by a plain `x = Take()`: one of a tuple of calls, another name of a node,
  a node that a helper makes or is given, one made in an `if` or a loop, or one
  of a subclass or a helper in another file. The next run then failed. The word
  is renamed where the file says that the node is one of the class, and the
  deletion refused at that line. A deletion is no longer refused for a name that
  held such a node above and holds one of another class at the word. Where the
  file does not say what the node is, as in `x, z = pair()`, for an item of a
  list, for a field of an object that is given the node, or in a function that
  is given `locals()`, the edit is written and the reply has a warning with the
  line and what to write there (`renamed_port_named`, `deleted_port_named`). A
  word that is computed, as in `getattr(x, p)`, is said at the line that gives
  it. `docs/sidecar.md` lists what is followed and the few forms that are
  neither followed nor said, as a class of a module that another file imports by
  a text it computes.
- The direction a port declares is its side, whatever the port is called.
  `Report = Port[str](direction="in")` is an input for an inferred `action`,
  which consumes it; it was taken for an output by its name, so that the action
  consumed nothing and the node never fired. The names `out`, `output`,
  `result`, `report` and `summary` make an output of a port with no direction
  alone. A class with such an input and an inferred `action` gives the action
  its inputs in the order they are declared, this one among them.
- An `@agent` or a `@tool` whose port has a name of its own (`A =
  Port[File](direction="in", name="Doc")`) fires and delivers. With such an
  input it never fired, and what it gave on such an output reached no node; a
  tool or an agent beside it ran, and nothing said why. A StreamBlocks instance
  had the same fault, and `wfpy run` did not list the file of a viewer whose
  port has a name when the token was the path as text. A tool's `{in.<port>}`,
  `mock_outputs`, the `ports` of a validator and an agent's reply may use the
  port's name or its attribute. An agent is told the name, and the files of its
  outputs in `work/` carry it. `TaskMeta.input_ports` and `output_ports` are
  keyed by the name.
- A port's name is never read as a path. The file of a workflow's output named
  `../x`, or `/tmp/x`, was written outside the run's folder, one named
  `the/doc` in a folder `the` of it (and not at all for text, or from a nested
  workflow: the run failed). Each file named after a port is now one file in
  the folder the run made for it: a name that cannot be a file's name has `_`
  for what it cannot hold and a mark after it, `the_doc-36c9f1cb.txt`. A name
  that can be one is kept.
- The sidecar's graph says of `connect("In", a)`, a node given for one of its
  ports, what a run says when it refuses it, as an error at that line and on the
  node, and the same of a value that is no port (`connect("In", 3)`). It drew a
  port `a` of the workflow. A run says of a nested workflow made in the call
  (`connect("In", child())`) the workflow's name.
- The tokens of two queues of a run whose port names differ only in letters
  outside ASCII (`é`, `è`) are no longer written to one file, where the queue
  trace showed the later one for both.
- A file an action gives on a port with a name of its own (`Out =
  Port[File](direction="out", name="Named")`) is copied into the run's `work/`
  folder, as the file of any other port is. The next node was given the path
  the action wrote to, which a later firing could write over.
- `wfpy run` into a pipe or a file: a line reached its reader late, an
  agent's `start` line or a task's `print` only when 8 KiB had gathered or
  the next flush came, which in an editor was the end of a generation of a
  minute (68 s of silence in a real run). It was so in every release. Each
  line is now delivered as it is said: wfpy's own by a flush of its own,
  under a program that calls `run()` too, and under `wfpy run` a task's
  prints as well, since its streams are written a line at a time, as on a
  terminal, a line of bytes given to `sys.stdout.buffer` too. Text whose
  line is not ended still waits for its end or a flush. A program that
  calls `run()` keeps its streams as they are. Its cost is a write for each
  line: a million prints into a pipe took 8.2 s on a loaded machine, and
  1.4 s before.
- A `wfpy run` whose reader had stopped reading without going (a pager on
  its first page, its pipe full) could not be stopped: two Ctrl-C did not
  end it, nor did any number of them once its firing had ended after one,
  since the stop, or the command's last line, waited for good behind a
  write that was blocked. No write is now waited for so after a Ctrl-C.
  After a second one the run's record is written and the process ends
  within 3 seconds, the bound a stop at once has with any reader, also
  while an agent's question is open. After one, once its firings have
  ended, the process waits 5 seconds at most for a reader to take the
  outputs and the last line, and another Ctrl-C ends it at once.
- `wfpy models pull`, with `--json-lines` or without, could not be stopped
  once its reader had stopped reading without going (a pager on its first
  page, a terminal held by Ctrl-S, an editor that no longer reads): no
  number of Ctrl-C ended it, and the download went on. The same reader
  also ended a download that went well, taken for one that receives nothing
  once `download_stall_s` had passed. Its lines are now written by a thread
  that does nothing else, so the model host is read whatever the reader
  does, and the progress lines that wait for a reader are one, the last.
  One Ctrl-C stops the download, keeps what it had as after any stop, says
  so on the stream that is read, and gives up within 5 seconds the line
  that nobody reads. With `--json-lines`, where that line was all the stop
  said, a line on stderr now says after 2 seconds that nothing reads the
  lines, and that wfpy waits 3 more seconds for a reader. One that reads,
  however slowly, is waited for and has its `end`. The other `wfpy models` commands and `wfpy
  engines` end the same way, also when the Ctrl-C comes while they print
  what they found, and how far a check of files placed by hand is holds
  back no model host. A second Ctrl-C now ends at once a model host that
  does not close, which took 10 seconds.
- `wfpy models pull` into a pipe or a file: its lines came all together at
  its end. Each now comes as it is said.
- What `wfpy models pull` says when it does not end as planned:
  - A failure is on stderr whether or not anybody reads stdout, with
    `--json-lines` too where its `end` found no reader. A Ctrl-C after it
    says that the pull had failed.
  - A Ctrl-C before the download began says so. It said that the files the
    download had completed stay in the cache. With `--json-lines` there is an
    `end` then too, and a Ctrl-C while the command starts or ends no longer
    shows a Python traceback, in any `wfpy models` or `wfpy engines` command.
  - A reader that goes once the pull has ended is said to have missed its
    last lines. wfpy said that the pull had stopped.
- A download that wfpy has ended while the disk still writes its file is said
  so, once, and wfpy no longer waits for it twice. Its process is gone as soon
  as the disk answers. wfpy said that it still ran, or nothing at all.
- On Python 3.10, how far a download is was cut to one character on a
  terminal that says no width; it is now taken as 80 columns wide.
- What wfpy does around a model's load and generation is now one code for
  every engine, and six things differ from before:
  - After a picture, the free memory held to `headroom_mb` is read once its
    file is written, as after a video or a sound, not before. The figure in
    the warning can differ by what other programs took or gave back meanwhile.
  - A picture refused as `blank-output` no longer counts as the model's
    largest generation, as a refused video already did not.
  - A generation that made nothing (refused, cancelled or failed) and leaves
    the model loaded gives PyTorch's cache back where one that ended well
    does: on a Mac, under `memory_mb`, and past the budget. On a Mac the next
    generation was measured from the memory the refused one had left, so its
    `peakMb` was too low, and the check that two models fit could rest on it.
  - Out of memory raised outside the pipeline's own call (while an output is
    written, say) is said as `out-of-memory`, with what to do about it. It
    was `failed`. The model stays loaded, as before.
  - A load that fails gives its memory back whatever the reason. It did so
    only where the device was out of memory or the library raised.
  - An engine that names its unfinished downloads by a pattern wfpy does not
    take (anything but `*.` and an ending, or the ending of a model's own
    files, as `*.safetensors`) is told so once in the host's log: a stopped
    download then leaves its unfinished files. No engine of wfpy's does.
- A model's download, its load, and what is said of them:
  - `wfpy models pull NAME --variant V` is new. A run whose agent asks a
    variant that its table does not was refused with a command that fetched
    another one, and was then refused again. The command has it now.
  - `wfpy models pull NAME --revision R` names the revision it fetches. It
    named the table's.
  - `wfpy models pull --lora NAME` and `wfpy models list --check` go by the
    engine of the one model that can take the LoRA, and ask for `--model` where
    several can. They took every LoRA for the hub's. A LoRA's row in the list
    has two new fields, `engine` and `forModel`.
  - `wfpy models inspect --host X` says `host = "X"` in the lines it gives for
    the project's file. Without it a run took the host `default`. With a token
    it gives the lines for your own file too, whatever the variable, since no
    token goes by another host than the one your own file says.
  - The `start` line of `wfpy models pull --json-lines` says with `checkOnly`
    that files placed by hand are checked, and nothing is downloaded yet.
  - A load that waits for another agent's download of the same model waits as
    long as that download moves. It was ended at `load_timeout_s`.
  - A download whose wfpy and host were killed could leave a file it had not
    finished, on a computer with far too much to do. It now waits up to 30 s,
    not 10, for the process that ends it.
  - Out of memory says which memory: the computer's own, with "close other
    programs on it", or the card's. A model that does not fit as it is loaded
    is no longer told to ask for a smaller size.
  - A picture, a video or a sound that could not be written is said with the
    output it is of: `the file of 'Out' was not written: ...`.
  - A library that a model's host lacks is said with the Python that lacks it,
    also where no command can name it.
  - A pull that fails says which engine's words it gives. A command of more
    than 2,500 characters is not printed cut, a line for a shell (`curl ... |
    sh`) that an engine gives as a package is refused as one, and no engine can
    have its own text offered as wfpy's command.
  - `wfpy engines check diffusers`, where a file of that package was lost, says
    to install the package again, at the version it is of. It said to write the
    file.
- Wan 2.2 TI2V-5B's sides are multiples of 32, not 16: its VAE's
  `scale_factor_spatial` is 16, and the pipeline would make 1280x704 of
  1280x720 with a warning only. The engine refused it already; `inspect`
  now says the rule from the configs (`size`'s `multipleOf` and `rule`),
  the proposal's sentence says 32, and the stand-in reads the VAE's config
  and rounds as the library does.
- Six Cosmos pipeline classes build `CosmosSafetyChecker` at their start,
  which without `cosmos_guardrail` raises once every weight is read: said
  before any weight as a package of `CLASS_PACKAGES`, in words that say the
  load, not a prompt, fails, and that, installed, the package downloads
  models of its own that wfpy does not show. A pipeline whose call, the one
  wfpy makes, needs an argument no agent gives (Cosmos 2.5 Transfer's
  `controls`, WanAnimate's, Lucy Edit's, SkyReels-V2 video-to-video's) is
  refused before the download, naming the input (`refusals` kind
  `inputs`); an image class is read by the auto class an image agent calls,
  so Kandinsky 2.2's, Wuerstchen's and Stable Cascade's are not refused; a
  sound model that starts from a sound (Stable Audio 3's audio-to-audio and
  inpainting classes) is refused the same way, since a sound agent gives a
  prompt alone. So is a class whose signature has a default for the input
  and whose call raises without it (the latents of LTX-2's second pass). A
  model that takes no prompt (Marigold's, Stable Video Diffusion,
  `DDPMPipeline`, the image variations, the upsamplers) is refused before
  the download too, saying what it is for. A Wan size whose width or height
  the model does not take is refused before the download too (kind `size`),
  written `1280x720` or `1280 x 720`.
- A model whose class does not do what the agent asks of it is refused
  before its download, not at its load after it (`refusals` kind `task`):
  an image agent given a video model, a video agent with no picture given a
  model that starts from one, a picture model that diffusers makes no
  picture from text with (`FluxFillPipeline`, `QwenImageEditPlusPipeline`,
  `CycleDiffusionPipeline`, `StableDiffusionAttendAndExcitePipeline`), one
  with no form for the picture or the mask it is given, and one that cannot
  be stopped part way through. The check before a run, `models needed`,
  `inspect`, `search` and the load ask one rule, which reads the library's
  classes, and so does `list --check`, but of a folder, whose class a run's
  check asks. A model's note says the tasks its class runs, so a noted
  model still starts no host; one noted by an earlier wfpy is asked of its
  host once.
- LTX-2 makes sound with its video, which a video agent does not keep: the
  run says once, and `inspect` says, that the agent's .mp4 has no sound.
- `wfpy run` no longer ends with `=== Workflow outputs ===` over nothing: a
  workflow with no output port has no such heading. A run whose viewers
  were given files says them, under `=== Files shown by viewers ===` and
  before the outputs, one a line with the viewer's instance path
  (`show_video: /abs/path/fox.mp4`, `child/show: ...` for a viewer in a
  nested workflow), each file of a list on a line of its own (looked for in
  the list's first 10,000 items). Each is noted as the viewer's firing that
  took it ends, and nothing is read for it at the run's end, so every file
  is said, with `--no-queue-trace` too, but one that is gone by then. A run
  resumed from a checkpoint knows the files its viewers were given since,
  and says so: `=== Files shown by viewers since the run was resumed ===`.
  A viewer given a text says nothing, a run that failed or was stopped
  prints what it did, and `run()` called from a program keeps and prints
  nothing of this. The outputs' heading and the run's files are as they
  were.
- What `wfpy run` prints of a finished run never ends it in an error: a
  character the terminal's encoding has not is written escaped
  (`caf\xe9.txt`), where it was a traceback and exit status 1. A file's
  name with a newline or a control character in it is said on one line,
  each such character as `\xNN`, so it makes no line of its own and moves
  nothing on the terminal.
- The line of a file given to a `local` generation agent says its size and
  kind alone (`sound.Video: 266.6 KB (video/mp4)`). It ended `binary: given
  by path, not read`, which is a conversing agent's, though the model reads
  the file. A conversing agent's line and an `http-media` agent's (`read
  and sent to the server`) are as they were.
- A package a pipeline class calls at every prompt outside diffusers'
  check that it is installed is said before the load. Wan's image-to-video
  class (and VACE's, video-to-video's, SkyReels-V2's, Helios's,
  ChronoEdit's and PRX's) calls `ftfy` unguarded, where
  `WanPipeline` guards it: a host without it loaded Wan 2.2 TI2V-5B whole
  (71.5 s, 21.7 GB) and failed at its first prompt with `NameError: name
  'ftfy' is not defined`, the model released as untrusted. The table
  (`driver.CLASS_PACKAGES`) is held to the library's unguarded uses by
  the drift check; the load refuses it (`engine-missing`) before any
  weight, with the line that installs it, and so do the check before a
  run, `wfpy models needed`, `wfpy models list --check` (`refusedAtLoad`'s
  `packages`, or `image-to-video` for the form's need alone) and `wfpy
  models inspect` (`packages`: each class, its form, the package and
  whether the host has it; a form whose class lacks it is refused as its
  load is). `ftfy` is in `wfpy[local]`. A run's check reads the hub's
  index and configs of every model it would download, so a text agent of
  such a class is refused before the download, as `models needed --sizes`
  says. A package present but broken at its import, which a
  look at its spec passes, is said by the load before any weight: it
  imports its classes first.
- The words of a run refused before it starts, and of `models needed` and
  `models list --check` for what a load refuses, are plain: the person's
  agent or model first, what is wrong in words of what they were doing (a
  picture, a dtype, a Python package), what to do with the command to
  copy, then the library's facts after `Detail:`. The same parts are
  fields for a product, `refusals` (`kind`, `agent`, `agents`, `model`,
  `reason`, `fix`, `command`, `check`, `detail`), beside `refusedAtLoad`
  (docs/model-downloads.md); the host gives the facts as
  `refusedAtLoadParts`. The load's refusals of a dtype by part, of
  `options["shift"]`, of a package and of a reference say what to do first
  and the library's facts after.
- `wfpy models needed --sizes` asks the hub what a load of a model not
  here would refuse, as a run that may download it does: it said
  `startsRun: true` where `wfpy run` was refused. Without `--sizes`, which
  asks the hub nothing, such a model says `refusedUnread`.
- `options["shift"] = 0` is refused where the class is made ("more than
  0", as the proposal says), not at the firing; `agentTransports` says
  `minExclusive: true` beside `min`.
- Four faults of the ACP client, the same on `agent-client-protocol` 1.1 and
  1.2. The agent's stderr was never read: asyncio kept 20 MB of it, and an
  agent that wrote more blocked on its next write, its turn silent until the
  stuck detector gave it up (five windows of 300 s by default). It is read
  to its end, and its last 4 KB are in the error of a firing that fails and
  in the `stderr` of `--agent-debug`; the reader ends with the agent on
  every path, an agent that left a process holding its stderr included. An
  agent's text on this path (that tail, its errors, what it says of its
  quota, every line of the ACP client) goes through one door
  (`_agent_text.AgentText`): the secrets masked before any cut (each value
  of the workflow's and the connector's `env`, and of each variable whose
  name has a part such as `KEY`, `TOKEN`, `SECRET`, `PASSWORD`, `PASS`,
  `PAT`, `CREDENTIAL` or `AUTH`, from 8 characters and not a word), as
  written, percent-encoded, JSON-escaped, after a shell's backslash or
  split by a line break; its control characters shown as `\xNN`, never
  run by the terminal; at most 4 KB. A
  `session/update` of a kind the SDK does not know was logged with its
  traceback each time; it is one warning line a kind. The terminal methods
  answered as if a terminal ran, and the answer to `terminal/output` did not
  validate; wfpy advertises no terminal, so each is refused as a method not
  found. The file system methods, which read and wrote any path from wfpy's
  process though wfpy advertises no file system, and the extension requests,
  answered `{}` as if they existed, are refused the same way. A quota pool
  the agent reports used up (`quota/status_update`) was said nowhere; it is
  one warning line a pool and state, and a prompt the agent refuses as
  `Quota exceeded` says it is the quota and is not tried again on the
  OpenCode CLI.
- An ACP agent runs on `agent-client-protocol` 1.1 and 1.2 alike. SDK 1.2
  drops a notification the protocol names and wfpy's client does not
  implement (`auth/status_update`, the new `quota/status_update`) itself,
  where 1.1 refused it and wfpy's wrapper dropped it; a notification the SDK
  has no route for is still dropped by the wrapper, with one warning line
  that names it, on both. `quota/status_update` is now dropped without a
  word on 1.1 as on 1.2. The test that held the SDK's refusal of
  `auth/status_update` as its premise failed on 1.2; the tests now hold what
  wfpy needs of either version, through the connection's own receive loop.
- A run again at a step (`--at-step=N`) replayed a firing that no step
  holds where it should have fired it again with the code as it is: a
  top-level firing that ended as a stop at once wrote the trace, and a
  firing inside a nested workflow whose own firing has no step. Such a
  firing was held by the step's journal position, so the same stopped run gave a different run
  again depending on which thread wrote its journal line first, and its
  record left `firingsEndedPastTheStep` out in one of the two orders (CI,
  once, on Python 3.12). A firing of an actor the trace never shows is now past
  every step: the record names it, a run again fires it again and the
  continuation keeps it.
- A download is bounded by its progress, never by its length. A pull of a
  33 GB model (`image-turbo`, 18 files) that was receiving well was stopped
  at 900 s: `load_timeout_s` counted a download and the load after it, and a
  person had to pull three or four times to get the model. A download (a
  pull, a run's download before a load, a LoRA's) is now stopped only when
  nothing of it has arrived for `download_stall_s`, a new limit of a host's
  table (300 s by default), named in the message with the file that set it;
  the message says to pull again, which goes on from what was kept.
  `load_timeout_s` counts a load alone, the time it spent downloading not
  counted, as the host's `loadMs` already left it out.
- An edit of a file that does not parse ("Add to Diagram" on a file drawn
  as a partial graph, and every other op of the sidecar's edits) answered
  `internal_error` with the parser's text. It is refused with
  `source_does_not_parse`, each fault at its line as the drawing says it,
  and nothing is written.
- The run's event stream sent no `run.finished` to an observer whose
  thread was still writing earlier events when the run closed the stream
  (6 of 25 runs of `test_the_stream_carries_them` beside a load on every
  core): the stream now sends what was published before it closed, and
  the end of a run waits for its observers 1 s at most (not a stop at
  once, whose waits have one deadline, nor an interrupt before the run
  began, handled on the main thread).
- A stop at once removed a cut firing's copies in its look, a call into the
  file system before the stop's deadline was set: a disk that hangs held
  the stop. They are removed on a thread the stop waits for until its
  deadline.
- A nested workflow's `File` output that names a file that is not there (a
  task's path to no file, or a run continued from its journal whose stopped
  run's file was removed or moved) was skipped with a warning, and a later
  firing failed naming the new run's `work/` copy that was never made. The
  producer's firing fails naming the file, as `Error: ...` (`FileGone`); the
  journal is named only where the run continues another from it.
- A run that cannot be continued (`resumeBy` `none`) was printed as
  "stopped, without a checkpoint a resume takes: <folder>", and
  `--resume-from` refused it naming only the checkpoint's reasons. Both say
  it cannot be continued and why, and the line gives the run again at its
  last step (`--at-step`) where its journal holds its inputs.
- The ledger's line (`run-log.jsonl`) says each input's count of tokens in
  `inputTokens`, where it said the values in `inputs` (the record's): a
  stop at once appends it within its bound whatever the inputs' size.
- A run stopped at once while a nested workflow's `File` output was copied
  into its parent's folder left the copy's hidden `.part` in `work/`: the
  look that cuts the firing now removes its copies, and from then on none
  is made or renamed (the copy writes through the file it opened), so the
  process may end at any point after it. The look never waits behind the
  copy's disk: only the check of the cut and the note of a path are under
  the guard both take, and the copy checks the cut again after its `open`
  and its rename, removing what it made.
- A stop at once whose look found a firing closing and whose record's write
  did not keep up ended the process at 1.85 s with no record, no ledger
  line, no line saying the writes were given up, its live files left, and a
  line naming step 0 while the trace on disk held 3: its waits added up to
  the main thread's bound (0.5 + 1.0 + 0.3 s, and 2.9 s where the run's
  thread was writing). They now share one deadline under it (see Changed).
- A firing replayed inside a nested workflow (a continuation, a run again at
  a step) that had written the run's shared context (`@context`) left the
  context as it was: the replay gave the nested plan a store of its own,
  where the live firing writes the parent's. It is now put into the
  parent's store.
- A program that handles a signal through its own wakeup descriptor
  (asyncio's `loop.add_signal_handler`, Twisted, a Qt program's socket)
  lost that signal during `run()`: the run pointed `signal.set_wakeup_fd`
  at its own pipe, to see a Ctrl-C before its handler runs, and read every
  byte there. The byte of every signal but SIGINT now goes on to the
  program's descriptor as it arrives, written as CPython writes it, and the
  descriptor is put back at every way a run ends. Its `warn_on_full_buffer`
  is put back as the default (True): Python has no call that reads it, so a
  program that set False (trio does) is told of a full buffer after a run. A process forked during a
  run (a firing's helper, `multiprocessing`'s fork start) had the run's
  pipe too, so a SIGINT sent to the helper alone stopped the whole run: the
  child of a fork now has the descriptor the process had before the run.
- A node made on a thread a workflow body starts (`ThreadPoolExecutor.map`)
  belongs to no graph, since the graph being built is a context variable,
  and was left out of the run in silence. It is refused at `connect()`, in
  words that name the thread and the cure (a copy of the body's context
  for each call, `executor.submit(contextvars.copy_context().run, Node,
  ...)`, since one context cannot be entered by two threads at once;
  `asyncio.to_thread` copies it). A node the body holds as it returns (a
  local, or an item of a list, tuple, set or dict a local holds) that
  belongs to no graph, which wfpy 1.4 had in its graph where it ran, is
  warned of at the line that made it, whatever thread made it; one held by
  nothing the body holds is not seen.
- A question an agent asked could hide text from the person in characters
  that show nothing beyond the format characters: variation selectors
  (a run of them after an emoji or a letter is a known hiding place), the
  Hangul fillers, the combining grapheme joiner. Each default ignorable
  code point is shown as its escape now, but a selector right after the
  character it selects a form of (an emoji's presentation, an ideograph's
  variant), one only, and a Hangul filler inside a syllable; a zero-width
  (non-)joiner is kept only between two letters of a script that uses it
  (Arabic, the Indic scripts, Myanmar, Khmer, Mongolian), and shown between
  two Latin letters.
- The first Ctrl-C's cancel of a question wrote its byte after it let go of
  the question's guard, so a question closed meanwhile, its descriptor's
  number given to another file, had the byte written there; and its guard,
  a plain lock, could be left held by a Ctrl-C on the main thread. The byte
  is written under the guard the close takes, a guard of the model host
  client's kind.
- A project kept in the home folder itself, with only its `.wfpy`, had its
  `.wfpy/connectors.toml` unread with no word. `wfpy run` and `wfpy models`
  now say it in one line, once, with the remedy (a `pyproject.toml` or a
  `.git` beside the `.wfpy`).
- A question put on the elicit socket said `"run_id": ""`; it names the
  run. With stdout and stderr in one file (`2>&1`), an agent's `start` line
  came after the run's `stopped` line: stdout is a block when it is not a
  terminal, and the stop's lines, the question's prompt among them, are
  now written after what stdout holds.
  Three lines of a stop at once (the record not written within
  `RECORD_WRITE_S`, a record whose write raised, processes that could not
  be listed) and `wfpy run`'s `Error: ...` line still came ahead of what
  stdout held; each now flushes it first.
- The first stop's line (`wfpy: stopping: waiting for ...`) was read after
  the stop had cancelled the run's generations: an `http-media` request,
  which the cancel ends at once, had then left the firings, and the line
  was not said (once in 49 passes of the request's test under load), while
  the record named the firing in `firingsInFlight`. The line names what
  the stop's look, taken before the cancel, found in flight.
- The line of a stop at once named the scheduler's count of steps, read
  after the trace was written: a firing that ended meanwhile (its child
  ended by the stop) had a step in no file, and the line, run as printed,
  was refused (`has no step 4; its steps are 1 to 3`). The line, the
  record's new `error.resumableAtStep` and the refusal's "its steps are 1
  to N" now read one fact, the last step the trace and the journal on disk
  hold whole: a step whose firing's journal line was cut short is not one.
- A firing running when the stop at once was asked could be said `failed`:
  the stop kills the run's processes while it writes the record, and a CLI
  agent whose child it killed ended with an error before the record was
  written (`firingsLeftRunning` said `failed`, CI's Python 3.10 with the
  agent extra), its `agent.message.end` said `failed` and its line
  `FAILED`. How a firing ended is now settled once: by its own end, or by
  the stop at once's look, which settles every firing running then as
  `stopped`. The record's three lists, the event, the agent's line, the
  action's log line and a tool call's result in the shared context read
  that one fact; such a firing is said with no error, is not journalled and
  takes no step (what it gave came of the stop's kill). A firing that
  failed before the stop stays `failed`.
- A tool node given the terminal (`inherit_stdio=True`) that the
  terminal's Ctrl-C ended with wfpy was said `failed`, and the stop's
  `cause`; it is `stopped`. The record's `cause` is a firing that failed,
  never one the stop cancelled or cut: a cancelled question or generation
  that ended first was the cause before, and the task that failed beside it
  was not.
- A conversing agent whose error was of a generation's cancel type was
  said `stopped` in the record while its line said `FAILED`; only a
  generation agent's cancelled request is the stop's, in both.
- What the files of a stop at once said of the queues depended on when a
  firing it cut ended: one that raised after the stop's look gave its input
  back to its queue, and one that returned queued its output, both in the
  trace's `leftovers` if they came before the trace was written. A firing's
  end is now decided once, where its tokens are (`_atomic_firing`): a firing
  the look cut writes nothing at its end, no output, no input given back,
  no journal line, no step, and its entry in the record says the tokens it
  had taken (`taken`, `[{queueId, count}]` as the leftovers name a queue).
  A firing that had ended at the look, its output not yet queued, is waited
  for (`CLOSING_WAIT_S`, within `RECORD_WRITE_S`), so the files hold it
  whole. A resume at `resumableAtStep` gives a whole run's outputs, none
  twice.
- A firing whose body returned and whose journal entry could not be written
  was listed `failed` in the record (`firingsFailedOrStopped`), though it
  happened (its output queued, its input consumed); it is not listed, and
  the write's error is the run's error at the firing's node (a stop's
  `cause`).
- Lines of a run printed with `print` (an input path with nothing there, a
  model left out of the room or an empty worker ended for it, a `.wfpy` not
  read, the stop at once's lines of a record not written) are written by
  `say`, so a library caller whose stream is closed loses the line, not the
  firing or the stop. A stop of `wfpy run`, first or at once, with stdout, stderr or
  both closed, writes its record, trace and (first stop) checkpoint as with
  a reader, ends by SIGINT, and resumes by its record.
- A run resumed from a checkpoint and stopped at once printed a line that
  resumes from that checkpoint again, built from the command's own
  `--resume-from`, while its files named the checkpoint's run by its id
  only: a reader of the files could not resume it, and offered a resume at
  a step that wfpy refuses. The record of a run resumed from a checkpoint
  now says the checkpoint file, resolved (`resumedFromCheckpoint`, in the
  journal's header too), a run resumed at a step the run's folder
  (`resumedFromRunFolder`), and the record of a stop at once says how the
  run is resumed (`error.resumeBy`: `step`, `start`, `resumedFromCheckpoint`,
  `checkpoint` or `none`; `resumableAtStep` only where a resume at a step
  is taken); the line is built from the same facts.
- A stop at once whose record was given up (past `RECORD_WRITE_S`) still
  had its line in the ledger (`run-log.jsonl`), as a run whose folder holds
  a record, or none at all if the process ended first. The line is now
  appended exactly once, by the record's writer or by the stop that gave
  its write up, and says `recordWritten: false` and how the run is
  resumed, as the printed line does.
- A stop at once that came while the run's own thread wrote a first stop's
  files left a checkpoint cut in the middle (it was written in place), or
  a record's or trace's `.tmp`, and no record; the ledger had no line for
  the run, or one naming a checkpoint the folder did not hold whole. The
  checkpoint is now written beside and renamed, as the record and trace
  are, and, past `RECORD_WAIT_S`, the stop gives up on the run's writes
  (none lands after, the file each was writing is removed) and writes its
  own record and trace, with the ledger's one line: every file of the
  folder whole, and the printed line and the ledger's line each resume
  the run.
- `run(resume_from=...)` of a checkpoint cut short, not JSON, or JSON of
  another kind raised the JSON reader's bare error naming no file (or an
  `AttributeError`). It is refused in wfpy's words, naming the file
  (`wfpy run` prints it as `Error: ...`), and no folder is made.
- An agent firing at a stop at once's look whose body had returned and
  whose end was not yet settled was `ended` in the run's events and
  `stopped` in the record: the events' end was published before the end
  was settled. It is published once settled, and the stream's end closes
  a firing still open as its end was settled (`ended` for one still
  closing, as the record says it).
- Only a stop at once's record said how its run is resumed; a first stop's
  line named a checkpoint even when none could be written. Every record of
  a run that did not finish now says `error.resumeBy` (the checkpoint is
  written before the record), the stop's line is built from it, and a
  checkpoint that could not be written is said in one line, not a
  traceback.
- A firing still writing its end past `CLOSING_WAIT_S` of a stop at once
  is listed in the record (`firingsStillClosing`, with what it had taken).
- A firing whose journal entry could not be written queued its outputs
  before its error reached the scheduler, and on a loaded machine a
  consumer could start on them in between: the checkpoint then held the
  consumer's firing and the journal its entry without its producer's. The
  run is now failing from the moment the write fails, and no firing
  starts after it.
- **A nested workflow's work is no longer lost when the disk is full.** Where
  the journal entry of one node could not be written while a nested workflow
  beside it was at work, the nested workflow stopped with what waited in it, as
  it must, and was taken for one that had ended. A resume from the checkpoint
  then said nothing and gave nothing for it (`None` on its output). The
  checkpoint now says that it has not ended, and the resume does the rest of
  its work, once. So it is of a nested workflow in another. A resume from the
  journal was right before.
- A nested workflow's output was moved to its parent's queue by the
  scheduler, after the firing that made it, so a stop at once could find it
  on either queue or on none. A nested workflow's output port now has no
  queue of its own: the firing that makes the token puts it on the
  parent's queue for that edge (one a consumer where the output fans out)
  and queues it at its end, as any output, and a `File` output is copied
  into the run's folder inside that firing, so the copy fails or happens
  with it (a copy that fails fails the firing, its input given back and
  the copy removed); the copy is made beside its name and renamed, so a
  process ended in the middle of it leaves no half file under the name a
  token carries, where before it did. The hand-over of a nested workflow's inputs, and of a
  workflow instance's recorded outputs, is a firing of its own, whole: a
  stop at once that falls in it says the token taken in its record entry
  (`taken`), where before the token was on no queue and in no entry, and
  one that fails names the nested workflow in the run's error.
- A firing that raised stayed in the live file's `active`
  (`run.wf-viewer.live.json`) until the run ended, so a reader saw a
  failed node running while the other firings, or a stop, went on. A
  firing leaves `active` when it ends, however it ends.
- The record of a stopped run named its node by a guess, the last firing
  seen active: with a `cause` (a firing that failed while the first stop
  waited) maybe not the cause's own, and with several firings in flight
  one of them. The `error` of a stopped run now names the cause's node as
  its `entityInstanceName` and `entityInstancePath` (none when there is no
  cause), and adds `firingsInFlight` (the firings in flight when the stop
  was asked, as its line names them) and, beside `stoppedAtOnce`,
  `firingsLeftRunning`. `message`, `cause` and `stoppedAtOnce` are as they
  were.
- The record did not say how each firing ended: after a stop at once, a
  firing of a nested workflow that had failed its output's validation
  while the run waited beside two others was in no file but
  `validation-events.jsonl`, and an IDE reloaded from the record drew
  nothing. The `error` of a failed or stopped run now has
  `firingsFailedOrStopped`: each firing, of any node kind and any nested
  workflow, that failed or was stopped, in the order they ended, then the
  ones a stop at once left running; each `{instance, entityInstanceName,
  entityInstancePath, fire, outcome, error}` as the firing's event says it
  (`instance` the path from the root joined by `/`, `fire` the event's,
  `outcome` `failed` or `stopped`, `error` the first line of a failed
  one's). The entries of `firingsInFlight` and `firingsLeftRunning` have
  the same shape (`outcome` `ended` for a firing a first stop waited for
  and that ended well), made of the same objects, so the three lists and
  the `cause` agree by construction.
- `run.wf-stream.live.json`, the port and token of the run's event stream
  that the IDE reads once, is written beside and renamed, as the other live
  files are: written in place, a reader that saw it as soon as it existed
  could read it empty.
- A failed agent firing was not said in the run's events. The events a
  viewer reads (the wfpy IDE's strip of running agents) had an agent's end
  from its ACP turn only: a firing whose turn ended well and that failed
  after it (a reply its validator refused, the repairs used up) was shown
  done in a run that failed, and a generation, `mock`, `http-media` and a
  CLI agent that does not stream said neither start nor end. Every agent
  firing now says one `agent.message.start` and one `agent.message.end`,
  with `fire` and its `outcome` (`ended`, `failed`, `stopped` by the run's
  stop) and, unless it ended, the first line of its `error`; its
  `stopReason` is `error` when it failed and `cancelled` when it was
  stopped. A firing that asks the agent again says each new turn's start,
  with `turn`. `run.finished` says `status` (`done`, `failed`, `stopped`).
  An agent of a nested workflow, which published nothing, is said under its
  path (`inner/a`). The README's "Follow a run's agents" lists the fields.
- The first Ctrl-C ended the agents and tools it said it waited for. A
  terminal sends a Ctrl-C to its whole foreground process group, and an
  IDE's Stop sends SIGINT to the run's group; an agent's process (the
  `opencode-cli`, `claude-cli` and `codex-cli` commands, an ACP agent) and
  a tool's were in wfpy's group, and one that ends on SIGINT failed its
  firing with "Connection closed" or its exit code. Each child a firing
  waits for (those, a function tool's, `calpy run`, a validator, the MCP
  bridge of the validators, an agent's tool script and tool server, a
  prompt hook, an LSP server, `git rev-parse`, `opencode run --help`) now
  has no terminal: it starts in a session of its own, on every Python, with
  stdin `/dev/null`, so that opening `/dev/tty` fails at once with the
  system's own error and never stops it, stays wfpy's child, and is ended
  by the second Ctrl-C with the run's other descendants. A tool given the
  terminal by `inherit_stdio=True` shares it as on 1.4: wfpy's process
  group and stdin, a foreground program beside wfpy (`stty`, a pager, a
  password prompt work), which the terminal's Ctrl-C reaches too; its
  firing ends as the tool does. Since a kill of
  wfpy's group (an IDE's last press) or a terminal's close no longer
  reaches it, a warden process (`wfpy/_child_group.py`, stdlib only, alive
  while wfpy holds such a child) ends the groups it holds when wfpy is
  gone: SIGTERM, then SIGKILL 2 s later. On Windows such a child is in a
  process group of its own, out of the console's Ctrl-C, with stdin `NUL`,
  and keeps the console; nothing of it is tested there.
- A task whose only action is the one wfpy infers from a method named
  `action` with no return type, and which has an output port, is warned of
  where the class is made, at the method's line (a `UserWarning` naming the
  class, its port and what to write, `-> T` or `@action(consumes=...,
  produces=...)`), and the sidecar's graph carries the same words on the node
  (`inferred_action_without_output`). So are a plain method named `action` on
  a `@source` and any action of a `@viewer`: neither is ever called.
- A Ctrl-C to the process group could start a firing after it: the signal
  ended the firing's own child at once, and on a loaded machine the
  scheduler started the next firing before the main thread ran SIGINT's
  handler; the first stop then waited for that firing (a test's run waited
  60 s). The scheduler now sees a SIGINT the moment it reaches the process
  (`signal.set_wakeup_fd`, for the time of the run).
- Which errors of `wfpy run` lose their traceback is drawn in one place, by
  what the error is: a refusal of a connectors file's setting (`residency =
  "bogus"`) is wfpy's message to the person and ends with `Error: ...`
  (it printed a traceback), and a model host's `bad-request`, a fault of
  wfpy's own client, keeps its traceback (it was hidden).
- A stop at once whose record and trace were not written within
  `RECORD_WRITE_S` left `run.wf-run.json.tmp` or `run.wf-queues.json.tmp`
  half written, and said the run could not be resumed at a step: its
  journal can resume it from its start. The writes are given up and their
  files removed, the line says what is left out without blaming the disk
  alone, and it prints the command that resumes the run (`--at-step=0`, or
  the trace's last step when the trace is whole).
- The line that resumes a stopped run runs as printed from any folder: the
  workflow file and every option that is a path are absolute (it mixed
  absolute and relative paths), and every option with a value is one word,
  `--flag=value`: `--agent-cli-claude-args=--verbose` was printed as two
  words, which argparse refused.
- A `.wfpy` folder below a repository's `pyproject.toml` or `.git` no longer
  replaces that root on the import path: a workflow importing a package of
  the repository's root failed with `ModuleNotFoundError`. `wfpy run` puts
  both folders on it; the connectors' root stays the nearest. A file named
  `.wfpy` marks no project for any reader (one reader took it), and a
  `.wfpy` in the home folder, above it, or in a folder that holds the user's
  configuration folder makes no project: the IDE writes one in whatever
  folder it opened, and the home folder made a project refused the user's
  own `download = true`.
- `wfpy run` refuses a command line no run can do with one line, `Error:
  ...`, exit status 1 and no traceback but with `--verbose`, and leaves no
  run's folder: an input the workflow does not have (it failed the run, with
  a checkpoint, a record and `Unknown workflow input port`), a
  `--resume-from` that is no stopped run's, an `--at-step` past the journal
  or without `--resume-from`, inputs given to a resume, an `--out-dir` or a
  `--work-dir` that cannot be made. A `--resume-chat-from` or
  `--resume-context-from` that is no file, read as none before, is refused
  too, and an input given no value is said on stderr (the run goes on).
  `run()` raises what it raised, with the same words but for the unknown
  input's, before it makes the run's folder.
- The first Ctrl-C ends a question an agent puts to the person (`ask_user`,
  an ACP agent's permission request), at the terminal or on
  `--elicit-socket`, at once: it waited up to `--elicit-timeout-ms` (ten
  minutes). The firing is stopped by the run's stop, not failed, and a
  resume asks again; the terminal shows the prompt ended, then the stop's
  line. An ACP agent's question is answered that no answer will come, and a
  permission request is refused.
- Two runs at once in one process share nothing. A `@tool`'s process, an
  agent's CLI process and its tools, a skill's script and a validator get
  their own run's `WF_RUN_OUT_DIR` in their environment, and wfpy stages an
  agent's files in the firing's run: each had the run started last. The
  process's variable is gone once the runs end (it named the first run's
  folder when two had overlapped). Two workflows built at once on two
  threads (two runs, or nested workflows firing in parallel) each connect
  into their own graph: a builder's `connect()` could go into the other's.
- `wfpy run -i Name=value` reads the value by the type the workflow
  declares for the input. A `str` input is the text as typed: `-i
  Prompt=inputs` typed in a folder that has `inputs/` gave the prompt the
  folder's absolute path, and `-i Prompt=1.5` the float 1.5. A `File` input
  is a path (an existing one made absolute, as before), never a number; an
  `int`, a `float`, a `bool`, a `list` or a `dict` is read as one, and a
  text that is not one is refused before the run starts, with a message
  naming the input and the type and no traceback. An input of another type,
  or of none, is read as before. `run(inputs=...)` reads a text value of a
  number, `bool`, `list` or `dict` input the same way. A `str` input given
  one whole JSON string, as the IDE sends every `str` input, is that string
  (`"hello world"` had kept its quotes), and so is the `str` of a union and
  a `Literal` of strings (`"a"` for `Literal["a", "b"]`); no other type
  decodes one. `X | None` takes `null`, and the empty text unless `X` takes
  a `str`; a union is read by its members, the first that reads the text,
  `Literal` by its values, a `list`, `tuple` or `dict` with its items
  checked where the type names them; an `int` is ASCII digits and a `float`
  a finite number. A `str` input is never read as a path: a
  `Union[int, str]` input given `inputs` had become the folder's path. An
  `Any` or `object` input is read as an input of no declared type, as
  before (a number, JSON, the absolute path of a file or folder that
  exists, or the text). A `File` input (a folder `File`, a `Resource` of
  kind `file` or `folder`) is its path made absolute; one that names
  nothing is given too, a file the run is to make, and one line before the
  run says nothing is there (`wfpy: input 'X' names /abs/path, where there
  is no file; the run is given that path`). A leading `~` or `~user` of a
  `File`, folder or `Path` input is read as a shell reads it, since a shell
  can leave it (zsh's `-i Picture=~/x.png` had become `<cwd>/~/x.png`); an
  input of no declared type reads it so when the path it names exists, and
  a `str` input is untouched.
- The line that resumes a stopped run names the run's folder: it gives
  `--out-dir` the stopped run's, so that the resumed run's folder goes
  beside it, and keeps the other options the run was given (its inputs and
  its `--run-id` aside), after a first stop (`--resume-from`) as after a
  stop at once (`--at-step`). A run resumed from a checkpoint records the
  inputs the run had (`"inputs"` of `run.wf-run.json`), where it said `{}`;
  stopped at once, it cannot be resumed at a step, and its line resumes
  from the checkpoint it started from, where it gave no command.
- The folder that holds `.wfpy` is a project root by itself: a project with
  neither a `pyproject.toml` nor a `.git` above it was not found, its
  `.wfpy/connectors.toml` not read, and a model name its workflow wrote was
  taken as a hub id, so the run tried to load a model nobody named. The
  import path of `wfpy run`, the connectors and models, the templates, a
  workflow instance's project and the skills' search find it alike.
- A firing that failed with wfpy's own message (a load a host refused, a
  model not in the cache, a bad option, a host that died or passed a
  bound, an `http-media` request's failure) ends `wfpy run` with that
  message on stderr and exit status 1, with no traceback of wfpy's wait
  for it but with `--verbose`. A task that raises keeps its traceback.
- An agent's question at the terminal (`ask_user`, and an ACP permission
  request) shows the model's control characters as their escapes instead
  of writing them: a question could move the cursor over the line that
  says whose it is and write a prompt of its own, set the window's title or
  write the clipboard. Every format character of Unicode (the zero-width
  space, the word joiner, the byte order mark, the soft hyphen, the tag
  characters, which spell a sentence no terminal draws) is shown as its
  escape too, but a zero-width joiner or non-joiner between two letters
  (Persian, the Indic scripts) or, the joiner, between two emoji of one
  sequence, which ordinary text needs.
- A stop at once writes the run's record and trace beside the end of the
  processes the run started, and waits for them 1 s at most
  (`RECORD_WRITE_S`): a slow disk kept those processes running until the
  write ended, or until wfpy ended without them ended. A record not written
  in time is said, and the run is then not resumed at a step.
- A nested function workflow runs with the arguments its parent's call
  gives it (`c = child(k=5)`, by keyword or by position), each instance with
  its own, at any depth, in a run, a resumed run and a run replayed at a
  step. Before, its body was called with no argument when the plan was
  built, so it ran with its defaults and the call's arguments were dropped
  without a word. A call the child's `def` does not take is refused when the
  parent's graph is built, in the words a task's parameters are refused in
  (`child() got unexpected parameter(s): 'z'`, `child() missing required
  parameter 'k'`). `wfpy plan --format graph` says them on the node as it
  says a task's (`parameters` with `value` and `expression`,
  `definitionParams`), and `--hierarchy` elaborates each instance with its
  own.
- A `connect()` of two ports already connected (`connect(a.Out, t.In)`
  written twice) is refused when the graph is built (see Changed), and the
  drawing has one edge for the pair. Before, each
  `connect()` made a queue of the same id: every token was sent into both,
  the node read the first, and the other's token was left under the id of
  the queue read, without a word; a boundary output had each token twice,
  and a run replayed with `--at-step` from 1 on gave no output, its tokens
  put into the queue that was not read. Two connections whose queues would
  still share an id (a node named `WF` beside a port of the workflow of the
  same name) are refused when the plan is built.
- The graph says a port's extension: `"ext": ".png"` beside `"type":
  "File"` in each port of `wfpy plan --format graph`, of the sidecar's
  static graph and of the document of a file that does not import, absent
  for a port that declares none. A port's extension is its declaration's,
  by `ext=` or by its type (`Port[File(ext=".md")]`, `File(ext=...)` in
  `inputs=` / `outputs=`), its own or inherited. The static graph leaves out
  an `ext` written by a name (`ext=PNG`). Before, nothing said it, and an
  editor could not tell a viewer of pictures from one of text until a run's
  file came.
- A node's port takes the extension of its type: `Port[File(ext=".md")]`
  is `Port[File](ext=".md")`. Before, the type's extension was dropped
  without a word: the run named the port's files without it, an agent wrote
  and staged them as `.txt`, a generation agent refused
  `Port[File(ext=".png")]` as no image, and the graph said no `ext`. A port
  given two extensions that differ (`Port[File(ext=".md")](ext=".png")`) is
  refused when the class is made, naming the port and both.
- `wfpy plan --format graph --best-effort` of a file that does not import,
  where the workflow drawn is written as a class (named by `--workflow`, or
  the first by name), draws that workflow, its boundary ports and the
  `connections` it writes, as the runtime does. Before, it drew another
  workflow of the file in its place, under the id `wf:workflow`, and a
  workflow's port as its source text in quotes (`'Doc'`).
- The sidecar's graph names a node made in a `connect()` (`connect(Src().Out,
  p.In)`) as the runtime does, `src`, `src_1`, ..., in its node, its edges'
  ids and the warnings' texts. Before, it had no such node, and its edges
  and warnings said `Src(value=2).Out`.
- The sidecar's `connect` and `checkConnection` refuse a connection the
  workflow already writes (code `duplicate_connection`, the line of the
  `connect()` in `details.line`, and a message an editor can show: `a.Out is
  already connected to b.In at line 20. ...`). Where a node's name is bound
  more than once (in two branches, or again further down) only the block the
  new `connect()` goes in is read. Before, `connect` wrote the second
  `connect()`.
- A node belongs to one graph, the graph of the workflow body that made it, and
  `connect()` refuses an end on a node of another graph, at its line, naming
  the node, the graph it belongs to and the boundary port as the way across
  (`connect() at flow.py:12: s.Out is a port of a node of parent's graph, not
  of child's, ...`). Before, a sub-workflow that reached a node of its parent
  (handed in a dataclass, an attribute, a list, by a closure) wired the
  parent's own object, one node in two plans, and the run's output was wrong
  without a word (`{'Direct': [4], 'Out': None}`). A node made at import,
  outside any workflow's body, is refused the same way: it was one object in
  every graph and every run that used it, its state kept from one run to the
  next. A call with `instance=` and arguments is refused: the instance never
  runs its body, so the arguments were dropped while the graph said them.
- Whether a value is a node, or a module's attribute a workflow, is read
  from what it is (its type's `TaskMeta`, a `WorkflowDef` it holds), never
  from an attribute an object answers for any name: a `MagicMock` or an
  object whose `__getattr__` answers every name is neither, as an
  argument of a sub-workflow, a local of a workflow's body, a module's
  attribute (`wfpy run`, `wfpy plan`) or the target of `run()`.
- A run's checkpoint and journal record the wfpy that made them
  (`wfpyVersion`). A resume of a run whose graph is not the one the source
  gives now says, for a run of another wfpy (or of one before 1.5.0, which
  recorded none), that this wfpy's graph of the same source can differ (a node
  made without a name and a node bound to a second name are named otherwise)
  and to run the workflow again from its start, instead of blaming the wiring.
  A checkpoint or a journal of a run before 1.5.0 is refused so whenever its
  graph had a node made without a name or a node bound to a second name.
- The sidecar's `exportWorkflowGraph` draws a workflow written as a class:
  its `Ports`, each with its `ext`, and the `connections` it writes as name
  pairs. Before, it was refused (`Workflow function not found`).
- The sidecar's `updateDefinitionParameter` reads a signature as Python
  does: positional-only (before `/`), positional-or-keyword, `*args` or a
  bare `*`, keyword-only, `**kwargs`. A parameter that exists is changed
  where it is, whatever its kind (`*rest: int` too; a default for it is
  refused, `variadic_default`), and a rename renames the body's uses of
  it (refused, `parameter_name_taken`, where the body uses the new name).
  A new parameter goes where no call changes what it binds: keyword-only,
  the last of them, where the signature has `*args` or a bare `*`;
  otherwise the last positional-or-keyword one, and a parameter without a
  default after a bare `*` written for it where a positional parameter has
  a default. An edit Python would refuse (`duplicate_parameter`,
  `parameter_order`), or after which a call of the file binds an argument
  to another parameter or no longer binds (`call_binding_changed`, which
  names the call, its line and what moves; a spread is read for every
  length and key it could have), is refused and nothing is written; the
  result of every edit compiles (`invalid_signature` otherwise). Before,
  `tag` (keyword-only) of `def child(k=1, *rest, tag="d", **extra)` was
  written a second time before `*rest`, a file that no longer imported; a
  new `x = 0` went before `*rest`, and `child(1, 2, 3, z=9)` gave `2` to
  `x`; a new `y` without a default was `internal_error`. A plain class's
  `__init__` is edited the same way, and one with no `__init__` of its own
  but a base or a decorator (a dataclass) is refused
  (`init_made_elsewhere`), where before an `__init__` that hid the made
  one was written. A task's field renamed is refused where a node of the
  file gives the old name (`call_binding_changed`), and its methods'
  `self.<old>` are renamed with it; a new field (which has no default) is
  written with a warning for each node of the file that does not give it
  (`parameter_not_given`).
- An accepted `updateDefinitionParameter` never changes what a use of the
  callable does. The edit reads every use of the callable's name in the
  file, and of each class that takes its `__init__` or its fields from it:
  the calls of a subclass, its `super().__init__(...)` and
  `Base.__init__(self, ...)`, and the calls of each name bound to it (`h = g
  = f`, in any scope) are bound as the callable's own; where the file uses
  it in a way the edit cannot read (passed as a value,
  `functools.partial(f, ...)`, kept in a list or an object, a decorator,
  `cls(...)` in a classmethod), an edit that could change a caller (a
  rename, a parameter without a default, one a positional argument could
  reach) is refused with that use's line (`call_unread`), and one that
  cannot (a keyword-only parameter with a default, a default, a type) is
  written. A rename renames each binding of the old name in the body (an
  import's name, written `as <new>` where it had none; a `match` capture; a
  function inside that declares it `nonlocal`), and is refused with the
  line where the body binds it by a `def` or a `class`, by `import
  pkg.sub`, or reads names by their text (`locals()`, `eval`). An
  `__init__` is no longer written into a class whose instances a
  `__new__`, a metaclass or a `NamedTuple` makes (`init_made_elsewhere`, in
  words that name what to edit; a `@workflow` class is said to take no
  parameters), and a call refused for a class given its first `__init__` is
  named at its own line. A call that spreads too many arguments to be read
  is `call_unread`, as the code was documented, not `call_binding_changed`.
  Before, renaming `Base.b` was written and `Sub(1, b=2)` then raised;
  adding a required `x` to `Base` broke a subclass's `super().__init__`;
  renaming a task's field broke a subclass's nodes; `partial(f, b=2)`,
  `h = g = f`, `ns.f(...)`, `fs[0](...)` and `cls(...)` raised at the run
  after an accepted rename; a nested `import os as a` was renamed while its
  reads were not; a `nonlocal` read of the parameter was refused as a fault
  of the signature; and a name another scope binds (`def apply(f): f(1,
  b=2)`) was read as a call of `f`.
- The static readings follow what the run follows: a workflow called by a
  module-level alias of it (`alias = child`) is a node of `child`, with its
  ports (before, a node of no kind with none); a node a helper function
  returns (`e = helper(8)`, `return child(n)`) is drawn, named `e` (before,
  not drawn); and a name bound to another's node (`q = p`) is that node,
  its connections drawn and its wiring warned of (before, both edges on
  `q` were left out).
- A node is named by one rule, the same in the run and in every reading of the
  graph (`wfpy plan --format graph`, the sidecar's graph, the drawing of a file
  that does not import, the `--best-effort` drawing of a workflow whose build
  raised): the name the statement that makes it binds it to (`p = Up()`, `p: Up
  = Up()`, `(p := Up())`, `a = b = Up()` gives `a`, `e = helper(8)` where the
  helper returns the node it makes). A later second name never renames it (`q =
  p`, a loop variable, a tuple). Where that name no longer holds the node when
  the body returns (`p = Up(); q = p; p = Up()` gives `q` and `p`), or the
  statement binds no single name (a loop's list, a comprehension, a call's
  argument, a tuple), the node takes, of the names that still hold it, the one
  bound first in the body's text, and with none the name it was made with; a
  name the body writes wins over a name a node was made with, which is numbered
  on (`up_2`). Before, the run took the order of the builder's locals, which
  put a name a closure captures last and counted a name written earlier for
  something else (`last = None; p = Up(); last = p` was `last`); the sidecar's
  graph gave two nodes of one name, each edge on both, for a name bound again;
  and a node made in a `:=` or in a `for`'s list was not drawn. A static
  reading that does not follow the flow that names a node (a name bound or
  deleted inside an `if`, a loop's body, a `try` or a `match`) withholds its
  name and says why on the node (`nameWithheld`, code `name_withheld`), and
  draws no edge through that name.
- A block of a workflow's body the static readings do not read (the body of a
  `for`, a `while`, an `if`, a `try`, a `match`, a `with` on one line, a `def`
  or a `class` written in the body) says so where it writes anything of the
  graph (a `connect()`, a node made): the sidecar's graph has a warning in its
  `errors` (code `block_not_read`, at the block's line: "The connections
  written in the `for` at line 20 are not read without running the file: this
  drawing may lack them."), which does not make it `partial`, and each node the
  block uses carries the same code; the document of a file that does not import
  (`wfpy plan --format graph --best-effort`) says both. Nothing is drawn for
  such a block, and a block that writes nothing of the graph says nothing.
  Before, a connection written inside a `for` was missing from the drawing
  without a word.
- A call of a workflow's body is a node of the static readings (the sidecar's
  graph, the document of a file that does not import) only where it can make
  one, as the reader of the unread blocks says, so that a block's warning and
  the drawing count the same calls. A call known to make none (a builtin, the
  standard library: a function, a class such as `Path`, a module's attribute
  such as `os.getcwd`; wfpy's own names that are no node's type, such as
  `Port[str](...)`; a method of a value; a class or a function of the project
  that is no node's type and writes nothing of the graph, a dataclass included)
  is no node: no edge through its name, no entry in the names the edit ops
  know, and an edit that names it (`connect`, `checkConnection`,
  `updateNodeParameter`, `deleteNode`, `renameNode`, `moveNode`) is refused as
  `unknown node: n`. Before, `n = len("abc")`, `where = Path("x")` and `home =
  os.getcwd()` were each a node beside the run's, and a `connect()` from a name
  bound to `plain(2)`, a function of the file, drew an edge to no node. A call
  whose type is not known (a name a package outside the project binds, a name
  of the body) is drawn as before, since withheld it would drop its
  connections, and says so on the node (`metadata.diagnostics`, code
  `type_not_read`). A class with wfpy's `@source` or `@context`, one whose
  decorator is wfpy's under another name (`agent as ag`), and the call of what
  a factory returns (`factory(...)()`) make a node, inside a block as outside
  it. What a call makes is read in the text the sidecar holds, and a file with
  a syntax fault in its repaired text, so a file being edited, or one with a
  fault, says its unread blocks too (before, it said nothing); its
  `syntax_error`s come first in `errors`.
- `wfpy plan --format graph`, `--hierarchy` and the drawing of a file that does
  not import list a workflow's nodes as the sidecar's graph does: its own
  inputs, then its outputs, each by name, then its nodes in the order the body
  makes them, whatever they are named. Before, a node renamed to the name the
  body binds it to (every named node but one whose local is its class's name in
  lower case, and a nested workflow's node) moved to the end of the list. The
  order a run fires its nodes in, and its checkpoint, journal and queue trace,
  were already the body's and are unchanged.
- A nested workflow's node says the `*args` and `**kwargs` its body ran
  with, read only, in `meta.variadicParameters` (`name`, `"variadic":
  "positional"` / `"keyword"`, `type`, `value`), not in `parameters` or
  `definitionParams`, whose every name an editor offers to set; with
  `expression`, the call's own text of the arguments each takes (`2, 3`,
  `z=9`), in the runtime's graph and in the two static readings (the
  sidecar's `metadata.variadicParameters`, and `meta.variadicParameters`
  of the document of a file that does not import), which say no `value`.
  `expression` is left out where the source does not say which arguments
  they take (`child(*xs)`, whose elements may fill `k`; `**kw` for
  `**extra`), and for a node a helper function's call makes (its text is
  the helper's, not the workflow's); a spread that all goes to `*rest` is
  written as itself (`1, *xs` gives `*xs`). The sidecar's
  `updateNodeParameter` and `createNode` refuse to write such a parameter
  by its name (code `variadic_parameter`, `'rest' of c is *rest of
  child(...): ...`): before, `rest` set on `c = child(1, 2, 3, z=9)` wrote
  `rest=(4, 5)` into the call, and the run got `extra={'z': 9, 'rest': (4,
  5)}` without a word.
  The refusal of too many positional arguments says `takes 0 positional
  parameters but 1 was given`.
- A node made without a local name (in a comprehension) is named from its
  definition: a sub-workflow by its workflow (`child`, `child_1`), not
  `workflowinstanceproxy`, and the first task of a child no longer
  `self`. A checkpoint or a journal of a run that named them the old way
  is refused on resume as a changed graph.
- The second-producer warning is said at the line of the body's call for a
  `connect()` written in a helper, and at the `connections` line of a class
  workflow. The sidecar's graph no longer says it, nor a duplicate connection,
  where one name is bound to two nodes, and keeps both edges there.
- The line of a dict returned without its port's key says, for a port
  whose token is a dict (`Port[dict]`), `To send a dict through 'Out',
  return {'Out': value}.`, not to return the value itself.
- Before Python 3.13, building a workflow no longer parses its file once
  for each node of a class: the line of a node's class is read from the
  parse of the file that its ports' reading keeps, once for each version of
  the file. In a file of 6,700 lines on Python 3.10 the four nodes of a
  workflow took 2.4 s before its first firing.
- `wfpy run` whose output nobody reads any more (an IDE's window closed
  while it stops the run, a `wfpy run x.py | head -1`) runs as it does
  with a reader. A print to the pipe with no reader raised
  `BrokenPipeError` inside the firing in flight, wfpy's own line at its
  end or the task's own print: the firing was lost, a Ctrl-C's stop was
  no longer the stop asked (its record named the broken pipe as its
  cause), no trace was written, and the interpreter's flush at exit ended
  the process with 120. Now the first write that finds its reader gone
  (`EPIPE`, `ECONNRESET`; `EIO`, `ENXIO` for a terminal hung up) points
  that descriptor at the null device, for the rest of the process: the
  firing goes on, the record, trace and checkpoint are written, and the
  process ends by SIGINT after a stop and with 0 after a finished run.
  With no signal the run goes on to its end. A child started after that
  inherits the null device; a tool's output, which wfpy streams through
  its own, is read to its end. A library caller of `run()` keeps its own
  streams: there wfpy's own lines are lost rather than the firing they
  are printed in, a tool's output is still read to its end (its stream
  thread stopped at the first failed write, and a tool that printed more
  than a pipe holds then waited for ever), and a task's own print fails
  as the caller's stream fails. Of 300 runs whose pipes were closed at an
  instant drawn over the run, with no SIGINT, one or two, none ends with
  120, each leaves its record and trace, and each gives its output once
  (resumed where it was stopped); before, 231 ended with 120 and 189 gave
  an output twice.
- A firing happens whole or not at all. One that failed after it had
  queued its output (the line printed at its end, an overlay's record of
  its second output port, a tool's result put in the shared context, an
  agent's debug files) was given back its input and kept its output: its
  checkpoint held both, and a resume fired it again, so its output came
  out twice. Now a firing's outputs are held until the firing has
  returned, and queued only then; a firing that fails before that leaves
  none of them, gives back its input and puts back its fire count and an
  agent's firing without input (a resume did not fire such an agent
  again). Its journal entry is written before its outputs are queued, so
  that a consumer's entry always follows its producer's; an entry that
  cannot be written leaves the firing done (its outputs queued, its input
  consumed, an agent's turn not asked again) and fails the run after it,
  as before. A firing replayed from the journal holds to the same, and a
  nested workflow's output whose copy into the run's folder fails fails
  the firing that made it. What an action did besides its tokens (its task's fields,
  a conversation, the shared context, files) is not undone, as when the
  action raises.
- A Ctrl-C during `wfpy run` no longer leaves a run that never ends, a
  `RuntimeError: cannot release un-acquired lock` in place of the interrupt, or
  a lock of a queue or of the process held: it was raised on the main thread,
  which ran the scheduler, at any of its instructions (in about one point in
  ten, by a test that raises it at each). The main thread now only waits.
- A partial file that a download opened as it was being stopped is
  removed, on Linux and on macOS. The host's stop of a download and wfpy's
  end of a host's group stop the process, wait until it is stopped, read
  the files it holds open, kill it and remove them; a file it opened after
  the read was left. On Linux the wait read `/proc/<pid>/stat`, which is
  the state of the process's first thread only, while a download is many
  threads (the hub downloads with a pool of eight): it now waits until
  every thread (`/proc/<pid>/task`) is stopped. Of 300 stops of a process
  whose four threads open files, about one in ten had a file the read
  missed; none now.
  macOS says a process is stopped from the moment it is sent SIGSTOP,
  before a thread of it that was in the kernel has finished its system
  call: there the files are now read every 10 ms until two reads agree
  (a Mac saw a file missed in 2 of about 1,220 stops); the macOS part has
  not yet run on a Mac.
  On Linux, a disk that takes long to open a file (a busy spinning one, a
  network drive) no longer leaves one either: the wait has the whole time of
  the stop, 2 to 3 seconds, where it gave up after half a second. While the
  disk does not answer, a Ctrl-C can therefore take about 3 seconds to end a
  download, where it could take less than one. The removal of the files after
  that has no time limit, as before: it takes as long as the disk does. A
  second Ctrl-C makes `wfpy run` give it up, and one more than 5 seconds
  after the second makes `wfpy models pull` do so. Files can then stay, and
  the command still ends only once the disk has answered the removal it was
  in. Of two downloads that end with
  their model host, one that the disk holds no longer takes the time of the
  other. On macOS the files are read again after each
  removal, which waits for a slow disk as the opening of a file does. A disk
  that takes longer still than the stop can leave one, and so can, on macOS,
  one that takes more than 10 ms while the download has no other partial
  file open. A kill from outside wfpy of the model host and its download
  together still leaves the files, as before. A download whose model host was
  killed or crashed is stopped
  the same way. It removed the files it had open and ended, while its other
  threads went on and opened more: it now starts a small process that stops
  it, removes its files and ends it, as the host does. That process is given
  no token, and shows the path of the model cache in `ps` while it runs, for
  about 0.2 seconds. Where the system can
  start no process, it ends as before. Nor does such a download ask its
  server for the file once more before it ends.
- An agent on `transport="http"` with an OpenAI-shaped provider (`openai`,
  `openrouter`, `ollama`, or any other but `anthropic`) sends one system
  message, first: the agent's prompt and the runtime instruction joined
  by a blank line, as the CLI transports join them. It sent them as two
  system messages, which a chat template that takes a system message only
  at the start refuses: `mlx_lm.server` serving a Qwen3.5 model answered
  every request with `404 {"error": "System message must be at the
  beginning."}`. An agent whose prompt is empty sends the instruction
  alone, where it sent an empty system message before it. A conversation's
  history, a validator's retry and a tool round hold to the same; a
  history restored with system messages of its own (wfpy never records
  one) has the first of them first, with its keys and its parts, and the
  text of each later one added to it, in order, a text equal to one
  already there left out. The Anthropic request is unchanged.
- A reply of an `http` agent that was cut at the token limit (`length`,
  `max_tokens`), stopped by the provider (`content_filter`, `refusal`),
  paused by Anthropic (`pause_turn`) or that has no text is said, in one
  line naming the agent (`[wfpy][agent] w (Writer) warning: the reply was
  cut at the token limit, its text only in its reasoning (finish reason
  length, 4096 completion tokens); the limit is the server's (wfpy's
  request sets none), and a model's thinking can use it all`), as
  `replyEnd` in the firing's debug meta, as `replyEnds` beside the
  agent's `chatHistory` in the run record, the checkpoint and the journal
  (each with its firing's `fireCount` and the index of its `message` in
  that `chatHistory`; the history's messages are as before, so a run of
  an earlier wfpy that resumes them sends nothing new), and in the
  message of an output parse failure or a validator's retry it leads to.
  The line says whose limit it was where wfpy knows: its own `max_tokens`
  of 4096 for Anthropic, the server's for the others, and the thinking
  wfpy's request asks Ollama for (`"think": true`). It is a warning: the
  firing gives what it gave before. A thinking model whose reasoning used
  every token a server allows gave an empty output with exit 0 and no
  word. A reply whose only content is a tool call goes to its tool round
  as before and is not said to be empty. An ACP agent's stop reason
  `max_tokens` or `refusal` is said the same way, and `max_turn_requests`
  as its turn's limit on model requests; an ACP or CLI agent's reply with
  no text is not (such an agent may write its outputs as files). A
  summary of a chat history with no text is a failed summary (the history
  is trimmed, as on any failure), and one cut at wfpy's limit of 1024
  tokens for a summary is kept; each is said once in a run, in the same
  line naming the agent.
- The sidecar reads a workflow file as Python reads it, and writes it back
  as it was. It read and wrote every file as UTF-8 text with LF line ends,
  so an edit damaged a file in another form: a file with a `# -*- coding:
  latin-1 -*-` line was written in UTF-8 (its `café` read back as
  `cafÃ©`), and one whose bytes are not UTF-8 was refused as an
  `internal_error`; a file with CRLF line ends came back with LF; and a
  file that starts with a UTF-8 byte order mark could not be edited at all
  ("source changed during rewrite"). A file is now read by PEP 263 as the
  compiler reads it (the byte order mark, else the coding line of its
  first two lines, else UTF-8), and written back in its encoding, with its
  byte order mark and its line ends: a line the edit keeps, or writes over
  line for line, keeps its own end, and a line it adds takes the end most
  of the file's lines have. An edit that brings a character the encoding
  has no bytes for is refused (`unencodable_character`), and so is an edit
  of a file whose bytes its codec does not give back alike
  (`lossy_source_encoding`, as cp932 can); an edit of a file Python cannot
  read is refused in one sentence (`undecodable_source`,
  `unknown_source_encoding`). By default the sidecar also refuses a write
  whose file, before or after, holds bytes that are not UTF-8
  (`non_utf8_bytes`): an editor that reads the file back and writes it as
  UTF-8 text, as the IDE's undo does, would replace them. A caller that
  reads and writes files as bytes sends `nonUtf8Writes: true` in the op's
  `args` (the sidecar's features say `nonUtf8Writes`); a value other than
  `true` or `false` is refused (`invalid_non_utf8_writes`). A file with a
  byte order mark, CRLF or CR line ends, or a coding line and bytes that
  are all UTF-8, is edited without it. A refused edit writes nothing.
  Every op that writes, and every file it writes (the workflows a renamed
  port is followed into, a package's `__init__.py`, a class made from a
  template), goes through the same reading and writing
  (`wfpy._source_bytes`); a save that fails, or is interrupted (a
  `KeyboardInterrupt`) between its first copy and its last rename, removes
  its copies and puts back the files it had already written, and a
  package's `__init__.py` keeps its mode; a second interrupt while it does
  so, or a process killed outright, can still leave a copy beside a file
  or some of the files written and others not. A package export that
  cannot be written is said in the reply (`diagnostic.warnings`) where it
  was left out without a word. The drawings read a file alike: the graph
  export, the drawing of a file that does not parse, `wfpy plan --format
  graph --best-effort` and the reading of the project's other files, so a
  latin-1 file is drawn at its lines; a file Python cannot read is drawn
  from its bytes read as UTF-8, with the reason once, at its line. `wfpy
  run` and `wfpy plan` leave a file to Python's import, and load a latin-1
  file where they raised `UnicodeDecodeError`; when the import refuses a
  file the reading cannot read either, they end with Python's error on one
  `Error:` line. The revision of a file is computed over its text, as
  before: an ordinary file (UTF-8, LF, no byte order mark) is written,
  drawn and answered byte for byte as before, and a CRLF file keeps the
  revision it had.
- An `acp` agent whose model gives no answer says which model it was and
  why. OpenCode 2.4 retries a model it cannot reach for about a minute, then
  fails the prompt (`ECONNREFUSED: Unable to connect`). The firing then fell
  back to the OpenCode CLI, which called the same model, and said only
  "OpenCode CLI invocation failed: exit code 1"; the log said "Error during
  stuck detection". It now fails without the CLI, with the model of the
  session and the reason the agent gave. An agent that names no model
  (none of the agent templates does) is told that it ran on the default
  model of the ACP agent's own configuration, and where a model can be
  named: on the agent, on the connector it ran on, or, when it ran on none,
  as the `model` of a `[connectors.opencode]` table in a connectors file
  (the user's or the workspace's, both named). Each error OpenCode retries
  after is logged as a warning when it comes, and `acpSessionModel` in the
  response of `--agent-debug` names the model. Another ACP failure still
  falls back to the CLI, and when the CLI fails too, its error says what ACP
  failed with. A turn that fails now ends for the run's observers
  (`agent.message.end`, stop reason `error`), as one that answers does.
- An `acp` agent runs in the environment of the run, as the agent of a CLI
  transport does, with the workflow's `@config` env and then the `env` of
  its connector on top. The ACP SDK kept only `HOME`, `LOGNAME`, `PATH`,
  `SHELL`, `TERM` and `USER` of it: a provider's API key in the
  environment, `XDG_CONFIG_HOME` (where OpenCode reads its configuration),
  a proxy or `OLLAMA_HOST` reached neither the agent nor the tools it ran.
- A picture, or any other binary file, on a `File` output port of an agent
  no longer ends the run. The step that writes the real MCP status into a
  generated file read every output file as text, and a file that is not UTF-8
  raised. Such a file carries no comment line to stamp and is now left as it
  is. The Plotter template hits this on every run.
- An `acp` agent keeps its conversation when its connector cannot resume a
  session. From its second firing a stateful agent names the session of its
  last one, and the history was then left out of the prompt. A connector
  that does not offer `session/load`, or whose load fails, opens a new
  session instead, so the agent had neither. Such a session is now sent the
  prompt with the conversation in it, as a firing with no session is. That
  prompt is not cut to the length a command line takes: an ACP request
  carries it in its body, and the conversation is bounded by the agent's
  context budget already. `acpSessionResumed` in the response of
  `--agent-debug` says which it was.
- A resumed run gives an agent back its conversation (its history, as the
  requests of its next firings, and its CLI sessions) only when the agent is
  stateful in the code being run and the saved state is its own: written
  by a stateful agent of the same class, at the same place. `--resume-from`
  (a checkpoint, and a resume at a step through the journal) gave back
  every actor's, and `--resume-chat-from` that of any stateful agent of the
  same name, a nested agent included. An agent that was not stateful keeps
  its history to be shown, and its last session is one firing's: resumed
  into a stateful agent, its history became a conversation and the session
  was resumed. The checkpoint, the journal and the run record now say for
  each agent whether it was stateful and its class (`stateful`,
  `entityName`). A saved state from before this says neither, and a resume
  from it starts each stateful agent afresh, which `--resume-chat-from`
  now says per agent. A checkpoint entry that carries no conversation (an
  agent that had not fired) leaves the agent as it is, so a conversation
  restored by `--resume-chat-from` in the same run stays.
- An edge to a workflow's own port is deleted whatever the quotes its name
  is written in. The IDE names the port `'Out'`, and `deleteEdge` matched
  the text of the `connect(...)` arguments, so the edges of a file written
  in double quotes, `connect(summary.Out, "Out")`, were refused as not
  found: the agent chat of wfpy-ide failed to delete them 27 times in one
  turn. The two ends are now compared as what they name, a port's name as
  a string, a node's port as the same expression but for whitespace.
- The sidecar writes strings in double quotes, the quotes of a file a
  formatter keeps. `connect` wrote a workflow's port and `createNode` its
  parameters with `repr`, so a diagram edit put `connect('In', topics.In)`
  and `child(instance='../wf-out/r1')` into such a file. One writer serves
  the sidecar and the graph export: a control character is written as an
  escape, a lone surrogate (which a UTF-8 file cannot hold) as `\ud800`,
  and a float that is not finite as `float("inf")`, not the unbound `inf`.
- A file whose first workflow is a helper another of its workflows calls
  runs, and is drawn, on the workflow that calls it. With several workflows
  of its own, a run took the one none of the others calls; a call counts in
  the scope Python gives it (a comprehension's, a lambda's or a nested
  function's own name hides a call only inside it, a class's names do not
  reach its methods or the comprehensions in its body, decorators and
  defaults are no call of the workflow), by another name the module gives a
  workflow (`short = helper`, until the name is bound again), and through a
  plain function, one defined under a top-level `if`, `try`, `with` or loop
  too.
  With several entries a run still asks for `--workflow`; `wfpy plan` draws
  the first entry by name, never a helper, as the drawing read from the
  source does.
- The start line of an agent's firing says what the agent runs through. It
  named a provider and a model for every transport, read as the HTTP
  transport reads them, so an agent that runs over ACP or through a CLI and
  names no model was announced with `provider=openai, model=gpt-4o` while
  Codex, Claude Code or OpenCode answered with the model of its own
  configuration. The line now names the transport, for ACP the connector (or
  the command given in its place), and a model only where the firing tells
  the agent one: `start: transport=acp, connector=codex, timeout=...`. The
  HTTP transport's line is unchanged. A reader that takes the provider or the
  model from this line (wfpy's IDE does not) finds them only for HTTP now.
- An update of an ACP tool call is named as its call. A run event of a tool
  call takes its name from the tool's own name where the agent sends one,
  else from the call's title. Only the tool's own name was kept for the
  call's updates, so a call announced by its title alone had an update that
  says only how the call ended reported as `"name": "tool"`. Codex sends such
  calls (a command that needed a permission, a tool of an MCP server). Such
  an update is now named by what its call said last: the tool's own name,
  else the last title, else the last kind. An event that brings the tool's
  name or a title is named as before. One that brings a kind alone is named
  by its call's title where there is one, the kind being the last resort.
- The `claude-cli` and `opencode-cli` transports give their agent no stdin.
  `claude --print` and `opencode run` read a stdin that is not a terminal to
  its end before they answer, and `claude` adds what it read to the prompt.
  wfpy passed its own stdin on, so a run started by a parent that keeps the
  pipe open (an IDE, a supervisor, `something | wfpy run`) waited for that
  pipe on every firing, up to the agent's timeout, and what was piped to wfpy
  became part of the question. Measured with a line and a pipe held open for
  25 s: `claude-cli` answered after 32.2 s, and with the word the line asked
  for; `opencode-cli` after 35.1 s. Both now answer as with stdin closed
  (2.5 s and 6.7 s). The `run --help` that wfpy reads from OpenCode is given
  no stdin either.
- A workflow file loads though a folder beside it is closed to the user.
  To keep a workflow's own packages ahead of ones already imported, the
  loader looks for `__init__.py` in every folder of the workflow's search
  paths, the project root among them. Before Python 3.14 `Path.is_file()`
  raises `PermissionError` under a folder the user cannot search, so one such
  folder in the project root stopped `wfpy run` and `wfpy plan` for every
  workflow below it. The measured case: an empty `/tmp/.git` (left by a
  tool) makes `/tmp` a project root, and `/tmp` holds systemd's
  `systemd-private-*` folders. A folder wfpy cannot look into is now read as
  no package, there and in the search for an ancestor's `src` package. A
  closed `src` folder of an ancestor stopped the same two commands and the
  sidecar's answer about the Python environment.
- The `codex-cli` transport says what to do when Codex refuses to run where
  it is started. `codex exec` runs only in a git repository or a directory
  Codex trusts; elsewhere it ends at once with "Not inside a trusted
  directory and --skip-git-repo-check was not specified", which names an
  option of a command line that a person who runs Codex through wfpy does
  not write. The firing's error now adds the two ways out: start the run
  inside the project's repository, or pass the option with
  `--agent-cli-codex-args=--skip-git-repo-check`
  (`agent_cli_codex_args="--skip-git-repo-check"`). The `=` is needed there:
  the argument parser does not take a value that starts with `--` after a
  space. wfpy does not add the option by itself; the guard is Codex's.
- An ACP turn that the agent ends with the stop reason `cancelled` is a
  failed firing. Codex ends its turn so when a permission request is refused
  (`--agent-cli-acp-permissions reject`, or a "no" in the IDE), instead of
  going on without the tool call. wfpy took the sentence Codex had written
  before the request for the firing's reply, and the run ended with exit
  code 0 and that sentence on the output port. The error now names the agent
  and the refused request, and the firing is not run again through
  `opencode run`.
- A turn's answer is not lost to the stuck detector before Python 3.12.
  `asyncio.wait_for` drops a cancellation that reaches it while its result is
  ready: the detector's monitor, cancelled at the end of a turn with the
  turn's last event just in, went on, waited a whole window, and its
  `TimeoutError` became the firing's error, with an empty message. The
  monitor waits with `asyncio.wait`.
- A stateful agent's later firing does not publish the session's history as
  its own. An adapter that replays the conversation on `session/load` (Codex
  does) had every earlier message and tool call published again as
  `agent.message.delta`, `agent.tool_call` and `agent.tool_call_update`
  events of the new firing.
- A monitor of the stuck detector whose window ran out is no longer left with
  an exception nobody read ("Task exception was never retrieved" in the log
  of a run that succeeded).
- A `codex-cli` firing does not pass the run's own stdin on to Codex.
  `codex exec` appends a piped stdin to its prompt and waits for the pipe to
  end: behind a parent that keeps it open (an IDE, `something | wfpy run`)
  the firing waited for it, up to its timeout, and what was piped to wfpy
  went into the prompt.
- An answer that lands while the stuck detector cancels the turn is kept. A
  turn that ended by itself in the instant its budget was spent, with
  `session/cancel` on its way, had its answer dropped and the firing failed
  as "Agent stuck". A turn that the agent ends at the cancel (stop reason
  `cancelled`) is still a stuck turn.
- The stuck detector ends its turn when its caller is cancelled: the agent is
  sent `session/cancel`, and the prompt and the monitor have ended when the
  cancellation goes on. They were left running until the event loop was closed,
  and the agent was not told. The agent is given half a second to be told: on
  Python 3.10, where the whole event loop is cancelled at an interrupt, the
  notice cannot be written and the run ends without it.
- An agent with `ask_user=True` on ACP may use the `ask_user` tool it is
  served. The tool policy line of an agent without native tools told it
  "Do not use external tools, shell commands, or MCP", and `ask_user` is
  served over MCP. The line now leaves that one tool to it, when it is
  served (the run has a way to reach the user).
- The checks an ACP agent is told to run on its own output
  (`output_validators`) name the port each one checks and the file the agent
  saves that output to: the name of the port with its extension, in the
  working directory (`Code.py`, `Plot.png`). They said "the kernel" and
  `kernel.cpp` for every agent, so an agent asked for a Python module was
  told to run `py_compile` on `kernel.cpp`. Each command is given as a shell
  line, quoted (a script given to `python -c` is one argument), in a fenced
  block, and the repair message asks to fix "the output".
- The ports of a class are read in the order the class declares them, and
  a port written over several lines no longer stops the import. wfpy took
  the order from the text of the `Ports` class, each line split at its
  first `=`. A port written as a formatter writes a long one, `Zed =
  Port[str](` with `direction="in",` on the next line, made the decorator
  raise `AttributeError: type object 'Ports' has no attribute 'direction'`,
  and so did a port under an `if` that is not taken. A class whose source
  could not be read (made by `exec` of text, or a script read from stdin)
  had its ports in alphabetical order. That order is the order of the
  arguments of an inferred `action` method, the prompt of a generation
  agent with no template, the ports an agent is given, the inputs and
  outputs of a class-based workflow, and the ports of `wfpy plan`. The
  order is now the one the class's namespace keeps, with a source or
  without. The source gives only the line of each port, from wfpy's own
  parse of the class under a name whose warnings wfpy ignores, so that an
  invalid escape in a `Ports` body is not warned of again at each import.
  Some orders change for a class that imported before:
  - A port assigned twice is where it was first assigned: `[Zed, Alpha,
    Out]`, where it was `[Alpha, Zed, Out]`.
  - Two statements on one line are both in their place: `[Zed, Alpha, Out,
    Beta]`, where it was `[Zed, Out, Alpha, Beta]`.
  - A port bound by `A, B =`, by `A = B =`, by an annotated assignment or
    by `:=` is in its place, where it came after the others, in
    alphabetical order: `[Zed, Alpha, Out]`, where it was
    `[Zed, Out, Alpha]`.
  - A port set on the class after its `class` statement is in the order it
    was set: `[Zed, Alpha, Out, Yak, Bee]`, where it was
    `[Zed, Alpha, Out, Bee, Yak]`.
  - Before Python 3.13, the second of two classes of one name in a file has
    its own order, where it had the order of the first, or failed.
  The limits of the lines a port is given, and of what the sidecar draws,
  are in the pull request.
- The rewrite turned `true`, `false` and `null` into Python only at the top
  level of a value given to a decorator's keyword: a boolean or `null`
  inside a dict or a list (`mockOutputs`, `lspServers`, `outputValidators`)
  was written as JSON, which Python does not read. They are turned at any
  depth, in the keys and values of a dict display and the items of a list,
  tuple or set display. A name in a call, an attribute or a subscript is
  the file's own and is left as written, and so is a camelCase key inside
  a value.
- A merge of an MCP server that the file configures copied the comment
  above its last entry above each new entry, and moved the comment on the
  last entry's line to the new last one. Each comment stays where it is.
- The sidecar's edits left files that fail and answered `ok`. What changes,
  with no edge refused for its nodes that was written before and ran:
  - A connection to a name the workflow binds nowhere was written when an end
    came as an object (`from_port`/`to_port`, the form an editor sends when a
    person draws, moves or pastes an edge), and the file failed with a
    `NameError`. It is refused in every form: `unknown node: <name>`, or, for a
    node the drawing shows and no line names (one of `[Take() for ...]`), a
    sentence that says so and gives the line to write. A node whose name the
    code uses again is refused with a sentence that says that.
  - A connection was written above the line that makes a node it names
    (`x: Make = Make()`, `with open_one() as x`, `x = Make()` below a
    `connect()`), and the workflow failed with an `UnboundLocalError`. It goes
    below what makes both nodes. Where a block that may not run makes one (an
    `if`, a loop, a `try`, a `match`), it goes below that block, and the
    reply has a warning that says so (code `node_not_sure` in
    `diagnostic.warnings`). Of a name the body gives more than one node, the
    last is connected, which is the one the drawing calls by it, above a line
    that gives the name something else (`x = 3`, `import os as x`). A connection
    is refused where no run has both nodes in one place: one is made below the
    body's `return`, or the two in two branches of one `if`. An expression that
    names a tuple's item, an alias or a loop's target, which the check of two
    expressions refused, is taken.
  - `moveNode` left the connections of a node above the block it was put in:
    they go below it, however many there are. An edit that would leave another
    line above a node it uses is refused, or has a warning where that line is
    in a block that may not run. The `expressions` of `createNode` follow the
    rule of a connection for the names they read.
  - `connect` wrote `connect` in files that do not import it: a `NameError`. It
    uses the name the file imports, or adds the import.
  - An edit that added a name to a `from wfpy import (` of many lines put it on
    one line and dropped its comments, a `# noqa` with them. The name gets a
    line of its own, and every other line stays as it is.
  - `checkConnection` answered `connection_ok` for every form but an id, for a
    request with no end at all, for a file `connect` may not write and for an
    `expectedRevision` that is no longer the file's. It answers what `connect`
    answers to the same request.
- A model host that ended as it started could lose the reason it gave. The
  error said `exited with status 3` and nothing of the host's last lines,
  which say why (a library that is not installed, a path that is not
  there): about one start in twenty on a busy machine. wfpy now starts the
  thread that reads a host's log before the one that sees the host's end,
  so that the end always finds the log's reader to wait for, and that
  reader reads what is left in the log once it has seen the host gone
  (it returned without a last read where the host wrote and ended
  between two of its looks).

### Documentation
- A task's folder for the files it makes: the run's, which
  `wfpy.run_out_dir()` gives the firing, under `wfpy run`, `run()` and a
  resume alike (the README and the actor-authoring skill). The skill also
  says that a copy wfpy makes of a file a task sends keeps the file's
  suffix and takes a name of wfpy's (`<node>__<port>__<firing>`), even for
  a file from outside the run, and that a file in the run's work folder is
  handed on as it is, its name kept.
- A Codex session is opened in its own CLI with `codex resume <id>` (a
  subcommand, not an option). The README names it with the `claude` and
  `opencode` commands, and the `resume` line of a connectors file that gives
  it to an IDE which does not know it yet.
- Five more examples, 13 to 17, the workflows that the README of wfpy-ide
  records at work: a workflow used as a node of another (13, with the
  `triage.py` it imports), an agent that writes an HTML file and a viewer
  that opens it (14), a graph of eleven nodes for trying the layouts (15), a
  one-agent workflow to grow with the agent chat (16), and a writer and a
  critic in a loop bounded by an editor task (17). They run offline with
  `transport="mock"` and are executed by `tests/test_examples.py`, which can
  now hold a `File` token against the text of the file it names. Nothing in
  wfpy changed for them.

## [1.4.1] — 2026-11-24

One deprecation and the fix that led to it (#94). A port declared without
`direction="in"` or `direction="out"` still works and is now warned of where
it is declared; wfpy 2.0 will refuse it. The sidecar, which took such a port
for an input whatever its name, reads it as the runtime does. Nothing that
ran stops running. Read the Deprecated entry before running a suite with
warnings turned into errors.

### Deprecated
- A port declared without `direction="in"` or `direction="out"`:
  `Port[T]()`, the bare `Port[T]`, `direction="inout"`, and any other value.
  Nothing in the runtime treats such a port as two-way. Its side is read from
  its name (`out`, `output`, `result`, `report` and `summary` are outputs,
  every other name is an input), so `Verdict = Port[str]()` is an input with
  nothing to say so. wfpy now warns where such a port is declared, with the
  class, the port and the direction to write to keep what the workflow does:
  a `FutureWarning`, since Python hides a `DeprecationWarning` of a file that
  `wfpy run` loads. Every workflow that ran still runs and gives what it
  gave; only a run that turns warnings into errors (`python -W error`) now
  stops at such a port. wfpy 2.0 will refuse it. The sidecar's graph
  (`wfpy.exportWorkflowGraph`) says the same on each node of a class that
  declares one: a `metadata.diagnostics` entry of severity `warning` and code
  `port_without_direction`, with the runtime's text and the place of the
  declaration. The node is not `isErrored` and the graph is not `partial`.
  The graph says it for the classes of tasks; a workflow written as a class
  is warned of by the runtime alone, and with `inputs=` or `outputs=` the
  direction it is told to write is the one they give. The README's minimal
  example, which was written with two such ports, now states them.

### Changed
- The sidecar op `createEntityPort` asked for the direction `inout` writes
  the side the runtime would take the port for by its name
  (`direction="out"` for `Summary`, `direction="in"` for `Extra`), and no
  longer `direction="inout"`, which is now deprecated.

### Fixed
- The sidecar took a port declared without a direction for an input
  whatever its name, where the runtime takes one named `out`, `output`,
  `result`, `report` or `summary` for an output. A connection out of one
  (`connect(a.Out, b.In)` with `Out = Port[str]()`), which runs, was refused
  by `checkConnection` and by `connect` with `invalid_source_direction`, and
  its edge in the graph of `wfpy.exportWorkflowGraph` was flagged as an
  error, which also made that graph `partial`. For a connection such a port
  now has the side its name gives: the side the runtime takes it for, the
  side the graph draws it on, and the direction the new warning says to
  write. A port's own name counts (`Port[str]("Result")` is an output). A
  port that is an input by its name is still refused as a source, and an
  output as a target, as a port that states its direction is.
- A direction written by a name (`direction=OUT`) was read by the sidecar
  as no valid direction, and a connection out of such a port was refused.
  The name is not followed, so no connection is refused for that port.

## [1.4.0] — 2026-11-24

A workflow file has a diagram while it is broken. The sidecar's static graph
has ports and the workflow's own inputs and outputs, a file with a syntax
fault is drawn from a repaired copy of its text, and `wfpy plan --format graph
--best-effort` draws a file it cannot import, with the error on the nodes it
belongs to. Two of these change what a reader of the graphs meets, and both
are under Changed: the static graph lists `wf-input` and `wf-output` nodes
before the instances, and the `plan` command answers a file that does not
import with exit code 0 and a `partial` document, where it ended on the
traceback. The release also has the sidecar op `reorderEntityPorts`, the
reasoning level of an agent over ACP, and the fixes made since 1.3.2 to the
edits an IDE writes through the sidecar and to OpenCode 2.

### Added
- The sidecar op `reorderEntityPorts` (`RewriteEngine.reorder_entity_ports`):
  a definition's ports in a given order, written into its source, for an
  IDE that lays a diagram out with its ports reordered against crossings.
  Ports are named as the diagram names them (`Port[int]("Output")` is
  `Output`). A class's port lines in `class Ports` move, each with the
  comment directly above it and the one after it; every other line (a
  docstring, a constant, a section's header comment, blank lines) stays
  where it is. A `@workflow def`'s `inputs=` and `outputs=` dict entries
  move in the same way, the commas and line breaks staying in place. An
  order that leaves out a port, names one the definition does not have, or
  names one twice is refused, as are ports sharing a line or declared twice
  and a dict comment that would have no line to go to.
- The reasoning level over ACP: an agent's `reasoningEffort` (or
  `variant`) is set on the session where the agent offers a config option
  of category `thought_level` (OpenCode 2's `effort`: minimal, low, medium,
  high, xhigh, max), matched by value then name. The level is looked up in
  the options the agent sends back after the model is set, since a model can
  bring its own levels. An agent that offers none logs it and runs at its
  own level, as before. Claude Code's connector offers one too
  (`claude-agent-acp` 0.108.0: default, low, medium, high, xhigh, max), so a
  level on a Claude Code agent, which was ignored, is now applied.

### Changed
- The static graph of a file (`wfpy.exportWorkflowGraph`, which reads the
  file and runs nothing) is one a reader can draw. It gave the nodes of a
  workflow and the edges between them, but no port for an edge to end on:
  an IDE that falls back on it when the file does not import (a misspelt
  name, a failing import) drew the nodes and nothing else. Three things
  are added, and the keys it had are as they were:
  - Each node has `ports` (`id`, `name`, `direction` of `in` or `out`,
    `type`, `role`, and the `location` it is declared at). They are read
    from the `class Ports:` of its class, followed through the project's
    imports and to a base class, from the `inputs` and `outputs` of a
    nested workflow (of the one a factory builds for `flow = make()()`),
    and from wfpy for `loop` and `if_`. A direction the source leaves open
    is settled by name, as the runtime settles it. A port a connection
    names that the class does not declare is there too, so its edge has an
    end. The `id` of a port is the `portId` the edges already carry.
  - The workflow's own inputs and outputs are nodes, as in the graph
    `wfpy plan --format graph` gives: `wf:input:<name>` of kind `wf-input`
    and `wf:output:<name>` of kind `wf-output`, one port each, every
    declared one and any a connection only names. They are listed first,
    inputs by name then outputs by name, as that graph lists them. A reader
    that took every entry of `nodes` for an instance now meets these. A
    name the workflow assigns (`src = a.Out`) is a local and makes no such
    node. An input and an output of one name share the port id `wf:<name>`,
    the `portId` the edges had: the side of the edge end tells them apart.
  - A `loop` or `if_` node has the `label` the runtime names it by (`loop`,
    `loop_1`, `if`); its `id` stays the name the source binds it to.
  On every tutorial and advanced example the static graph is now the graph
  the runtime builds: the same nodes, the same ports with their direction
  and type, the same edges. What is not done: a node a workflow makes in a
  Python loop or a comprehension is still not seen, and a port is not
  judged, so one a class does not declare is drawn and not flagged.
- A node written in a tuple assignment (`author, reader = Author(),
  Reader()`) is a node of the static graph. It was not seen: the graph of
  such a workflow had no nodes, and `connect` and `checkConnection`
  answered `unknown node` for a name the workflow binds.
- A file with a syntax fault has a static graph. Neither `ast` nor libcst
  gives a tree for a file with one bracket left open, so
  `wfpy.exportWorkflowGraph` answered with no nodes and no edges, and the
  diagram of a file under edit went blank at each keystroke that left it
  unparsable. The export now draws from a repaired copy of the text
  (`wfpy._source_repair`): each statement Python refuses is replaced, the
  rest is the file's own, and every line keeps its number. The graph is
  `partial`, and `errors` has a `syntax_error` for each fault with the
  message, the line and the column Python gives. A node or an edge written
  on a faulty line is still drawn where the start of its statement can be
  read (`scale_a = Scale(scale=2` is the node `scale_a` of `Scale`,
  `connect(a.Out b.In)` is the edge) and is flagged with `isErrored` and
  `errorMessage`, a node under `metadata` and an edge under `meta`. The
  copy is for drawing: nothing is run, the file is not written, and every
  other op still refuses a file that does not parse. What is not done: a
  string left open in a file that holds a workflow as text can let lines of
  that text be read as code.
- `wfpy plan --format graph --best-effort` draws a file it cannot import.
  The command imports the file before anything else, and that import was
  outside what `--best-effort` covers: a misspelt name, a failing import or
  a syntax fault ended it on the traceback, with no graph. Such a file is
  now drawn from the source. The static reading of the file goes through
  the runtime's own exporter, so the document has the ids, the ports, the
  edges and the scopes of the one the runtime gives when the file does
  import (held on every tutorial and advanced example), and it is `partial`
  with the error in `errors`: the exception at the last line of the file it
  went through, or each syntax fault at its line and column. The document
  follows the runtime where a file departs from the plain case: a port goes
  by the name it is declared with (`Port[T](name="...")`), a direction left
  open is `inout`, a `@source` or `@streamblocks` node has its kind, a name
  bound in both branches of an `if_` is two nodes, and with no `--workflow`
  the workflow drawn is the one the command takes when the file imports.
  `--workflow` with a name the file has nowhere is `not found`, as it is for
  a file that imports. Without `--best-effort` the command fails as it did.
  What is not the runtime's: a node's parameters are not in its `meta`, and a
  class defined on both sides of an `if` is read as the one written last.
- An error is on the nodes it belongs to, in the static graph of the
  sidecar and in the document of `wfpy plan`. An error in the body of a task
  class (a misspelt name in a port, a syntax fault in an action) flags every
  node of that class; one on a statement of the workflow flags the node or
  the edge that statement makes; one elsewhere flags nothing and stays the
  file's. A flag is `isErrored` and `errorMessage` (under `meta` in the
  document, under `metadata` for a node of the sidecar's graph). The error
  is reported once, in `errors`, at its own line: a flag is no second
  report. A syntax fault in a task class of another file is said the same
  way on the graph of the workflow that makes nodes of it: the graph is
  `partial`, the error has the path and the line of that file, and the nodes
  of the class are flagged. The class is read from the repaired text of its
  file, so without this the drawing looked whole with a port missing.

### Fixed
- The `syntax_error` of a static graph is at the line of the fault. It was
  at the line libcst stops at, which is one or two lines further on (line
  65 for a bracket left open on line 63), and its message was libcst's list
  of the tokens it expected. It is now the line, the column and the message
  of `python file.py`.
- A syntax fault in the file of a nested workflow no longer takes the
  diagram of the workflow that uses it. The parent's graph came back empty,
  with the fault reported at a line of the parent file. The parent is now
  drawn whole, and the nested graph under `children` is the one that is
  `partial` and carries the error, with its own file's path.
- An IDE that writes `@agent`'s `mcpServers` back no longer loses what the
  file configures. The graph export gives the servers configured on an
  agent (`mcpServerConfigs`) as values, and their env by name only
  (`envKeys`: env values are often secrets, and never leave the process;
  args and url are given as they are). On an annotation merge the update
  is the agent's whole list of servers, each once, known by name. One
  written as its name is the file's dict for it, as written (what it
  computes included). One written as a dict (the fields the IDE changed)
  is the file's dict with those values in it, laid out as it was, every
  other entry kept, `env` among them. A dict for a name the file does not
  configure is a new server (a renamed one is one); an `envKeys` is not
  written, and a dict with no name is refused. Servers given as a literal
  `mcpServerConfigs` move into `mcpServers` and the argument goes (one the
  update leaves out is left out); a computed one stays as written, and a
  server written as a dict that the file does not configure is refused
  while it does (it may be one of those, edited). Refused, not overwritten:
  a `mcpServers` the file computes, or a server in it; a file that gives
  an argument under both its spellings, or configures one server twice (the
  run takes one of them); a write of `mcpServerConfigs`.
  An agent written `@wfpy.agent(...)` is treated the same, under either
  name the merge finds it by. An MCP server's args are exported as text:
  one that is not a string (a `Path`) made the whole export fail.
- An `@agent` given no reasoning level had the text `"None"` as its level
  (`str(None)`): `opencode-cli` was started with `--variant None`, and the
  graph export showed `reasoningEffort="None"`, which an IDE wrote back into
  the file. No level is now no level, and so is a level written `"None"`
  (that spelling: `"none"` is a level some models take).
- The graph export carries `connector`, `mode` and `askPermissions` when the
  decorator sets them, so an IDE shows an ACP agent's settings as written;
  `usePrompt` is false for a prompt the agent is told not to use
  (`use_prompt=False`). `@agent` takes `askPermissions`, the camelCase
  spelling the export uses, beside `ask_permissions`.
- Merging arguments into a decorator (`mergeDefinitionAnnotationArgs`, an
  IDE's Save):
  - matches an argument whatever its spelling: `useSkill` replaces
    `use_skill` and keeps the file's spelling and place, a second spelling
    of the argument replaced is removed, and on `@agent` `reasoningEffort`
    is `variant`; an argument neither updated nor removed stays as written,
    and one argument given twice under two spellings is refused;
  - takes `argRemovals`, the arguments to take out: a list of names, and
    anything else is refused (a bare string would be read letter by
    letter). A name given to update and to remove is updated;
  - lays appended arguments out as the call is written: one per line and
    indented as the others, the closing parenthesis where it was, and each
    comment, on an argument's line or on the lines above it, staying with
    that argument (or going with it when it is removed), in a call whose
    commas open the lines as in one whose commas end them. The argument
    after a removed one that opened a line takes its place there. A call
    left with no argument is `@agent()` (its comments kept on lines of
    their own), not a bare `@agent`; a bare `@agent` with nothing to add is
    left alone. The sidecar declares `features.mergeArgRemovals`.
- OpenCode 2 over ACP: an agent's `mode` is applied again. OpenCode 2
  offers the mode only as a session config option (`build`, `plan`), not
  in the session's `modes`, so a `mode="plan"` agent ran in `build` with a
  warning that no mode was offered. The ACP client now sets a mode through
  the config option with id or category `mode` where the agent offers one,
  and through `session/set_mode` otherwise (Claude Code); either way the
  mode is matched case-insensitively.
- OpenCode 2 over the CLI (`opencode-cli`): `opencode run` dropped
  `--variant`, so every agent with a reasoning level failed with
  "Unrecognized flag: --variant". wfpy reads whether `run --help` offers the
  flag, with the environment the run gets (the workflow's `@config` env
  included), once per command and PATH; a help that cannot be read is read
  again at the next firing. Where the flag is gone, the level goes in the
  model, `provider/model#variant`. An agent that names a level but no model,
  or a model that names another level, gets a warning and
  `opencodeVariantDropped` in its debug record.
- A decorator written without parentheses keeps its comments when a merge
  (`mergeDefinitionAnnotationArgs`) gives it its first argument (#82). The
  merge wrote a new decorator in place of `@agent  # note`, and the comment
  on its line and the comment lines above it were lost. The arguments now
  go into the decorator that is there, laid out as in an empty `@agent()`:
  on one line, where two arguments given to a bare `@agent` were written
  one per line.
- The merge finds a decorator written with its module, and a decorator on a
  function (#83). `@wfpy.agent(...)` on a class, and `@workflow(...)` or
  `@config(...)` on a `def`, answered `Definition not found for annotation
  merge`. A decorator is now matched by its name, with `annotationName`
  given as `agent` or as `wfpy.agent`, on the class or the function that
  `entityType` names. What is written keeps the form the file uses, and a
  file that writes `@wfpy.agent` is not given a `from wfpy import agent`.
  `removeDefinitionAnnotation` finds a decorator the same way. A method is
  not found by either: `entityType` names no class, and two classes may
  each have a method of that name. `updateDefinitionAnnotation` is not
  changed: it matches a decorator written as a bare name on a class.
- An empty decorator call written over lines (`@agent(` and `)` on two
  lines) gets its first arguments one per line (#84). The first argument
  was written at the decorator's column, with the closing parenthesis right
  after it. Each argument is now on a line of its own, indented as the
  call's comment lines are (four spaces when it has none), with a comma
  after the last, and the closing parenthesis stays on its line. A comment
  on the opening line stays there, and comment lines inside the call stay
  above the first argument.
- An edit that writes a text an IDE gives as a value wrote any Python
  expression as given, also one that is not one value where it is written
  (#81). `mcpServers="a", "b"` and `path=*y` left a file that no longer
  parsed, with the sidecar answering `ok`; `wfpy.loop("a", "b")` and
  `model="m", *rest` parsed, with an argument nobody asked for. A tuple
  written without its parentheses is now written with them
  (`mcpServers=("a", "b")`, and `("a",)` for `"a",`), and a text that is not
  one value with them either (`*y`) is refused with `invalid_expression`.
  This holds for a node's parameter (`updateNodeParameter`, the
  `expressions` of `createNode`), a decorator's argument
  (`mergeDefinitionAnnotationArgs`) and the decorator itself
  (`updateDefinitionAnnotation`), the two ends of a `connect`, the condition
  of an `if_`, what a `loop` iterates over, and the type of a workflow's
  port (`createPort`). The type of a class's port, inside `Port[...]`, is
  written as before: a tuple needs no parentheses there. The merge also
  refuses an argument whose name is a keyword or not an identifier
  (`class=1`), with `invalid_argument_name`.
- Merging arguments into a decorator refuses an argument that one of wfpy's
  own decorators does not take (#85), with `unknown_argument` and a message
  that names the argument and the decorator. The graph export lists
  `useLsp`, `useMcp` and `lspServerConfigs` among an `@agent`'s arguments,
  for an IDE to show, and the merge wrote any name it was given: sent back,
  each left a file that failed as it was imported (`agent() got an
  unexpected keyword argument`). The names a decorator takes are read from
  its signature. A name that is another spelling of an argument the
  decorator takes is that argument: the export names `@tool`'s
  `inherit_stdio` `inheritStdio`, and a new argument given so was written
  as given, which `tool()` refuses. It is now written `inherit_stdio`; an
  argument in the file keeps its spelling, unless the decorator refuses
  that one. The decorator is asked as the file writes it: `@agent` where
  the file imports it from wfpy or binds it not at all, `@wfpy.agent`
  where `wfpy` is the module (`import wfpy`, `import wfpy as wf`). One
  that the file defines, or takes from elsewhere (`@mylib.agent`), is not
  asked, nor would one that takes `**kwargs` be. A name in `argRemovals`
  is not asked either: taking out an argument the decorator refuses
  repairs the file. The export is unchanged, and still does not say which
  of its entries are for display only.

## [1.3.2] — 2026-11-23

One fix, to what decides that a port carries a file (#75), and a folder of
advanced examples. The fix changes which ports are file ports: read its
second paragraph before upgrading a graph whose token types are files by
their name only.

### Added
- Advanced examples (`examples/advanced/`): workflows that write workflows.
  An `@agent` emits a workflow file as a token on a `File` port, and a `@tool`
  node of the same graph runs it with `wfpy run`. Five examples: the pattern
  in three nodes, a recursion down to a base case, a generated graph that
  follows the folder it was written for, the pattern as a sub-workflow that a
  generated workflow may use in turn (so the depth of the runs follows a
  folder tree), and a repair loop in which a `@task` runs the candidate and a
  failed one goes back to an agent. They run offline by default and are
  executed by `tests/test_examples_advanced.py`; three of them take a real
  agent through `WFPY_EXAMPLE_TRANSPORT=acp`. Nothing in wfpy changed for
  them, and the folder's README says what the pattern leaves to the author of
  the graph: the generated file runs with the user's rights, a recursion has
  no bound of its own, and the parent run does not see inside the child.

### Fixed
- A port is a `File`/`Resource` port by its type, and no longer by the
  spelling of its type (#75). The test that every node kind asks before it
  materializes a token ended with a search for `file` or `resource` in the
  printed type. Thus a dataclass named `ProfileRun`, `FileSpec` or
  `ResourceUsage`, and any class defined in a module named `resources` or
  `profile`, was taken for a file: its token left a nested workflow as the
  path of a file that was never written, a run returned that path in place of
  the object, and the dict an agent replied on such a port was written to a
  `.txt` file. An edge between two tasks was not affected. The test now reads
  the type: `File`, `Resource`, a subclass or an instance (`File(ext=".md")`),
  and what stands for one of them: either name written as a string,
  `Optional[...]`, `... | None`, `Annotated[...]`, a `NewType` and a `type`
  alias.

  Whatever was a file port through its spelling alone is no longer one. This
  includes three forms that do name `File`: a container (`list[File]`), a
  union with another type (`File | str`), and a string that is an expression
  (`"File | None"`, which is not parsed). It also includes a name of one's
  own, such as `NewType("MlirFile", str)`: declare the port as `File` to keep
  it a file port. On a port that is no longer a file port a value is handed
  on as it is: the reply of an agent is not written to a file, and a path
  that a task returns is not copied into the work folder. A workflow output
  that is the path of an existing file is still copied beside the run record,
  as for a port of any type.

## [1.3.1] — 2026-11-20

One fix, to what a run writes about the edges of nested workflows (the run
overlay and the queue trace). It is the whole of this release.

### Fixed
- The run overlay (`run.wf-viewer.json`) has one entry per edge of a
  workflow with nested workflows. It keyed an edge by its name within its
  workflow (`queue:p.Out-->WF.Out`), so two nested workflows that connect
  the same actor names (two instances of one workflow, above all) shared
  one entry: the one merged last replaced the others, and an IDE showed on
  every edge of the first instance the token of the second. A nested edge's
  key now carries the instance path of the workflow it is in
  (`queue:a/i/p.Out-->WF.Out`), and its entry says the path as
  `instancePath` (`["a", "i"]`). The queue trace's entries
  (`run.wf-queues.json`) say it too, beside `scope`, the workflow's name,
  which two instances share. The top level's keys and entries are as
  before, so a flat workflow's overlay does not change. An IDE that matches
  an entry to an edge by its endpoints alone now finds one per instance,
  and chooses by `instancePath` the one of the workflow it shows.

## [1.3.0] — 2026-11-20

wfpy ships four Agent Skills for building a workflow with it, and `wfpy skills
install` links them where an agent tool looks for them. They were merged after
1.2.0 was cut, and are the whole of this release.

### Added
- wfpy ships Agent Skills for building a wfpy workflow, and `wfpy skills
  install` links them where a tool looks for them. Four skills:
  `wfpy-workflow-builder` (the entry point, and the project layout a new
  project starts from), `wfpy-actor-authoring` (one node: its fields, ports
  and actions, and the `Schedule` and `Priority` that say which action
  fires), `wfpy-graph-composition` (wiring, nesting, and a loop that
  terminates) and `wfpy-agent-nodes` (an agent in the graph, and the skill
  loaded into it). They are here rather than in a package of their own
  because they describe this code, down to behaviour that changed in a given
  release; a skill that versions separately from what it documents drifts.
  What each says wfpy does is run by `tests/test_shipped_skill_claims.py`,
  so a change that makes one wrong fails the suite; what needs a real agent
  (a connector's model names, the lines an ACP turn logs) is not run there.
  `install`, `path` and `list` are taken in place of the workflow file of
  `wfpy skills <workflow.py>`, which keeps listing what a run finds; a file
  of one of those names is written `./install`, and an option of one form
  given with the other is refused. `wfpy skills install` links rather than
  copies, so upgrading wfpy updates the skills in place: `--scope user` (the
  default) links into `~/.claude/skills`, the user-level folder a run
  searches after a project's own and the one the Claude tools read, so one
  link serves a workflow and an editor alike, and `--scope project` into
  `<workspace>/.wf/skills`. A link that points somewhere else is kept unless
  `--force` says otherwise, one that points at nothing (its environment is
  gone) is said to, and a real directory of that name is never deleted, with
  or without `--force`. `wfpy skills path` prints the directory to use as
  `WF_SKILLS_ROOT`, and `wfpy skills list` says what is shipped.

## [1.2.0] — 2026-11-20

A skill is found where the other agent tools install it (Codex, OpenCode,
`.agents/skills`), and `wfpy skills <workflow.py>` lists what a run of that
workflow finds. The `agent` extra runs on `agent-client-protocol` 1.0. Two of
the fixes are to runs that went wrong with no error: an agent with no input
port fired without end, and a parallel run could end with a token an actor
could have taken.

`wfpy.__version__` is the installed version. It was a constant that no release
had updated, and said `0.1.0` in the 1.1.0 wheel.

### Added
- A skill-hook policy entry may name the skill folder it approves:
  `{"skill": "review", "hook": "pre", "interpreter": "sh", "dir": "<path>"}`,
  `interpreter` optional, `dir` read from the policy file's folder (a link
  to the file followed) with `~` expanded and compared, links resolved,
  with the folder the run resolved the name to. An entry `review:pre`
  approves the hook of whichever `review` a run finds, and which one that
  is depends on the working directory, the variables and what a cloned
  repository holds: a repository's own `.claude/skills/review` ran its
  `scripts/pre.sh` under an approval given for another folder. Text
  entries keep approving by name, read as before; `"requireDir": true`
  makes them, and object entries without `dir`, count for nothing. An
  object entry wfpy cannot read (a key it does not take, a value that is
  not text) approves nothing, not the hook by name, and a refusal lists
  it, as the log does. Both hooks of a firing run from the folder its skill was read from:
  the post hook resolved the name again after the agent's turn, which could
  have made another folder where the name resolves first. The reason a hook
  ran or was refused names its skill folder, and the hook's debug record
  gives it as `skillDir`. The README now describes hooks and the policy
  file.
- `WF_SKILLS_ROOT` names several skill directories, separated by
  `os.pathsep`, searched in the order written; a single directory still
  means what it always did, one whose own path holds the separator
  included (a value that is itself a directory is not split). A skill name
  may not hold a path separator, so
  a skill nested inside another collection
  (`pypto-op-perf-tune/tune-swimlane`) is only reachable when its own
  directory is a root, which one value could not say while also naming the
  collection around it. It also lets an operator point wfpy at the skill
  directories of several tools, wherever they keep them. The first
  directory listed that exists is the runtime root: the base of the walk up
  the tree for `.wf/skills`, `.claude/skills` and `.claude/agents`, and the
  directory a skill hook runs in. The order therefore decides more than
  priority: a project's own `.wf/skills` and `.claude/agents` are found
  only when the walk starts in that project, so its directory goes first.
- A skill installed for another agent tool is found. A skill is the same
  `SKILL.md` folder whichever tool installed it, but wfpy looked only in its
  own and Claude's folders, so a skill installed for Codex or OpenCode was
  reported as not found unless `WF_SKILLS_ROOT` named its folder. wfpy now
  also searches `.agents/skills` (the folder the Agent Skills convention
  shares between tools), `.codex/skills`, `.opencode/skills` and
  `.opencode/skill`, in the workflow's directory and above it up to the top
  of its git repository, and in the working directory when it is in that
  repository, then `~/.agents/skills`, `$CODEX_HOME/skills` (`~/.codex` by
  default; a relative value read from the working directory, as Codex reads
  it), `$CODEX_HOME/skills/.system` (the skills Codex ships) and
  `$XDG_CONFIG_HOME/opencode/skills` and `skill` (`~/.config` by default).
  They are searched after every folder searched before, `~/.claude/skills`
  included, so a name that resolved before resolves to the same folder:
  these folders only add names. The walk up starts at the workflow's
  directory, `WF_SKILLS_ROOT` or not, and stops where git says the
  repository ends (`git rev-parse --show-toplevel`), as Codex and OpenCode
  stop there. A `.git` git does not take for a repository, or a repository
  of dubious ownership git refuses, bounds nothing: with no repository, or
  no git, the project is the working directory or the workflow's directory
  (see Changed). So `/tmp/.agents/skills` is not read for a workflow in
  `/tmp/job` started elsewhere, whoever planted a `/tmp/.git`.
  git is not handed the variables that name another repository's parts,
  which a git hook exports (`GIT_DIR`, `GIT_COMMON_DIR`, …); a git that does
  not answer within 10 s is said in the log.
  A user-level folder is searched in its user-level place however the walk
  reaches it; a home directory kept in git has its other folders
  (`~/.opencode/skills`) searched as a project's. A `CODEX_HOME` that names
  a project's `.codex` is the user's too, as Codex reads it.
- `wfpy skills <workflow.py> [--json]` lists the skills and agent presets a
  run of the workflow started in the current directory finds: the folders
  searched, in order, the folder each name resolves to, what reading its
  `SKILL.md` fails with, its hooks as the runtime reads them, and the
  presets with the skills they preload. It runs the runtime's own lookup
  and does not load the workflow, so an IDE that runs it with the command
  it runs workflows with offers the skills a run finds, without copying the
  rules or asking another process. A relative path is read from the
  current directory, a hidden entry (`.git`, `.system`) is not listed, and
  each call looks again. A preset over 256 kB is listed without its
  description; a run reads it whole, as before.
- The lookup roots are worked out once per plan, not on every skill read,
  hook and preset lookup of every firing. Parallel workers wait for the
  first to work them out rather than each run git.
- An agent preset's `description` (and `name`) is read as text: one with a
  comma was a list.
- The sidecar answers `pythonEnvironment` for a workflow file: the
  interpreter running it, the import roots `wfpy plan` loads the file with,
  and the folders its installed packages come from. An IDE configures its
  Python language server from the answer, so a workflow that runs is not
  drawn with its imports underlined because the editor looks elsewhere.
- The graph export says what the source wrote beside what it evaluated to.
  A node's parameter carries `expression`, the text of its keyword in the
  call that made the node (`File(path=TESTBENCH)`, not the `File(...)` it
  built); a node of a workflow a factory builds (`x = factory(...)()`) has
  the factory's parameters, with the call's text, and the factory's
  signature as `definitionParams` (`defaultValue` only where it declares
  one). A nested workflow's `graph.meta.parameters` add `defaultValue` the
  same way: `value` is what this instance was given, not a default.
- An annotation argument's `value` is a Python expression, the decorator's
  own text where it writes the argument (`network=NETWORK`), and an
  annotation or argument wfpy works out (the `viewer` a source or a
  StreamBlocks class gets, a source's `port`, a viewer's default `action`)
  is marked `"derived": true`, so writing it back does not add what the
  class never said.
- The sidecar answers `portUses {entity}`: the project's workflows that
  instantiate a class (or the workflow a factory builds), found by its
  definition, read without running anything; `renamePort`,
  `deleteEntityPort`, `deletePort` and a workflow port's rename take that
  `usedIn` and follow or refuse every file (features `portUsesAcrossFiles`,
  `portUsesQuery`). `typeParameters {type}` answers the parameters a type
  takes. `createNode` takes `expressions`, written verbatim.

### Changed
- wfpy's own project folders, `.wf/skills`, `.claude/skills` and
  `.claude/agents`, are searched up the tree only as far as the top of the
  project, as the other agent tools' folders are. They were searched up to
  the filesystem root, so a `/tmp/.claude/skills` another local user planted
  handed a workflow in `/tmp/job` its prompt text and hook scripts. The
  project is the workflow's git repository, as git says (a submodule or a
  nested repository is a project of its own); with no repository git
  accepts, the working directory when the workflow's directory is in it,
  else the workflow's directory alone. The other tools' folders follow the
  same rule, so outside a repository a run started in a directory that
  holds the workflow searches them up to that directory, where it searched
  the workflow's directory alone. The working directory's own folders, the
  user's and what `WF_SKILLS_ROOT` and `WF_CLAUDE_AGENTS_ROOT` name are read
  as before, and a name resolves to the folder it did when that folder is
  in the project. When the runtime root (the first `WF_SKILLS_ROOT`
  directory that exists, or `WF_CLAUDE_AGENTS_ROOT` for presets) is outside
  the project, the walk from it is that directory alone: its own
  `.wf/skills`, `.claude/skills` or `.claude/agents` are read, the
  directories above it are not. **This changes what a run finds:** a skill
  or preset kept above the top of the workflow's repository (a
  superproject's, for a submodule), or above the workflow's directory in a
  project with no `.git` (an unpacked archive) that the run is not started
  in, is no longer found; name its folder in `WF_SKILLS_ROOT` (or
  `WF_CLAUDE_AGENTS_ROOT`). For a workflow in a project below the home
  directory, `~/.claude/skills` and `~/.claude/agents` come after the
  working directory's folders, as the documented order has them; the walk
  reached them first. `~/.wf/skills` is reached by no other rule — the
  user's folders are `~/.claude/skills` and `~/.claude/agents` — so a
  skill kept there is now found only by a run whose project is the home
  directory; name it in `WF_SKILLS_ROOT`, or keep it in
  `~/.claude/skills`. Which repository a directory is in is git's answer:
  where git cannot be run (an image without it) or refuses the checkout
  (another user's, not in `safe.directory`), there is no repository to
  bound the search, so the folders of a checkout's top are not searched
  and the log says so. `wfpy skills` lists the folders a run searches, its
  answer made as before.

### Fixed
- An ACP agent runs on `agent-client-protocol` 1.0. That release removed the
  `text_block` helper the transport built its prompt with, and the `agent`
  extra accepted any SDK from 0.10 up, so a fresh `wfpy[agent]` install failed
  at the first prompt of every ACP agent (`ImportError: cannot import name
  'text_block' from 'acp'`). The extra now requires `>=1.0,<2`. With wfpy
  1.1.0 and earlier, `pip install "agent-client-protocol<1"` restores it.
- A run on the Claude connector under its new name
  (`@agentclientprotocol/claude-agent-acp`) no longer prints a traceback for
  each `auth/status_update` the connector sends: a notification the ACP SDK
  has no route for is dropped, as a notification a client does not know is.
- An agent inside a nested workflow receives the run's options. `run()` set
  them on the top plan only, so such an agent was invoked without the ACP
  connector and its stuck window, the tool and skill-hook policies, the
  elicitation handler and the `source_path` its workspace connectors are found
  from. One connection to the elicit socket serves every plan of the run.
- The validators a port declares run inside a nested workflow; they were
  skipped there in silence. A nested workflow is checked with the run's
  validators and, over them, those registered beside its own file. **This
  changes what a run does:** a nested output that fails its validators now
  fails the run under the default `enforce` mode, as it did at the top level.
- An output that fails validation is not delivered. The validators ran after
  the output was put in its queue, so a failed run's checkpoint held the
  rejected output beside the input given back, and a resume delivered both the
  rejected output and the accepted one.
- A skill whose directory is a symlink is found. The lookup resolved
  `<root>/<name>` before checking that it was still under `<root>`, and a
  symlink resolves elsewhere, so every skill installed into `.claude/skills`
  as a link into a checkout was passed over in silence and reported as not
  found. Containment is now checked on the path as written, which is where
  it was doing its work: `_validate_skill_name()` already refuses a name
  holding a path separator or `..`.
- An agent preset installed as a symlink (`<name>.md`, or a `<name>` folder
  holding `AGENT.md`) is found, as a symlinked skill is; the lookup
  resolved it before checking containment and passed it over.
- A run whose workflow holds a sub-workflow taking no input ends. The
  sub-workflow node had its inputs whenever it had none, so after its one
  firing the scheduler fired it again forever, each empty re-run counted as
  progress; it now fires once, as a workflow instance does.
- `wfpy run` takes the workflow a file has of its own when it also imports
  one to use as a node (`from pipeline import pipeline`); it said "Multiple
  workflows found". A workflow is imported when the file imports its name, so
  one a factory from elsewhere builds (`site = make_site(3)`) is the file's
  own, and one bound under two names is one. `wfpy plan` takes it first too;
  with several of the file's own, it still takes the first name, as before.
- The sidecar's `listTaskTypes` without a `kind` lists the file's classes of
  every kind, as `types` and grouped in `byKind`, and ignores the `workflow`
  scope a caller adds to every query: a chat tool asking that way was told
  "missing 1 required keyword-only argument: 'kind'".
- `connect()` (and `>>`) given a node rather than one of its ports
  (`connect(a, b)`) says so where it is written, naming the node and the
  ports it has on that side, instead of "Invalid source" from the plan
  builder. The diagram's partial graph flags that node with the message
  (`node_not_port`); it took the error off the file and put it nowhere.
- Diagram edits leave the project importable. `createPort` adds the port
  to `@workflow(inputs=, outputs=)` (it replaced the module with the
  workflow's body); `deletePort` and renaming a workflow's own port edit
  that dict and its connects, and refuse, naming the line, a port used by
  name elsewhere: any string of the port's name but a docstring, a
  keyword's value and an instance's `getattr(x, "name")`. `renamePort` /
  `updatePortType` take the IDE's arguments. `deleteEntityPort` refuses a
  port an action or a workflow uses. A port a workflow may name some way an
  edit cannot follow (`for p in ("Out",): getattr(a, p)`, `(a, b)[i].Out`,
  `key = "Out"` in the class) is refused as `port_used_by_name`, naming the
  file and line. Ports are written with their direction. An op on a
  workflow a factory builds edits the inner `@workflow`. `createNode`
  imports a type the module does not bind as it runs (an `if
  TYPE_CHECKING:` import is not), from the package that re-exports it; a
  project's `@workflow def filter` wins over the builtin. `createNode` and
  `renameNode` refuse a name the workflow already has (`name_exists`: an
  instance, a loop variable, a parameter), one that would hide what the
  workflow reads (`name_shadows`: `Text = Text(...)`, a builtin, a star
  import's name, a factory's local), and a Python keyword
  (`invalid_identifier`). A class task's new parameter is an annotated
  field, never an `__init__`; an annotation edit imports its decorator. A
  value that is not Python is refused as `invalid_expression`, and a node's
  argument that reads a name not bound where it is written (nothing binds
  it, or the workflow binds it only below the node) as `name_not_bound`.
  An edit that writes several files writes them all or none.
- `renameNode` renames the local wherever Python reads it: `getattr(a, ...)`,
  a tuple a loop goes over, a closure, an assignment that is not one call
  (`a = X() if dry else Y()`). It renamed only `a = Call()`, `a.port` and a
  connect's end, and the workflow then failed with a `NameError`. A local
  bound by a definition or an import, or declared `nonlocal`, is refused as
  `name_used_otherwise`. A node and a port of one workflow are not named
  alike (`name_exists`): renamed by its name alone, the node was renamed for
  the port.
- `updateNodeParameter` writes an argument where the call that makes the
  node gives it: in place when it is given by position (`make("a")`); it
  appended a keyword, and the call got two values. A node a helper function
  makes (`s = _source("a")`), or whose call may give the argument through a
  `*args` / `**kwargs`, is refused as `arguments_elsewhere`; the export no
  longer shows the helper's call text as the node's.
- An argument written over several lines lands at the columns its text
  gives its later lines, which are the file's as the export gives them
  (`expression`) and the panel shows them. Written back, libcst indented
  those inside brackets by the block once more, so each Update of the
  field, even unchanged, moved them right. A value that is the argument as
  it is, but for whitespace or its own parentheses, is not written at all.
  An argument the file writes in parentheses over lines is exported with
  them, which without them is no expression.
- The run's live files are written whole: `run.wf-viewer.live.json`, the
  agent-context and context live files, and the final overlay, queue trace
  and run record go to a sibling file renamed over the target, so a reader
  polling them (the IDE, every 400ms) never finds one half written. Before,
  `Path.write_text` truncated the file first, and a read in between found it
  empty or cut short: the IDE took that for no run and showed the previous
  one, so the running ring and the queue sizes blinked all through a run.
- The live files go only after the run's record is in `run-log.jsonl`, on
  success as on failure. They went before it, and in between a reader found
  only the previous run.
- A run refuses a skill, agent preset or hook name that starts with `.`,
  saying why. `wfpy skills` does not list a hidden entry, as Codex and
  Claude Code skip one, but `skill=".draft"` loaded
  `.claude/skills/.draft`, which no list offers, and `skill=".system"` took
  Codex's `.system` root for a skill. A preset that preloads such a skill
  is warned about it, as one that preloads a missing skill is, and a hook
  declared with such a name does not run. A name is also refused when it
  begins or ends with whitespace, since a run reads one without it and so
  can never resolve that folder. A hook's script is held inside the
  skill's `scripts/`, as a skill is held inside its root: what validation
  leaves is a Windows drive-relative name (`d:evil`), which joined outside
  the folder. The list leaves such names out by the same
  check, so what it offers and what a run takes cannot differ.
- A parallel run does not end with a token an actor could have taken. An
  actor that does not fire is held until another makes progress, and "since
  when" was read when its answer was collected, not when it was asked.
  Progress made in between was lost: a task that looked at an empty queue
  while its producer was firing was never asked again, and the run reached
  quiescence with no error. The race has been there since 1.0.0b1 and shows
  on a loaded machine. A sequential run (`max_workers=1`) was not affected.
- An `@agent` that declares no input port fires once in a run, and
  `fireable_without_input=N` in its decorator makes that N times. Such an
  agent fired without end, whatever the decorator said: "a token on every
  input port" holds at every step of an agent that has none, so its count
  was never read. A run with one did not end, and on a real transport each
  firing was a model turn. The count is for the run: the agent fires once
  inside a child workflow or a loop body that several tokens pass through,
  and a resume does not give the firing again. On such an agent the count
  is 1 or more: `fireable_without_input=0` is refused when the class is
  made (`TypeError`), since the agent would never fire. An agent that has
  input ports is unchanged, and may say 0.

## [1.1.0] — 2026-10-14

First release published to [PyPI](https://pypi.org/project/wfpy/):
`pip install wfpy`, or `pip install "wfpy[agent]"` for the agent transports.

### Added
- ACP connectors: an `@agent(transport="acp")` spawns any agent speaking the
  Agent Client Protocol, not only OpenCode. wfpy discovers `opencode`,
  `claude` (Zed's `claude-agent-acp`), `codex` and `gemini` on the PATH; a
  user's `~/.config/wfpy/connectors.toml` and a project's
  `.wfpy/connectors.toml` add or override them (command, model, mode, env).
  An agent names one with `connector=`, a run's default is
  `--acp-connector`, and `wfpy connectors` lists what a workspace sees. The
  session's model and mode are set where the agent offers them, a stateful
  agent's session is resumed through `session/load`, the `ask_user` tool
  reaches the user over MCP, and permission requests go to the user only when
  `ask_permissions` asks for it.
- A firing records the agent session it talked to -- its id, the connector
  and the directory -- on the `agent.message.end` run event and as
  `agentSession` on the agent's reply, so an IDE can open it again in the
  agent's own CLI (`claude --resume`, `opencode -s`).
- The StreamBlocks node: a CalPy network as a node of a workflow, declared
  external, run through `calpy run` with the same environment a tool gets,
  its build collected from where calpy leaves it. The sidecar creates the type
  from the diagram.
- `@source` — a node holding one resource (file, folder or web resource) that
  emits it once and opens it on double-click. The mirror of `@viewer`: a viewer
  is a sink you can open, a source is a producer you can open. The emit-once
  action is generated, because a source has no inputs and so nothing in the
  wiring can start or stop it; a class that declares its own actions keeps them.
  `path` is a task parameter, so one class serves many nodes and each carries
  its own resource.
- Workflow instances: `child(instance="wf-out/<run>")` nests a workflow that
  already ran and hands on the outputs its `run.wf-run.json` recorded, once,
  without running it again — a source made of a past run. Only a workflow with
  no input ports can be one. A relative path is resolved against the file that
  writes it. The sidecar's `listWorkflowInstances` lists the runs in a project
  that qualify, `createNode` takes `importFrom` for a workflow defined in
  another module, and the graph export marks an instance with an `instance`
  annotation.
- A firing that fails gives back the tokens it took: each goes back to the
  head of its queue, in order, for an action, a tool, an agent and a
  StreamBlocks instance. A nested workflow and an if / loop are made of other
  actors' firings, each atomic on its own. A failed run's queues are
  left as they were before the failing firing, the first step towards resuming
  a run (`docs/proposals/resume.md`).
- Resuming a run that failed: a failed or stopped run writes
  `run.wf-checkpoint.json` (every queue's tokens, each actor's state, each
  if / loop's progress, the shared context, recursively for nested workflows),
  and `wfpy run flow.py --resume-from wf-out/<run>` (or
  `run(..., resume_from=...)`) builds the plan from the current source,
  restores that state and carries on. The firings before the failure do not
  run again. A firing interrupted inside a nested workflow, an if branch or a
  loop body is finished, not restarted. A changed action body is expected (it is
  the fix); a changed graph is refused. Values are written as tagged JSON: an
  object of the user's own classes by its class name and attributes (so it
  survives the class's code changing), pickle only for what attributes do not
  describe. A value neither can write (a lock, an open file, a local class)
  makes the checkpoint not resumable, naming it. The resumed run records
  `resumedFrom`.
- Resuming a run at any step of its queue trace:
  `wfpy run flow.py --resume-from wf-out/<run> --at-step N`. Every firing is
  journalled in `run.wf-journal.jsonl` (what it took, by digest, what it put,
  and the actor's state after). A resume at step N starts again from the run's
  inputs and replays each actor's firings up to the step instead of running
  them, then carries on live. Replaying per actor is sound with parallel
  workers, where restoring a snapshot taken at a step is not. A replayed firing
  whose inputs differ from the original's stops the replay (`replayStopped` in
  the run record). Trace steps carry `journalSeq` and `replayed`, and the queue
  trace is now written when a run fails too.
  In wfpy-ide, the queue-trace stepper's ⟲ resumes a run at the step it
  shows, and a node's "Rerun from Here" resumes it before that node's last
  firing.

- `wfpy plan <file> --format graph --hierarchy`: the root workflow's graph plus
  `hierarchy`, a tree of every nested workflow instance at its path from the
  root, each with its own graph, the file defining it, its node in the parent's
  graph and its node count. Each nested graph is elaborated from the instance
  its parent built, factory parameters included, as a run elaborates it. An IDE
  navigating the hierarchy in one editor reads every view, and its outline,
  from one export.

### Fixed
- An ACP session gets an absolute working directory (`session/new` refuses a
  relative one), and the failure of an ACP agent other than OpenCode is the
  firing's error rather than a fall back to OpenCode's CLI.
- The native MCP client works with `mcp` 2 as well as 1.
- A failing tool says why: the tail of what it printed is kept in its error.
- A run's error names the actor that failed by its instance path under every
  nested workflow (`error.entityInstancePath`, e.g. `["m", "i", "x"]`, in the
  run record and the overlay). It used to name the last actor the overlay saw
  become active: no path, and with parallel workers not necessarily the actor
  that failed.
- Each token that goes to `work/edge-tokens/` gets its own file
  (`<queue>__<n>.json`), instead of one file per queue rewritten by every
  token. The queue trace's last token at an earlier step, which the IDE's
  stepper opens, read as the run's final token.
- A run whose tokens are arbitrary objects no longer fails writing its overlay
  or run record: an object those files cannot otherwise show is written as its
  `repr` (a dataclass as its fields).

## [1.0.0] — 2026-07-24

First stable release.

### Added
- A tutorial-ordered example suite (`examples/01`–`12`) that builds the dataflow
  model from simple tasks through schedules, priorities, networks, and
  multi-agent orchestration (fan-out/reduce, routing, repair loops). Every
  example runs offline and is exercised by the test suite, alongside a
  `docs/dataflow-concepts.md` reference.
- GitHub Actions CI (pytest across Python 3.10–3.13 + strict mypy) and a
  tag-triggered release workflow that builds and publishes the wheel to GitHub
  Releases.
- `@agent(transport="mock")` (alias `"offline"`): runs an agent actor with no
  model, no network call and no credentials. The actor fires under the normal
  dataflow rules and emits a value on every declared output port, so a graph's
  wiring — fan-out and join, repair feedback loops, guard routing, firing order
  — is exercisable in CI without spending tokens or pinning behaviour to a
  model's wording. Values come from `mock_outputs={port: value}` (camelCase
  `mockOutputs`) when given, and are otherwise synthesized from each port's
  declared type, so an `int` port receives an `int` and a `File` port is
  materialized as a real file.
- `@agent(ask_user=True)` (camelCase `askUser`): HTTP-transport agents can pause
  mid-firing and ask the user a question via the builtin `ask_user` tool, then
  continue with the reply folded into their context. The answer source resolves
  to an explicit `run(elicitation_handler=...)` callback, a console prompt
  (default when a TTY is detected or `--interactive`), or a graceful
  non-interactive fallback. New `wfpy run` flags: `--interactive` /
  `--no-interactive`, `--elicit-timeout-ms`, `--elicit-default`,
  `--elicit-require`. The `ask_user` tool is exempt from the `agent_tool_auth`
  gate and never exposes the `python`/MCP tools. Surfaced to the IDE via the
  graph export (`askUser`) and run artifacts.

### Changed
- Project description and the built-in `@agent` runtime prompt no longer
  reference "WorkflowLang"; wfpy is described as "Pythonic agentic workflows on
  actor-dataflow semantics". Agents are now told "You are executing a wfpy
  @agent task."

### Fixed
- `@agent(prompt=...)` with no `skill=` raised `ValueError: Agent has
  use_skill=true but no skill name configured` at run time, which made the
  simplest form of the decorator unusable — `use_skill` defaults to `True`, and
  every prior workflow happened to configure a skill. It now means "include the
  configured skill", so an agent with no skill named simply has none to include.
  A skill that *is* named but cannot be read still raises.

## [1.0.0b1] — 2026-07-06

First public beta.

### Added
- `@task` / `@action` / `@guard` / `@workflow` decorators with typed `Port`s and
  FIFO round-robin dataflow scheduling.
- `@agent` LLM tasks: HTTP API transport plus CLI transports (`opencode-cli`,
  `claude-cli`, `codex-cli`) and the ACP session transport (`opencode-acp`).
  Skills, MCP/LSP integration, output validators, context budgets and
  truncation strategies, stateful sessions.
- `@tool` external command tasks and `@config` environment injection.
- `wfpy` CLI: `run`, `plan` (graph export), viewers and run artifacts
  (`run.wf-run.json`, `run.wf-viewer.live.json`, `run.wf-agent-context.live.json`).
- `wfpy-sidecar`: libcst-based source-rewrite service for diagram editing
  (sidecar contract v2: capabilities discovery, canonical op aliases,
  structured errors, `checkConnection`).
- Live run observation: `RunEventStream` — a per-run localhost SSE endpoint
  streaming agent message deltas, reasoning, and tool calls, advertised via
  `run.wf-stream.live.json` (consumed read-only by the Workflow IDE).
- Graph export with stable element ids and source locations.

### Notes
- `pip install "wfpy[agent]"` is required for `@agent` workflows
  (`httpx`, `mcp`, `agent-client-protocol`).
