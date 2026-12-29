# Proposal: engines outside wfpy

**Status:** proposed. Nothing of it is built. Its claims were tried with small
programs (What was tried, near the end); where a claim was not tried, the text
says so.
**Affects:** wfpy (the model host, `connectors.toml`, the `wfpy models`
commands, a new `wfpy engines` command, the check before a run, the sidecar's
feature `agentTransports`, by one added field); later a second package,
`wfpy-diffusers`.
**Release:** 1.5.0 is not out yet. Question 1 at the end asks which pull
requests go before it.

Today wfpy contains the code that runs diffusers models. Whoever wants another
kind of model, such as MMAudio, which makes the sound of a video, has to change
wfpy itself: the names of the engines, their options, their files and their
downloads are closed lists inside it.

This proposal opens that. An **engine** becomes a folder with two files, which
anybody can write, in a project or in a package of their own. wfpy keeps what
every engine needs and no model's code. The owner has decided the two rules the
rest follows from:

- **wfpy contains no model's engine and depends on none.** Only the fake
  engine stays, which needs no library and shows how an engine is written.
- **`pip install wfpy` installs no engine.** A model whose engine is missing
  gets one line that says what to install.

## In short

| File | What it is | Who reads it |
| --- | --- | --- |
| `engine.toml` | facts: what the engine makes, its inputs, options, table keys, packages, files | wfpy, which runs no code to read it |
| `engine.py` | the code: `load` and `generate`, and up to seven more functions | a process of the model's own, on the Python that has the model's library |

A project names the folder and uses it:

```toml
# .wfpy/connectors.toml
[engines.mmaudio]
path = "engines/mmaudio"

[models.foley]
engine = "mmaudio"
model = "large_44k_v2"
```

wfpy keeps the agent, the host, a process for each model, the memory room, the
cancel, the seeds, the files, the stop and the resume. It gains three things
for whoever writes an engine: a template (`wfpy engines new`), a test
(`wfpy engines check`), and a fetch of the files an engine lists.

An engine that lists its files in `engine.toml` writes two functions and no
download code. This is the whole of a working one:

```toml
contract = 1
version = "1"
about = "A tone, its pitch by the seed."

[makes.audio]
extensions = [".wav"]
inputs = ["text"]

[options]
seconds = { max = 10, default = 1 }
steps = { max = 50, default = 4 }
```

```python
"""Tones, with the standard library."""
import array
import math
import wave


def load(request, job):
    return {"rate": 8000}


def generate(model, request, job):
    options, rate = request["options"], model["rate"]
    steps, seconds = options.get("steps", 4), options.get("seconds", 1)
    for step in range(steps):
        job.step(step + 1, steps)
    for output in request["outputs"]:
        pitch = 200 + output["seed"] % 400
        wave_of = (math.sin(2 * math.pi * pitch * i / rate) for i in range(int(seconds * rate)))
        with wave.open(output["path"], "wb") as out:
            out.setnchannels(1)
            out.setsampwidth(2)
            out.setframerate(rate)
            out.writeframes(array.array("h", (int(9000 * s) for s in wave_of)).tobytes())
        job.wrote(output, seconds=seconds, sampleRate=rate, channels=1)
```

## A worked example: the sound of a video

MMAudio takes a finished video, a text or both, and makes the sound that goes
with it. On main this agent cannot be written: a sound agent refuses the video
where its class is made, or takes only its path, as text of the prompt.

### The agent

```python
from wfpy import File, Port, agent


@agent(
    transport="local",
    model="foley",
    prompt="{in.Sounds}",
    timeout_ms=600_000,
    options={"steps": 25, "negative_prompt": "music", "extra": {"solver": "euler"}},
)
class Foley:
    """A video in, the sound of what happens in it out."""

    class Ports:
        Clip = Port[File](direction="in", ext=".mp4")
        Sounds = Port[str](direction="in")
        Sound = Port[File](direction="out", ext=".wav")
```

`Clip` is a video by its extension, so it has the role `video` and is not part
of the prompt. `steps` and `negative_prompt` are options every engine names
alike. `solver` is MMAudio's own, so it is under `extra`.

### Its data file

`engines/mmaudio/engine.toml`:

```toml
contract = 1
version = "1"
about = "Sound for a video, or from a text (MMAudio)."

[makes.audio]
extensions = [".wav", ".flac", ".mp3", ".ogg"]
inputs = ["text", "video"]

[options]
seconds = { max = 30, note = "the video's own length when it is left out" }
steps = { max = 100, default = 25 }
guidance = { max = 20, default = 4.5 }
negative_prompt = {}

[extra]
solver = { type = "str", values = ["euler", "adaptive"], default = "euler" }

[table]
dtype = { values = ["auto", "float32", "float16", "bfloat16"], default = "auto" }

[[packages]]
module = "torch"
say = "PyTorch, the build for your card: https://pytorch.org"
[[packages]]
module = "mmaudio"
pip = "git+https://github.com/hkchengrex/MMAudio.git"

[models.large_44k_v2]
files = [
  "net.pth", "ext/v1-44.pth", "ext/synchformer_state_dict.pth",
  "bigvgan/bigvgan_generator.pt", "bigvgan/config.json",
  "clip/open_clip_pytorch_model.bin", "clip/open_clip_config.json",
]

[files."net.pth"]
url = "https://huggingface.co/hkchengrex/MMAudio/resolve/main/weights/mmaudio_large_44k_v2.pth"
bytes = 4122474715
sha256 = "a6bf693424fbd4ce0244fff8c412347714d5ac586e28dbeffadfa0f2b647af74"
[files."ext/v1-44.pth"]
url = "https://github.com/hkchengrex/MMAudio/releases/download/v0.1/v1-44.pth"
bytes = 1221942998
sha256 = "ab6cc15dc31947675f75c950c41f4dcfd0d6d1817555ac871f809ec388e4651a"
[files."ext/synchformer_state_dict.pth"]
url = "https://github.com/hkchengrex/MMAudio/releases/download/v0.1/synchformer_state_dict.pth"
bytes = 950058171
sha256 = "8aff082f2df5c3bc52759db0c865c7ee772ae6400b860d1b7e90413f2defb67c"
[files."bigvgan/bigvgan_generator.pt"]
url = "https://huggingface.co/nvidia/bigvgan_v2_44khz_128band_512x/resolve/95a9d1d/bigvgan_generator.pt"
bytes = 489041291
sha256 = "d9fe7ec6bd0b44ed9d66973d5012d8181c1570b01e5c72df51973e241dccd357"
[files."bigvgan/config.json"]
url = "https://huggingface.co/nvidia/bigvgan_v2_44khz_128band_512x/resolve/95a9d1d/config.json"
bytes = 1403
sha256 = "65b7f487bfaf15256056a75f6667ef5f640214c981922a111927873705ea4ddb"
[files."clip/open_clip_pytorch_model.bin"]
url = "https://huggingface.co/apple/DFN5B-CLIP-ViT-H-14-384/resolve/01b771e/open_clip_pytorch_model.bin"
bytes = 3947081637
sha256 = "c07a17b547d461c60a3cce5062b26bf8545b13de602c4c59d8490361eb716033"
[files."clip/open_clip_config.json"]
url = "https://huggingface.co/apple/DFN5B-CLIP-ViT-H-14-384/resolve/01b771e/open_clip_config.json"
bytes = 735
sha256 = "e043bd1129b97d3afc77eef2e8bfda940af588dabf2cbaacc21e956345402f67"
```

The sizes and hashes are those of the files fetched on this project's machine.
The addresses were not asked again. A real file names each commit in full.

### What the engine is given

`load` gets the model:

```python
{"name": "foley", "model": "large_44k_v2", "kind": "audio",
 "table": {}, "loras": [],
 "folder": "/home/me/.cache/wfpy/models/mmaudio/large_44k_v2-3f1c09aa",
 "asks": [{"agent": "foley", "inputs": ["text", "video"],
           "options": {"steps": 25, "negative_prompt": "music", "extra": {"solver": "euler"}}}]}
```

`generate` gets one firing:

```python
{"agent": "foley", "prompt": "paws crunching through deep snow", "negative_prompt": "music",
 "options": {"steps": 25, "extra": {"solver": "euler"}},
 "inputs": {"video": "/runs/r1/work/clip.mp4"}, "loras": [],
 "outputs": [{"port": "Sound", "path": "/runs/r1/out/.foley-1.part.wav",
              "ext": ".wav", "seed": 5120934417}]}
```

### Its code

This is a sketch. It was not run. It follows the trial of MMAudio on this
project's GPU, whose calls are these.

```python
"""MMAudio behind wfpy's contract 1. Libraries are imported in the functions."""


def weights_mb(request, job):
    import torch

    device = job.torch_device(torch)
    return 4751 if _dtype(request, device) != "float32" else 9326


def load(request, job):
    import torch

    device = job.torch_device(torch)
    dtype = getattr(torch, _dtype(request, device))
    from mmaudio.eval_utils import all_model_cfg
    from mmaudio.ext.autoencoder import autoencoder
    from mmaudio.model.networks import get_my_mmaudio
    from mmaudio.model.utils import features_utils

    folder = request["folder"]
    # MMAudio names two repositories in its code. This process holds one model,
    # so pointing both at the files here reaches nothing else.
    clip, vocoder = features_utils.create_model_from_pretrained, autoencoder.BigVGANv2.from_pretrained
    features_utils.create_model_from_pretrained = lambda _, **k: clip(f"local-dir:{folder}/clip", **k)
    autoencoder.BigVGANv2.from_pretrained = lambda _, **k: vocoder(f"{folder}/bigvgan", **k)

    config = all_model_cfg[request["model"]]
    net = get_my_mmaudio(config.model_name).to(device, dtype).eval()
    net.load_weights(torch.load(f"{folder}/net.pth", map_location=device, weights_only=True))
    features = features_utils.FeaturesUtils(
        tod_vae_ckpt=f"{folder}/ext/v1-44.pth",
        synchformer_ckpt=f"{folder}/ext/synchformer_state_dict.pth",
        enable_conditions=True, mode=config.mode, need_vae_encoder=False,
    ).to(device, dtype).eval()
    return {"net": net, "features": features, "lengths": config.seq_cfg, "device": device}


def generate(model, request, job):
    import torch
    from mmaudio.eval_utils import generate as sound_of, load_video
    from mmaudio.model.flow_matching import FlowMatching

    options, lengths = request["options"], model["lengths"]
    steps, clip, sync = options.get("steps", 25), None, None
    solver = options.get("extra", {}).get("solver", "euler")
    seconds = float(options.get("seconds", 30.0 if "video" in request["inputs"] else 8.0))
    if "video" in request["inputs"]:
        video = load_video(request["inputs"]["video"], seconds)
        seconds = video.duration_sec
        clip, sync = video.clip_frames.unsqueeze(0), video.sync_frames.unsqueeze(0)

    class Steps(FlowMatching):
        def run_t0_to_t1(self, fn, x0, t0, t1):
            done = 0

            def counted(t, x):
                nonlocal done
                flow, done = fn(t, x), done + 1
                job.step(done, steps if solver == "euler" else 0)
                return flow

            return super().run_t0_to_t1(counted, x0, t0, t1)

    lengths.duration = seconds
    model["net"].update_seq_lengths(
        lengths.latent_seq_len, lengths.clip_seq_len, lengths.sync_seq_len)
    for output in request["outputs"]:
        rng = torch.Generator(device=model["device"]).manual_seed(output["seed"])
        with torch.inference_mode():
            sounds = sound_of(
                clip, sync, [request["prompt"]], negative_text=[request["negative_prompt"]],
                feature_utils=model["features"], net=model["net"],
                fm=Steps(0, solver, steps), rng=rng, cfg_strength=options.get("guidance", 4.5))
        job.write_sound(output, sounds[0], lengths.sampling_rate)


def _dtype(request, device):
    asked = request["table"].get("dtype", "auto")
    return asked if asked != "auto" else ("float16" if device.startswith("cuda") else "float32")
```

## What runs where

An engine's code runs on **one Python, the host's, in two kinds of process**.
Today the diffusers code runs in six, the host's own and wfpy's among them.

| Process | Python | What of an engine it uses | Needs the model's library |
| --- | --- | --- | --- |
| wfpy: a run, a command, the sidecar | wfpy's, 3.10 or newer | `engine.toml`; the notes and the listed files on disk | no; it runs no engine code |
| the model host | the host's | no code: the values wfpy sends it | no |
| a model's process (the worker) | the host's | `look`, `search`, `inspect`, `discard`, `weights_mb` | only where the answer needs it |
| the same process | the host's | `load`, `generate`, `release` | yes |
| the download process | the host's | `fetch`, or wfpy's own fetch of the listed files | only what the fetch needs |

### Why wfpy and the host do not load the look

The look answers whether a model is here and what a load would refuse. An
earlier shape of this design had it in a file that wfpy and the host would load
too. We propose that only the model's process does:

- **One Python to write for.** A look loaded by wfpy would have to run on 3.10
  and on the host's Python. Whoever writes an engine would have to know that.
- **No engine's code beside a run's or another engine's.** A fault in a look
  ends that model's process and nothing else.
- **The cache is found where it is.** A process of the host has the host's
  environment, so `HF_HOME` in `[hosts.*] env` is simply set.
- **It costs half a second, and seldom.** A host and a worker that import no
  library take 0.43 to 0.57 s together on this machine. A run pays it only for
  a question its notes do not answer, and its first load then uses both
  processes. The look must therefore not import the library where it can avoid
  it. The driver's refusals before a load read files with the standard library,
  but for some classes, as today.

What wfpy still answers with no host started:

| Question | Answered from |
| --- | --- |
| Is there such an engine, and does this wfpy know its contract? | `engine.toml` |
| Does the engine take this agent's inputs, options and table? | `engine.toml` |
| Are a model's listed files here, how large are they, what is left to fetch? | `engine.toml` and the disk |
| Is a model of an engine with a `look` here, and does it suit these agents? | the note of the last look that said yes (The note, below) |

## `engine.toml`

wfpy reads it, with `tomllib` or, on 3.10, the `tomli` it already requires. The
host never does: its Python may be 3.10 and has no TOML reader. wfpy sends the
host what it needs, as values, in the requests that name an engine. We chose
TOML over JSON since a person writes this file, with comments, beside a
`connectors.toml` in the same language.

A key the contract does not have is refused, with its name. So a word written
wrong is never silently ignored.

### Its keys

| Key | Required | What it says |
| --- | --- | --- |
| `contract` | yes | the contract's number, `1` |
| `version` | yes | the engine's own version, a text. It is in the run's record |
| `about` | no | one sentence for a person |
| `python` | no | the Python the host needs, `">=3.11"` |
| `answers` | no | which of `look`, `fetch`, `discard`, `search`, `inspect` `engine.py` has, so that wfpy knows what it may ask without running it |
| `cache_env` | no | the environment variables that say where the engine's cache is. A note holds only while they are the same |
| `[makes.<kind>]` | one at least | `kind` is `image`, `video` or `audio` |
| `extensions` in it | yes | the files it writes, among those wfpy knows for the kind |
| `inputs` in it | yes | what it can be given: `text`, `reference`, `mask`, `video`, `sound` |
| `needs` in it | no | those it cannot do without |
| `[options]` | no | which of wfpy's options it takes: `steps = {}`, narrowed by `kinds`, `min`, `max`, `values`; `default` and `note` for a reader |
| `[extra]` | no | the engine's own options, reached as `options["extra"]`: `type`, and the same keys. `refused = "..."` names one it does not take and what to use. `"*" = {}` passes names it does not list on to `generate`, which checks them |
| `[table]` | no | the keys of `[models.*]` it reads, beside wfpy's: `type`, `min`, `max`, `values`, `default`. `parts = true` lets `dtype` be a table by part |
| `[[packages]]` | no | what the host's Python must have: `module`, and `pip` (what to install) or `say` (a sentence, where a command would be wrong). A package that only some models or files need is the engine's to ask for |
| `[models.<id>]` | no | a model with known files: `files`, a list of names |
| `[files."<name>"]` | no | `url`, `bytes`, `sha256` of one of them |

An entry of `[options]`, `[extra]` and `[table]` is written as the feature
`agentTransports` writes an option today, so there is one form to know. The
types are `int`, `number`, `str`, `bool` and `table`.

`default` is what the engine uses when nothing is given. wfpy shows it and does
not fill it in: `request["options"]` holds what the agent wrote. The driver
needs this: it refuses `vae_tiling` where it was asked and cannot be done, and
only notes it where it was not asked.

### The fake engine's

```toml
contract = 1
version = "1"
about = "A model that needs nothing: a picture of one colour, a moving one, a tone. For tests and for trying a workflow."

[makes.image]
extensions = [".png"]
inputs = ["text", "reference", "mask", "video", "sound"]
[makes.video]
extensions = [".gif"]
inputs = ["text", "reference", "mask", "video", "sound"]
[makes.audio]
extensions = [".wav"]
inputs = ["text", "reference", "mask", "video", "sound"]

[options]
size = {}
steps = {}
guidance = {}
negative_prompt = {}
frames = {}
fps = {}
strength = {}
revision = {}
variant = {}
sampler = {}
shift = {}
loras = {}
vae_tiling = {}
seconds = {}

[extra]
"*" = {}

[table]
load_ms = { type = "int", min = 0 }
step_ms = { type = "int", min = 0 }
decode_ms = { type = "int", min = 0 }
release_ms = { type = "int", min = 0 }
weights_mb = { type = "int", min = 0 }
call_mb = { type = "int", min = 0 }
fail = { type = "str" }
fail_at = { type = "str", values = ["generate", "load"] }
crash_at_step = { type = "int", min = 1 }
exit_at_step = { type = "int", min = 1 }
ignore_cancel = { type = "bool" }
stdout_noise = { type = "bool" }
gate = { type = "str" }
gated = { type = "str" }
revision = {}
variant = {}
dtype = {}
offload = {}
vae_tiling = {}
```

### The diffusers driver's

```toml
contract = 1
version = "1"
about = "Pictures, video and sound from the diffusers models of the Hugging Face hub."
python = ">=3.11"
answers = ["look", "fetch", "discard", "search", "inspect"]
cache_env = ["HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "HF_HOME", "XDG_CACHE_HOME", "HOME"]

[makes.image]
extensions = [".png", ".jpg", ".jpeg", ".webp"]
inputs = ["text", "reference", "mask"]
needs = ["text"]
[makes.video]
extensions = [".mp4", ".gif"]
inputs = ["text", "reference"]
needs = ["text"]
[makes.audio]
extensions = [".wav", ".flac", ".mp3", ".ogg"]
inputs = ["text"]
needs = ["text"]

[options]
size = {}
steps = {}
guidance = {}
negative_prompt = {}
frames = {}
fps = {}
strength = {}
revision = {}
variant = {}
shift = {}
loras = { kinds = ["image"] }
vae_tiling = { default = true }
seconds = {}
[options.sampler]
kinds = ["image"]
values = ["euler", "euler-a", "heun", "dpm++-2m", "dpm++-2m-karras", "dpm++-2m-sde", "dpm++-2m-sde-karras", "unipc", "ddim", "lcm"]

[extra]
"*" = {}
prompt = { refused = "the agent's prompt=" }
negative_prompt = { refused = "options['negative_prompt']" }
width = { refused = "options['size']" }
height = { refused = "options['size']" }
num_inference_steps = { refused = "options['steps']" }
guidance_scale = { refused = "options['guidance']" }
strength = { refused = "options['strength']" }
image = { refused = "an image input with the role 'reference'" }
mask_image = { refused = "an image input with the role 'mask'" }
num_images_per_prompt = { refused = "one output port for each image" }
generator = { refused = "options['seed']" }
output_type = { refused = "the output port's extension" }
return_dict = { refused = "" }
callback_on_step_end = { refused = "" }
callback_on_step_end_tensor_inputs = { refused = "" }
callback = { refused = "" }
callback_steps = { refused = "" }
num_frames = { refused = "options['frames']" }
frames = { refused = "options['frames']" }
frame_rate = { refused = "options['fps']" }
num_videos_per_prompt = { refused = "one output port for each video" }
num_waveforms_per_prompt = { refused = "one output port for each sound" }
audio_end_in_s = { refused = "options['seconds']" }
audio_length_in_s = { refused = "options['seconds']" }
audio_duration_s = { refused = "options['seconds']" }
audio_duration = { refused = "options['seconds']" }
duration = { refused = "options['seconds']" }

[table]
revision = {}
variant = {}
dtype = { values = ["auto", "float32", "float16", "bfloat16"], default = "auto", parts = true }
offload = { values = ["none", "model", "sequential", "group"], default = "none" }
vae_tiling = {}
token_env = {}

[[packages]]
module = "torch"
say = "PyTorch, the build for your card: https://pytorch.org"
[[packages]]
module = "diffusers"
pip = "diffusers>=0.43"
[[packages]]
module = "transformers"
pip = "transformers>=5.27"
[[packages]]
module = "accelerate"
pip = "accelerate>=1.16"
[[packages]]
module = "safetensors"
pip = "safetensors>=0.8"
[[packages]]
module = "PIL"
pip = "Pillow>=13.0"
```

It lists no model: its models are the hub's, so it has a `look` and a `fetch`.
The packages that only a class or a file needs (`ftfy`, `peft`, the writer of
`.mp4`) are not listed. The driver asks for them where they are needed, as
today.

## Options and inputs: what is checked when

An agent's class is made when its file is imported. At that moment no
connectors file has been read, so wfpy cannot know the engine. It never could:
today's check is right only because there is one engine. So the check has two
parts, and what the class can know stays where it is.

| When | What is known | What is refused |
| --- | --- | --- |
| **The class is made** (import, an edit of the IDE) | the kind, by the output's extension; the inputs; the options | an option wfpy has no word for, so a slip of the pen is caught at once as today; a value of the wrong type or past wfpy's widest bounds; an option of another kind (`frames` on a picture); two inputs of one role; a `mask` with no `reference`; a role wfpy does not know; a file input named in the prompt; a blank prompt where nothing else is given |
| **Before the run starts** (`wfpy run`, `run()`, `wfpy models needed`), no host | the engine and the table | an engine that is not there, or of a newer contract; a kind the engine does not make; an input it does not take or needs; an option it does not take, or past its bounds; a name of `extra` it does not have; a table key it does not read |
| **The same check, asking the engine** (its `look`) | the model's own files | what this model cannot do for this agent: a picture given to a model of text alone, a length past its longest, a dtype by part |
| **The load** | the library and the weights | what only they can say: a LoRA of another model |
| **The generation**, before its first step | the call | what the library's own check refuses, `bad-options` |

Nothing is checked when the plan is built: building a plan reads no connectors
file today, and the check before the run comes at once after it.

### The words every engine shares

wfpy keeps its closed list of options (`_generation_runtime.OPTIONS`), with the
types and the widest bounds of today: `size`, `seed`, `steps`, `guidance`,
`negative_prompt`, `roles`, `frames`, `fps`, `strength`, `revision`, `variant`,
`sampler`, `shift`, `loras`, `vae_tiling`, `seconds`, `extra`.

- `seed` and `roles` are wfpy's and every engine's. An engine does not list
  them.
- The others are words with one meaning. An engine lists those it takes.
- `extra` holds the engine's own. This keeps the check of a misspelt option at
  the class, changes no workflow, and shows a reader which options tie an agent
  to one engine.

`_USED`, `_FORCED`, `_IGNORED` and `_REFUSED` stay as they are. They are about
fields of `@agent`, not about engines. `SAMPLERS` and `OWNED_ARGUMENTS` become
the driver's data file. `_ONE_KIND_WHY` stays with the closed list, its words
no longer naming models of one library.

### The inputs an agent can have

| Input | Role | How wfpy knows it |
| --- | --- | --- |
| a `str`, or a text file | text of the prompt | as today |
| a picture | `reference`, or `mask` | its extension; the role by `options["roles"]` where there are two |
| a video | `video` | `.mp4`, `.gif`, or any extension with `roles = {"Clip": "video"}` |
| a sound | `sound` | `.wav`, `.flac`, `.mp3`, `.ogg`, or by `roles` |

Any agent of the `local` transport may have any of them, whatever it makes. The
engine's `inputs` says what it takes, before the run:

```
Agent 'bark' gives its model a video, and the engine 'diffusers' makes sound from text only.
  Give 'bark' a model of another engine, or remove its input Clip.
```

`video` is what MMAudio needs. None of the three engines takes a `sound`. We
include it because the person who does need it would otherwise have to change
wfpy, which is what this proposal ends; it costs one row of this table. A role
of a third kind, such as a pose, is a new contract number.

Four refusals move from the class to the check before the run, since they are an
engine's to make: a sampler's name, a name of `extra` the driver sets itself, a
picture given to a sound agent, and a picture with no text. An edit in the IDE
that makes one of these is written, and `wfpy models needed` says it.

The `http-media` transport takes the inputs its dialects take, as today.

### What the IDE is told

The feature `agentTransports` keeps its version, its shape and its content.

- `transports.local.options` is made of wfpy's closed list and the data file of
  the default engine, `diffusers`. We derived it so from the file above: the
  result equals today's, key for key.
- Where the driver is not installed, that part is the closed list alone: no
  list of sampler names, and no names refused in `extra`.
- One field is added: `engines`, an object by engine name, for the built-in and
  installed engines. Each entry has `kinds`, `inputs`, `needs`, `options`,
  `extra` and `table`, in the same schema. An IDE that does not read it loses
  nothing.
- A project's own engines are not known when the feature is made. `wfpy engines
  list --json --workspace DIR` gives them in the same form, and `wfpy models
  list --json` already names each model's `engine`.

So no new Dialogram release is needed for this. An IDE that later wants a form
for each engine has what it needs. Until then `extra` is drawn as the table it
is today.

## `engine.py`

Functions of a module, no class to derive from, nothing to import from wfpy.
The Python that runs it need not have wfpy.

| Function | Required | Given, and gives |
| --- | --- | --- |
| `load(request, job)` | yes | the model, any object. It is kept, and handed to `generate` |
| `generate(model, request, job)` | yes | writes each of `request["outputs"]`; returns nothing |
| `weights_mb(request, job)` | no | what the load will put on the device, in MiB; `0` for a model kept off it, `None` if unknown. Loads nothing. Used for the room before a load and for the run's estimate |
| `release(model, job)` | no | lets go of what dropping the object would not |
| `look(request, job)` | no | whether a model is here, and what it would refuse (A model's files) |
| `fetch(request, job)` | no | downloads a model, in the download process |
| `discard(request, job)` | no | removes what a stopped download kept: `{"files": n, "bytes": n}` |
| `search(request, job)` | no | `wfpy models search`, in the form `docs/model-downloads.md` gives |
| `inspect(request, job)` | no | `wfpy models inspect`, the same |

A library is imported inside the functions that need it, not at the top of the
file. Then a look costs no import.

### `request`

A plain dict. For every function but `generate`:

| Key | What it holds |
| --- | --- |
| `name`, `model`, `kind` | the table's name, its `model`, and `image`, `video` or `audio` |
| `table` | the table's values for the keys of `[table]`, as written |
| `folder` | the model's folder: of its listed files, or what `look` said |
| `asks` | what the run's agents ask of it: `agent`, `inputs` (roles), `options` |
| `loras` | the LoRAs it will be used with: `name`, `model`, `revision`, `weight_name`, `file` |
| `what` | `look` and `fetch` only: `"model"`, or `"lora"` for one LoRA, whose `name`, `model`, `revision` and `weight_name` these then are |
| `remote` | `look` only: true where it may ask the engine's hub, fetching no weight |
| `token` | the variable's name of `token_env`, for `fetch`, `look`, `inspect` |

For `generate`: `agent`, `prompt`, `negative_prompt`, `options`, `inputs` (role
to path), `loras` (with `file` and `weight`), and `outputs`, each with `port`,
`path`, `ext` and `seed`.

- **Seeds are wfpy's.** Each output has its own, chosen as today. The engine
  uses it and makes no other.
- **The path is not the final one.** The engine writes a hidden file beside it.
  wfpy checks that every output is there and not empty, then renames them all.
  A generation that fails, or is cancelled, leaves no file, whatever the engine
  did.

### `job`

What the engine is handed in place of an import. A helper is in it only if two
of the three engines need it, or if the driver could not be moved without it.

| Member | What it does |
| --- | --- |
| `job.step(done, total)` | says a step is done, and raises `job.Cancelled` if the firing was cancelled. `total` is 0 where it is not known |
| `job.cancelled()` | whether it was, for a loop that cannot raise |
| `job.Cancelled` | the class `step` raises, for an `except` that must let it through |
| `job.error(code, message)` | an exception to raise: a refusal in words, the model kept. `untrusted=True` where the model can no longer be relied on; `lora=` names the LoRA at fault |
| `job.torch_device(torch)` | the device of the host's table (`"cuda:0"`, `"mps"`, `"cpu"`), checked to run this build of PyTorch. From then on wfpy measures the process itself |
| `job.holds(weights_mb=, call_mb=)` | what the model takes, for an engine without PyTorch, or after `generate` added to it |
| `job.room(mb, what)` | asks for room in the middle of a generation (a LoRA), or refuses with `no-memory` |
| `job.wrote(output, **facts)` | says an output is written, with what the run prints and records of it: `width`, `height`, `frames`, `fps`, `seconds`, `sampleRate`, `channels` |
| `job.write_sound(output, samples, rate)` | writes `.wav`, `.flac`, `.mp3` or `.ogg` from a tensor, an array or a list of channels, refuses an empty one (`blank-output`), and says `wrote` |
| `job.note(text)` | one line under the agent's name in the run's log |
| `job.record(**facts)` | facts for the run's record: `pipeline`, `dtype` |
| `job.host` | `name`, `device`, `memory_mb`, `headroom_mb` of the host's table |
| `job.partials(folder, pattern)` | `fetch` only: where its unfinished files are and how they are named, so that a kill removes them |
| `job.progress(**state)` | `fetch` only: how far it is, in the fields the download process sends today |

### Errors, without a shared class

The host's file is run by its path, so its classes are not those of any module
an engine could import. An `except` there would not catch them. The rule
therefore reads the exception and not its class:

- `job.error(...)` gives an exception of the host's own.
- **Any exception with a `code` that is one of the contract's** is a refusal
  too. An engine may have its own class with a `code`. The driver raises in
  about 67 functions, and they keep their class.
- `job.Cancelled` ends the generation as cancelled. If a library swallows it,
  wfpy sees the cancel when `generate` returns, and delivers nothing.
- PyTorch's out-of-memory error becomes `out-of-memory`, in today's words.
- Any other exception is `failed`. The model is not used again: its process is
  ended, and its next firing loads it anew, as today.

The codes are today's (`ERROR_CODES`), the whole list open to an engine but for
`bad-request`, `cancelled` and `released`, which are the host's.

### What wfpy does around it

For a load, in the model's process:

1. The packages of the data file are looked for. One that is missing is said
   with how to install it.
2. The model is looked for: the listed files, then `look`. If it is not here
   and may be downloaded, the host runs the download process, and the look is
   made again. The same for each LoRA.
3. What the look refuses, the load refuses, in the same words.
4. `weights_mb` is asked, and the host makes the room.
5. If the firing was cancelled meanwhile, it ends here.
6. `load` runs. With PyTorch, wfpy then reads what the model takes.

For a generation, wfpy measures the peak, gives PyTorch's cache back where the
room needs it, and checks and renames the files. None of this is asked of an
engine. Today the driver calls these helpers itself, and an engine that forgot
to would be counted wrong.

An engine that uses no PyTorch and calls no `job.holds` is counted by its
`weights_mb`, and by nothing if it has none. `wfpy engines check` says so.

A library's prints go to the host's stderr, as today.

### Files beside `engine.py`

The process runs with `-I`, which leaves the folder off the import path. wfpy
makes the folder a package named `wfpy_engine` and loads `engine.py` in it. A
file beside it, or a folder of them, is imported with a dot:

```python
from . import sampling
from .video import read_frames
```

`sys.path` is not changed. So a file of the engine named `json.py` does not
hide the standard library's. Python writes its `__pycache__` in the folder, as
for any module. The model's process holds one engine and one model, so two
engines cannot meet in it.

## Finding an engine

A table's `engine` is looked for in this order:

1. `[engines.<name>]` of the workspace's connectors file, then of the user's.
2. An installed package, in the Python that runs wfpy.
3. wfpy's own: `fake`.

`fake` and `http` are wfpy's names, and nothing may take them. `http` is not an
engine: it is a server's model, on the `http-media` transport.

**A package** ships an engine with one entry point, its name the engine's:

```toml
[project.entry-points."wfpy.engines"]
mmaudio = "wfpy_mmaudio"
```

The value names the package whose folder holds the two files. wfpy finds that
folder without importing the package: none of its code runs. This works for an
installed package and for an editable one. Where two packages give one name,
wfpy refuses it and names both.

The package goes in the Python that runs **wfpy**. The host's Python needs the
model's library only, and wfpy sends it the folder's path. So one environment
with wfpy can drive models on another, as today.

**The project's name wins over an installed one.** A project may keep its own
copy of an engine, `diffusers` included. `wfpy engines list` says where each
comes from:

```
diffusers  1  image, video, audio  installed: wfpy-diffusers 1.5.0
fake       1  image, video, audio  wfpy's own
mmaudio    1  audio                this project: engines/mmaudio
```

**Two projects may give one name to two folders.** The folder's real path is
part of the model's key, so in one program that runs both, each has its own
process.

### What the host is told

Every request that names an engine carries `engine`: its `name`, the real path
of its `folder`, its `contract`, `python`, `packages`, `answers`, and the files
of the model where the data file lists them. The host needs no table of engines
of its own, and its first greeting (`hello`) does not change. A model's process
is started as `_model_host.py --worker <folder> <host pid>`, one for each
model, as today. The download process gets the same `engine` with its request.

### The contract's number

`contract = 1` names this document. wfpy knows its own number and the earlier
ones it still serves. Whatever is added, a key or a helper, raises the number,
so an engine that needs it says so. wfpy ships its host file with itself, so
only wfpy has to compare: a host never meets a contract it does not know.

```
Error: the engine 'mmaudio' was written for a newer wfpy (contract 2, and this wfpy knows 1).
  Update wfpy: /home/me/flow/.venv/bin/python -m pip install -U wfpy
  Detail: engines/mmaudio/engine.toml
```

### When the engine is not there

`diffusers` is the engine of a table that names none, as today. It is no longer
in wfpy, so a fresh install meets this line:

```
The model 'vega' needs the engine 'diffusers', which is not installed. To install it: /home/me/flow/.venv/bin/python -m pip install wfpy-diffusers
```

The Python in it is the one that runs wfpy, so the line works as it is copied.
It names every model that needs the engine: `The models 'vega' and 'wan' need
...`.

| Where | How it is said |
| --- | --- |
| the check before a run | `Error: ` and the line, exit 1, before the run's folder is made. `--allow-missing-models` does not pass it: such a model can never run |
| `wfpy models needed` | the line; in `--json`, `state` `no-engine` and a refusal of kind `engine` with the command |
| `wfpy models list` | under the model; in `--json`, `engineMissing: true` and `install`, the command. `--check` gives the state `no-engine` it has today |
| `wfpy models pull`, `inspect`, `search` | `Error: ` and the line |
| the firing | the same line as the firing's error, `engine-missing`, for a plan run without `run()` |

What installs what:

| Install | Brings |
| --- | --- |
| `wfpy` | no engine but `fake` |
| `wfpy[diffusers]` | `wfpy-diffusers`, the driver alone: plain Python that requires nothing else. For models on another Python |
| `wfpy[local]` | `wfpy-diffusers`, on every Python wfpy supports, and the libraries it brings today, on 3.11 and newer |
| `wfpy[video]` | the writer of `.mp4`, as today |

A project such as wfpy-generate lists `wfpy-diffusers` among its own
requirements. The driver's code is read by the host's Python and never imported
by wfpy's, so it is the same package on 3.10. Should this ever be decided
otherwise, one requirement in `pyproject.toml` is the whole change.

For any other name wfpy knows no package:

```
Error: the model 'foley' names the engine 'mmaudio', and there is none of that name.
  An engine is a folder. Say where it is, in /home/me/flow/.wfpy/connectors.toml:
    [engines.mmaudio]
    path = "engines/mmaudio"
```

### When it does not load

A folder that is missing, a file that is missing and a fault in `engine.toml`
are said before the run starts. A fault in `engine.py` is found when it is
first loaded. That is before the run for an engine with a `look`, and otherwise
at the first firing:

```
Error: the engine 'mmaudio' has a mistake in its code. Nothing was downloaded or loaded.
  engines/mmaudio/engine.py, line 41: expected ':'
```

## The connectors file

### `[engines.<name>]`

It has one key, `path`, the folder.

- **In the workspace's file** a relative path starts at the folder that holds
  `.wfpy`, as `[hosts.*] python` does.
- **In the user's file** the path is absolute, or starts with `~`, as `python`
  must there. The engine is then known in every project.
- `TABLE_KEYS` gains `"engines": {"defines": ("path",)}` and nothing else.

**A workspace may name an engine.** It adds no power a project lacks: its
workflows are Python that wfpy runs, and its connectors file may already name
the Python of a host, its environment and the command of an agent. A grant is
another matter: `download = true` still counts in the user's file alone, and an
engine cannot give it.

### `[models.<name>]`

| Kind of key | Keys | Who reads them |
| --- | --- | --- |
| wfpy's, for every engine | `engine`, `model`, `host`, `residency`, `download` | wfpy |
| shared words, for the engines that list them in `[table]` | `dtype`, `offload`, `vae_tiling`, `revision`, `variant`, `token_env` | the engine |
| the engine's own | what `[table]` adds, written flat beside the others | the engine |

- **No file has to change.** The shared words keep their names, their meaning,
  and their kind in `TABLE_KEYS`: the user's file may limit a project's model
  by `dtype` as it does now.
- **An engine's own key** is of the kind `own`: only the file that defines the
  model may give it.
- **A key the engine does not read is refused**, naming the file, the table and
  the key, as a key nobody reads is today. The fake engine refuses `download`
  and `token_env` by this rule: it has nothing to fetch.
- **A table is held to its engine when the engine is found.** One whose engine
  is not installed is listed with the line above, and does not stop a run that
  does not use it.
- `model` may be left out where the data file lists exactly one.
- Every key of `[table]` is part of the model's key, as `dtype` is now: two
  tables that differ in one are two models.

`[loras.*]` tables do not change. An engine that lists `loras` under
`[options]` takes them, by its `look` and `fetch` with `what = "lora"`.

## A model's files

There are two ways, and an engine picks one.

| | The files are listed in `engine.toml` | The engine finds them |
| --- | --- | --- |
| For | a model of known files: MMAudio, most others | a hub of models: diffusers |
| The engine writes | nothing | `look` and `fetch` |
| Is it here, how large, what is left | wfpy, from the disk, no host | the note, or `look` |
| The download | wfpy's own, checked by size and SHA-256 | `fetch`, by its library |

An engine that does neither, as the fake one, has nothing to fetch and is
always ready.

### Listed files

They are kept in the host's `WFPY_MODEL_CACHE`, or `~/.cache/wfpy/models`:

```
files/<sha256>                         the bytes, once for every model that lists them
files/<sha256>.wfpy-partial            a download that did not finish
mmaudio/large_44k_v2-3f1c09aa/net.pth  a link to them, by the names of the data file
```

The number in the folder's name is of the list. When a later version of an
engine changes a file, the model is another folder, and what did not change is
not fetched again. MMAudio's models of 44 kHz share 6.6 GB of files, which are
kept once.

- **The fetch is wfpy's**, with the standard library, in the download process.
  It goes on where a stopped one ended, checks the hash, starts a file again
  once if it does not match, and only then gives it its name.
- `token_env` is sent to the address's own host and not past a redirect to
  another. Python's own redirect would carry it along, so ours removes it.
- **Nothing else is fetched.** The model's process of such an engine has
  `HF_HUB_OFFLINE=1`. A library that wants a file the list lacks then says so
  at the load, instead of downloading 4 GB unseen.
- A mirror, or a file with no address, is not in contract 1.

### `look`

It answers one of three things:

```python
{"folder": "/…/snapshots/7714c43", "files": ["/…/refs/main", "/…/unet/….safetensors"]}
{"why": "not in the Hugging Face cache of host 'default'", "unfinished": {"bytes": 1288490188, "of": 3650722201}}
{"unknown": "the hub did not answer"}
```

- **It is here.** `files` is every path the answer rests on. That includes the
  small file that says which commit `main` is, and a module's own file where a
  class needs an extra package.
- **It is not here.** With `remote`, `to_fetch` may say `files` and `bytes`.
- **It cannot tell.** This refuses nothing, as today: the firing says the rest.

Beside any of them, `refusals`: what a load would refuse of the `asks`, in the
form `wfpy models needed --json` has today.

| Key | What it holds |
| --- | --- |
| `kind` | a word of the engine's: the driver keeps `image-to-video`, `dtype`, `packages`, `inputs`, `size`, `length` |
| `agent` | the agent it is about; absent where it is the model's own |
| `reason`, `fix` | plain sentences, for a person |
| `command`, `check` | a command to copy, or absent |
| `detail` | the technical facts, said last |
| `code`, `facts` | the error's code at a load; what a reader of the JSON gets as `refusedAtLoadParts` |

wfpy writes the head line (`Agent 'animate' cannot use the model 'wan'.`) and
adds `agents` and `model`. The engine writes the rest. Today wfpy holds the
words for six kinds; they move with the driver, so a new kind needs no change
in wfpy.

### The note

The note that a model is here (`wfpy-ready.*.json`) becomes general and becomes
wfpy's. When a look says yes, wfpy writes in its own cache folder
(`~/.cache/wfpy/ready/`):

- what was asked: the engine's folder and its files' times, the table, the
  host's Python, the variables of `cache_env`;
- the size of each path in `files`, where it links to, and the hash of those up
  to 64 KB;
- which `asks` were answered with no refusal.

Later, wfpy holds the note to the disk with the standard library. If all of it
still holds, and each ask was answered before, no host is started. Otherwise
the look is made again. So a run whose models have not changed starts no host
for its check, as today. Unlike today, the first time an agent asks a model
something new, a look is made. A refusal is never noted.

The notes that main writes into the Hugging Face cache are not read any more.
No release has written any. The cost is one more look for each model. The notes
of a stopped download and its partial files stay as they are, in the hub's
cache, and belong to the driver. No download starts again.

### The download

The rule stays: a download runs in a process of the host's, a cancel kills it,
its model stays loaded, and its unfinished files are kept or removed as its
engine does today. An engine's `fetch` runs in that process:

1. It calls `job.partials(folder, "*.incomplete")` before it starts.
2. It calls `job.progress(...)` as it goes. wfpy works out the speed, the time
   left and whether it has stalled, and writes the lines.
3. It returns when the files are here, or raises `job.error("download-failed",
   ...)`, `"no-access"` or another code.

The folder and the pattern are sent on in the `downloading` event. The host
removes such files when it ends a download, and wfpy does when it kills a host.
Both have the pattern `*.incomplete` written into them today. The checks on
what may be removed do not change: open in a process of the group, under the
folder named, the same file.

The host today refuses a download where `HF_HUB_OFFLINE` is set. That becomes
the driver's own refusal, in the same words.

### The commands

| Command | An engine with listed files | An engine with a `look` |
| --- | --- | --- |
| `models needed`, and the check before a run | from the disk, no host | the note, else `look` |
| `models needed --sizes` | from the list, no network | `look` with `remote` |
| `models list --check` | from the disk | the note, else `look` |
| `models pull` | wfpy's fetch | `fetch`, then `look` |
| `models pull --discard` | wfpy removes the partial files | `discard` |
| `models search --engine mmaudio` | the models of the data file | `search` |
| `models inspect large_44k_v2 --engine mmaudio` | kinds, inputs, options, files, sizes, the table's lines | `inspect` |

Without `--engine`, `search` and `inspect` ask `diffusers`, as today. Their
JSON keeps its fields. An engine leaves out what it cannot say. Where an engine
has no answer, the command says `The engine 'x' has no search.`

## For whoever writes an engine

```
wfpy engines new engines/mymodel --makes audio     a folder that works as it is
wfpy engines check engines/mymodel                 is it right?
wfpy engines list [--json] [--workspace DIR]       which engines there are, and from where
```

**`new`** writes the two files, a small engine like the one at the top of this
document, with a comment at each place to change. It prints the lines for the
connectors file. The next `check` passes before anything is changed.

**`check`** runs the engine in a real host and a real process of its own. It
uses no other test and no other process than a run does. `--python`,
`--device`, `--model`, `--table KEY=VALUE` and `--input video=clip.mp4` say
what to run it with. `--allow-model-download` lets it fetch.

| It checks | How |
| --- | --- |
| the data file | every key; each option inside wfpy's bounds; every listed file described |
| the code loads | on the host's Python; the functions named in `answers` are there; no package of `[[packages]]` was imported by loading it |
| the packages | each is found, or its line is printed |
| a missing model | asked for a model that is not here, it says so in words, and nothing is loaded |
| the load | it ends, says what it takes, and prints nothing into the protocol |
| each kind it makes | one small generation for each extension; the file begins as such a file does; the facts agree |
| the seed | two outputs of two seeds differ. One seed twice is compared and said, not required |
| the steps | `job.step` was called, at least twice, and reached its total |
| a cancel | after the first step: the generation ends within the grace, no file is left, and the next one works in the same process |
| a refusal | an option out of bounds is refused before the model is asked; one the engine refuses keeps the model |
| the release | the model is dropped, loads again, and generates again |
| memory | what `weights_mb` said against what the load took, where wfpy can measure |

It prints a line for each: `ok`, `failed` with what to do, or `not checked`
with why (the model is not here, no package, no input given). It exits with 1
if one failed. `--json` gives the same to a CI job. Input pictures it makes
itself; a video or a sound has to be given.

The fake engine is the reference: it passes every row, and wfpy's own tests run
the check on it, on the template and, once it is out, on the driver with the
stand-in libraries.

A page, `docs/engines.md`, tells all this to a person in the order they need
it. This proposal is not that page.

## The diffusers driver, whole

The contract has to carry the driver without loss, so each thing it does today
has its place:

| Today | In the contract |
| --- | --- |
| `load`, forms by `from_pipe`, offload, tiling | `load`, `generate`; the driver's own |
| an agent that gives a reference (`forms`), a length, a frame size, an input never given | the `asks` of `look` |
| `dtype` by part | `[table] dtype` with `parts`; its refusal by `look` and `load` |
| `folder_refusals`, `refused_before_load`, `packages_refused`, `longest_sound` | `look`, with the standard library first |
| the hub's configs for a model not here (`hubLook`) | `look` with `remote` |
| `--sizes` (`dryRun`, a cache of its own) | the same |
| `noted_ready`, `hub_cache_of` | wfpy's note, and `cache_env` |
| `loras_missing`, `fetch_loras` | `look` and `fetch` with `what = "lora"`, called by wfpy |
| a LoRA attached in a generation, its room, its figures | `job.room`, then `job.holds` |
| `adaptersLoaded` and its line | `job.note` and `job.record` |
| `lora-mismatch`, and a model that must go | `job.error(..., lora=, untrusted=)` |
| the continued download, its tally, its notes | `fetch`, with `job.progress` and `job.partials` |
| `--discard`, the bytes a stopped pull kept | `discard`, and `unfinished` of `look` |
| `estimate`, and an offload that counts as 0 | `weights_mb`, 0 included |
| `room_device`, `describe`, `engine._torch` | `job.torch_device`, `job.record` |
| `_Peak`, the budget, `overBudget`, the cache given back, out of memory | wfpy's, around every engine |
| `negativePromptUnused`, `framesAsked`, `soundDropped`, `notes` | `job.note`; the facts by `job.record`, under the names they have |
| `sound_parts`, `_write_sound` | `job.write_sound` |
| pictures by Pillow, video by imageio | the driver's own, to the path it is given |
| `search`, `inspect`, their tasks | `search`, `inspect` |
| tokens (`token_env`) | `request["token"]` |
| `HF_HUB_DISABLE_IMPLICIT_TOKEN`, `HF_HUB_DISABLE_TELEMETRY` | wfpy keeps setting both for every host: they protect the person whatever the engine |

By the inventory of main at `9a0f58c`, about 6,100 of the host file's 11,773
lines are the driver's or the hub's. About 860 serve any engine with PyTorch or
files of its own, of which most stay in wfpy behind `job`. About 4,800 are the
host.

## What stays and what changes

**Stays the same:** every workflow file; every connectors file; the options and
their bounds; the seeds; the journal and the resume; the graph's `meta.agent`;
the feature `agentTransports`, but for one added field; the run's lines and the
fields of its record; the Hugging Face cache, so no model is fetched again; the
fields of the commands' JSON.

**Changes for a user:**

- Plain `wfpy` needs `wfpy-diffusers` for a diffusers model, also where the
  model runs on another Python. One line says so.
- A sound agent can be given a video. A video or a sound that a prompt names
  today, which puts its path in the text, is refused there from now on, as a
  picture is.
- Four mistakes are said when the run is about to start, and no longer when the
  file is imported (The inputs an agent can have).
- The first look at a model with a new question starts a host, about half a
  second and no library.

**Changes for an IDE:** `refusals` may have the kinds `engine` and `options`
beside today's, with the same fields, and later kinds of other engines. A
reader shows `reason`, `fix` and `command`, and needs no list of kinds. We did
not open the IDE to see that it does.

## Trust and safety

**An engine is code, run with the person's rights.** It can read their files
and use the network. wfpy does not confine it, and says so in `docs/engines.md`
in those words. Using a project's engine is trusting the project, as running
its workflow is.

What limits who runs what:

- Nobody's engine runs because it is there. A model's table has to name it, and
  an agent the model.
- Listing engines, models and needs reads data files. The exception is a look
  that a note does not answer, which runs the engine's code on the host's
  Python.
- `download = true` stays the user's to give.

What wfpy checks: the data file; the contract; the packages; size and hash of
each listed file; that each output is a file with something in it, at the path
wfpy chose.

What it cannot check: what `engine.py` does; that an engine asks nothing of the
network; that a file is what its author says it is. A hash proves only that it
is the file the engine's author listed.

Weights in Python's pickle format can run code when they are read. The driver
loads safetensors only. Other models have nothing else, MMAudio among them. We
propose that each model's process has `TORCH_FORCE_WEIGHTS_ONLY_LOAD=1`, with
which PyTorch reads such a file as data and refuses the rest, whatever the
library asked. An engine can undo it: it is a safe default and not a wall.

wfpy says nothing about any model's licence. That is between the person, the
engine and the model's publisher.

## The pull requests

Main works after each. Sizes are changed lines with their tests, moved lines
apart, all rough. The branch `fix/what-a-class-needs` is merged first, since it
changes the same functions.

| # | Content | Changed | Moved |
| --- | --- | ---: | ---: |
| 1 | **Seams.** What asks an engine's name asks the engine. The PyTorch helpers leave the driver's class and are called around it. The download's supervision, in the host and in wfpy, takes its folder and its pattern as values. No behaviour changes; the tests of today hold it | 500 | 300 |
| 2 | **The door, the fake engine first through it.** `engine.toml` and its reader, `[engines.*]`, entry points, loading by folder, `job`, the video and sound inputs, the check of an agent against its engine before a run, the messages. The fake engine becomes `src/wfpy/engines/fake/`, shipped as package data. The driver stays as it is, beside the door | 1,900 | 430 |
| 3 | **Listed files.** The fetch, the cache folder, and the commands and the check for such engines, with no host | 1,100 | 0 |
| 4 | **For whoever writes an engine.** `wfpy engines new`, `check`, `list`; the template; `docs/engines.md`; a skill | 1,000 | 0 |
| | *MMAudio in wfpy-generate: the engine, the Foley agent, a workflow. It can begin after 2 and is whole after 3. It is the proof, by somebody outside, before the driver moves* | *400* | |
| 5 | **The look.** wfpy's notes; the asks; refusals with their words; `needed`, `list --check` and the check before a run through it. The driver answers from `src/wfpy/engines/diffusers/` | 1,000 | 1,500 |
| 6 | **The download, the search.** `fetch`, `discard`, `search` and `inspect` through the door | 700 | 2,400 |
| 7 | **The driver behind the door.** `load` and `generate`; the driver's data file; the closed lists go (`MODEL_ENGINES`, `SAMPLERS`, `OWNED_ARGUMENTS`, the table's values) | 800 | 2,500 |
| 8 | **The second package.** The folder moves to `engines/diffusers/`, with its `pyproject.toml`, CI for both, the release of both, the extras, and the line of a missing engine | 500 | the folder |
| 9 | **Tests and texts.** The driver's tests and stand-ins move beside it. The tests that are not about diffusers use a test engine with a download. README, skills, `CLAUDE.md` | 800 | 3,000 or more |

What each is held by:

- **2.** The fake engine's tests of today, unchanged but for its import; the
  probes of this proposal as tests; a table of faulty data files and their
  messages; the class matrix of inputs; the feature equal to today's. The
  owner's ruling is testable here: no test of 2 to 4 imports a model's library.
- **3.** A server on this machine that stops, gives no ranges, sends wrong
  bytes and redirects; the cancel, and the kill of wfpy, with no partial file
  left open.
- **5 to 7.** The driver's tests of today, with their paths changed and nothing
  else. After 7, the real model on GPU 0 and the drift check, which CI does not
  run and which must follow the moved tables.
- **8.** An install of each row of the table What installs what, on 3.10 and
  3.13, from built packages: plain `wfpy` with a host on another Python gets
  the line, then the package, then a picture.

After 7 the move itself changes paths and nothing else. That is why it comes
late: until then every step can be taken back.

## What was tried

The programs are small and are not in the repository. Each ran on 3.10 and
3.14, with no network but a server on the machine itself, and no GPU.

| Claim | What was run | Result |
| --- | --- | --- |
| `engine.py` loads by its path under `-I`, and imports its neighbours | a folder with a neighbour, a sub-folder, and a `json.py` | holds; `sys.path` unchanged; the standard `json` is not hidden |
| an error is known without a shared class | an engine's own class with a `code` | holds |
| a package's folder is found with none of its code run | a package whose `__init__` raises: installed, editable by path, editable by hook | holds; 3.14 found it and 3.10 ran it, and the other way round |
| finding is cheap | a scan of 25 to 78 packages | 3.5 to 9 ms |
| the data file is read alike on 3.10 | `tomli` and `tomllib`, the three files above | holds |
| the feature can be derived | `transports.local.options` from the driver's file, against main's | equal |
| today's host can serve such an engine | a copy of the host file with an adapter of 161 lines; host, worker and client otherwise unchanged | loads, two seeds, room refused in words, a refusal that keeps the model, a cancel at a step that leaves no file, a fault that ends the process and loads again |
| asking a host costs half a second | the fake engine, a host and its worker | 0.43 to 0.57 s, then 1 to 2 ms |
| listed files can be fetched with the standard library | a server that redirects, stops, has no ranges, sends wrong bytes | goes on where it ended; starts again once; keeps nothing wrong |

**Not tried:** the sketch of MMAudio's engine; anything of the driver behind
the door; `job.torch_device` and the memory helpers, which are today's code to
be moved; macOS and Windows, where links may need a copy; the names
`wfpy-diffusers` and `wfpy_diffusers` on PyPI; the IDE.

## Questions

For the owner:

1. **Does 1.5.0 wait for the driver to leave?** If it does not, people will
   have installed a wfpy that contains the driver, and some will need one
   command after an update. *We recommend that 1.5.0 waits for all nine: it is
   the first release with local models, so nobody has to change anything. If
   the date matters more, release after 4, with this line in the changelog.*
2. **An engine's own options under `extra`, or beside the others?**
   `options={"solver": "euler"}` is shorter. But a class could then no longer
   refuse a misspelt option, for any engine. *We recommend `extra`.*
3. **Where do listed files go?** They are large, and `~/.cache` is on the
   system's disk. *We recommend `~/.cache/wfpy/models`, as other tools do, and
   `WFPY_MODEL_CACHE` for another disk.*
4. **`TORCH_FORCE_WEIGHTS_ONLY_LOAD` for every model's process?** *We recommend
   it.* An old model whose file holds more than weights is then refused, with
   PyTorch's own message.
5. **May a project replace an installed engine by its own of the same name?**
   *We recommend yes*, with the line of `wfpy engines list` that says so.

What we are unsure of:

- **`search` and `inspect` are the hub's in form.** Downloads, likes and gated
  access mean little to another engine. We keep them since the driver needs
  them, and expect few others to write them.
- **LoRA is in the contract by name.** A general "part added to a loaded model"
  would be cleaner. One engine has such parts, so we did not invent it.
- **The steps of a load by a library that offers none.** A cancel during it
  still ends the process, as today. The contract has no better answer.
- **How much of the driver's look needs its library.** The function that
  refuses before a load says "cannot tell" for some classes. We count these as
  few from reading it, and did not measure it.
