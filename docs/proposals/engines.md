# Proposal: engines outside wfpy

**Status:** accepted, and being built in the order of The pull requests. An
independent review read it against main; what the review changed is in the text
below. Its claims were tried with small programs (What was tried, near the
end); where a claim was not tried, the text says so.
**Affects:** wfpy (the model host, `connectors.toml`, the `wfpy models`
commands, a new `wfpy engines` command, the check before a run, the sidecar's
feature `agentTransports`, by one added field); later a second package,
`wfpy-diffusers`.
**Release:** 1.5.0 waits for all of it (Decisions, at the end).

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
| `engine.py` | the code: `load` and `generate`, and up to eight more functions | a process of the model's own, on the Python that has the model's library |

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

`load` gets the model, and what the agent of this firing asks of it:

```python
{"name": "foley", "model": "large_44k_v2", "kind": "audio",
 "table": {}, "loras": [],
 "folder": "/home/me/.cache/wfpy/models/mmaudio/large_44k_v2-3f1c09aa",
 "asks": [{"agent": "foley", "inputs": ["text", "video"],
           "options": {"steps": 25, "negative_prompt": "music", "extra": {"solver": "euler"}}}]}
```

`generate` gets one firing:

```python
{"name": "foley", "model": "large_44k_v2", "kind": "audio",
 "agent": "foley", "fire": 1, "attempt": 1,
 "prompt": "paws crunching through deep snow", "negative_prompt": "music",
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

    lengths, clip, sync = model["lengths"], None, None
    # What the agent wrote, or the data file's default.
    steps, solver, guidance = (job.option(o) for o in ("steps", "solver", "guidance"))
    seconds = float(job.option("seconds") or (30.0 if "video" in request["inputs"] else 8.0))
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
                clip, sync, [request["prompt"]], negative_text=[request["negative_prompt"] or ""],
                feature_utils=model["features"], net=model["net"],
                fm=Steps(0, solver, steps), rng=rng, cfg_strength=guidance)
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
| a model's process (the worker) | the host's | `look`, `weights_mb`, `search`, `inspect`, `discard` | only where the answer needs it |
| the same process | the host's | `load`, `generate`, `release` | yes |
| the download process | the host's | `fetch`, or wfpy's own fetch of the listed files; a `look` with `remote` | only what they need |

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
- **It is asked seldom.** A run asks only what its notes do not answer, and its
  first load then uses both processes.

What a look costs is the engine's to keep low. A host and a model's process
that import no library take 0.43 to 0.57 s together on this machine. The
driver's own library takes far longer: importing PyTorch and diffusers took 6.8
to 7.6 s there, with the files in memory already. So the driver's `look`
answers with the standard library first (no folder in the cache, an index
alone, a missing package, the refusals it can read from the configs), and the
note is not held to what a look does not read (The note).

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

The file is somebody else's text, so it is bounded before it is believed. wfpy
reads 1 MB of it at most and refuses a longer one before parsing it. Its values
nest 20 deep at most, a number has at most 64 bits, and a control character
other than a line break or a tab is refused: a terminal would run it.

### Its keys

| Key | Required | What it says |
| --- | --- | --- |
| `contract` | yes | the contract's number, `1` |
| `version` | yes | the engine's own version, a text. It is in the run's record |
| `about` | no | one sentence for a person |
| `python` | no | the Python the host needs, `">=3.11"` |
| `answers` | no | which of `look`, `fetch`, `discard`, `search`, `inspect` `engine.py` has, so that wfpy knows what it may ask without running it. |
| `look_reads` | no | the options a look reads of an agent, such as `["size", "seconds"]`, or a table of them by kind, `{ video = ["size"], audio = ["seconds"] }`. An edit of any other option asks nothing anew. The inputs and the table always count |
| `cache_env` | no | the environment variables that say where the engine's cache is. A note holds only while they are the same |
| `tasks` | no | the words `wfpy models search --task` takes for this engine; any, where it is left out |
| `[makes.<kind>]` | one at least | `kind` is `image`, `video` or `audio` |
| `extensions` in it | yes | the files it writes, among those wfpy knows for the kind |
| `inputs` in it | yes | what it can be given: `text`, `reference`, `mask`, `video`, `sound` |
| `needs` in it | no | those it cannot do without |
| `writes` in it | no | `[makes.audio]` only: `true` for an engine that writes its sound files itself, without `job.write_sound` |
| `[options]` | no | which of wfpy's options it takes: `steps = {}`, narrowed by `kinds`, `min`, `minExclusive`, `max`, `values`; `default` and `note` for a reader. A `min` is the least it takes, itself included; `minExclusive = true` leaves it out, as wfpy's own bound of `seconds` does (more than 0) |
| `[extra]` | no | the engine's own options, reached as `options["extra"]`: `type`, and the same keys. `refused = "..."` names one it sets itself and what to use, or is empty. `"*" = {}` passes names it does not list on to `generate`, which checks them |
| `[table]` | no | the keys of `[models.*]` it reads, beside wfpy's: `type`, `min`, `max`, `values`, `default`. `parts = true` lets `dtype` be a table by part |
| `[[packages]]` | no | what the host's Python must have: `module`, and `pip` (one package, by its name or at an address, never an option of `pip`'s) or `say` (one line, where a command would be wrong); and `python`, the oldest one the package installs on, `">=3.11"`: where it is missing and the host's is older, wfpy says to name another Python, and one that is there runs. And `for`, a few words, where only some models or files need it (`for = "a LoRA"`): it stops nothing where it is not there, and wfpy's command for the packages that every model needs brings it too. The reply of a load says the version of each that it imported (`packages`), and the run's line that of the first two. A package that only some models or files need is the engine's to ask for, by `job.error`, `for` or not |
| `[models.<id>]` | no | a model with known files: `files`, a list of names. The id is a name, not a path |
| `[files."<name>"]` | no | `url`, `bytes`, `sha256` of one of them, all three. The name is a path inside the model's folder: none that starts with `/`, none with `..` or `\`. The address is `https`; `http` is for this machine alone |

An entry of `[options]`, `[extra]` and `[table]` is written as the feature
`agentTransports` writes an option today, so there is one form to know. The
types are `int`, `number`, `str`, `bool` and `table`.

`default` is what the engine uses when nothing is given, and a value JSON has:
no date, no infinity. wfpy shows it and does not fill it in:
`request["options"]` holds what the agent wrote. The driver needs this: it
refuses `vae_tiling` where it was asked and cannot be done, and only notes it
where it was not asked. An engine that does not care asks
`job.option("steps")`, which gives the agent's value or the default, so that
the number is written once.

An engine that has `fetch` has `look` too: the look says where the unfinished
files will be (The download).

### What of contract 1 is not built yet

The contract is one number, and its parts are built one after another. Until
the pull request beside it is merged, an engine that uses one of these gets
nothing from it:

| Part | Comes with |
| --- | --- |
| the driver as an engine of a folder, and an installed package in its place | 5 to 8 |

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
writes = true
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
load_ms = { type = "int" }
step_ms = { type = "int" }
decode_ms = { type = "int" }
release_ms = { type = "int" }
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
look_ms = { type = "int" }
revision = {}
variant = {}
dtype = {}
offload = {}
vae_tiling = {}
```

A time below zero blocks until a cancel. Three of its cues are the host's to
play, since they are about the host and not about a model: `crash_at_step` ends
the host, the word `pool` in `gated` holds a load between its reply and its
place among the loaded models, and `look_ms` makes the look at a LoRA slow.
They are not part of the contract. They live in the host file, in one class
named `_FakeCues`, which only wfpy's own `fake` folder gets.

### The diffusers driver's

```toml
contract = 1
version = "1"
about = "Pictures, video and sound from the diffusers models of the Hugging Face hub."
answers = ["look", "fetch", "discard", "search", "inspect"]
look_reads = { video = ["size"], audio = ["seconds"] }
tasks = ["text-to-image", "image-to-image", "inpainting", "text-to-video", "image-to-video", "text-to-audio"]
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
mask_image = { refused = "an image input with the role 'mask'", kinds = ["image"] }
num_images_per_prompt = { refused = "one output port for each image", kinds = ["image"] }
generator = { refused = "options['seed']" }
output_type = { refused = "the output port's extension" }
return_dict = { refused = "" }
callback_on_step_end = { refused = "" }
callback_on_step_end_tensor_inputs = { refused = "" }
callback = { refused = "" }
callback_steps = { refused = "" }
num_frames = { refused = "options['frames']", kinds = ["video"] }
frames = { refused = "options['frames']", kinds = ["video"] }
frame_rate = { refused = "options['fps']", kinds = ["video"] }
num_videos_per_prompt = { refused = "one output port for each video", kinds = ["video"] }
num_waveforms_per_prompt = { refused = "one output port for each sound", kinds = ["audio"] }
audio_end_in_s = { refused = "options['seconds']", kinds = ["audio"] }
audio_length_in_s = { refused = "options['seconds']", kinds = ["audio"] }
audio_duration_s = { refused = "options['seconds']", kinds = ["audio"] }
audio_duration = { refused = "options['seconds']", kinds = ["audio"] }
duration = { refused = "options['seconds']", kinds = ["audio"] }

[table]
revision = {}
variant = {}
dtype = { values = ["auto", "float32", "float16", "bfloat16"], default = "auto", parts = true }
offload = { values = ["none", "model", "sequential", "group"], default = "none" }
vae_tiling = { default = false }
token_env = {}

[[packages]]
module = "torch"
say = "PyTorch, the build for your card: https://pytorch.org"
[[packages]]
module = "diffusers"
pip = "diffusers>=0.43"
python = ">=3.11"
[[packages]]
module = "transformers"
pip = "transformers>=5.27"
python = ">=3.11"
[[packages]]
module = "accelerate"
pip = "accelerate>=1.16"
python = ">=3.11"
[[packages]]
module = "safetensors"
pip = "safetensors>=0.8"
python = ">=3.11"
[[packages]]
module = "PIL"
pip = "Pillow>=13.0"
python = ">=3.11"
[[packages]]
module = "peft"
pip = "peft>=0.22"
python = ">=3.11"
for = "a LoRA"
[[packages]]
module = "sentencepiece"
pip = "sentencepiece>=0.2.3"
python = ">=3.11"
for = "some tokenizers"
[[packages]]
module = "google.protobuf"
pip = "protobuf>=7.37"
python = ">=3.11"
for = "some tokenizers"
[[packages]]
module = "ftfy"
pip = "ftfy>=6.3"
python = ">=3.11"
for = "the prompts of some video models"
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
| **The generation** | the call | what the engine refuses with a code. The driver turns a `ValueError` of its library before the first step into `bad-options`, and the model stays; that is its rule, not the contract's |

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
fields of `@agent`, not about engines. The names of the samplers, the arguments
of a call that an agent may not give and the value of an option in force
without one are the driver's data file's: wfpy reads them there and has no list
of its own. `_ONE_KIND_WHY` stays with the closed list, its words no longer
naming models of one library.

### The inputs an agent can have

| Input | Role | How wfpy knows it |
| --- | --- | --- |
| a `str`, or a text file | text of the prompt | as today |
| a picture | `reference`, or `mask` | its extension; the role by `options["roles"]` where there are two |
| a video | `video` | `.mp4`, or any extension with `roles = {"Clip": "video"}`. A `.gif` is one where the engine takes a video; to any other it is a file with no role, as before engines |
| a sound | `sound` | `.wav`, `.flac`, `.mp3`, `.ogg`, or by `roles` |

Any agent of the `local` transport may have any of them, whatever it makes. The
engine's `inputs` says what it takes, before the run:

```
Agent 'bark' gives its model a video, and 'hum' makes sound from text only.
  Choose a model that makes sound from a video for 'bark', or remove its input Clip.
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
- An installed engine that cannot be used is there too: its entry has every
  field, all of them empty, and `fault`, the text a person reads. No other entry
  has `fault`. The feature is made when it is asked for and not when wfpy is
  imported, so no engine's mistake can stop the sidecar from starting.
- `transports.local.options` says for `roles` the four an agent may name
  (`reference`, `mask`, `video`, `sound`), for every kind, and in `byExtension`
  the role an extension has without it. Which of them a model takes is in the
  `inputs` of its engine.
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
| `start(job)` | no | imports the engine's library, once, before all else of the first load or estimate, never for a check. The model may not be here yet, so it reads none of its files. Its time is said apart from the load's (`startMs`) |
| `weights_mb(request, job)` | no | what the load will put on the device, in MiB; `0` for a model kept off it, `None` if unknown. Loads nothing. Used for the room before a load and for the run's estimate, which says the words of a `job.error` raised here |
| `release(model, job)` | no | lets go of what dropping the object would not. It may be called as the process ends, on another thread than the load's |
| `look(request, job)` | no | whether a model is here, and what it would refuse (A model's files) |
| `fetch(request, job)` | no | downloads a model, in the download process |
| `discard(request, job)` | no | removes what a stopped download kept: `{"files": n, "bytes": n}` |
| `search(request, job)` | no | `wfpy models search`, in the form `docs/model-downloads.md` gives |
| `inspect(request, job)` | no | `wfpy models inspect`, the same. What a pull would fetch, wfpy asks the engine's `look` with `remote`, for the `revision` and the `variant` that `inspect` answered |

A library is imported inside the functions that need it, not at the top of the
file. Then a look costs no import.

**Which functions run at the same time.** Each request runs on a thread of its
own. A `look` for a LoRA can run beside a `generate`. Two `generate` run at once
only where the host's table allows more than one (`max_concurrent`).

**How long each may take.** Past its limit the function is given up on. The
model's process is then ended, unless it holds a model that may be generating
for another agent.

| Function | Limit |
| --- | --- |
| `start`, `weights_mb` | 300 s together for an estimate; else the load's |
| `load` | `load_timeout_s` of the host's table, 900 s |
| `generate` | the agent's `timeout_ms`, then `cancel_grace_s` |
| `release` | 10 s. Past it, or where it raises, the model's process is ended |
| `look` | in a check, 180 s, or the host's `load_timeout_s` where that is less; at a load, the load's; for a LoRA of a loaded model, which may be generating, 10 s (`WORKER_LOOK_S`), past which the load that asked fails |
| `fetch` | none, as long as bytes arrive: `download_stall_s` |
| `search`, `inspect`, `discard` | 180 s |

**Programs an engine starts**, such as ffmpeg, must stay in the process group
they are born in (no `start_new_session`), or a stop leaves them running. They
find nothing on their standard input.

### `request`

A plain dict. For every function but `generate`, `start` and `release`:

| Key | What it holds |
| --- | --- |
| `name`, `model`, `kind` | the table's name, its `model`, and `image`, `video` or `audio` |
| `table` | the values in force for the keys of `[table]`: the table's, the user's and the workspace's files merged, and the `default` of a key that none sets; and for `revision` and `variant`, first what `--revision` asks, then the table's, then the agent's option, then the `default`. An empty one in a table is as none written, but takes a `default` away |
| `folder` | the model's folder: of its listed files, or what `look` said. In the `weights_mb` of an estimate it is given for listed files and for a model that is a folder, and is `None` where only the engine's `look` knows it. An estimate does not ask an engine whose listed files are not here yet, or not held to their hashes yet. A `look` is given it where a note says the model is here: then only the refusals are asked |
| `asks` | what agents ask of it: `agent`, `inputs` (roles), `options` as written. For a `load`, the agent of this firing alone; for a `look`, the run's agents of this model. A `look` for a command that has no agent (`models list --check`) has one ask with no `agent` |
| `loras` | the LoRAs it will be used with: `name`, `model`, `revision`, `weight_name`, `file` |
| `what` | `look` and `fetch` only: `"model"`, or `"lora"` for one LoRA, whose `name`, `model`, `revision` and `weight_name` these then are |
| `remote` | `look` only: true where it may ask the engine's hub, fetching no weight. Such a look runs in the download process |
| `loading` | `look` only: true where a load asks it, or a generation for a LoRA, and false for a check. `start` was called where it is true |
| `sizes` | `look` with `remote` only: true where what a download would fetch is asked (`to_fetch`: `models needed --sizes`, `inspect`), false before a run, which needs only what a load would refuse |
| `token` | the variable's name of `token_env`, for `fetch`, `look`, `inspect` |

`search` gets `words`, `task` and `limit` instead, and `token`. `inspect` gets
the first rows, `table` made of the command's flags, and `prefer_variant`: true
where the variant is a wish and not a demand (`diffusers` alone is asked so, for
`fp16`). Both return a dict of what JSON holds, in the shape that the host holds
it to (`_search_takes`, `_inspect_takes`; docs/engines.md, Finding a model).

For `generate`: `name`, `model`, `kind`; `agent`, `fire` (which firing of the
agent, from 0) and `attempt` (from 0); `prompt`, a text, empty where the agent gives
none; `negative_prompt`, `None` where it gives none; `options`, without `seed`,
`roles`, `revision`, `variant`, `negative_prompt` and `loras`, which are
elsewhere here; `inputs` (role to path); `loras` (with `file` and `weight`);
and `outputs`, each with `port`, `path`, `ext` and `seed`.

**A model that is a folder** (`model = "/models/mine"`, or a path from the
project) is loaded where it is. `model` and `folder` are then both its whole
path, a `look` is asked for the refusals alone, and nothing is ever fetched for
it. An engine whose data file lists its models takes no folder. A LoRA that is
a file or a folder is the same: wfpy finds it, with no host, and `file` is its
path.

- **Seeds are wfpy's.** Each output has its own, chosen as today. The engine
  uses it and makes no other.
- **The path is not the final one.** The engine writes a hidden file beside it.
  Its ending is the real one, `.wav` here, for a writer that goes by it.
  wfpy checks that every output is there and not empty, then renames them all.
  A generation that fails, or is cancelled, leaves no file, whatever the engine
  did.

### `job`

What the engine is handed in place of an import. A helper is in it only if two
of the three engines need it, or if the driver could not be moved without it.

| Member | What it does |
| --- | --- |
| `job.step(done, total)` | says a step is done, and raises `job.Cancelled` if the firing was cancelled. `total` counts the steps of all outputs, and is 0 where it is not known. In a `load` it is a point where a cancel can end it, and says nothing. On a Mac the memory is read here, since PyTorch keeps no peak there |
| `job.cancelled(wait=0)` | whether it was, for a loop that cannot raise; it waits for a cancel up to `wait` seconds |
| `job.option(name)` | what the agent wrote for an option of `[options]` or `[extra]`, or the data file's `default`, or `None` |
| `job.Cancelled` | the class `step` raises, for an `except` that must let it through |
| `job.error(code, message)` | an exception to raise: a refusal in words, the model kept. Beside the message, its parts, for an editor that shows them apart (The parts of a refusal). `untrusted=True` where the model can no longer be relied on; `lora=` names the LoRA at fault. With `cause=`, an error that is PyTorch's out of memory, or any error where the code is `out-of-memory`, `message` says what was being done ("loading a LoRA into"), and wfpy makes the sentence, with the figures and what makes it fit |
| `job.torch_device(torch)` | the device of the host's table (`"cuda:0"`, `"mps"`, `"cpu"`), checked to run this build of PyTorch, with the host's `threads` set. From then on wfpy measures the process itself. Asked again in one load, it answers the same. wfpy calls it itself before the room of a load, for an engine that lists `torch` and has not |
| `job.holds(weights_mb=, call_mb=)` | what the model takes in all, for an engine without PyTorch, or after `generate` added a LoRA to it. In a `generate` the measured peak begins anew here, so that what was added is not counted twice |
| `job.room(mb, what, advice="")` | asks for room in the middle of a generation (a LoRA), or refuses with `no-memory`, `advice` at its end |
| `job.wrote(output, **facts)` | says an output is written, with what the run prints and records of it: `width`, `height`, `frames`, `fps`, `seconds`, `sampleRate`, `channels`. Of a video, say `frames` and `fps`, or `seconds`: without its length an editor shows it as a picture. `ms` is the time of its own call, where each output has one. Said again of one output, the facts are added. What wfpy knows of a sound it wrote (`write_sound`) is said only while the file is as `write_sound` left it, by its inode, its size and its time: an engine that writes to it, tags it or puts another in its place says all of it again |
| `job.write_sound(output, samples, rate)` | writes `.wav`, `.flac`, `.mp3` or `.ogg`, 16 bits a sample, with the model, the prompt, the seed and the `steps` in the file (of one output, not the total `job.step` counts: those `job.record` said, else the agent's); refuses silence and samples that are no numbers (`blank-output`, with a larger `dtype` to try where the engine takes one), and says `wrote`. `samples` is `(channels, samples)`, or `(samples,)` for one channel: a tensor on any device and of any float type, or an array, or a list. A generator is refused, since what fails as it is read is the model's. Its range is -1 to 1, and what is past it is cut there |
| `job.note(text, once=False)` | one line under the agent's name in the run's log: a line break in it becomes a space, a control character is shown and not run, and past 2,000 characters it is cut; with `once`, one time a run for each agent |
| `job.record(**facts)` | facts for the run's record: `pipeline`, `dtype`, and `steps`, those of one output; in `load`, `weightsMb`, what a model kept off the device takes of the computer's memory. A name by which a run reads a chat model's reply (`usage`, its tokens) is kept as `engineUsage`. One name has a meaning: the `loadMs` of each of `adaptersLoaded` is taken off the generation's time |
| `job.host` | `name`, `device`, `threads`, `memory_mb`, `headroom_mb` of the host's table |
| `job.scratch()` | a folder to work in. One for each call of a function, the same one at each ask of that call; it is removed when the function has returned. Where the process ended first, the host removes it, and wfpy where the host was killed. It is left only where wfpy and the host are both killed outright, in the temporary folder as `wfpy-scratch-*` |
| `job.partials(folder, remove=, keep=)` | `fetch` only, for an engine whose `look` could not say it: where its unfinished files are (The download). It returns when the host knows |
| `job.progress(files=, files_done=, files_here=, bytes_total=, bytes_done=, bytes_here=)` | `fetch` only: how far it is; any of them may be left out. `files_here` and `bytes_here` are what was here before it began, which the other two count too. For a download that goes on from what it kept: `bytes_kept=`, `files_kept=`, `bytes_received=`, `bytes_in_flight=`, `sizes_unknown=`, `checking=(name, bytes, read)`, `restarted=(name, why)`, `largest_left=(name, bytes)`. Each is a field that the events of a download have (docs/model-downloads.md) |

### Errors, without a shared class

The host's file is run by its path, so its classes are not those of any module
an engine could import. An `except` there would not catch them. The rule
therefore reads the exception and not its class:

- `job.error(...)` gives an exception of the host's own.
- **Any exception with a `code` that is one of the contract's, and a
  `message`,** is a refusal too, with its `untrusted` and its `lora` where it
  has them. An engine may have its own class with these. The driver raises in
  about 67 functions, and they keep their class. The `message` is asked for
  because a library's exceptions may have a `code` of their own.
- `job.Cancelled` ends the generation as cancelled. If a library swallows it,
  wfpy delivers nothing of what `generate` returns after a cancel, removes its
  files, and says that it ended late, as today.
- **An engine catches what it names.** An `except Exception` around a library's
  call has to let `job.Cancelled` and PyTorch's out-of-memory error through
  first, or neither is said as what it is.
- PyTorch's out-of-memory error becomes `out-of-memory`. Its advice names what
  the engine lists: `offload` and a smaller `dtype` where they are in
  `[table]`, a smaller `size` of a picture or a video, a video's `vae_tiling`
  where it was off and fewer `frames`, and fewer `seconds` of a sound, where
  they are in `[options]`. What an agent asks for is named of a generation
  alone: less of it does not make a model load. Python's `MemoryError` is the
  computer's memory, and is said as that. The model's process is ended, since
  the error can leave tensors on the device. An engine that knows that the error
  came from beside its model (the writing of a file) raises
  `job.error("out-of-memory", "generating with", cause=exc)`: the same sentence,
  the model kept, and PyTorch's cache given back. `job.write_sound` does so by
  itself. Neither needs `job.torch_device` to have been called: the PyTorch that
  the engine imported tells the error.
- **A failed call leaves nothing on the device.** Once its error is said, wfpy
  empties the frames of the engine's that the error holds, so that a tensor of
  a firing that failed is gone before the next one, whatever names the engine
  gave its errors.
- **Any other exception is `failed`**, `SystemExit` and `KeyboardInterrupt`
  included, which command-line code reused as a library raises. So are a
  `job.Cancelled` where nothing was cancelled, and a code the contract does not
  have. The model is
  not used again: its process is ended, and its next firing loads it anew, as
  today.
- The reply's error says the line of the engine's own code that failed, in
  `where`: `file` (its path in the engine's folder), `line` and `function`. It
  is the last line of the engine's before a library's, and a refusal has none.
  A run's message does not repeat it; `engines check` prints it. A `release`
  that raised is said the same way, in `failed` of the release's reply.
- A run's record and events say an engine's refusal in fields too: its `code`,
  and its message as `reason` (docs/model-downloads.md).
- A code the contract does not have is in `engineCode`, as the engine gave it. It
  is a mistake for whoever writes the engine, so a run's message does not say it:
  the run's record has it (`error.engineCode`), and `wfpy run --verbose` and
  `engines check` print it. An engine that gives no message is said to have
  failed and to have given no reason.

**The parts of a refusal.** `job.error` takes `reason`, `fix`, `detail`,
`command`, `page`, `packages` and `case`, and an engine's own exception may have
them as attributes. The line a person reads and the fields of the record are made
of the same words, so neither says what the other does not:

- a `reason` is a part of the message, or it is not read. With none, it is what
  the message says before its `fix` or its `detail`;
- a `fix` or a `detail` that the message does not have is put after it;
- a `command` is put after it, and always said to be the engine's: "The engine
  'hum' says to run: ...". It is in the `fix` alone: the `command` of the record
  is wfpy's own, whoever the engine is, since an editor may offer it to be run;
- `packages` are read of an `engine-missing` alone. wfpy makes the command that
  installs them, with the Python of the host, in the sentence it has for the
  `[[packages]]` of a data file: one sentence for a missing library, whoever the
  engine is. A package is one by its name, with extras, versions and a marker
  (`hum[sound]>=1.0,<2`), or one at an address (`hum @ git+https://...`). An
  address is the engine's own word: the line has the whole command and says so,
  or has the engine's own `command` where it gives one (an address may need an
  option), and the record has the `packages` and no `command`. The name of a
  file (`hum.whl`), which `pip` opens in the folder it is run in, is no name of a
  package. For anything else (an
  option of `pip`'s, two in one text) wfpy has no command: then the record has
  neither, and the line has the engine's own command, or with none says which
  ones wfpy left out;
- a `case` is a word of the engine's. Those that wfpy says itself (`libraries`,
  `python-too-old`, `engine-code`, `sound-writer`, `wfpy-file`) are not read;
- each is an engine's text and is treated as its message is: a secret in it is
  masked before any cut, it is bounded, and a control character is shown.

What a person is told of a token, of a variable of theirs or of their connectors
file is wfpy's own and is made of none of this: a token that may not go is refused
before an engine is asked for a download.

The codes are today's (`ERROR_CODES`), the whole list open to an engine but for
`bad-request`, `cancelled` and `released`, which are the host's. An engine that
raises one of these three has `failed`, with its words. The driver raises none of
them: a kind, a dtype, an offload or a task of a search that it does not have, and
a LoRA's weight that is no number, are `bad-options`.

### What wfpy does around it

Before an engine's code is loaded, its process puts the two pipes it speaks to
the host by out of reach. Descriptor 1 points at standard error, as today, and
descriptor 0 at the null device. We probed why the second is needed: a program
that an engine started read half of a cancel from the pipe, and the cancel
never arrived. The download process does the same.

For a load, in the model's process:

1. The packages of the data file are looked for. One that is missing is said
   with how to install it.
2. `start`, once. A library that does not import is said before a byte of a model
   is fetched for it.
3. The model is looked for: the listed files, then `look`. If it is not here
   and may be downloaded, the host runs the download process, and the look is
   made again. The same for each LoRA.
4. What the look refuses of this agent, the load refuses, in the same words.
5. `weights_mb` is asked, and the host makes the room.
6. If the firing was cancelled meanwhile, it ends here.
7. `load` runs. What the model takes is `weights_mb`'s answer, else what
   PyTorch then holds.

For a generation, wfpy measures the peak, gives PyTorch's cache back where the
room needs it, and checks and renames the files. Where an output is a `.flac`,
`.mp3` or `.ogg`, it looks before the first step whether this Python has the
program that writes one, unless the data file says `writes = true`. An output
whose extension is in none of the data file's `extensions` is refused there
too, so that no file is of another kind than its name says. None of
this is asked of an engine. Today the driver calls these helpers itself, and an
engine that forgot to would be counted wrong.

The peak of a model whose `weights_mb` is 0 is not kept: it was kept off the
device, and what a call borrows is given back.

An engine that uses no PyTorch and calls no `job.holds` is counted by its
`weights_mb`, and by nothing if it has none. `wfpy engines check` says so.

**What an engine or its library prints** goes to the host's log, which
`--verbose` shows, a line at a time and before each reply. What a process has
not ended a line of, or not flushed below Python, is lost only where the process
is killed: a cancel past its grace, a time limit, a stop of the run at once.

**What an engine answers is held to its shape.** A `weights_mb` that is no
number, or a `look` that is no dict, is the engine's fault and is said with its
name and the function; so is a `start` that is no function, and an exception
whose text cannot be read, which ends the process as any other does.

A fact of `job.wrote` or `job.record` is a number, a text, true, false, `None`,
or a list or a dict of them. A number of a library's class (numpy, a tensor of
one element) is read by its `__index__` or `__float__`. Anything else is left out
and said in one line: a NaN, a fact of a port the agent does not have, and what
is too long, the notes and facts of one reply sharing 64 KB. A finished
generation is never lost for what was said about it. A folder or a link in the
place of an output is refused, and removed.

**An engine may start processes and threads.** A process that it forks holds
none of wfpy's pipes, so the end of the model's process is heard at once,
whatever helper outlives it. `job.room` may be asked from any thread.

### Files beside `engine.py`

The process runs with `-I`, which leaves the folder off the import path. wfpy
makes the folder a package named `wfpy_engine` and loads `engine.py` in it. A
file beside it, or a folder of them, is imported with a dot:

```python
from . import sampling
from .video import read_frames
```

`sys.path` is not changed. So a file of the engine named `json.py` does not
hide the standard library's. No bytecode of the engine's own files is read or
written: Python knows that bytecode is old by the time and the size of the
file, and would run the old code after an edit made within the same second. A
library installed inside the folder is imported as any other. The model's
process holds one engine and one model, so two engines cannot meet in it.

## Finding an engine

A table's `engine` is looked for in this order:

1. `[engines.<name>]` of the workspace's connectors file, then of the user's.
2. An installed package, in the Python that runs wfpy.
3. wfpy's own: `fake`.

`fake` and `http` are wfpy's names, and nothing may take them. `fake` is wfpy's
own engine, for tests and examples. `http` is not an engine: it is a server's
model, on the `http-media` transport. A table `[engines.fake]` is refused
whatever the models name, so that nobody's engine is passed over without a word:

```
Error: /home/me/flow/.wfpy/connectors.toml: [engines.fake]: 'fake' is wfpy's own engine, for tests and examples. Give yours another name
```

**A package** ships an engine with one entry point, its name the engine's:

```toml
[project.entry-points."wfpy.engines"]
mmaudio = "wfpy_mmaudio"
```

The value names the package whose folder holds the two files. wfpy finds that
folder without importing the package: none of its code runs. This works for an
installed package and for an editable one. The folder is the package's own, and
not one of that name that a project has beside its workflow: `wfpy run` puts the
project's folders first on `sys.path`, and wfpy looks for no package there, nor
for a package's metadata. A folder that you put on `PYTHONPATH` yourself counts as a place
of packages, as it does for Python. Where two packages give one name, wfpy refuses
it and names both. The name `diffusers` is the package `wfpy-diffusers`'s alone,
since the hub's token goes to that engine (Trust and safety): the entry point of
any other package that takes it is passed over.

The package goes in the Python that runs **wfpy**. The host's Python needs the
model's library only, and wfpy sends it the folder's path. So one environment
with wfpy can drive models on another, as today.

**The project's name wins over an installed one.** A project may keep its own
copy of an engine, `diffusers` included. A run that uses it says so once:

```
[wfpy][agent] the engine 'mmaudio' is this project's, engines/mmaudio, in place of the installed wfpy-mmaudio 1.0
```

`wfpy engines list` says where each comes from:

```
diffusers  1  image, video, audio  installed: wfpy-diffusers 1.5.0
fake       1  image, video, audio  wfpy's own
mmaudio    1  audio                this project: engines/mmaudio
```

**A mistake is its engine's alone.** An engine whose data file cannot be used,
installed or a project's, is said in `engines list`, and to the models that name
it, which refuse to run; an installed one in the feature too. Everything else
works.

**Two projects may give one name to two folders.** The folder's real path is
part of the model's key, so in one program that runs both, each has its own
process.

### What the host is told

Every request that names an engine carries `engine`: its `name`, its `folder`
(below), its `contract`, `version`, `python`, `packages`, `answers`,
the `defaults` of its options, the `extensions` it writes, `writesSound` (its
`writes`), `takes` (the names of its options and table keys) and `dtypes` (the
values of its table's `dtype`), both for the advice of an error, and the `files` of the model where the data file lists them. The
host needs no table of engines of its own, and its first greeting (`hello`)
does not change. A model's process is started as
`_model_host.py --worker <folder> <host pid>`, one for each model, as today.
The download process gets the same `engine` with its request.

The `folder` is its real path. An engine inside the folder that holds wfpy, as
one that is installed in the same `site-packages`, is said from there
(`wfpy_diffusers`): a host that is shown that folder at another path, in a
container, finds the engine beside its own wfpy. Any other has to be at the same
path in there, an engine installed by `pip install -e` too. It is always a path,
never a name to look up on the host's Python, which needs nothing of wfpy. A file
that is not there is said with its path and what to do.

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
in wfpy, so a fresh install meets this:

```
Error: the model 'vega' needs the engine 'diffusers', which is not installed.
  First, PyTorch, the build for your card: https://pytorch.org
  Then, to install the engine:
  /home/me/flow/.venv/bin/python -m pip install 'wfpy[local]'
```

The Python in it is the one that runs wfpy, where wfpy looks for its engines, so
the command works as it is copied. Where the model's host runs on that Python
too, it names `wfpy[local]`, which brings the engine and its libraries. Some of
them require PyTorch, and `pip` would bring PyPI's build, which may not be the
one for the card. So where that Python has no PyTorch, the line says it first,
and there is no `command` for an editor to offer. With PyTorch there, the line is
`To install it:` and the one command. Where the host is another Python, it names
`wfpy[diffusers]`, which brings the engine alone: that Python has the libraries,
or is told of them at the first load. Both extras bring the engine of wfpy's own
version, where the package's name alone would bring the newest.

The libraries need Python 3.11 or newer. Where the host runs on wfpy's own Python
and that is 3.10, the extra would bring none of them, so the model needs another
Python, and there is no `command` either:

```
Error: the model 'vega' needs the engine 'diffusers', which is not installed.
  First, a newer Python for its models: 3.11 or more, and wfpy's own is 3.10. Name it in [hosts.default] python =
  Then, to install the engine:
  /home/me/flow/.venv/bin/python -m pip install 'wfpy[diffusers]'
```

A run names every model that needs the engine once: `the models
'vega' and 'wan' need ...`, with `wfpy[local]` where any of them runs on wfpy's
own Python. One function makes the sentence (`_engines.not_installed`).

| Where | How it is said |
| --- | --- |
| the check before a run | `Error: ` and the text, exit 1, before the run's folder is made. `--allow-missing-models` does not pass it: such a model can never run |
| `wfpy models needed` | the text once, then each agent; in `--json`, each agent is in `unread`, with a `refusal` of kind `engine` that has the command, alone in `command` or, after what comes first, in `fix` |
| `wfpy models list` | under the model; in `--json`, `engineMissing: true`, `reason` and `install`, the command (null where something else comes first). `--check` gives the state `no-engine` it has today, a LoRA of the hub too |
| `wfpy models pull`, `inspect`, `search`, `wfpy engines check diffusers` | `Error: ` and the text |
| `wfpy engines list` and the feature `agentTransports` | the engine `diffusers`, with the text as its `fault`. An option of an agent is held to what every engine's is |
| the firing | the same text as the firing's error, for a plan run without `run()` |

What installs what:

| Install | Brings |
| --- | --- |
| `wfpy` | no engine but `fake` |
| `wfpy[diffusers]` | `wfpy-diffusers`, the driver alone: plain Python that requires nothing else. For models on another Python |
| `wfpy[local]` | `wfpy-diffusers`, on every Python wfpy supports, and the libraries it brings today, on 3.11 and newer |
| `wfpy[video]` | the writer of `.mp4`, as today |

Both ask for `wfpy-diffusers` at wfpy's own version and no other
(`wfpy-diffusers==1.4.1` in wfpy 1.4.1), since the two are released and tested
together: `pip install -U "wfpy[local]"` upgrades both, and `pip install -U wfpy`
leaves the engine as it was. The two versions are not compared as a model is
loaded: what is installed from a checkout can say an old one of itself. What is
held there is the engine's `contract`.

A project such as wfpy-generate lists `wfpy[diffusers]` among its own
requirements. The driver's code is read by the host's Python and never imported
by wfpy's, so it is the same package on 3.10. Should this ever be decided
otherwise, one requirement in `pyproject.toml` is the whole change.

For any other name wfpy knows no package. The names there are come first, since
the usual cause is a name typed wrong:

```
Error: the model 'foley' needs the engine 'mmaudio', which this project does not have.
  The engines here are diffusers and fake.
  To add one, install the package that has it, or say where its folder is, in .wfpy/connectors.toml:
    [engines.mmaudio]
    path = "engines/mmaudio"
```

An agent whose model has no table is told in the same form (`Error: there is no
model called 'folley'. Agent 'bark' uses it.`), and an editor gets both as an
object with `reason`, `fix`, `command` and `detail` (docs/model-downloads.md).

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
- **`dtype` and `offload` take words**, which mean the same for every engine:
  `auto`, `float16`, `bfloat16` and `float32`; `none`, `model`, `sequential`
  and `group`. wfpy has them in one place (`_engines.SHARED_WORDS`). An
  engine's `values` are those it takes, and may be no others; without `values`
  it takes them all. A table that only limits a model names no engine, and is
  held to the words alone.
- **An engine's own key** is of the kind `own`: only the file that defines the
  model may give it.
- **A key the engine does not read is refused**, naming the file, the table and
  the key, as a key nobody reads is today. `download` and `token_env` are
  refused for an engine that has nothing to fetch, as the fake one.
- **A table is held to its engine when the engine is found.** One whose engine
  is not installed is listed with the line above, and does not stop a run that
  does not use it.
- `model` may be left out where the data file lists exactly one.
- The model's key is made of the engine's folder, the `kind`, the `model` and
  the values in force of `[table]`, an agent's own `revision` and `variant`
  included. Two agents that differ in one have two models. `token_env` is never
  in it: it says how a model is fetched, not which it is.
- **`model` may be a folder**, by its whole path or from the project, for an
  engine that lists no models. It is loaded where it is (`request`).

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
files/<sha256>.<8 hex>.checked         what reading that file for its hash found
files/<sha256>.wfpy-partial            a download that did not finish: kept, and gone on with
files/<sha256>.lock                    held by the process that fetches it
files/<sha256>.<hex>.incomplete        the same download on a disk without locks: removed
mmaudio/large_44k_v2-3f1c09aa/net.pth  a link to them, by the names of the data file
```

The number in the folder's name is of the list. When a later version of an
engine changes a file, the model is another folder, and what did not change is
not fetched again. MMAudio's models of 44 kHz share 6.6 GB of files, which are
kept once.

- **The fetch is wfpy's**, with the standard library, in the download process.
  It goes on where a stopped one ended, checks the hash, starts a file again
  once if it does not match, and only then gives it its name. What a server
  sends in place of a file, as a page that asks for a login, never costs what is
  kept.
- **A token goes to one server**, which the data file names: `token_origin =
  "https://huggingface.co"`. Every other address of the list is asked without
  it, and a redirect to another server loses it: Python's own would carry it
  along. An engine that lists files and takes a `token_env` must name it. Whose
  token goes where is under Trust and safety.
- **The names are not trusted.** A name of a file, an id of a model and a hash
  become paths, so each is checked again where it does: a name that would leave
  the folder, and an address that is not `https`, are refused. `engine.toml` is
  held to the same rules by the same code when it is read.
- **Whether they are here is said before a run**, from the disk: `wfpy run`
  refuses to start without them, and `models needed`, `list --check` and `pull`
  say which are missing. An engine with a `look` of its own and no list is asked
  it there (The commands).
- **The code is `_listed_files.py`**, of the standard library alone: wfpy
  imports it, and the host's processes load it by its path. The host, each
  worker and the download process have one object of it each
  (`_model_host._ListedFiles`), made as the process starts: the module, and the
  notes no folder takes. No module holds them, so two loads that start at once
  cannot have one each.
- **A file is held to its hash before it is used**, whoever put it there. A
  download does so as it ends. A file placed by hand is read whole the first
  time a command or a run would use it, in the download process, with the lines
  of a download. What was found is kept beside the file with its size, times and
  inode, so it is read once, and again when it changed. A note has a short hash
  of those in its name, and the last eight of a file are kept: two files in turn
  at one path are read once each. An image of a disk built with fixed times can
  give another file the same size, times and inode: it is taken for the one that
  was read, until its note is removed. A file that is not the
  listed one is said and not used, with the note to remove to have it read
  again. A file whose note is lost is read again, never called missing or
  changed. A wfpy that waits while another reads a file
  shows how much that one has read, and waits as long as it reads.
- **A model's folder leads to the files the cache has now**: each link to the
  same disk and inode as the cache's name for the file, or the folder is made
  again. On a disk with no links the folder says which of its files are copies.
- **A cache that cannot be written is read as it is**: a team's, on a disk
  mounted read-only. What the read of a file found is kept in the person's own
  cache folder, `~/.cache/wfpy/stores/<name>-<hex>/` (`XDG_CACHE_HOME` is
  honoured), one for each cache, and held to the file as a note beside it is: one
  line says where, and the next run reads nothing. A model whose folder of links
  is not in the cache has it there too: links only, never a copy. The lock of a
  check is there as well, so that of the runs that start together one reads.
  Where that folder cannot be written either, the run's processes keep what they
  found and tell one another, every run reads the files again, and the links are
  in a temporary folder of the model's host. Whatever the error of one place,
  the next is tried, before a run as at the load. Where there is no place for that
  one, no run starts. Nothing is fetched into such a cache.
- **No other note is written** that such a model is here (The note is for a
  `look`). The look reads those small files and the disk's facts, and no
  weight.
- **A download keeps what arrived**, at every end, and the next one asks for
  the rest. While the disk writes, it says so, and one that waits past
  `download_stall_s` is stopped in words that name the disk.
- **Nothing else is fetched.** The model's process of such an engine has
  `HF_HUB_OFFLINE=1`, unless the person set that variable in `[hosts.*] env`,
  which wins. A library that wants a file the list lacks then says so at the
  load, instead of downloading 4 GB unseen. A person who sets it in the host's
  environment means no network at all: wfpy then fetches no listed file either,
  and says so.
- A mirror, or a file with no address, is not in contract 1.

### `look`

It answers one of three things:

```python
{"folder": "/…/snapshots/7714c43", "files": ["/…/refs/main", "/…/unet/….safetensors"]}
{"why": "not in the Hugging Face cache of host 'default'",
 "unfinished": {"bytes": 1288490188, "of": 3650722201},
 "partials": {"folder": "/…/hub", "remove": "*.incomplete", "keep": "*.wfpy-partial"}}
{"unknown": "the hub did not answer"}
```

- **It is here.** `files` is every path the answer rests on. That includes the
  small file that says which commit `main` is, and a module's own file where a
  class needs an extra package. For a LoRA, `file` is the one to load.
- **It is not here.** With `sizes`, `to_fetch` may say `files` and `bytes`.
  An engine with a `fetch` says `partials` (The download). `unfinished` may say
  more than its two numbers: `files` that are here, `of_files` in all, `no_size`
  (the files whose size the hub does not give), `kept_files` and `kept_bytes` (what
  the next download goes on from), and `since`, when the download began, a text.
- **It cannot tell.** This refuses nothing, as today: the firing says the rest.

Two texts may stand beside any of the three, for the sentences wfpy makes of a
model that is not here: `called`, how a person knows the model (its repository and
its commit), and `where`, the place it was looked for. With both, a load says
"`called` is not in `where`: `why`"; the events of a download say `called` too, as
the `label` they have (docs/model-downloads.md).

A check before a run and a load ask the same look, hold its answer to this shape
and say it in the same words. An answer of another shape is a fault of the
engine, never a yes: a key that is none of these, two of the three answers in
one, a `why` or an `unknown` that says nothing, a `folder` or a `file` that is no
path, `files` that are not whole paths, an `unfinished` without its two whole
numbers, a `to_fetch` or a `partials` of another form, any of these three without
its `why`, a refusal about an agent that was not asked. The model's process is
then ended, as after a load that raised. A refusal keeps it, warm for the load.

`files` may be long: they go to wfpy in events before the reply (`looked`), so
that no line of the protocol is too long for them.

Beside any of them, `refusals`: what a load would refuse of the `asks`, in the
form `wfpy models needed --json` has today.

| Key | What it holds |
| --- | --- |
| `kind` | a word of the engine's: the driver keeps `image-to-video`, `dtype`, `packages`, `inputs`, `task`, `size`, `length` |
| `agent` | the agent it is about; absent where it is the model's own |
| `reason`, `fix` | plain sentences, for a person |
| `command`, `check` | a command to copy, or absent |
| `detail` | the technical facts, said last |
| `message` | the one sentence a load raises; the JSON's `refusedAtLoad` has it by kind, the first where agents differ |
| `head` | the head line where no agent is named, in place of wfpy's |
| `code`, `facts` | the error's code at a load; what a reader of the JSON gets as `refusedAtLoadParts`, by kind |

wfpy writes the head line (`Agent 'animate' cannot use the model 'wan'.`, or
`The model 'wan' cannot load as it is set up.` where the ask had no agent) and
adds `agents` and `model`. The engine writes the rest. Today wfpy holds the
words for six kinds; they move with the driver, so a new kind needs no change
in wfpy.

### The note

The note that a model is here (`wfpy-ready.*.json`) becomes general and becomes
wfpy's. When a look says yes, wfpy writes in its own cache folder
(`~/.cache/wfpy/ready/`):

- what was asked: the engine's folder and the times of its files (but
  any `__pycache__`), the model and its `kind`, the table without `token_env`, the
  host's Python, the variables of `cache_env`;
- the size, times and inode of each path in `files`. One that changed since is
  noticed, its rights changed or its old time put back included. The number of the
  disk is not in a note, since it changes from one machine to another and at each
  mount;
- apart from these, which asks were answered with no refusal: of each its inputs
  and the options of `look_reads`, and nothing else of it.

A note holds for the question that was asked and by the files that its look named.
A picture and a video of one model are two questions with a note each, and so is
`list --check`, which asks for no agent where the engine makes more than one kind.
`wfpy models pull` has the question of `list --check`: the look after its
download is noted, with no ask answered, since a pull asks nothing of an agent.

The folder follows `XDG_CACHE_HOME` of wfpy's own environment. Where neither
that nor `HOME` is a whole path, nobody says which folder is the person's: no
note is kept, rather than one in the project. What was asked is kept as a hash,
since a table and an environment may hold what is nobody's to read. Nothing is
noted, and the look is asked each time, where wfpy could not hold the note to
the disk:

- the look named no `files`, or one that is no file;
- one of them changed after the look began, or so little before it that a change
  after it could have the same time (on a disk that keeps whole seconds, two
  seconds). The look after a download begins a little after its last file, so
  that only such a disk leaves its model without a note, until the next check;
- the engine's folder or the model has more than 5,000 files. The commands then
  say how many the look named.

A note that cannot be read or written costs one more look and is no error.

**A note goes where the model is found not to be here**, whoever finds it: a look
of a check, the look of a load, what it refuses there included, and a `load` or a
`generate` that says `not-cached`. All the notes of the model go, of each kind. So
where a file is gone that the look read and did not name, one run fails at that
agent, and the next is refused before it starts.

Later, wfpy holds the note to the disk with the standard library. Two questions
are kept apart:

- **Is the model here?** Yes, if the first two hold.
- **Does it suit these agents?** Yes, if each ask was answered before. If one is
  new, a host is started and the look is given the noted `folder`: it answers
  the refusals of the new asks and names its files again. `answered` says the
  asks that the note holds, each by its `inputs`: what was looked at once for a
  picture is not looked at again. The note then rests on the files of both
  answers. One that names none is not noted.

A refusal is never noted. What an edit of an agent costs at the next run:

| The edit | Today | With the note |
| --- | --- | --- |
| a seed, the steps, the guidance, a prompt | nothing | nothing |
| a size or a length (`look_reads`), an input added | nothing, but for a class the standard library cannot judge | a host and a look at the noted folder: about half a second; for such a class the 7 s of the library's import |
| the table, the engine's own files, the host's Python | nothing, or a look | a host and a whole look: the driver's imports its library, 7 s |

The notes that main writes into the Hugging Face cache are not read any more.
No release has written any. The cost is one more look for each model. The notes
of a stopped download and its partial files stay as they are, in the hub's
cache, and belong to the driver. No download starts again.

### The download

The rule stays: a download runs in a process of the host's, a cancel kills it,
its model stays loaded, and its unfinished files are kept or removed as its
engine does today. An engine's `fetch` runs in that process:

1. wfpy knows already where its unfinished files will be, from the `partials`
   of the look that said the model is not here.
2. It calls `job.progress(...)` as it goes. wfpy works out the speed, the time
   left and whether it has stalled, and writes the lines. For the listed files,
   the time spent putting bytes on the disk (`saving`) is progress too, or the
   message of a stall names the disk.
3. It returns when the files are here, or raises `job.error("download-failed",
   ...)`, `"no-access"` or another code.

`partials` has a `folder`, the pattern of the files to `remove` when a download
is ended, and of those to `keep` for the next one. They are sent on in the
`downloading` event before the process starts, so that at no moment is a file
open that neither the host nor wfpy knows of. (The event's field `cache` keeps
its name; the patterns are added beside it.) The host removes such files when it
ends a download, and wfpy does when it kills a host. wfpy adds up those that
are kept from the disk, with the host gone. All of them have today's names
written into them now.

What may be removed is narrow, since a wrong pattern could take the weights
another process is reading:

- a pattern is `*.` and a plain ending, and nothing else; `keep` may be the name
  of one such file, where others beside it are another download's;
- one that matches a file of the look's `files`, or a listed one, is refused;
- a file is removed only under the folder named, only where the download process
  opened it to write, only while the path names the same file, and only where no
  other process has it open.

The process says each such file before it opens it (an audit hook of Python's, on
`open`), so that the host can remove one that was closed by the error that ended
the download, or that a crash left. That is for every end the host sees, and for
the download's own watch where the host is gone. Where wfpy kills a host that
does not answer, it removes what the processes hold open then. A file that a
program or a library in C wrote is not known: where a download has ended, well
or not, those of the pattern, written since it began and that no process has
open, are said once, each with its path, and stay. So is one that could not be
removed. `discard` is never called by a download that failed: it removes what is
kept too.

A `fetch` that knows the place only as it runs says it with `job.partials`,
which returns once the host has it and has told wfpy (the event `partials`).
Until then it opens no such file.

What stops a download, the host or the process that ends one whose host is gone,
ends the programs that its `fetch` started, with the unfinished files that they
have open. They are looked for while the download is stopped, when it can start no
more: one that is ended before that, a `fetch` may start again. A program that
outlives a `fetch` that ended by itself goes on until the host ends, which ends
what is left of its process group, wfpy itself gone too. (A host whose `python`
is a script that starts Python as its child, and not by `exec`, does not lead its
group and ends none of it.)

A `look` with `remote` true runs in the same process, so that an engine's hub is
asked where a download is, and never in the model's own. It is asked where the
look before it said "not here", for `models needed --sizes` and for a run that
may download. What it answers of a model here is not used: it is not here.
Where it fails, or cannot tell, nothing is refused by it (`refusedUnread`).

A LoRA is looked for, and fetched, in the load of its model, or before the first
generation that names it where the model is loaded already. `load` and `generate`
are given its `file`. The LoRA's own table says whether it may be downloaded.

The host today refuses a download where `HF_HUB_OFFLINE` is set. That becomes
the driver's own refusal, in the same words, and wfpy does not say it of an
engine's `fetch`.

### The commands

| Command | An engine with listed files | An engine with a `look` |
| --- | --- | --- |
| `models needed`, and the check before a run | from the disk, no host | the note, else `look` |
| `models needed --sizes` | from the list, no network | `look` with `remote` |
| `models list --check` | from the disk | the note, else `look` |
| `models pull` | wfpy's fetch | `fetch`, then `look` |
| `models pull --discard` | wfpy removes the partial files | `discard`, in 180 s at most |
| `models pull --lora ink --model oil` | wfpy looks for no LoRA of such an engine | the same, with `what` `lora`. Without `--model` it goes by the one model that can take a LoRA, and asks where several can (docs/model-downloads.md) |
| `models search --engine mmaudio` | the models of the data file | `search` |
| `models inspect large_44k_v2 --engine mmaudio` | kinds, inputs, options, files, sizes, the table's lines | `inspect` |

`search --task` takes the words of the engine's `tasks`. Without `--engine`,
`search` and `inspect` ask `diffusers`, as today: a project's own engine of that
name, where it has one. Their JSON keeps its fields. An engine leaves out what it
cannot say, and its options are read in its data file. Where an engine
has no answer, the command says `The engine 'x' has no search.` The lines to
write, in the project's file and in the person's own, are wfpy's: none that an
engine answers are passed on. An `inspect` with `--token-env` asks nothing of an
engine whose folder the project holds, until the person's own file names it: the
command line is their word on the variable and on the engine's name, and not on
whose code that is.

## For whoever writes an engine

```
wfpy engines new mymodel --kind audio       a folder that works as it is, engines/mymodel
wfpy engines check mymodel                  is it right? Nothing is loaded
wfpy engines check mymodel --real           the same, and its model is used
wfpy engines list [--json]                  which engines there are, and from where
```

**`new`** writes the two files, a small engine like the one at the top of this
document, with a comment at each place to change, and a workflow that tries it.
It prints the lines for the connectors file and never writes that file. The next
`check` passes before anything is changed. `--dir FOLDER` is where its folder
goes, `engines` where it is left out.

**`check`** takes the name of an engine or a folder. It runs the engine in a real
host and a real process of its own, as a run does. `--real` loads a model.
`--model` and `--host` say which, and on which host; the table of the model gives
the rest, its device included. A model that neither the project nor `engine.toml`
names is refused before anything starts. `--input video=clip.mp4` gives it a file
of the person's. It never downloads: where listed files are missing, it says the
command that does. Files placed by hand are read for their hash before the load.

| It checks | How |
| --- | --- |
| the data file | every key; each option inside wfpy's bounds; every listed file described. Every mistake is said at once, each with its line (`_engines.faults`) |
| the code | read on the host's Python, in a process of its own: the functions named in `answers` are there, each takes what wfpy gives it, no package of `[[packages]]` was imported and no program started by reading it |
| the packages | each is found, or its line is printed |
| the load | it ends, and says what it takes |
| each kind it makes | one small generation for each extension; the file begins as such a file does; what `job.wrote` says is what the file has, for every output |
| the seed | two outputs of two seeds differ. One seed twice is compared and said, not required |
| the steps | `job.step` was called, never went back, and reached its total, with two outputs too. Once a file is right for a model that works in one call, and is said |
| the options | each is given two values that `engine.toml` allows. For `steps`, `seconds`, `size` and `frames`, two files that show no difference is a failure; for any other it is said |
| the inputs | a firing with each input beside the text |
| what is left | no file beside the output or in the temporary folder, no program running, and no more memory with each load |
| a stop | after the first step: the generation ends within the grace, nothing is left, and the next one works in the same process. An engine that goes on after it was told is a failure, however soon it ends. A process that wfpy ended is right for one long call, and is said |
| a refusal | an empty text and a file that is not what its name says: the engine makes something or says no in words, and the model is kept |
| a missing model | asked for a model that is not here, it says so in words, and nothing is loaded |
| memory | what wfpy counts against what the card says, where `nvidia-smi` is there |
| the release | the model is dropped, loads again, and generates again; the card and the process give its memory back |

An option is asked only what `engine.toml` allows: its `min`, `max` and `values`.
The picture, the clip and the sound that an engine needs are made by the check, of
plain Python; `--input` replaces one. An engine that refuses the clip of the check
has made nothing: that is a failure, and says to give one.

It prints a line for each: `passed`, `failed` with what to do, or `not checked`
with why (the model is not here, no package, no value to compare). What the engine
printed is below the check it came in. It exits with 1 if one failed. `--json`
gives the same to a CI job.

`list --json` has `engines`, an object by name. Each entry has the form of the
feature `agentTransports`, and `source`, `where`, `folder`, `version` and `about`
beside it. An engine that cannot be used is an entry with a `fault`, and one that
takes the place of another has `replaces`.

The fake engine is the reference: it passes every row, and wfpy's own tests run
the check on it, on the templates and, once it is out, on the driver with the
stand-in libraries.

A page, `docs/engines.md`, tells all this to a person in the order they need
it, with the limits of each function and what a host that shuts its process in has
to see. This proposal is not that page. What the page says of an engine and the
check can run is a row of `tests/test_engine_tools.py`, so the two agree.

## The diffusers driver, whole

The contract has to carry the driver without loss, so each thing it does today
has its place:

| Today | In the contract |
| --- | --- |
| `load`, forms by `from_pipe`, offload, tiling | `load`, `generate`; the driver's own |
| an agent that gives a reference, a length, a frame size, an input never given | the `asks` of `look`, of `weights_mb` and of `load` |
| `dtype` by part | `[table] dtype` with `parts`; its refusal by `look` and `weights_mb` |
| `folder_refusals`, `refused_before_load`, `packages_refused`, `longest_sound` | `look`, with the standard library first |
| the hub's configs for a model not here (`hubLook`) | `look` with `remote` |
| `--sizes` (`dryRun`, a cache of its own) | the same, in the download process, its cache in `job.scratch()` |
| `noted_ready` | wfpy's note, and `cache_env` |
| `never_fetched`, `hub_cache_of` | the host file's: where the hub's cache is and whether it has anything of a model. wfpy asks them only of what it may not download, since its token is held back, so that no host is started for the refusal. The engine has its own of the second, since it takes nothing of wfpy but its `job`; one test holds the two over a table of caches |
| `loras_missing`, `fetch_loras` | `look` (its `file`) and `fetch` with `what = "lora"`, called by wfpy |
| a LoRA attached in a generation, its room, its figures | `job.room`, then `job.holds` |
| `adaptersLoaded`, its line, its time | `job.note` and `job.record` |
| `lora-mismatch`, and a model that must go | `job.error(..., lora=, untrusted=)` |
| the continued download, its tally, its notes | `fetch`, with `job.progress` and the look's `partials` |
| `--discard`, the bytes a stopped pull kept | `discard`, and `unfinished` of `look` |
| `estimate`, its `why`, and an offload that counts as 0 | `weights_mb`, a `job.error` in it, 0 |
| the library imported apart from the load (`startMs`), `threads` | `start`, `job.torch_device` |
| the facts in a file: `instance`, `fireCount`, `attempt` | `agent`, `fire`, `attempt` of the request |
| `room_device`, `describe`, `engine._torch` | `job.torch_device`, `job.record` |
| `_Peak`, the budget, `overBudget`, the cache given back, out of memory | wfpy's, around every engine |
| `negativePromptUnused`, `framesAsked`, `soundDropped`, `notes` | `job.note`, `once` for the third; the facts by `job.record`, under the names they have |
| `sound_parts`, `_write_sound` | `job.write_sound` |
| pictures by Pillow, video by imageio | the driver's own, to the path it is given |
| `search`, `inspect`, their tasks | `search`, `inspect` |
| tokens (`token_env`) | `request["token"]` |
| `HF_HUB_DISABLE_IMPLICIT_TOKEN`, `HF_HUB_DISABLE_TELEMETRY` | wfpy keeps setting both for every host: they protect the person whatever the engine |

By the inventory of main at `9a0f58c`, about 6,100 of the host file's 11,773
lines are the driver's or the hub's. About 860 serve any engine with PyTorch or
files of its own, of which most stay in wfpy behind `job`. About 4,800 are the
host.

### Found while the seams were cut

Pull request 1 moved the driver's code up to this contract. What it found that
the contract had not settled is settled here, for pull requests 5 to 7:

| Found | Settled |
| --- | --- |
| out of memory while a LoRA is loaded into a loaded model has words of its own, with the LoRA's name | `job.error("out-of-memory", "loading a LoRA into", lora=name, cause=exc)`: with a `cause` that is PyTorch's error, wfpy makes the sentence, the figures and the advice |
| the driver's own words of a pipeline that raised | `job.error("failed", ..., untrusted=True)`, which works today |
| `estimate` says a dtype beside the figure | goes: nothing read it |
| what a load says of itself | `job.record` in `load`: `pipeline`, `dtype`, `dtypeParts`, `offload`, `notes`. The versions of the packages wfpy reads itself, by the data file's `[[packages]]` |
| each output's own time | the fact `ms` of `job.wrote`, given by the engine: only it knows whether one call made several |
| facts a line of the run prints | names kept for them: `framesMade`, `fps`, `fpsFrom`, `fileFps` in `job.wrote`; `steps`, `vaeTiling`, `framesRule`, `framesAsked`, `adaptersLoaded`, `loras` in `job.record` |
| `weights_mb` of a very small model | 0 is what the engine said, never a figure wfpy cut |
| what the download process is sent | the whole request of the contract, and the `partials`: with its host gone, it has a process of its own end it and remove its unfinished files, as the host would have |
| the folder whose bytes are counted | goes: `job.progress` says them |
| the refusal under `HF_HUB_OFFLINE`, the label of a LoRA in the events (`called` of its look), `HF_HUB_DISABLE_PROGRESS_BARS`, `HF_HUB_CACHE` | the driver's. Whether the variable of `token_env` is set is wfpy's to check, for every engine |
| `inspect` reads the machine | `job.torch_device` there; its refusal is caught by the driver and becomes a `why` |
| which task an agent is (`tasks`, by agent) | an ask's `inputs` with the request's `kind` say it (`Ask.task` in wfpy). What a model's class does of it is the engine's answer, in the `refusals` of its look; the data file says only what the engine takes for every model. The note holds the asks that were answered, and so the tasks |

## What stays and what changes

**Stays the same:** every workflow file; every connectors file; the options and
their bounds; the seeds; the journal and the resume; the graph's `meta.agent`;
the feature `agentTransports`, but for one added field; the run's lines and the
fields of its record, but for one added field, `generated` (what each generation
made); the Hugging Face cache, so no model is fetched again; the fields of the
commands' JSON.

**Changes for a user:**

- Plain `wfpy` needs `wfpy-diffusers` for a diffusers model, also where the
  model runs on another Python. One line says so.
- A sound agent can be given a video. A video or a sound that a prompt names
  today, which puts its path in the text, is refused there from now on, as a
  picture is.
- Four mistakes are said when the run is about to start, and no longer when the
  file is imported (The inputs an agent can have).
- A question a model was not asked before starts a host (The note says what each
  edit costs).

**Changes for an IDE:** `refusals` may have the kinds `engine`, `inputs` and
`options` beside today's, with the same fields, and later kinds of other
engines. A reader shows `reason`, `fix` and `command`, and needs no list of
kinds. wfpy-ide's branch that asks before a run does so: its reader, run on
what this wfpy writes, gives wfpy's words. An engine that cannot be used is in
`unread`, with its words in `refusal`. That branch does not read it: it starts
the run, which refuses in the same words.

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
- **A token goes to an engine's server, or to an engine that downloads its model
  itself, only where the user paired it.** It is the one rule of every secret wfpy sends (`wfpy._secret_pairs`; generation-agents.md,
  Trust and safety). Five things have to hold, and wfpy sends nothing and
  downloads nothing where one does not:
  - the user's own file names the variable (`token_env`). A project's file can
    name any variable of the person's, and even an installed engine's server is
    trusted with one of them and not with all. Where both files name one, the
    user's is the one sent;
  - the user's table of that model names the engine (`engine`), which is what
    says where the token goes: a project's table could name another;
  - the model runs on the host that the user's table gives it, else on
    `default`: another of the user's own hosts can have another proxy;
  - the project's file did not change that host: no other `python`, and no
    variable of its `env` that the user's file does not set to the same value
    (`UsersFile.changed`). The download is a process of that host and obeys its
    whole environment;
  - the server (`token_origin`) is that of an engine the user has: one of an
    installed package, or one whose folder the user's file names. That folder is
    what the path points at when it is read, each link followed. A path through
    a link that is in the project names nothing, since the project can turn it.

  The user's own file counts only outside the folder that holds the project's
  `.wfpy`. wfpy says that nothing was downloaded, what was named and by which
  file. The last thing said is what to do: `If you trust this, add these two
  lines to ~/.config/wfpy/connectors.toml:`, and the lines, which are enough. A
  server that
  refuses a file that was asked for without a token is said too, with how to
  name one. An engine whose server is the hub itself may be given the hub's own
  variable by a project's file, as a model of the hub is: that pair is wfpy's.
  An engine with a `fetch` names no server, and sends the token where its code
  says. So no such pair is wfpy's, `HF_TOKEN` included, but for one engine:
  `diffusers`, of the package that calls itself `wfpy-diffusers` in the metadata
  that pip keeps of it, in wfpy's own Python. Its models are the hub's, and its
  `fetch` asks the hub alone. For any other, the user's file
  names the variable, the engine and, for a project's, its folder. Its code
  chooses the server by what it is given, so the user's file also gives each text
  of the project's that reaches it: a key of its `[table]`, the `model`, and of a
  LoRA the `model`, the `revision` and the `weight_name`. Any key: which of them
  holds an address, no list can say. A number, a yes or no and a key with `values`
  hold none. A LoRA goes by the engine and the host of the model it is for.
  Where one of these does not hold, `fetch` is not called, and the look is given
  no token and does not ask its hub (`remote`).

  This is what wfpy sends. An engine's code, and the `python` and the `env` of
  a host that a project changed, run with the person's environment, and version
  1.5.0 does not shut them in.
- **A project's engine that stands in place of an installed one is said** in one
  line of the run (Finding an engine).

What wfpy checks: the data file; the contract; the packages; size and hash of
each listed file; that each output is a file with something in it, at the path
wfpy chose.

What it cannot check: what `engine.py` does; that an engine asks nothing of the
network; that a file is what its author says it is. A hash proves only that it
is the file the engine's author listed.

Weights in Python's pickle format can run code when they are read. The driver
loads safetensors only. Other models have nothing else, MMAudio among them.
Each model's process therefore has `TORCH_FORCE_WEIGHTS_ONLY_LOAD=1`, with
which PyTorch reads such a file as data and refuses the rest, whatever the
library asked. `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD`, with which PyTorch would
refuse every load beside it, is taken out of that process. Whoever sets either
of the two in `[hosts.*] env` has what they set. An engine can undo it: it is a
safe default and not a wall.

wfpy says nothing about any model's licence. That is between the person, the
engine and the model's publisher.

## The pull requests

Main works after each. Sizes are changed lines with their tests, moved lines
apart, all rough. The branch `fix/what-a-class-needs` is merged first, since it
changes the same functions.

| # | Content | Changed | Moved |
| --- | --- | ---: | ---: |
| 1 | **Seams.** What asks an engine's name asks the engine. The PyTorch helpers leave the driver's class and are called around it. The download's supervision, in the host and in wfpy, takes its folder and its pattern as values. No behaviour changes; the tests of today hold it | 500 | 300 |
| 2a | **The door, the fake engine first through it.** `engine.toml` and its reader, `[engines.*]`, entry points, loading by folder, `job`, a missing or faulty engine said before the run. The fake engine becomes `src/wfpy/engines/fake/`, shipped as package data. The driver stays as it is, beside the door | 2,600 | 430 |
| 2b | **An agent and its engine.** The video and sound inputs, the check of an agent against its engine before a run, the four refusals that move there, the feature's `engines`. The driver's `engine.toml` ships here, as facts beside the door, so that a wrong sampler is refused before the load and not after it | 1,400 | 0 |
| 3 | **Listed files.** The fetch, the cache folder, and the commands and the check for such engines, with a host only to download and to read what was placed by hand | 1,100 | 0 |
| 4 | **For whoever writes an engine.** `wfpy engines new`, `check`, `list`; the template; `docs/engines.md`; a skill | 1,000 | 0 |
| | *MMAudio in wfpy-generate: the engine, the Foley agent, a workflow. It begins after 2a with a text, has its video after 2b, and is whole after 3. It is the proof, by somebody outside, before the driver moves* | *400* | |
| 5 | **The driver moves, whole.** Its text goes to `src/wfpy/engines/diffusers/`, loaded by its path behind the functions it has today: in a model's process, in a download from the hub, in the host for a check that the notes in the cache answer, and in wfpy for those notes and what a folder's configs refuse. Row 6 took the last two away: the driver is loaded in a model's process and in a download process, and nowhere else. The download process's own entry stays the host's, so that a fetch of listed files loads no driver. Behaviour unchanged | 500 | 6,000 |
| 6 | **The look, the download, the search.** wfpy's notes; the asks; refusals with their words; `needed`, `list --check` and the check before a run through them, so that they ask the look of an engine and do not say "not checked"; then `fetch`, `discard`, `search`, `inspect`. Opened one at a time, inside the one folder | 1,700 | 0 |
| 7 | **The load and the generation.** `load`, `start` and `generate` behind the door; the closed lists go (`SAMPLERS`, `OWNED_ARGUMENTS`, the table's values) | 800 | 0 |
| 8 | **The second package.** The folder moves to `engines/diffusers/`, with its `pyproject.toml`, CI for both, the release of both, the extras, and the line of a missing engine | 500 | the folder |
| 9 | **Tests and texts.** The driver's tests and stand-ins move beside it. The tests that are not about diffusers use a test engine with a download. README, skills, `CLAUDE.md` | 800 | 3,000 or more |

What each is held by:

- **2a.** The fake engine's tests of today, but for the shape of a request that
  a test writes itself; the probes of this proposal as tests; a table of faulty
  data files and their messages. The owner's ruling is testable here: no test of
  2a to 4 imports a model's library.
- **2b.** The class matrix of inputs; the feature equal to today's; the driver's
  data file held to the lists the driver still has.
- **3.** A server on this machine that stops, gives no ranges, sends wrong
  bytes and redirects; the cancel, and the kill of wfpy, with no partial file
  left open.
- **5 to 7.** The driver's tests of today, with their paths changed and nothing
  else, and `engines/diffusers/tests/test_driver_loads.py`: which processes load the driver, and
  that a model of another engine loads it in none. After 7, the
  real model on GPU 0 and the drift check, which CI does not
  run and which must follow the moved tables.
- **8.** An install of each row of the table What installs what, on 3.10 and
  3.13, from built packages: plain `wfpy` with a host on another Python gets
  the line, then the package, then a picture.

What the door and the listed files leave, each with the pull request that takes
it:

| Left | Today | Goes with |
| --- | --- | --- |
| an agent that both the engine and the model's class refuse | a run says the engine's refusal alone, and `needed --sizes` says both: the class is the look's to know | 6 |
| a real download by a run | tested with a server on this machine. `wfpy models pull` fetched MMAudio's seven files for real, stopped once and gone on with, by the same path | 7, in its check of the real model |

The driver moves as one text before any part of it is opened. Counted by name,
a cut between its look and the rest would leave 26 names used one way and 4 the
other, and two copies of its error classes with 33 handlers of them: that is
where a refusal is caught by the wrong handler.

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
| the driver's library costs more | the reviewer: PyTorch, diffusers and its pipeline class imported, no GPU | 6.8 to 7.6 s |
| a program an engine starts can take a cancel | the reviewer: `head -c 30` in a `generate`, on today's process | it did; with descriptor 0 at the null device it did not |
| `sys.exit` in an engine is answered | the reviewer: on today's process | no answer in 6 s; hence the rule above |
| listed files can be fetched with the standard library | a server that redirects, stops, has no ranges, sends wrong bytes | goes on where it ended; starts again once; keeps nothing wrong |

**Not tried:** the sketch of MMAudio's engine; anything of the driver behind
the door; `job.torch_device` and the memory helpers, which are today's code to
be moved; macOS and Windows, where links may need a copy; the names
`wfpy-diffusers` and `wfpy_diffusers` on PyPI; the IDE.

## Decisions

Taken for the owner, who may overrule each. Each is a small change.

1. **1.5.0 waits for all of it.** It is the first release with local models, so
   nobody has to change anything.
2. **An engine's own options are under `extra`.** `options={"solver": "euler"}`
   would be shorter. But a class could then no longer refuse a misspelt option,
   for any engine.
3. **Listed files go to `~/.cache/wfpy/models`**, as other tools do, and
   `WFPY_MODEL_CACHE` names another disk, also for one host by its `env`.
4. **Every model's process has `TORCH_FORCE_WEIGHTS_ONLY_LOAD=1`.** An old model
   whose file holds more than weights is refused, with PyTorch's own message.
5. **A project may replace an installed engine by its own of the same name.**
   `wfpy engines list` and a line of the run say so.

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
