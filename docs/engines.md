# Writing an engine

An engine is what runs a model for wfpy: two files in a folder. Write one when
you have a model that wfpy does not run, and a Python library that does. You
need to know Python and that library. You do not need to know wfpy's code.

An agent uses the model like any other: `transport="local"`, a prompt, output
ports. wfpy makes room for the model in memory, keeps it loaded between firings,
gives the seeds, shows the steps, stops it, and puts the files where they
belong. Your engine loads the model and makes the files.

## Five minutes, from nothing to a file

In your project's folder:

```bash
wfpy engines new hum --kind audio     # or image, or video
```

This writes an engine that works, of a few lines of plain Python. It prints two
tables to paste into `.wfpy/connectors.toml`, a command that makes a sound with
the new engine, and a command that checks it. Do these three things first. Then
change the places marked `CHANGE`, one at a time, and check again after each.

```bash
wfpy engines list                     # the engines this project can use
wfpy engines check hum                # its two files, with nothing loaded
wfpy engines check hum --real         # its model too: loads it and uses it
```

`check` says each mistake with its line and what to write. Its exit status is 1
where a check failed, so it can be a step of your CI. wfpy downloads nothing for
it, and tells a Hugging Face library to download nothing. Where files of the
model are missing, it says the command that downloads them. What it tries is in
[What the check tries](#what-the-check-tries), and what is left for you in
[What the check cannot see](#what-the-check-cannot-see).

**An engine is code, run with the person's rights.** It can read their files
and use the network. wfpy does not confine it.

## What is easy to get wrong

These cost time to whoever wrote the first engine outside wfpy.

- **The seed is not the agent's number.** An agent's `options["seed"]` is a
  base. wfpy makes from it one seed for each output, and your engine is given
  that one. To compare with your library's own demo, use the seed that the
  run's line says, and not the agent's.
- **One firing can ask for several outputs.** They differ by their seed alone.
  Read the video, or encode the text, once for all of them. The total of
  `job.step` counts the steps of all of them.
- **Import your library inside the functions.** wfpy reads `engine.py` before it
  loads anything: to check it, and to ask how much memory the model takes. An
  import at its top makes that slow (7 seconds, for one that uses PyTorch), and
  a library that is broken is then said as a mistake in your code. The same goes
  for the top of a file that `engine.py` imports.
- **List every package your code imports.** wfpy looks for them first, and says
  how to install one that is missing. One that you did not list fails with
  Python's own error, and nothing says how to install it.
- **An exception ends the model's process.** wfpy cannot know what an unknown
  error left behind, so the next firing loads the model again, which can take a
  minute. For what a person can mend (a file that cannot be read, an empty
  text), raise `job.error("bad-input", "...")`. wfpy shows your sentence and
  keeps the model.
- **`PYTHONPATH` is not read.** The process runs with Python's `-I`. A package
  has to be installed in the Python of the model's host, and a file of yours
  beside `engine.py` is imported with a dot: `from . import sampling`.
- **A library may download at its first use.** Point it at the folder wfpy
  gives you. Where your `engine.toml` lists its files, the process has
  `HF_HUB_OFFLINE=1`, so a Hugging Face library says what it misses and
  fetches nothing unseen.
- **Leave PyTorch's peak alone.** wfpy starts its count anew at each
  generation. An engine that calls `reset_peak_memory_stats` makes it wrong.
- **Sound is `(channels, samples)`,** from -1 to 1. One channel can be a plain
  list or array.
- **Fix each address to a full commit.** An address that says `main` gives
  another file one day, and that is not the file you listed.

## A whole engine

It makes a beep for each word. Nothing has to be installed for it. Copy it,
run it, then put your model in its place.

`engines/tones/engine.toml` is what wfpy reads before a run. It runs no code
for this:

```toml
contract = 1
version = "1"
about = "A tone, its pitch by the seed: a beep for each word."

[makes.audio]
extensions = [".wav"]
inputs = ["text", "sound"]
needs = ["text"]

[options]
seconds = { max = 30, default = 1 }
steps = { max = 100, default = 4 }

[extra]
wobble = { type = "number", min = 0, max = 10, default = 2.0, note = "How much the pitch moves" }

[table]
voice = { type = "str", values = ["deep", "bright"], default = "deep" }
```

`engines/tones/engine.py`:

```python
"""Tones: a beep for each word of the text, its pitch by the seed. It lasts as
long as a sound you give, or as long as you ask."""

import math

RATE = 16000


def load(request, job):
    """Called once. What it returns is the model: generate gets it back."""
    voice = request["table"].get("voice", "deep")
    return {"lowest": 100 if voice == "deep" else 500}


def generate(model, request, job):
    """Called at each firing. It writes every file of request["outputs"]."""
    words = request["prompt"].split()
    if not words:
        raise job.error("bad-input", "There is no text to make a sound of.")
    given = request["inputs"].get("sound")
    seconds = length_of(given, job) if given else job.option("seconds")
    steps, wobble = job.option("steps"), job.option("wobble")
    outputs, count = request["outputs"], int(seconds * RATE)
    for nth, output in enumerate(outputs):
        pitch = model["lowest"] + output["seed"] % 300
        samples = []
        for step in range(steps):
            for n in range(step * count // steps, (step + 1) * count // steps):
                time = n / RATE
                turn = pitch * time + wobble / 10 * math.sin(12 * math.pi * time)
                beeps = n * 2 * len(words) // count % 2 == 0
                samples.append(0.5 * math.sin(2 * math.pi * turn) if beeps else 0.0)
            job.step(nth * steps + step + 1, len(outputs) * steps)
        job.write_sound(output, samples, RATE)
    if given:
        job.note(f"as long as the sound it was given: {seconds:.1f} s")


def release(model, job):
    """Called when wfpy needs the room. Drop what you hold of the model."""
    model.clear()


def length_of(path, job):
    """How long a WAV file is, in seconds."""
    import wave

    try:
        with wave.open(path) as sound:
            return sound.getnframes() / sound.getframerate()
    except (wave.Error, EOFError):
        raise job.error("bad-input", "The sound cannot be read. Give a .wav file.") from None
```

In `.wfpy/connectors.toml`:

```toml
[engines.tones]
path = "engines/tones"

[models.beeps]
engine = "tones"
voice = "bright"
```

And an agent that uses it:

```python
from wfpy import File, Port, agent


@agent(transport="local", model="beeps", options={"steps": 8, "extra": {"wobble": 4.0}})
class Beeper:
    class Ports:
        Text = Port[str](direction="in")
        Sound = Port[File](direction="out", ext=".wav")
```

## `engine.toml`

wfpy reads it before a run and refuses, with nothing loaded, what your engine
does not take. So list what your code reads, and no more.

| Key | What it says |
|---|---|
| `contract` | `1`: the rules on this page |
| `version` | a text; raise it when the same request makes another file |
| `about` | one line for `wfpy engines list` |
| `python` | the oldest Python it runs on, as `">=3.11"` |
| `[makes.image]`, `[makes.video]`, `[makes.audio]` | `extensions` it writes; `inputs` an agent may give (`text`, `reference`, `mask`, `video`, `sound`); `needs`, those it must. For a sound, `writes = true` where your code writes the file itself and not `job.write_sound`: wfpy then asks for no `ffmpeg` |
| `[options]` | the options of wfpy it reads, of those below, each with the `min`, `max`, `values`, `default` and `note` of your model |
| `[extra]` | options of your own, each with a `type` (`int`, `number`, `str`, `bool` or `table`). An agent writes them in `options["extra"]` |
| `[table]` | what a `[models.*]` table may set: wfpy's `dtype`, or keys of your own, each with a `type` |
| `[[packages]]` | `module`, what a program imports, with `pip`, one package by its name or at an address, as `"hum @ git+https://..."`, or `say`, one line on how to get it, and `python`, the oldest one it installs on, as `">=3.11"`, where that is newer than your code's. One block for each. Where only some models need it, say for what, as `for = "a LoRA"`: a model runs without it, and wfpy's command installs it with the others. The run's record says the version of each, and its line of a load that of the first two |
| `[models.NAME]`, `[files."NAME"]` | the models you know and their files |

The files `wfpy engines new` writes show each of these. Those you do not need
yet are there as comments.

`[options]` takes these names and no others. wfpy knows what each means, so an
agent writes the same word for every engine:

| Option | Of what | What it is |
|---|---|---|
| `steps` | all | how many steps the model takes |
| `guidance` | all | how closely it follows the text |
| `negative_prompt` | all | what should not be in it. `generate` finds it in `request["negative_prompt"]` |
| `shift` | all | how a flow-matching model spreads its steps |
| `revision`, `variant` | all | which commit, and which kind, of a hub's model. `load` finds them in `request["table"]`. One written as `""` is left out, or given as `""` where your `engine.toml` has a `default` for it |
| `size` | picture, video | `"WIDTHxHEIGHT"` |
| `strength` | picture, video | how far it may go from the picture it is given, from 0 to 1 |
| `sampler` | picture | the name of a sampler |
| `loras` | picture | small files that change the model's style. They are in `request["loras"]` |
| `frames`, `fps` | video | how many frames, and how many a second |
| `vae_tiling` | video | whether it decodes in pieces, to need less memory |
| `seconds` | sound | how long it lasts |

The agent's `seed` is not one of them: it is every engine's. An option that you
do not list is refused before the run. One that you list and do not read is
accepted and does nothing, and nobody is told: leave it out.

## `engine.py`

| Function | When wfpy calls it |
|---|---|
| `load(request, job)` | once for a model. What it returns is given back to the others |
| `generate(model, request, job)` | at each firing |
| `start(job)` | once, before all else of the first load: slow imports, so that they are not counted as the load's time. The model may not be here yet: read none of its files. Optional |
| `weights_mb(request, job)` | before the load: how much memory the model will take. Optional; see Memory |
| `release(model, job)` | when the memory is needed for another model. Optional |
| `look(request, job)` | before a run, by `wfpy models needed` and `wfpy models list --check`, and before the load: is the model on this computer? Only where you do not list its files. Optional; see An engine that looks for its files |
| `fetch(request, job)` | to download a model or a LoRA that `look` says is not here: by `wfpy models pull`, and before a load where the run may download. Optional; see An engine that downloads its files |
| `discard(request, job)` | to remove what a stopped download left, by `wfpy models pull --discard`. Optional; see the same |
| `search(request, job)` | by `wfpy models search --engine NAME`: which models are there? Only where you do not list their files. Optional; see Finding a model |
| `inspect(request, job)` | by `wfpy models inspect MODEL --engine NAME`: would this model run here? Optional; see the same |

`load`, `weights_mb`, `look`, `fetch` and `discard` are given:

| Key | What it holds |
|---|---|
| `name` | the name of the model's table, `[models.NAME]` |
| `model` | what the table says is its `model`; the table's name where it says none |
| `kind` | `image`, `video` or `audio` |
| `table` | what the table sets, of the keys you list in `[table]`, and the `default` of each it does not set |
| `folder` | the folder of the model's files, or `None` where wfpy does not know it |
| `asks` | what agents want of the model, a list: `[{"agent": "bark", "inputs": ["text", "video"], "options": {"steps": 8}}]`. For `load` it has one, the agent that fires |
| `loras` | the LoRAs it will be used with, a list: each has `name`, `model` and, where your `look` found it, `file` |
| `token` | the name of the variable that holds the person's token for a hub, or `None`. Never print what is in it |

`generate` is given:

| Key | What it holds |
|---|---|
| `prompt`, `negative_prompt` | the text, `""` where there is none; the second is `None` where there is none |
| `inputs` | the path of each file given: `reference`, `mask`, `video`, `sound` |
| `options` | what the agent wrote. `job.option(name)` gives your default too |
| `outputs` | for each file to write: `path`, `ext`, `seed` and `port` |
| `loras` | the LoRAs to use this time, each with its `weight` and, where your `look` found it, its `file` |
| `agent`, `fire`, `attempt` | which agent, which of its firings, and which try, both from 0 |

Write each file at its `path`, and nowhere else. It is a hidden name: wfpy looks
that every file is there with something in it, and then gives them their names.
Where the firing fails or is stopped, wfpy removes them. It does not know of any
other file: one that you write beside them stays in the person's folder.

### `job`

| Member | What it does |
|---|---|
| `job.step(done, total)` | says a step has ended: how many so far, of how many for all the outputs. A stop ends the work here |
| `job.option(name)` | what the agent wrote, or the default in `engine.toml`, or `None` |
| `job.error(code, message, cause=None)` | what to raise to say no, and keep the model. For what it takes beside the message, see Saying no |
| `job.write_sound(output, samples, rate)` | writes the sound, in the kind of file its `ext` says. It takes a tensor, an array or a list, not a generator, and it refuses silence |
| `job.wrote(output, **facts)` | for a file you wrote yourself, what it is: `width`, `height`, `frames` and `fps` of a video, the first two of a picture, `seconds`, `sampleRate` and `channels` of a sound. The run says them. A number of numpy's or PyTorch's will do. After `write_sound`, or said again, it adds: `ms`, how long that output took. What wfpy knows of the sound it wrote holds while the file is as `write_sound` left it. Once you write to it, tag it or put another in its place, say all of it again. wfpy sees that by the file's size and time, so it misses a file of the same size whose time you set back |
| `job.note(text, once=False)` | a line in the run's log, below the agent |
| `job.record(**facts)` | facts for the run's record, as `dtype`, or the `steps` of one output. In `load`, `weightsMb` says what a model that you keep off the card takes of the computer's memory |
| `job.torch_device(torch)` | the device to use, and from then on wfpy measures PyTorch's memory |
| `job.holds(weights_mb=, call_mb=)` | what the model takes, for an engine without PyTorch |
| `job.room(mb, what, advice="")` | asks for room in the middle of a generation. A `fetch` has no device to ask for it on |
| `job.scratch()` | a folder to work in, the same one at each ask of a call. wfpy removes it when the function has returned, or its process has ended |
| `job.partials(folder, remove=, keep=)` | in `fetch` only: where its unfinished files are, where your `look` could not say it |
| `job.progress(files=, files_done=, files_here=, bytes_total=, bytes_done=, bytes_here=)` | in `fetch` only: how far the download is. For a download that goes on from what it kept, see An engine that downloads its files |
| `job.cancelled(wait=0)` | whether a stop was asked. With `wait`, it waits that many seconds for one |
| `job.Cancelled` | what `job.step` raises at a stop. Let it pass |
| `job.host` | `name`, `device`, `threads`, `memory_mb` and `headroom_mb` of the host |

### Saying no

`raise job.error(code, message)` ends the firing with your message. Write it for
the person: what is wrong, then what to do. Say what is wrong in the first 50
characters: an editor shows little more in its list of agents. wfpy adds which
engine, model and host it was. The codes you will use:

| Code | For |
|---|---|
| `bad-input` | a file or a text that cannot be used |
| `bad-options` | options that do not go together |
| `not-cached` | a model whose files are not here |
| `no-access` | a download that the person must first ask for: an account, terms to accept, a token |
| `download-failed` | a download that did not end well |
| `device-unsupported` | a card, or a Mac, that your library does not run on |
| `blank-output` | a model that made nothing |
| `not-on-the-hub` | a model that its server does not have |
| `unsafe-model` | weights that could run code when they are read |

An editor shows what is wrong apart from what to do. Give it the two, and the
message with both:

```python
raise job.error(
    "device-unsupported",
    "This model runs on a card of NVIDIA alone. Name one in the host's device.",
    reason="This model runs on a card of NVIDIA alone.",
    fix="Name one in the host's device.",
)
```

| Beside the message | What it is |
|---|---|
| `reason` | what is wrong: a part of the message, word for word |
| `fix` | what to do. wfpy puts it after a message that does not say it |
| `detail` | what only somebody who looks for the cause wants, as a library's own words. The same |
| `command` | what the person can run, whole. wfpy puts it after the message, as your engine's word, so do not write it in the message too |
| `page` | the address of a page to open |
| `packages` | with `engine-missing`: what `pip` installs, as `["mmaudio>=1.0"]`. wfpy writes the command, for the Python of the model's host. Give each by its name, as `"hum[sound]>=1.0,<2"`, or at an address, as `"hum @ git+https://..."`, which the line says is yours; none is an option of `pip`, nor the name of a file alone. Where an address needs an option, give the whole line in `command` too: it is said in place of wfpy's. List in `[[packages]]` what every model needs; this is for what one model needs more |
| `case` | one word of yours for this kind of mistake, for a program that reads the record. Not `libraries`, `python-too-old`, `engine-code`, `sound-writer` or `wfpy-file`, which wfpy says itself |
| `lora` | the name of the LoRA that is at fault |
| `untrusted` | `True` where the model can no longer be relied on: its process is ended |

Give only what you have. Use these codes and no word of your own. A code that wfpy does not have, as
`job.error("bad-text", ...)`, is taken for a fault, and ends the process. The
person is not told the code. `wfpy engines check` tells you, and so does
`wfpy run --verbose`.

Any other exception is a fault: wfpy says its class and its words, and ends the
model's process. PyTorch's out-of-memory error is said as one, with what to do, whichever
function it leaves, `fetch` too.
Where it did not come from your model, as when you write a file, catch it and
raise `job.error("out-of-memory", "generating with", cause=error)`: the person
reads the same, and the model stays. With a `cause`, your message is only what
was being done, and wfpy makes the sentence, also for Python's own
`MemoryError`, which it says as the computer's memory and not as the card's.
`job.write_sound` does that by itself.
`sys.exit` in a library is a fault too.

## A stop

A person can stop a run at any moment. wfpy cannot end a call into your library
from outside. It can only ask, and your engine sees that in two places:

- `job.step` raises `job.Cancelled`. Do not catch it. An `except Exception`
  around your loop catches it: put `except job.Cancelled: raise` before it.
- `job.cancelled()` answers `True`. Ask it in a long loop that has no steps: the
  reading of a video, a decoder at the end.

A library with a callback for each step is the easy case: call `job.step` in it.

One long call with no callback is allowed too. Call `job.step` once after each
file: `job.step(number + 1, len(outputs))`. Nobody then sees how far a file is,
and a stop waits for the call to end. wfpy waits for half of the host's
`cancel_grace_s` (30 seconds, so 15), then ends the process, and the next firing
loads the model again. Nothing is lost but that time.

An engine that catches `job.Cancelled` and goes on is a fault, however soon it
ends. A load that is stopped has one second to end.

## How long each function may take

| Function | Limit |
|---|---|
| `load` | the host's `load_timeout_s`, 900 seconds |
| `generate` | the agent's `timeout_ms` |
| `release` | 10 seconds, then the process is ended |
| `start`, `weights_mb` | the load's; 300 seconds where wfpy only asks how large a model is |
| `look`, `discard`, `search`, `inspect` | 180 seconds; a `look` for a LoRA of a model that is loaded, 10 seconds |
| `fetch` | none, while `job.progress` says more than before; it is stopped after `download_stall_s` of the host with no more said, 300 seconds |

wfpy ends what is past its limit. Give your own waits a shorter one, so that
your engine can say what it waited for: a request to a server its timeout, a
lock its timeout, a program the loop below. A wait with no end is said as
"the generation was not over", which helps nobody.

## Threads

Each load and each generation runs on a thread of its own, never on the main
one. A library that must be used from one thread only (some that draw) needs a
thread that you keep.

wfpy runs one generation of a model at a time, unless the host's table sets
`max_concurrent` above 1. Then two calls of `generate` share one model. Keep
what belongs to one call in that call: its random numbers, its buffers, its
callback. Do not set the library's global seed: make a generator from the
output's seed and give it to the call.

## Programs you start

`ffmpeg` and others may be used. Four rules:

- **Do not wait for one without looking for a stop.** `subprocess.run` holds the
  firing until the program ends.
- **Do not give it a session of its own** (`start_new_session`). wfpy ends the
  model's processes as one group, and would not reach it: it would run on after
  the workflow.
- **End it before `generate` returns,** at a stop too: in a `finally`, as below.
  A program that you keep for the next firing is fine, if there is one of it.
- **It finds nothing on its standard input,** so give `ffmpeg` its files by
  name. Its output goes to the host's log, or where you send it. A pipe that
  nobody reads fills up, and the program then waits for ever: send it to a file.

```python
def run_program(job, command):
    """Run a program to its end. A stop ends it, and its failure is said."""
    import subprocess
    import tempfile

    with tempfile.TemporaryFile() as log:
        program = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
        try:
            while program.poll() is None:
                if job.cancelled(wait=0.1):
                    raise job.Cancelled()
        finally:
            program.kill()
            program.wait()
        if program.returncode:
            log.seek(0)
            said = log.read().decode(errors="replace").split("\n")
            last = next((line for line in reversed(said) if line.strip()), "no reason given")
            raise job.error("bad-input", f"{command[0]} failed: {last}")
```

## Where prints go

To the log of the model's host. `wfpy run --verbose` shows them, each line with
the host's name, and `wfpy engines check` shows them below the check they came
in, each once. A `print` can break nothing, and neither can a library's progress
bar. For what the person should read, use `job.note`.

## Memory

wfpy counts what each model takes, so that a second model waits for room, or the
first one is released for it. It can only count what it is told:

- **With PyTorch,** choose the device with `job.torch_device(torch)`. wfpy then
  measures the process: the model after its load, the peak of each generation.
- **Without PyTorch** (JAX, ONNX, a program), call `job.holds(weights_mb=...)`
  in `load`. With neither, wfpy counts nothing, and may load another model where
  there is no room.
- **`weights_mb(request, job)`** is asked before the load, so that wfpy makes the
  room first. Say what the load puts on the card, in MB, not the size of the
  files: a model of 10 GB on the disk can take 5 in half precision. Return `0` if
  you keep the model off the card between calls, and `None` if you do not know.

To find the number, leave `weights_mb` out at first and run `wfpy engines check
NAME --real`. Its line on memory says what wfpy counts for the model after the
load: with PyTorch that is what was measured. Write that number. If the table's
`dtype` changes it, measure each one.

`release` is your turn to let go. wfpy drops the model you returned and gives
PyTorch's memory back after it. What still holds the model is then yours: a
module's global, a cache, a hook.

With PyTorch, the two functions look like this:

```python
def weights_mb(request, job):
    return 4650


def load(request, job):
    import torch
    from their_library import TheirModel

    device = job.torch_device(torch)
    model = TheirModel.from_pretrained(request["folder"], torch_dtype=torch.float16)
    return model.to(device).eval()
```

Weights in Python's pickle format can run code when they are read. The process
is set so that `torch.load` reads them as data only
(`TORCH_FORCE_WEIGHTS_ONLY_LOAD=1`). Take safetensors where there is a choice.

## The model's files

There are three ways to say where a model is:

1. **You list the files** in `engine.toml`: each one's address, size and sha256.
   wfpy then downloads them, says before a run which are missing, keeps one copy
   of each, and gives `load` a folder with all of them, by the names you wrote.
   This is the best way for a model with a few known files.
2. **Your engine answers for them,** where its library has a store of its own.
   Write `answers = ["look"]` and a function `look`; see An engine that looks for
   its files, below. With a function `fetch` too, `wfpy models pull` downloads
   them; without one, say in your README how a person gets the files.
3. **The person gives a folder:** `model = "/models/mine"` in the table. `load`
   finds it in `request["folder"]`. An engine that lists its files takes none.

With none of these, wfpy takes it that nothing can be missing.

wfpy says nothing of a model's licence. **Your engine's own README does**: what
the licence of the code and of the weights allows, and for whom, where a person
reads it before they download anything.

### An engine that looks for its files

```toml
answers = ["look"]
look_reads = ["seconds"]
cache_env = ["THEIR_CACHE"]
```

```python
def look(request, job):
    import os
    from pathlib import Path

    cache = os.environ.get("THEIR_CACHE") or Path.home() / ".cache" / "theirs"
    weights = Path(cache) / request["model"] / "weights.safetensors"
    if not weights.is_file():
        return {"why": f"there is no {weights}"}
    refusals = []
    for ask in request["asks"]:
        if ask["options"].get("seconds", 0) > 30:
            refusals.append({
                "agent": ask["agent"],
                "reason": "This model makes 30 seconds of sound at most.",
                "fix": "Ask for 30 seconds or less.",
            })
    return {"folder": str(weights.parent), "files": [str(weights)], "refusals": refusals}
```

It returns one of three answers:

| Answer | What it means |
|---|---|
| `{"folder": ..., "files": [...]}` | the model is here. `load` finds the folder in `request["folder"]`. `files` are all the files that the answer rests on, each by its whole path. Both may be left out: `{}` says that it is here too |
| `{"why": "..."}` | it is not here, and what is missing. A run then does not start. `"unfinished": {"bytes": 2000000, "of": 5000000}` beside it says how much of a download is here. For `partials` and `to_fetch` see the next part |
| `{"unknown": "..."}` | you cannot tell, and why. A run starts all the same |

Return one of the three, and no other key: `{"why": ""}` or a key written wrong
is a mistake that wfpy says, not a yes. Leave `why` out where nothing is missing.

Two more may stand beside any of them, where the table's name does not say enough:
`called`, what a person calls the model, and `where`, the place you looked in. With
`{"why": "2 of 9 files are missing", "called": "org/hum", "where": "their store"}` a
run says "org/hum is not in their store: 2 of 9 files are missing".

`refusals`, beside any of them, is what the model cannot do for an agent. Each has
a `reason`, a `fix` and the `agent`; without an `agent` it is about every one. The
run is then refused before it starts, with your words.

- **Return `files`.** wfpy keeps a note of them. While none of them changes, it
  does not ask again, and a run whose models are all noted starts no process for
  its check. Without `files` it asks before every run, and with more than 5,000
  too: it then says how many you named.
- **Name in `look_reads` the options that you read** from `asks`. When an agent
  changes one, wfpy asks again. It asks again for a new input too. Where you read
  another option for each kind, name them by kind:
  `look_reads = { video = ["size"], audio = ["seconds"] }`.
- **Name in `cache_env` the variables that move the store**, so that another
  store is another question.
- **Be quick, and fetch nothing.** Before a run a look has 180 seconds, or the
  `load_timeout_s` of the host where that is less. Past it, or where `look` raises,
  the run goes on, wfpy says that the model was not checked, and the model's
  process is ended. `start` was not called yet: import no large library here.
  At a load it was: `request["loading"]` is `True` there, and `False` in a check.
- `request["asks"]` has the agents of the run that use the model: all of them, or
  those with something new where wfpy has a note of the others. For `wfpy
  models list --check`, which has no agents, it has one whose `agent` is `None`,
  with no inputs and no options, and `request["kind"]` is `""` where your engine
  makes more than one kind.
- Where `request["folder"]` is set, the model is known to be there: look at the
  `asks` alone, and name the `files` again, or wfpy asks the same before every
  run.
- **Name each file that you read,** the small ones too. Where one that you did not
  name is gone, wfpy does not know before the run, and the run fails at that agent.
  It asks you again before the next one.
- For a LoRA, `request["what"]` is `"lora"`, and `name`, `model`, `revision` and
  `weight_name` are the LoRA's. Return its `file` in place of a folder: `load` and
  `generate` find it in their `loras`. For a model `what` is `"model"`. wfpy may
  ask it of a LoRA while the model generates for another agent.

### An engine that downloads its files

```toml
answers = ["look", "fetch", "discard"]
```

```python
def fetch(request, job):
    import os
    import their_store

    folder = their_store.folder(request["model"])
    size = their_store.size(request["model"])
    token = os.environ.get(request["token"] or "")
    done = 0
    try:
        with open(folder / "weights.part", "wb") as part:
            for piece in their_store.download(request["model"], token=token, timeout=30):
                part.write(piece)
                done += len(piece)
                job.progress(bytes_done=done, bytes_total=size)
    except their_store.TermsNotAccepted:
        raise job.error("no-access", "Accept the model's terms on its page first.")
    os.replace(part.name, folder / "weights.safetensors")
```

`fetch` is given what `look` was, with `what`. It returns when the files are here:
wfpy then asks `look` again, and a model that `look` still does not find is a
download that failed. Where it cannot download, it raises `job.error`.

It runs in a process of its own, which has no model and which wfpy ends when the
person stops. `start` was not called there. Download in Python, not with a program
that you start: wfpy ends such a program with this process where it stops the
download, and removes the unfinished files that the program holds open then, but
not those it had closed. One that goes on after `fetch` has returned or raised ends
with the model's host. Two workflows may download one model at once: give each its
own unfinished file, or take a lock.

**Say what a stop leaves.** The `look` that says "not here" gives,
beside `why`:

```python
"partials": {"folder": str(folder), "remove": "*.part", "keep": "*.half"}
```

- `remove` is for the files that nobody can go on with. wfpy removes those that your
  Python code opened to write, however the download ended: an error, a crash, a
  stop, wfpy itself killed. One that another download has open stays. Where wfpy has
  to kill a host that does not answer, only those still open are removed.
- What a program or a library in C wrote, wfpy does not know as yours: it leaves
  such a file, and says it with its path, however the download ended: in the
  message of one that failed or was stopped for its silence, after the last line
  of one that ended well, and on a line of its own at a Ctrl-C. It says nothing
  where it had to kill the model's host, or wfpy itself was killed. `discard` is
  where you remove those. wfpy never calls it by itself.
- `keep` is for the files that the next `fetch` goes on from. wfpy tells the person
  how much of them there is.
- Each is `*.` and an ending that no file of a model has. One of the two may be
  left out. `keep` may also be the name of one such file, where the others in the
  folder are another download's.
- Where only `fetch` knows the folder, call `job.partials(folder, remove="*.part")`
  in it, **before** you open such a file. A folder within the one that `look` gave
  says more: other programs may write beside it, and wfpy then says as left only
  what is in yours.

**Call `job.progress` often.** The person sees it, and it is how wfpy knows that
the download lives: a download that says nothing new for the host's
`download_stall_s`, 300 seconds, is stopped. Leave out what you do not know. The
figures are of the whole: `bytes_done` and `files_done` count what was here before
the download began too. Say how much that was in `bytes_here` and `files_here`:
the person reads it as "here already", and it is left out of the speed.

A download that goes on from what it kept, or that reads its files for their hash,
can say so. All are of the whole too, but for the last three:

| `job.progress(...)` | What it is |
|---|---|
| `bytes_kept=`, `files_kept=` | how much of a stopped download it went on from, and of how many files. `bytes_done` counts it too |
| `bytes_received=` | what came over the network, where that is not what was written |
| `bytes_in_flight=` | how much of the files is not whole yet |
| `sizes_unknown=` | how many of the files have no known size. The person then sees no percentage |
| `checking=(name, bytes, read)` | the file whose hash is being made: its size, and how much was read. Say it as it goes on: it counts as life |
| `restarted=(name, why)` | a file that is fetched again from its start. The last reason of each file is kept |
| `largest_left=(name, bytes)` | the largest file that is still to come; `None` for a size you do not know |

The person's token is in the variable that `request["token"]` names. Write
`token_env = {}` in `[table]`. wfpy gives you the name only where the person's own
connectors file has it, with `engine`, your engine's name, in the model's table,
and names the folder of an engine that belongs to a project. The hub's own
`HF_TOKEN` is no exception here, since your code says where it goes. No `fetch` is
called without it, nor through a host that a project's file changed (Files that
you list). Nor where the project's file sets a text that you read, as a `mirror`
of your `[table]`, the `model` or the `revision`, and the person's own file does
not set the same: any of them could send the token elsewhere. A number, a `bool`
and a key with `values` do not matter. wfpy says the lines that the person writes.
Send the token to your model's server and to nobody else, and never print it.

`discard(request, job)` removes what stopped downloads left of the model, and
returns `{"files": 2, "bytes": 5000000}`, what it removed. It must not take the
file of a download that still runs.

A `look` may ask your model's server where `request["remote"]` is true, and
nowhere else. It still fetches no weight. It is asked so before a run that will
download, and by `wfpy models needed --sizes`: say there what the `load` would
refuse, so that nobody waits for a model that cannot do it. Where
`request["sizes"]` is true, say how much there is to fetch too, in
`"to_fetch": {"files": 2, "bytes": 5000000}` beside `why`.

### Files that you list

`wfpy engines list` says which engines there are. It says nothing of files. The
commands for the files are those of every other model:

```bash
wfpy models list --check              # which models are on this computer
wfpy models pull NAME                 # download the model of the table [models.NAME]
```

A download that was stopped goes on from where it was. A run downloads only where
the person lets it, with `--allow-model-download`.

wfpy uses no file before it has checked its size and its sha256. Take both from
the files that you tried your engine with: `wc -c FILE` and `sha256sum FILE`.

wfpy keeps the files in `~/.cache/wfpy/models`, or in the folder that
`WFPY_MODEL_CACHE` names. Where the host's `python` is a script that shuts the
process in (a container, `bwrap`), let it see that folder, the engine's own
folder, the run's folder and the whole folder of wfpy, not `_model_host.py` alone.
`python -c "import wfpy; print(wfpy.__path__[0])"` says where that one is. An
engine that is installed beside wfpy, in the same `site-packages`, is looked for
beside the wfpy that the process sees. Any other is looked for at its path here.

**A person who has the files already** can put them there by hand. They go in the
folder `files` inside that one, each with its sha256 as its whole name, and no
extension. wfpy reads such a file from end to end the first time it needs it, and
says how far it is. It never uses one that is not the file you listed: it says
which one it is, and `wfpy models pull` downloads the right one in its place.

**Where a server asks for a login,** write its address above the first table,
`token_origin = "https://huggingface.co"`, and `token_env = {}` in `[table]`.
wfpy sends the token to that server and to no other. For the Hugging Face hub,
your project's table may name the hub's own variable, `token_env = "HF_TOKEN"`.
For any other server or variable, the person writes two lines in the model's
table of their own connectors file, `~/.config/wfpy/connectors.toml`:
`token_env`, the variable that holds their token, and `engine`, your engine's
name. For an engine that belongs to a project alone they name its folder there
too. wfpy sends no token through a host that a project's file changed: another
`python`, or anything in its `env`. So leave both out of your project's
`[hosts.*]` tables, and say in its README what the person writes in their own.
Where wfpy sends no token, it says so, and what to do.

This is about what wfpy sends. Your `engine.py` runs with the person's whole
environment, their tokens included, and wfpy does not shut it in. So does the
`python` a project names for a host, at every command that starts one, `wfpy
engines check` too. Say it to whoever uses your engine: use only a project, and
an engine, you trust.

## Finding a model

```bash
wfpy models search [WORDS ...] --engine NAME
wfpy models inspect MODEL --engine NAME
```

The first says which models your engine runs. The second says of one model what an
agent can give it, how much there is to download, and the lines of its table, ready
to paste. **Where you list the files of your models in `engine.toml`, both work as
they are:** wfpy answers from your list and runs none of your code. For models that
are too many to list, write the two functions:

```toml
answers = ["look", "search", "inspect"]
tasks = ["hum", "drone"]
```

```python
def search(request, job):
    import their_store

    found = their_store.find(request["words"], kind=request["task"])
    return {"models": [{"model": one.name} for one in found[: request["limit"]]]}


def inspect(request, job):
    import their_store

    try:
        model = their_store.info(request["model"])
    except their_store.NoSuchModel:
        raise job.error("not-on-the-hub", "Their store has no model of that name.")
    if model.pickled:
        why = "its weights are no safetensors"
        return {"checks": {"verdict": "refused", "code": "unsafe-model", "reason": why}}
    return {"checks": {"verdict": "runs"}, "revision": model.version}
```

`tasks` are the words that `--task` takes. Leave the line out, and it takes any.

`search` is given `words`, a list, `task`, the word or `None`, and `limit`. It returns
`models`, a list of dicts:

| Key | What it holds |
|---|---|
| `model` | what a table writes as its `model`. The one key that is needed |
| `verdict` | `candidate`, which it is where you leave it out, `refused` or `unknown` |
| `reason` | why it is refused, or not known |
| `kinds` | what it makes, a list |

`inspect` is given what `load` is, where `asks` and `loras` are empty, `folder` is
`None`, and `table` holds what the person wrote on the command line (`--revision`,
`--variant`, `--dtype`), of the options and the keys that you list. It returns a dict.
Leave out what you do not know:

| Key | What it holds |
|---|---|
| `checks` | would a load take it: `verdict`, which is `runs`, `refused` or `unknown`, with a `reason`, and for a refusal a `code` of Saying no |
| `forms` | where a model may do some of your tasks and not others: for each task a dict as `checks` is |
| `kind` | what it makes, where your engine makes more than one kind |
| `revision`, `variant` | the ones you found. The table that wfpy proposes names them |
| `weights` | `{"bytes": 3000000}`, what a load puts on the device |
| `machine` | `{"device": "cuda:0", "memoryBytes": 34000000000, "ramBytes": 64000000000}`. With `weights`, wfpy says whether the model fits |
| `card` | `{"text": "..."}`, what its publisher wrote of it |

Everything in both answers is text, numbers, `True` or `False`, lists and dicts. A key
that is not here is given to whoever reads `--json`, whatever its name. A number is no
`nan` and no infinity, and one that says bytes is 0 or more. An answer has at most
260,000 characters as JSON, and of `models` wfpy takes the first `limit`. wfpy asks your
`look` how much there is to download, with `remote` and `sizes`. Load nothing here, and
fetch no weight.

For `inspect`, `request["token"]` is the name of the variable that the person gave
with `--token-env`, or `None`. With that option wfpy asks nothing of an engine that
belongs to a project, until the person's own connectors file names its folder.

## Giving it to others

A project's engine is a folder in the project. Commit it, with the tables of
`.wfpy/connectors.toml`.

To use it in many projects, put the folder in a Python package and add this to
its `pyproject.toml`:

```toml
[project.entry-points."wfpy.engines"]
tones = "my_tones"
```

`my_tones` is the package whose folder holds the two files. Install it beside
wfpy. The model's library goes in the Python of the model's host, which can be
another one: `[hosts.*] python = "/path/to/python"`. A project's own engine of
the same name comes first, and `wfpy engines list` says so. The name `diffusers`
is taken: wfpy knows the package it belongs to, and passes over any other that
has an engine of that name.

## What the check tries

`wfpy engines check NAME` reads the two files, on the Python of the model's host.
With `--real` it loads the model and uses it as a run does. It asks only for what
your `engine.toml` allows: the fewest steps, and values within your bounds. It
gives your engine a picture, a short video or a sound that it makes itself;
`--input video=FILE` gives yours in its place. `--model NAME` says which model. An
engine that makes two kinds of file is asked for both: where the model makes only
one, the check says so, and you run it again with a model that makes the other.

It then looks at what this page asks of an engine:

- each kind of file that you list is made, and begins as such a file does;
- `job.step` is called, never goes back, and ends at its total, with two outputs
  too;
- two seeds make two files;
- what `job.wrote` says is what the file has;
- nothing is left: no file beside the output or in the temporary folder, no
  program running;
- each option changes something. For `steps`, `seconds`, `size` and `frames` it
  fails where two values make the same;
- a stop ends the work, leaves nothing, and the model goes on working;
- an empty text and a broken file do not end the process;
- a model whose files are missing is refused in words (it downloads nothing: try
  your `fetch` with `wfpy models pull`);
- `look`, where you have one, says that the model is here, and names files that
  are there;
- the memory that wfpy counts is what an NVIDIA card says, and a release gives it
  back. On Linux the computer's own memory is looked at too: what stays the same
  after each release is fine, and what grows each time is held by your code.

`not checked` says why, and what to give it.

With `--json`, `checks` has an entry for each line, and a `name` may come twice:
`packages` is `passed` for those that are there and `not checked` for those that only
some models need and that are not. Read every entry of a name.

## What the check cannot see

`0 failed` does not cover these. Look at them yourself:

- **The picture or the sound.** Open a file that your engine made.
- **A fetch at the first use.** Some libraries fetch a part of the model when it is
  first needed, in `generate`. In the check, one that uses the Hugging Face hub
  fails, and any other fetches with nothing said. List the files in
  `engine.toml`: `wfpy models pull` then downloads them, and wfpy looks for them
  before a run.
- **What `search` and `inspect` answer.** The check sees that they are there, and
  asks them nothing. Run the two commands.
- **A thread left running after `generate` returns.** It takes time from the next
  firing, and nobody sees its errors. End it in a `finally`, and wait for its end
  with `join()`.
- **A file left in another place.** The check looks beside the output and in the
  temporary folder. Make your own files there with Python's `tempfile`, and remove
  them in a `finally`.
- **A stop, where your engine is very quick.** The check asks for up to 1,000
  files, to have time for a stop. Where they are all made in less than a second,
  it says `not tried`. Look at each `except` around `job.step`: it has to let
  `job.Cancelled` pass.
- **The computer's own memory on a Mac.** The check reads it on Linux only. Write
  `residency = "firing"` in the model's table, so that each firing loads the model
  and releases it. Run a few firings and look at Activity Monitor: the memory of
  `python` must not grow with each one.

## The list, for an editor

`wfpy engines list --json --workspace FOLDER` says the same as the list, for a
program to read. It runs no engine's code. `FOLDER` is the project's folder, or
any folder in it. `engines` holds one entry for each name that a model's table
can give:

```json
{
  "engines": {
    "horn": {
      "source": "project",
      "where": "/home/me/flow/.wfpy/connectors.toml",
      "folder": "/home/me/flow/engines/horn",
      "kinds": {},
      "options": {},
      "extra": {},
      "refusedExtra": {},
      "otherExtra": false,
      "table": {},
      "downloads": false,
      "fault": "the engine 'horn' is not there: there is no folder engines/horn.\n  Set the path of [engines.horn] to the folder that holds its engine.toml."
    },
    "tones": {
      "source": "project",
      "where": "/home/me/flow/.wfpy/connectors.toml",
      "folder": "/home/me/flow/engines/tones",
      "version": "1",
      "about": "A tone, its pitch by the seed: a beep for each word.",
      "kinds": {
        "audio": {"extensions": [".wav"], "inputs": ["text", "sound"], "needs": ["text"]}
      },
      "options": {
        "seconds": {
          "type": "number", "kinds": ["audio"],
          "min": 0, "minExclusive": true, "max": 30, "default": 1
        },
        "steps": {"type": "int", "kinds": ["audio"], "min": 1, "max": 100, "default": 4}
      },
      "extra": {
        "wobble": {
          "type": "number", "min": 0, "max": 10, "default": 2.0,
          "note": "How much the pitch moves"
        }
      },
      "refusedExtra": {},
      "otherExtra": false,
      "table": {
        "voice": {"type": "str", "values": ["deep", "bright"], "default": "deep"}
      },
      "downloads": false
    }
  }
}
```

| Field | What it holds |
|---|---|
| `source` | whose it is: `project`, `user` (your own connectors file), `installed` (a package) or `wfpy` |
| `where` | the connectors file with its table, or the package and its version, or `wfpy's own` |
| `folder` | its folder, `""` where there is none |
| `version`, `about` | what its `engine.toml` says. Absent where it cannot be used |
| `kinds` | what it makes: for each kind its `extensions`, its `inputs` and what it `needs`; for sound, `writes` where its `engine.toml` says it |
| `options` | the options of wfpy that it takes, each with its bounds |
| `extra` | its own options, which an agent writes in `options["extra"]` |
| `refusedExtra` | names that an agent may not write in `extra`, each with what to use instead, or `""` |
| `otherExtra` | `true` where it takes other names in `extra` too, and checks them itself |
| `table` | what a `[models.*]` table may set for it, beside wfpy's own keys |
| `downloads` | `true` where `wfpy models pull` can download its models: the files it lists, or by its `fetch` |
| `replaces` | there only where it takes the place of another engine of its name: which one |
| `fault` | there only where it cannot be used: why, and what to do. It then makes nothing. A path in it is short below the folder that the command runs in |

`kinds` and what follows it are as the sidecar's feature `agentTransports` says
them of the engines it knows, so one reader reads both. A later wfpy may add a
field. It renames none. The exit status is 0 with a faulty engine in the list.
Where the connectors file itself cannot be read there is no JSON: the exit
status is 1, and the standard error says why.
