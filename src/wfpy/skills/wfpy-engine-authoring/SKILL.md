---
name: wfpy-engine-authoring
description: "Write an engine: the two files (engine.toml, engine.py) that let wfpy run a model it does not know, from that model's own Python library. Use when a model's engine is missing or a hub model is refused because diffusers does not run it, when the person has a Python script or package that makes pictures, video or sound and wants it as an agent in a workflow, or when an engine of theirs fails or `wfpy engines check` reports a mistake. Triggers: write an engine, engine.toml, engine.py, wfpy engines new, wfpy engines check, [engines.*], custom model, model not supported, wrap a model, run my own model, MMAudio, ONNX, JAX, job.step, transport=\"local\"."
---

# Writing an engine for a model

An engine is a folder of two files. `engine.toml` says what the model makes and takes;
wfpy reads it before a run and runs no code for it. `engine.py` has `load` and `generate`;
only the model's own process runs it, on the Python of the model's host. An agent uses
the model with `transport="local"`, as any other.

wfpy does the rest: memory, the seeds, the steps on screen, the stop, the files. An engine
that does one of these itself is wrong.

The whole guide is `docs/engines.md` of wfpy's repository. This is the order to work in,
and what fails without a word.

Other skills named here are read with `wfpy skills path <name>`, which prints the path of
that skill's file.

## 1. See that one is needed

If the model is on the Hugging Face hub, `wfpy models inspect org/name` says whether wfpy
runs it already. If it does, stop: `wfpy-generation-models` is the skill for it.

Then read the library's own example: the script in its README that makes one file. That
script is what you turn into `load` and `generate`. If there is none that you can read, ask
for one. Do not write the calls from memory.

Ask the person which Python has the library. It goes in the host's table
(`[hosts.NAME] python = "..."`) of their own `~/.config/wfpy/connectors.toml`: wfpy sends
no token through a host that a project's file changed. Install nothing yourself, and
download nothing.

## 2. Start from one that works

```bash
wfpy engines new NAME --kind audio        # or image, or video
```

It writes `engines/NAME`, which works as it is, and prints two tables. Paste them into
`.wfpy/connectors.toml`: the command never writes that file. Then run the two commands
it prints. Change nothing before both pass.

## 3. Change one thing at a time

After each, `wfpy engines check NAME`. It loads no model, says every mistake of
`engine.toml` with its line, shows what the code prints, and exits 1 where a check failed.

1. **`engine.toml`: what it makes and takes.** The extensions, the inputs, the options your
   code reads, with the `min`, `max` and `values` of the model. An option you do not list is
   refused before the run. An option you list and do not read does nothing, and nobody is
   told: leave it out.
2. **`[[packages]]`:** what a program imports, and what to install.
3. **`load`:** the script's part before the first call, and what it returns.
4. **`generate`:** the script's call, once for each of `request["outputs"]`.
5. **`weights_mb`:** the memory that the load takes. Leave it out at first: with PyTorch, the
   memory line of `wfpy engines check NAME --real` says what was measured. Write that.
6. **The files:** listed in `engine.toml` with address, size and sha256, or `look`. wfpy
   downloads listed files with `wfpy models pull NAME`. That can be many GB: say how many,
   and let the person run it. A `look` is asked before each run: return the `files` its
   answer rests on, and wfpy asks it again only when one of them changes. Beside a `look`,
   `fetch` lets `wfpy models pull` download for a library with a store of its own: have it
   call `job.progress` often, and have the look say which unfinished files a stop leaves.
   `wfpy models inspect MODEL --engine NAME` reads the listed files as they are; an engine
   with a store of its own can answer it with `search` and `inspect`.

Then ask before `wfpy engines check NAME --real`: it loads the model on their machine and
makes about ten small files, with the fewest steps that `engine.toml` allows. It makes the
picture, the clip or the sound it needs. wfpy downloads nothing for it.

## Rules that fail without a word

- **Use `output["seed"]`, and no other number.** It is not the number the agent wrote:
  wfpy makes one for each output from the agent's. To compare with the library's demo,
  give the demo the seed that the run's line says. Make a generator from it; do not set the
  library's global seed.
- **Write at `output["path"]` alone.** wfpy checks each file there, then gives it its name.
  A file you write beside it is left behind, in the person's folder.
- **The total of `job.step` counts the steps of all the outputs.** Do what they share (the
  text, the video) once. If the library makes a file in one call with no callback, call
  `job.step(number + 1, len(outputs))` once after each file.
- **Do not catch the stop.** `job.step` raises `job.Cancelled`, which `except Exception`
  catches. Put `except job.Cancelled: raise` before it.
- **Tell wfpy the memory.** With PyTorch, take the device from `job.torch_device(torch)`.
  Without it, call `job.holds(weights_mb=...)`. With neither, the model is counted as
  nothing, and another one may be loaded where there is no room.

## Rules that fail with one

- **List every package in `[[packages]]`.** One that is missing is then said with the line
  that installs it. One you did not list fails with Python's own error.
- **Import the library inside the functions.** wfpy also runs the top of `engine.py` where no
  model is loaded, and `wfpy engines check` fails on a listed package imported there.
- **Say no with `job.error`.** `raise job.error("bad-input", "The video cannot be read.")`
  shows the sentence and keeps the model. Any other exception ends its process, and the
  next firing loads the model again.
- **A file of yours is imported with a dot,** `from . import sampling`. `PYTHONPATH` and the
  engine's folder are not on the path.
- **A program you start must not hold the firing.** Ask `job.cancelled(wait=0.1)` in a loop
  while it runs, end it in a `finally`, and give it no session of its own: it would run on
  after the workflow. The guide has the function to copy.

## Write for the person

Every message is read by someone who runs a workflow and has not seen your code: what is
wrong, then what to do, in short sentences. No class names, no paths of yours.

**The licence is yours to say.** wfpy says nothing of a model's licence. Write a `README.md`
in the engine's folder: what the licence of the code and of the weights allows, where the
weights come from, how large they are. Tell the person before they fetch anything.

## Before you say it works

- `wfpy engines check NAME --real` says `0 failed`. Read the lines `not checked` too: each
  says why, and what to give it (`--input video=clip.mp4`).
- One run of a workflow with an agent on it, and you looked at the file: a check cannot hear
  a sound or see a picture. "What the check cannot see" in the guide lists the rest: go
  through it.
- One file from the library's own example and one from your engine, with the same seed and
  the same options, compared.

Say which of these you did, and which you did not.
