# Where a generation is, as a program reads it

What a run's event stream (`run.wf-stream.live.json`, README "Follow a run's
agents") says of a generation agent's firing, from its start to its end. A
field is added to these events, never renamed or given another meaning. An
event or a field a reader does not know is left alone.

`docs/model-downloads.md` says the fields of a download.

## The rule

- Every event has `instance`, the agent's path (`draw`, `inner/draw`), as
  `agent.message.start` has. An agent has one firing at a time: the events
  between its `agent.message.start` and its `agent.message.end` are of that
  firing (`fire` is in those two).
- **The last event is the stage the firing is in.** Nothing repeats while a
  stage lasts, but `step` and `downloading`: a reader counts the time itself.
- Every `agent.generation.*` event has `at`, the time it was said, in
  seconds since 1970 (a float): the time of a stage is now less `at`, plus
  the `seconds` of a `loading`. A reader that connects late is given the stage
  of each firing with the `at` it had (A reader that connects late, below).
- Any of them can be left out: a model that is loaded already has no
  `starting` and no `loading`, and a run's check of its models before it
  starts can have started the model's process. Any can come again: a wait in the middle of a
  load is followed by another `loading`.
- `agent.message.end` ends the stage, whatever it was: a failure or a stop
  comes at any point, and no event of the stage says so.

## The events, in the order they come

| Event | When | Fields beside `instance` and `at` | What a person reads |
| --- | --- | --- | --- |
| `agent.message.start` | the firing starts | `fire` | (the agent is at work) |
| `agent.generation.starting` | something is started before the load | `what`: `host` (the program that keeps the models between firings), `look` (once a run with more than one local model: wfpy reads how much memory they take, which starts each model's process), `model` (the model's own process, its libraries imported: 5 to 15 s for a large one); `name`, the model's name as the run says it | `starting the model's process` for `model`; `starting` for the others and for a `what` not known |
| `agent.generation.waiting` | another generation or load has what this one needs. During a load, for room; before the generation, for the model or the device | `for`: `room`, `model` or `device`. For `room`, `holders`: a list of `{"name", "holds"}`, `holds` one of `in-use`, `loading`, `releasing`, `turn`, `same-model-load`. For `model`, `holder`: the agent that is generating with it | `waiting for room (X is generating)`, `waiting for the model (draw is generating)`, `waiting for the device` |
| `agent.generation.downloading` | the model's or a LoRA's files are being fetched, from the hub, from the server its engine lists, or by the engine itself; one a second | those of docs/model-downloads.md (`percent`, `secondsLeft`, ...). `checkOnly` true: nothing is fetched, files a person placed by hand are read | `downloading 43%`; with `checkOnly`, `checking the files 43%` |
| `agent.generation.downloaded` | the download, or the check, has ended | those of docs/model-downloads.md | (a `loading` follows at once; an engine that lists its files may start after them, so a `starting` can come next) |
| `agent.generation.loading` | the model is being loaded: at its start, and again after a `waiting` or a `downloaded` in the middle | `name`; `seconds`, how long it has been loading already, waits and downloads not counted (0.0 at its start) | `loading the model, 34 s` (`seconds` and the time since) |
| `agent.generation.loaded` | the model is ready; once each load that was asked, so once a firing as a rule | `name`; `loadMs`, the load's own time, 0 when the model was loaded already (by an earlier firing, or by another agent's load that this one waited for); `startMs` where its process was started, `roomWaitMs` where it waited for room | nothing: the next event follows at once |
| `agent.generation.started` | the generation has the model and the device | `waitMs`, how long it waited for them | `generating, 3 s` until the first step (an engine need not say its steps) |
| `agent.generation.step` | a step has ended | `step`, `steps` (all the outputs of the firing counted together; `steps` 0: not known) | `step 12 of 25` |
| (nothing) | after the last step (`step` equal to `steps`) the picture, video or sound is decoded and written, which can take a while | | `finishing, 4 s` |
| `agent.message.end` | the firing has ended | `fire`, `outcome` (`ended`, `failed`, `stopped`), `error`, `stopReason`, `generated`: a list, an object a file (What was made, below) | what was made |

A model that another firing's error released while this one waited for it is
loaded again: the events go back to `starting` or `loading`, and `loaded`
comes a second time.

An agent on a server (`transport="http-media"`) has one event between its
start and its end:

| Event | When | Fields | What a person reads |
| --- | --- | --- | --- |
| `agent.generation.requested` | before its first request is sent | `api`, the server's dialect (`openai`, ...) | `waiting for the server, 12 s` |

## A reader that connects late

A reader that connects while the run goes on is first given what was said
before it, in the order it was said, each event with `"replay": true` and the
`seq` it had:

- `run.started`;
- for each agent that has a firing open, its `agent.message.start`, the last
  `agent.generation.*` event and the last question that is not answered,
  however long ago they were said;
- for each agent whose firing has ended, the last one's `agent.message.end`;
- the last 512 events, of any kind.

An event that is in two of these comes once. What follows has no `replay` and
is said as it happens. Such a reader knows the stage of every agent. What it
does not get is the older text and tool calls of a conversing agent, the older
steps of a generation, and the `agent.message.start` of a firing that has
ended, whose `agent.message.end` may be given alone.

`seq` rises from each event to the next, and it can skip numbers: a reader
drops an event whose `seq` is not above the last it read, and nothing else. A
reader that reads too slowly to keep up is given the same again, of what was
said after the last event it has: `replay` can come in the middle of the
stream.

## An example: a sound model's first firing

```json
{"seq": 3, "instance": "sound", "type": "agent.message.start", "fire": 0}
{"seq": 4, "instance": "sound", "type": "agent.generation.starting", "at": 1798531200.10, "what": "host", "name": "foley"}
{"seq": 5, "instance": "sound", "type": "agent.generation.starting", "at": 1798531200.31, "what": "model", "name": "foley"}
{"seq": 6, "instance": "sound", "type": "agent.generation.loading", "at": 1798531206.02, "name": "foley", "seconds": 0.0}
{"seq": 7, "instance": "sound", "type": "agent.generation.waiting", "at": 1798531209.50, "for": "room", "holders": [{"name": "image-turbo", "holds": "in-use"}]}
{"seq": 8, "instance": "sound", "type": "agent.generation.loading", "at": 1798531221.70, "name": "foley", "seconds": 3.5}
{"seq": 9, "instance": "sound", "type": "agent.generation.loaded", "at": 1798531252.20, "name": "foley", "loadMs": 34000, "startMs": 5700, "roomWaitMs": 12200}
{"seq": 10, "instance": "sound", "type": "agent.generation.started", "at": 1798531252.21, "waitMs": 0}
{"seq": 11, "instance": "sound", "type": "agent.generation.step", "at": 1798531253.40, "step": 1, "steps": 25}
{"seq": 35, "instance": "sound", "type": "agent.generation.step", "at": 1798531260.90, "step": 25, "steps": 25}
{"seq": 36, "instance": "sound", "type": "agent.message.end", "fire": 0, "outcome": "ended", "stopReason": "end_turn", "generated": [{"port": "sound", "seconds": 8.0, "sampleRate": 44100, "channels": 1}]}
```

The firings are counted from 0. The next one of the same agent, its model kept:

```json
{"instance": "sound", "type": "agent.message.start", "fire": 1}
{"instance": "sound", "type": "agent.generation.loaded", "at": 1798531270.02, "name": "foley", "loadMs": 0}
{"instance": "sound", "type": "agent.generation.started", "at": 1798531270.03, "waitMs": 0}
```

A model that is downloaded first, whatever its engine:

```json
{"instance": "sound", "type": "agent.generation.starting", "at": 1798531206.02, "what": "model", "name": "foley"}
{"instance": "sound", "type": "agent.generation.downloading", "at": 1798531207.10, "percent": 43.1, "bytesDone": 1048576, "bytesTotal": 2432696}
{"instance": "sound", "type": "agent.generation.downloaded", "at": 1798531260.00}
{"instance": "sound", "type": "agent.generation.loading", "at": 1798531260.00, "name": "foley", "seconds": 0.0}
```

## What was made

An object of `generated` has the output's `port`, its file's `path`, and:

| File | Fields |
| --- | --- |
| a picture | `width`, `height`; no `seconds` |
| a video | `width`, `height`, `seconds` (how long the file plays), `frames` (in the file), `fps` (asked). `framesMade` where it is known: a GIF merges a frame equal to the one before it, so its `frames` can be fewer. `fileFps` where a GIF's own rate is not the one asked |
| a sound | `seconds`, `sampleRate`, `channels` |

Each has `sizeBytes` too, the size of the file, but for a picture of the
diffusers engine and a file of `http-media`.

`seconds` beside `width` is a video, `seconds` beside `sampleRate` a sound.
wfpy's own drivers say all of them, and more beside (`seed`, `ms`).
An engine of a project says these facts itself (`job.wrote`), so any of them can
be missing: for a video, wfpy works `seconds` out where the engine said
`frames` and `fps`. Where a video's engine said only its size, or nothing, the
extension of `path` says what it is.

```json
{"port": "Clip", "path": "/runs/r1/work/generated/clip.mp4", "width": 832, "height": 480, "frames": 81, "framesMade": 81, "fps": 16, "seconds": 5.062, "sizeBytes": 1482231}
```

The run's record lists the same objects in its own `generated`.

A sound or a video, and every file of an engine of a project, is under a hidden
name while it is made, `.NAME.part.EXT` beside its own. It has its own name once
every output of that firing is made, so a viewer that watches the folder shows
no file of a firing that failed or was stopped: such a firing leaves neither.

## The lines a person reads

A run says the same on stdout, a line an agent, once a stage has lasted a
second. Under `wfpy run` on a terminal the line is rewritten in place, and the
line that ends the stage takes its place:

```
[wfpy][agent] sound: loading the model, 34 s
```

Elsewhere (an editor's output, a file, a program of yours that calls `run()`, on
a terminal too) a stage is one line as it begins, then one every 10 s with where
it is, however many its steps:

```
[wfpy][agent] sound: starting the model's process
[wfpy][agent] sound: loading the model
[wfpy][agent] sound: loading the model, 11 s
[wfpy][agent] sound: loading the model, 21 s
[wfpy][agent] sound: loaded foley in 24.3 s
[wfpy][agent] sound: step 2 of 25
[wfpy][agent] sound generated Sound: 8.01 s, 44100 Hz, mono, seed 843557957, 4.2 s (waited 0 s)
```

The time beside a step is the generation's, from `started`. The lines are for a
person: a program reads the events.

A terminal has one such line for the whole run. Where two agents or more have
something to say at once, of a generation, a load or a download, they take turns
on it: each is seen for about two seconds, saying where it is then, and after it
the next. An agent alone keeps the line. One whose stage or download ends gives
its turn up at once, and what it says of the end (`loaded`, `generated`,
`downloaded`) is a line of its own, as with one agent. The events, and the lines
elsewhere, say every agent at any time.

Whatever else is printed (a task's `print`, another agent's line) takes the
place of this line, which is written again under it: no old stage stays between
the lines of a run. While something else has the terminal (an agent's question to
the person, a tool with `inherit_stdio=True`), the line is not written, and it
comes back when the person has answered or the tool has ended. On a narrow
terminal the agent's name is cut from its left (`…painter: loading the model,
34 s`): the stage and its time are kept.

## Before the run: the check of its models

`run()` looks for the models a run needs before it makes the run's folder, which
can take from an instant to a minute (a host and a model's process started, a
large file read). **It has no event**: the event stream opens after it, with the
run's folder, and `run.wf-stream.live.json` is not there yet. A program that
started `wfpy run` and has seen no stream file is importing the workflow or in
this check.

A person reads a line, by the same rule: once the check has lasted a second,
rewritten in place on a terminal, elsewhere one a model that takes long and one
every 10 s.

```
[wfpy] looking for the model image-turbo, 12 s
[wfpy] looking for the LoRA style
```

Where a person placed the files of a model by hand, the check reads them once,
and its line says how far it is (`[wfpy] foley: 3.2 GB of 9.9 GB checked
(32.3%)`).

The run's line is on stdout. `wfpy models needed` and `wfpy models list --check`
say the same words while they look, on stderr and only where that is a terminal:
stdout is their answer alone, and a program that reads their stderr finds there
what went wrong and nothing else.
