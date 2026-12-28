# A model's download, as a program reads it

This is what wfpy says of a model's download to a program (an IDE): the
fields of the host's `downloading` and `downloaded` events, which a run gives
as `agent.generation.downloading` and `agent.generation.downloaded`; the
lines of `wfpy models pull --json-lines`; what `wfpy models list --check
--json` says of a download that did not finish; and what `wfpy models needed
--json` says a workflow needs. The protocol table of
`docs/proposals/generation-agents.md` says the same.

A field is added to these, never renamed or given another meaning; each line
of `--json-lines` carries `"v": 1`, which a change that a reader must know of
raises.

## How far a download is

A download first asks the hub what it will fetch (huggingface_hub's own
`dry_run`): the files, the size of each, and which are in the cache already.
From then on every `downloading` event (one a second) carries:

| Field | Type | What it is |
| --- | --- | --- |
| `filesTotal` | int | the files the model needs, those in the cache included |
| `filesCached` | int | those that were in the cache when the download started |
| `filesDone` | int | those in the cache now, `filesCached` included |
| `bytesTotal` | int | the size of the files the hub gave a size for |
| `sizesUnknown` | int | the files the hub gave no size for (0 as a rule) |
| `bytesCached` | int | the size of the files that were in the cache |
| `bytesDone` | int | `bytesCached`, `bytesKept` and the bytes this download has written |
| `percent` | float or null | `bytesDone` of `bytesTotal`, cut to one decimal (never rounded up): 100.0 only once every byte and every file is there, 99.9 at most before; null when `sizesUnknown` is not 0 |
| `bytesPerSecond` | float or null | the bytes written over the last 10 s (`RATE_WINDOW_S`), not the mean since the start; null in the first two seconds |
| `secondsLeft` | int or null | what is left at that speed; null when `percent` is, or the window saw less than 1 MB written (`RATE_MIN_BYTES`: a pipeline's first files are a few hundred bytes each) |
| `largestLeft` | object or null | `{"name": ..., "bytes": ...}`: the largest file not yet whole (the hub fetches eight at once, so it is one of those in flight or the next) |
| `bytesReceived` | int or null | what the hub has received from the network for the model's files. Over plain HTTP the hub counts each piece as it writes it, so it equals `bytesDone` less `bytesCached` and `bytesKept`; with Xet it can run ahead of that (a file is written once its pieces are there) or stay below it (pieces the cache already had). Null before a byte is received, and for a LoRA's single file over HTTP, whose bar the hub gives no such count |
| `bytesKept` | int | the bytes of files in flight kept from a download that did not finish (wfpy's partial files), which this one goes on from rather than fetching again |
| `partialsKept` | int | the files those bytes are of |
| `bytesInFlight` | int | the bytes the files in flight hold now in wfpy's partial files, the kept ones included: what a stop at this moment would keep |
| `restarted` | list | `{"name": ..., "why": ...}` for each file that could not go on and was fetched from its start (its part kept did not match the hub's size or hash, or the file changed on the server), in order |
| `bytesChecked` | int | the bytes of files continued from a download that did not finish that wfpy has read to hold them to their hash, all files together: such a file is read whole once its last byte is there, before it becomes the cache's, and no byte arrives meanwhile (about 200 s for 20 GB on a disk of 100 MB/s) |
| `checking` | object or null | `{"name": ..., "bytes": ..., "bytesChecked": ...}`: the file being held to its hash now and how much of it is read; null when none is |
| `dryRun` | true, or absent | present only on the events of a dry look (`wfpy models needed --sizes`), which fetches nothing; a reader of a download's progress passes them by |

Every `downloading` event has `bytes` and `seconds`, as before these fields
were added: `bytes` is what the download has added on disk under the
repository's blobs folder since it began (whole files and partial ones,
measured by the host whatever the hub says, so another process writing
there at the same time is counted too), and `seconds` its time so far. The
first event, which has `cache`, `model` and `revision`, says 0 of both. A
LoRA's events add `lora` and `weightName`. Before the hub has answered (the
first event), and with a huggingface_hub that has no `dry_run`, the fields of
the table are absent, and `bytes` is the only figure, but for `bytesChecked`
and `checking`, which such a hub's events have too once wfpy has begun to
hold a continued file to its hash (nothing arrives during it, and it is
progress all the same); once they are there,
`bytesDone` is the one that says how far the download is, and `bytes` can
differ from it (it counts nothing that was on disk when the download
began, the parts kept from a download before included, and it falls when a
partial file is removed to be fetched again). A reader shows a
figure only where its field is there and not null; wfpy never invents a
total.

`downloaded` adds `filesTotal`, `filesCached`, `bytesTotal`, `bytesCached`,
`bytesKept`, `bytesDone`, `bytesPerSecond` (the mean over the whole download) and
`restarted` (every file fetched again from its start: a restart after the
last `downloading` event is in this list only) to its
`bytes`, `seconds` and `path`.

A model in more than one repository (a pipeline whose card names another)
adds the second's files to the totals when its download starts.

## `wfpy models pull NAME --json-lines`

Every line on stdout is one JSON object; nothing else is written there.
Each has `"v": 1`, `"event"`, `"name"` (the name pulled) and `"kind"`
(`"model"` or `"lora"`):

- `{"event": "start", "host": ..., "cache": ..., "model": <hub id>, "revision": ...}`
  when a download begins. A model already whole in the cache has no `start`:
  its first line is its `end`.
- `{"event": "progress", ...}` once a second, with the fields of the table
  above, and `seconds`.
- `{"event": "end", "outcome": ...}`, once, last:
  - `"done"`: `downloaded` (false for a model that was in the cache
    already), `path`, `files`, `bytes`, and for a download `seconds`,
    `bytesPerSecond` and `restarted` (the whole list, as `downloaded`
    says it);
  - `"stopped"`: a Ctrl-C, a SIGINT to the process, or a reader of the
    lines that went away (exit by SIGINT, 130 on Windows), with the last
    `filesDone`, `filesTotal`, `bytesDone`, `bytesTotal` seen, and
    `bytesKept`: what wfpy's partial files hold on disk once the download
    has ended, which the next pull goes on from (null where no download
    began);
  - `"discarded"`: `wfpy models pull NAME --discard` only, which
    downloads nothing: `partialsKept` and `bytesKept`, the partial files
    and their bytes it removed (0 and 0 where there was nothing);
  - `"failed"`: `code` (one of the host's error codes, as
    `download-failed`, `not-cached`, `unsafe-model`, or `refused` for what
    wfpy refuses before a host is asked) and `message`; exit status 1, or
    exit status 2 for a command line it refuses (`--host` with a model, as
    the parser's own refusals).

A process that ends without an `end` line was killed: the download did not
finish. A reader that goes away (closes its end of the pipe: an IDE's window
closed) stops the pull as a Ctrl-C does: the first line that finds no reader
ends the download and removes its partial files, says
`wfpy: the pull stopped: the reader of its lines is gone` on stderr, and the
process ends by SIGINT; the lines after it, its `end` too, go nowhere. A
reader that goes away after the `end` changes nothing.

## How long a download may take

A download is bounded by its progress, never by its length: a pull, a run's
download before a load and a LoRA's all go on for as long as they receive,
and wfpy stops one only when nothing of it has moved for `download_stall_s`
of its host (`[hosts.<name>]`, 300 s by default; the hub's own read timeout
and retries come first). What moves is read from the host's `downloading`
events, one a second: the bytes on disk under the repository's blobs (which
the host measures whatever the hub), the bytes received and written where
the hub says them, the files done, and `bytesChecked` (wfpy's hash check of
a continued file, during which nothing arrives). The download has moved when
one of them is greater than at the event before: a figure that falls (a
partial file removed) is no progress, and one that climbs again below an
earlier high (a file fetched again from its start) is. `download_stall_s`
must be 2 s or more (twice the period of the events): a file that sets less
is refused. A value under the hub's own read timeout (about 10 s) stops a
download that the hub would have retried. The message names the limit and
the file that set it, and says to pull again, which goes on from what was
kept (below):

```text
the download received nothing for download_stall_s = 300 s of host 'default', wfpy's default; it was stopped. The files it completed stay in the cache, with what it had of the files in flight: pull the model again (wfpy models pull) and the download goes on from them
```

A load's `load_timeout_s` (900 s) counts the load alone: a run whose load
downloads first has the download under its stall bound, then the load under
`load_timeout_s`.

## A download that did not finish

Every end of a download that is not its success removes the files it was
writing (the hub's `*.incomplete`), whatever stopped it: a Ctrl-C, the
window or terminal closed, a kill of wfpy or of the host. The files it had
completed stay in the cache, and the next pull of the same model fetches only
the others; a file that was being written is fetched again from its start.

wfpy notes a download when it starts in the model's folder of the cache,
each download in a file of its own (`wfpy-pull.<hex>.json`; a note of an
older wfpy is `wfpy-pull.json`, read as one of them), which the hub's own
tools ignore and `hf cache delete` removes with the model, and removes the
notes of the model's revision and variant once it is whole. A reader of the
notes reads every file of those names.
`wfpy models list --check --json` gives, on the row of a model that is not
whole and has such a note (its `state` is `not-cached`):

```json
"unfinished": {"filesTotal": 19, "filesHave": 12, "bytesTotal": 6938040682,
               "bytesHave": 1093281123, "sizesUnknown": 0, "startedAt": "2026-12-26T10:41:07Z"}
```

`filesHave` and `bytesHave` are what the cache holds now of what the
download needed; `partialsKept` and `bytesKept` what it holds of the files
that were in flight, in wfpy's own partial files (`blobs/<etag>.wfpy-partial`,
listed in the note's `partials`, never the hub's `*.incomplete`), which the
next pull or run goes on from: a model's files are fetched over plain HTTP
(the Xet downloader keeps nothing of a file it did not finish), the server
asked only for the bytes not kept, and a file that went on is held to the
hub's size and SHA-256 (or git hash) before it becomes the cache's; one that
does not match is fetched again from its start, once, and said in
`restarted`. Those partial files are removed with the note when the model is
whole; to give up a download nobody will go on with,
`wfpy models pull NAME --discard` removes them and the note and downloads
nothing (with `--json-lines`, one `end` line: `"outcome": "discarded"`,
`partialsKept`, `bytesKept`; both 0 where nothing was kept). It reads every
note of the model, whatever its revision. While a pull of that model is
fetching a file it kept a part of (the hub holds its lock of that file), it
removes nothing and fails with `in-flight`; each file is removed holding
that lock, so a pull that starts during the discard keeps its own. On
Windows (no `flock`) whether a pull is in flight is not checked, and the
command says so.

A partial is its blob's: its etag names it, and a pull of another revision,
whose file of the same name is another blob, never removes it. A pull goes on
only from a part it can hold to a hash (the hub's etag is the file's SHA-256
or its git hash; a mirror that gives neither has the file fetched from its
start); a part longer than the file, and a server that sends the whole file
for a range, are fetched from the start too, each said in `restarted`; a part
that holds the whole file, of a size the hub did not give (the server answers
416), is held to its hash. The hub library fetches no single file over plain
HTTP past its bound (`MAX_HTTP_DOWNLOAD_SIZE`, 50 GB in 2.8): a model with such
a file is refused before its first byte, in words that name
`WFPY_DOWNLOAD_XET=1` (Xet, whose stopped files start over). The hub's warning
of too little disk space for a file is given as the hub gives it. A model whose download was never started by wfpy, or that
is whole, has no `unfinished`. The note is of the revision and variant it
names: another revision or variant of the same model, whole, neither takes it
as its own nor removes it. A download of a run (one allowed to download)
leaves the same note as a pull. A LoRA's download (`wfpy models pull NAME`
of a `[loras.*]` table, or `--lora`, and a run's fetch of a LoRA) goes on
the same way: its note says `"kind": "lora"` and the `weightName` its pull
names, and is read only for that LoRA's pull (a LoRA of another file of the
same repository, or the model, has notes of its own, which neither its
`--discard` nor its `bytesKept` reads); its row of `wfpy models list
--check --json` (under `loras`) has the same `unfinished`, and
`wfpy models pull NAME --discard` (with `--lora` for a hub id) removes what
it kept. A note that
does not read as one wfpy wrote (sizes that are not numbers, a path outside
the model's folder) is no note. To go on, run `wfpy models pull NAME` again.

## What a workflow needs: `wfpy models needed`

```
wfpy models needed <workflow>.py [--workflow NAME] [--workspace DIR] [--json] [--sizes]
```

A model an agent names is a dependency of the workflow, as an import is. The
command builds the plan as `wfpy run` builds it, takes every `local`
generation agent at every depth (nested workflows, the bodies of `if_` and
`loop`, whether a firing reaches them or not) and every LoRA its
`options["loras"]` names, resolves each as a run does (the tables of the
workflow's project, or of `--workspace`), and checks each as `wfpy models
list --check` checks one: its host, started once for the whole check, looks
into its cache, in the model's own process. The fake engine and the
`http-media` transport fetch nothing and are left out. Nothing is fetched;
with `--sizes` the hub is asked what a model or a LoRA not in the cache would
fetch (its dry run, in a download process that stops once the hub has
answered): the network, and nothing else. The host's events of such a look
(`downloading`, `planned`, then `downloaded` with `bytes` 0) carry
`dryRun: true`: no line of a download is written for them, and the look is
bounded as a check is (`load_timeout_s`), never by `download_stall_s`, since
it fetches nothing.

The exit status is 0 where a run would start, 1 where it would be refused
(`startsRun` false), 2 where the file gives no plan (it does not import, no
workflow of that name): then nothing is written on stdout, and the reason on
stderr as `Error: ...`. With `--json` the object below is written on stdout
at 0 and at 1 alike. A Ctrl-C ends the command as it ends `list --check`.

```json
{"workflow": "flow", "file": "/abs/flow.py", "startsRun": false,
 "needed": [
  {"kind": "model", "name": "vega", "engine": "diffusers", "model": "segmind/Segmind-Vega",
   "revision": null, "variant": "fp16", "dtype": "auto", "offload": "none",
   "host": "default", "download": false, "file": "/abs/.wfpy/connectors.toml",
   "state": "not-cached", "ready": false, "cached": false, "reason": "...",
   "unfinished": {"startedAt": "...", "filesHave": 3, "filesTotal": 9,
                  "bytesHave": 1200000000, "bytesTotal": 6900000000,
                  "sizesUnknown": 0, "bytesKept": 40000000, "partialsKept": 1},
   "agents": ["paint", "inner/paint"],
   "mayDownload": {"allowed": false, "by": null, "file": null},
   "pull": ["wfpy", "models", "pull", "vega", "--workspace", "/abs/project"],
   "bytesTotal": null, "filesTotal": null}],
 "missing": ["vega"],
 "unread": []}
```

- `needed`: one entry per model as a run loads it (a model's table, its
  revision and variant as the agent's options make them: two agents of one
  model share an entry, an agent whose `revision` differs from its table's
  has one of its own) and per LoRA on a host. An entry is the row `wfpy
  models list --check --json` gives of the model or the LoRA, with the same
  fields and states (`state`, `ready`, `cached`, `reason`, `unfinished`),
  `revision` and `variant` being what the agents load, and:
  - `kind`: `model` or `lora`; a LoRA's entry has `weightName`, and `host`,
    the host of the model it is loaded into;
  - `agents`: the instance paths of the agents that name it (`inner/paint`);
  - `mayDownload`: whether a run may download it, and by what: `by`
    `grant` (`download = true` in the user's connectors file, `file`),
    `allow-model-download` (a run given `--allow-model-download`; said in a
    run's own check only), or `null`. A folder or a file read where it is is
    never downloaded;
  - `pull`: the command that fetches it, as argv, run as it is: `wfpy
    models pull NAME`, then `--revision R` where the agents ask a revision
    their table does not, then `--workspace DIR`; for a LoRA `wfpy models
    pull --lora NAME`, then `--host H` for a host other than `default`, then
    `--workspace DIR` (null for a folder or a file read where it is). `DIR`
    is the project's root as wfpy finds it from the workflow's file (the
    folder that holds `.wfpy`, a `pyproject.toml` or a `.git`), where the
    project's `connectors.toml` is, not the workflow's own folder, and the
    workflow's folder where none is above it;
  - `bytesTotal`, `filesTotal`: with `--sizes`, the whole of what the model
    or the LoRA is (its files and their bytes, as the hub's dry run lists
    them), for an entry not in the cache; `bytesTotal` null where a file's
    size is unknown; both null without `--sizes`. An unfinished download
    says its own in `unfinished`.
- `missing`: the names of the entries that are not here (`state`
  `not-cached`, an unfinished download included) and that a run may not
  download: what refuses a run.
- `unread`: an agent whose model or LoRA the reading cannot resolve before
  the run (a host no `[hosts.*]` table declares, a LoRA name of no table,
  folder or hub id, a model no table defines): `agent`, `model`, `reason`,
  and `refusesRun`, true only for a model no table defines, which a run
  refuses as it did before. Any other refuses nothing: its firing fails with
  the same words.
- `startsRun`: `missing` empty and no `unread` entry that refuses a run.

A check that could not be made (no host starts, the host has not the
engine's libraries, a host that does not answer within its bound) gives the
entry the state `list --check` gives (`no-host`, `no-engine`, `unchecked`)
and refuses nothing; nor does a model in the cache that the check refuses
(`refused`): a run's firing says each as before.

### The same before a run

`wfpy run` and `run()` make the same check before the run starts, at the
place where a model no table defines is refused: before the run's folder,
its record or its line in `run-log.jsonl` is made. Only what the run may not
download is asked (`--allow-model-download` and a grant hold nothing back:
those download at the firing, as before), and a workflow with no such model
starts no host. Where something is missing the run is refused, `Error:` and
exit 1 under `wfpy run`, `wfpy._models_needed.ModelsMissing` (a
`connectors.SettingRefused`) under `run()`:

```
Error: this run needs models that are not on this machine, and it may not download them:
  model 'vega' (segmind/Segmind-Vega), for agents paint, inner/paint: not in the Hugging Face cache of host 'default'
  lora 'ink' (org/ink-lora), for agent paint: a download that did not finish, 1.2 GB of 3.4 GB here
Fetch them first:               wfpy models pull vega; wfpy models pull --lora ink
Or let this run download them:  wfpy run flow.py --allow-model-download
Or allow them on this machine:  download = true in [models.vega], [loras.ink] of ~/.config/wfpy/connectors.toml
Or run without this check:      wfpy run flow.py --allow-missing-models (a firing that needs one fails as before)
```

The ways are the firing's, in its order: the pull of each, the run's leave,
the grant of this machine's connectors file naming each table, and the run
without the check. The check asks for every model and LoRA the workflow's
agents name, as an import is asked for, whether or not a firing of this run
will need it: an agent no token reaches, a branch not taken, a resume whose
firings left need none (a run again at a step, or continued, is checked as
a run is). `--allow-missing-models` is the way past it. A size is said only
for a download that did not finish (a run never asks the hub). A pull is written with `--workspace` where the current folder reads
other tables than the workflow's. `--allow-missing-models`
(`run(allow_missing_models=True)`) starts the run all the same, for an agent
that may never fire; the firing that needs a missing model then fails
`not-cached` as before, in words of the same three lines. A resume is
checked too.

### The note of a model found whole

The library decides whether a model is in the cache, whole, and its process
takes seconds to start (PyTorch and diffusers imported). Where its look (a
check, a pull's end, a load) finds a model or a LoRA whole, after the checks
a pull makes, its process notes that verdict in the model's folder of the
cache, beside a download's notes and written as they are (beside and
renamed): `wfpy-ready.<hex>.json`, one for each ask (the revision and
variant asked, a LoRA's file), with the commit it resolved to, the cache the
library read, and the snapshot's files with their sizes and blobs. The next
check holds the note to the disk with the standard library alone: the ref
still names that commit (a commit asked is that commit), and every file is
there at its size and points to its blob. Where it holds, the model is ready,
and no host is started for it; where it does not (no note, another revision
or variant, a file gone or of another size, a ref moved, a note that does not
read as one), the library looks as before, in the model's own process, and
its look writes the note again or removes it. A note says no more than the
library's look: neither reads a file's bytes.

wfpy reads the note before it starts a host, in the cache the host's
environment names (the hub's own rule: `HF_HUB_CACHE`, `HF_HOME`,
`XDG_CACHE_HOME`; the note records the cache the library read, and is read
only where it is that one). A host whose interpreter is a wrapper that sets
another cache is not seen through: there the firing says what is missing,
as before this check. The host itself answers a model that has no folder in
its cache at all without a worker or a library (not cached by any reading),
after it has found its engine's packages. So a run whose models are all
noted starts no host for its check (its host starts at its first firing), a
refusal of a model never fetched costs a host's start and no import, and
only what the note cannot say pays the library's import, once, in the
process the model's load then uses. A cache this process cannot write keeps
no note, and each check is the library's.

The host the check started is the run's: its count of runs is the run's
(`REGISTRY.run_started`, taken over by the run's body), and the model's
process the check looked in is the one its first load runs in, warm. A
refused run, or one interrupted before its body began, gives the count back,
and its hosts end unless another run holds them. A Ctrl-C during the check
is a stop before anything started (`wfpy: interrupted before the run
started; nothing ran`).
