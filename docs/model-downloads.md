# A model's download, as a program reads it

This is what wfpy says of a model's download to a program (an IDE): the
fields of the host's `downloading` and `downloaded` events, which a run gives
as `agent.generation.downloading` and `agent.generation.downloaded`; the
lines of `wfpy models pull --json-lines`; and what `wfpy models list --check
--json` says of a download that did not finish. The protocol table of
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
