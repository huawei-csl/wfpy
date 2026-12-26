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
| `bytesDone` | int | `bytesCached` and the bytes this download has written |
| `percent` | float or null | `bytesDone` of `bytesTotal`, one decimal; null when `sizesUnknown` is not 0 |
| `bytesPerSecond` | float or null | the bytes written over the last 10 s (`RATE_WINDOW_S`), not the mean since the start; null in the first two seconds |
| `secondsLeft` | int or null | what is left at that speed; null when `percent` is, or the window saw less than 1 MB written (`RATE_MIN_BYTES`: a pipeline's first files are a few hundred bytes each) |
| `largestLeft` | object or null | `{"name": ..., "bytes": ...}`: the largest file not yet whole (the hub fetches eight at once, so it is one of those in flight or the next) |
| `bytesReceived` | int or null | what the hub's Xet downloader has received from the network, which can run ahead of `bytesDone` (it writes a file once it has its pieces); null for a download without Xet |

Before the hub has answered (the first event, which has `cache`), and with a
huggingface_hub that has no `dry_run`, these fields are absent: the event
then has only what it had before, `bytes` (what the model's folder holds on
disk) and `seconds`. A reader shows a figure only where its field is there
and not null; wfpy never invents a total.

`downloaded` adds `filesTotal`, `filesCached`, `bytesTotal`, `bytesCached`,
`bytesDone` and `bytesPerSecond` (the mean over the whole download) to its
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
    already), `path`, `files`, `bytes`, and for a download `seconds` and
    `bytesPerSecond`;
  - `"stopped"`: a Ctrl-C, or a SIGINT to the process (exit by SIGINT, 130 on
    Windows), with the last `filesDone`, `filesTotal`, `bytesDone`,
    `bytesTotal` seen;
  - `"failed"`: `code` (one of the host's error codes, as
    `download-failed`, `not-cached`, `unsafe-model`, or `refused` for what
    wfpy refuses before a host is asked) and `message`; exit status 1.

A process that ends without an `end` line was killed: the download did not
finish.

## A download that did not finish

Every end of a download that is not its success removes the files it was
writing (the hub's `*.incomplete`), whatever stopped it: a Ctrl-C, the
window or terminal closed, a kill of wfpy or of the host. The files it had
completed stay in the cache, and the next pull of the same model fetches only
the others; a file that was being written is fetched again from its start.

wfpy notes a download when it starts in the model's folder of the cache
(`wfpy-pull.json`, which the hub's own tools ignore and `hf cache delete`
removes with the model), and removes the note at its success.
`wfpy models list --check --json` gives, on the row of a model that is not
whole and has such a note (its `state` is `not-cached`):

```json
"unfinished": {"filesTotal": 19, "filesHave": 12, "bytesTotal": 6938040682,
               "bytesHave": 1093281123, "sizesUnknown": 0, "startedAt": "2026-12-26T10:41:07Z"}
```

`filesHave` and `bytesHave` are what the cache holds now of what the
download needed. A model whose download was never started by wfpy, or that
is whole, has no `unfinished`. To go on, run `wfpy models pull NAME` again.
