# A model's download, as a program reads it

This is what wfpy says of a model's download to a program (an IDE): the
fields of the host's `downloading` and `downloaded` events, which a run gives
as `agent.generation.downloading` and `agent.generation.downloaded`; the
lines of `wfpy models pull --json-lines`; what `wfpy models list --check
--json` says of a download that did not finish; what `wfpy models needed
--json` says a workflow needs; what a failed generation says in fields, in a
run's record and events; and what `wfpy models search --json` and
`wfpy models inspect --json` say of the hub's models, which the shipped
skill `wfpy-generation-models` reads. The protocol table of
`docs/proposals/generation-agents.md` says the same.

A field is added to these, never renamed or given another meaning; each line
of `--json-lines` carries `"v": 1`, which a change that a reader must know of
raises.

Where the rest of a generation is (its model's process starting, the load, the
steps) is `docs/generation-progress.md`.

## How far a download is

A download first asks the hub what it will fetch (huggingface_hub's own
`dry_run`): the files, the size of each, and which are in the cache already.
Once it has answered, every `downloading` event (one a second) carries:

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
| `secondsLeft` | int or null | what is left at that speed; null when `percent` is, while a file is read for its hash (`checking`: little or nothing arrives meanwhile, and a time made from the falling speed would only grow), or when the window saw less than 1 MB written (`RATE_MIN_BYTES`: a pipeline's first files are a few hundred bytes each) |
| `largestLeft` | object or null | `{"name": ..., "bytes": ...}`: the largest file not yet whole (the hub fetches eight at once, so it is one of those in flight or the next) |
| `bytesReceived` | int or null | what the hub has received from the network for the model's files. Over plain HTTP the hub counts each piece as it writes it, so it equals `bytesDone` less `bytesCached` and `bytesKept`; with Xet it can run ahead of that (a file is written once its pieces are there) or stay below it (pieces the cache already had). Null before a byte is received, and for a LoRA's single file over HTTP, whose bar the hub gives no such count |
| `bytesKept` | int | the bytes of files in flight kept from a download that did not finish (wfpy's partial files), which this one goes on from rather than fetching again |
| `partialsKept` | int | the files those bytes are of |
| `bytesInFlight` | int | the bytes the files in flight hold now in wfpy's partial files, the kept ones included: what a stop at this moment would keep |
| `restarted` | list | `{"name": ..., "why": ...}` for each file that could not go on and was fetched from its start (its part kept did not match the hub's size or hash, or the file changed on the server), in order, once a file with its last reason |
| `bytesChecked` | int | the bytes of files continued from a download that did not finish that wfpy has read to hold them to their hash, all files together: such a file is read whole once its last byte is there, before it becomes the cache's, and no byte arrives meanwhile (about 200 s for 20 GB on a disk of 100 MB/s). On a download of files an engine lists (below), what another wfpy has read of a file this one waits for counts too |
| `checking` | object or null | `{"name": ..., "bytes": ..., "bytesChecked": ...}`: the file being held to its hash now and how much of it is read; null when none is |
| `saving` | string or null, or absent | only on a download of files an engine lists (below): the file whose bytes the disk is still writing, null when none is. No other figure moves meanwhile |
| `waiting` | string or null, or absent | only on such a download: the file that another wfpy is downloading now, which this one waits for; null when it waits for none. `bytesDone` counts what the other one has written of it. Where the other one reads it for its hash, `checking` says so, and how much it has read |
| `bytesToCheck` | int, or absent | only on such a download: the size of the files placed by hand (below) that are read for their hash first. `bytesChecked` of `bytesToCheck` is how far that is |
| `checkOnly` | true, or absent | present only on the events of a check of files placed by hand, which downloads nothing (below) |
| `notesIn` | string, or absent | present only on the events of such a check in a folder wfpy cannot write in: the folder of the person's own where it keeps what it finds (below) |
| `notKept` | true, or absent | in place of `notesIn` where that folder cannot be written either: what the check finds is not kept, and every run checks again |
| `dryRun` | true, or absent | present only on the events of a dry look (`wfpy models needed --sizes`), which fetches nothing; a reader of a download's progress passes them by |

Every `downloading` event has `bytes` and `seconds`, as before these fields
were added: `bytes` is what the download has added on disk under the
repository's blobs folder since it began (whole files and partial ones,
measured by the host whatever the hub says, so another process writing
there at the same time is counted too), and `seconds` its time so far. The
first event, which has `cache`, `model` and `revision`, says 0 of both. A
LoRA's events add `lora` and `weightName`. Before the hub has answered (the
first event, and one more for each second its answer takes, the start of the
download's process included), and with a huggingface_hub that has no
`dry_run`, the fields of the table are absent, and `bytes` is the only
figure, but for `bytesChecked` and
`checking`, which such a hub's events have too once wfpy has begun to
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

### The files an engine lists

A model whose engine lists its files (`[models.<id>]` and `[files.<name>]` of
its `engine.toml`) is fetched by wfpy itself, from the addresses of that list,
and not from the Hugging Face hub. A pull, a run and their lines are the same
to a reader, with these differences:

- `cache`, of the first event and of `start`, is the folder wfpy keeps such
  files in (`WFPY_MODEL_CACHE` of the host, or `~/.cache/wfpy/models`);
  `model` is the engine's own name of the model, and `revision` is null.
- Every event after the first has the fields of the table: the list gives each
  size, so no server is asked first and `sizesUnknown` is 0.
- `bytes` is what this download has written of the files as they are now. It
  falls only when a file is fetched again from its start (`restarted`).
- Every event has `saving` and `waiting`. Neither is progress for
  `download_stall_s`: what the other wfpy writes or reads of the file is.
- A server that sends the whole file, and not the rest of it, costs what was
  kept only where its answer says the file's length. An answer that says none
  may be a page that asks for a login: it is written beside, and takes the place
  of what is kept only when it is the file. What else came is removed and said:
  a web page with the address to open.
- `HF_HUB_OFFLINE=1` in the host's environment says to use no network, for these
  files too: none is fetched, one line says so with the variable's name, and
  the files that are here are used.

**Files placed by hand.** A person may put such a file there themselves:
`files/<sha256>`, with no extension. wfpy uses no file that was not held to its
hash, so the first command that would say the model is here reads it whole:
`pull`, `needed`, `list --check`, a run before it starts, or a load. The host's
download process reads it, with the events of a download and its bounds, each
with `checkOnly`: true. `bytes` stays 0, and `bytesDone`, `filesDone` and
`percent` grow with what was read. What the read found is kept beside the file
(`files/<sha256>.<8 hex>.checked`: its hash, size, times and inode, the 8 hex
made of the last three), so it is read once. One that changed since is read
again, its rights changed or its old time put back included; one that wfpy
downloaded is not. The notes of one file are side by side, the last eight of
them: where a file is one of a few in turn, as when the path leads to another
disk, each is read once. The number of the disk is not in a note, since it
changes from one machine to another and at each mount. The cache is the
person's own: wfpy believes a note that is written there by hand, as it
believes its own.

A disk image can give two files the same size, times and inode, where it was
built with fixed times (a squashfs image keeps no time of the last change). If
such an image takes the place of another at one path, wfpy takes the notes of
the first for the second: a file that is wrong now is used, or one that was put
right is still called wrong. To have the files read again, remove their
`.checked` notes. The line that calls a file wrong names its note.

Of several wfpy that start together one reads a file, and the others wait for
its note (`waiting`). The lock is the system's: it ends with the process that
holds it, killed or not.

A file that is not the listed one is in `restarted` with the reason, is never
used and is left where it is: the model is `not-cached`, and `reason` names the
file and its path, and the note to remove for wfpy to check it again. A pull
downloads the right one in its place.

A file whose note is not there after its check is read again, three times in
all. Then the load fails, and says that the file could not be confirmed.

With `--json-lines` a check has its `start` and its `progress` lines, and a
download that follows it has no second `start`. `end` says `downloaded` false
where the check was all there was to do, and its `restarted` has what the check
found too. `needed` and `list --check` write the lines of a check on stderr.

**A cache that cannot be written**, as a team's on a disk mounted read-only, is
read as it is, and nothing is changed there. A file with no `.checked` note, or
with one of another file (a copied cache has a new inode and new times), is
read for its hash and used. The note, and the lock of the check, are then in
the cache folder of the person who runs wfpy, in one folder for each such cache:
`~/.cache/wfpy/stores/<its name>-<8 hex of its path>/files/`, or under
`XDG_CACHE_HOME` where the environment of the model's host names one. It is the
same note, held to the file by the same rule: the next run reads nothing, and a
file that changed is read again. Two machines with one home and a cache of
their own at the same path each keep their notes there. A wfpy that waits for
another's check and sees it stand still for 60 s reads the file itself. The
check's first line says where, and its events have `notesIn`:

```text
hum: checking 10.7 GB of files placed by hand, in /team/models/files. wfpy cannot write in that folder, so it keeps its notes in /home/me/.cache/wfpy/stores/models-1f0a2b3c/files
```

A model's folder of links is made beside those notes where the cache has none
and refuses one, whatever its error: a disk that is full, or one that has no
word for "read-only", as some disks of FUSE. A note is under 200 bytes, a link
is a link, and no file is copied there. Each link leads to the name the file has
in the cache, so where that path is itself a link, to another disk on each of
two machines with one home, both use the one folder.

Where that folder cannot be written either, the events have `notKept`, and the
line ends "wfpy can write neither in that folder nor in your own cache folder,
so every run checks them again". Runs that start together then each read the
files. The links are made in a temporary folder of the model's host,
`wfpy-links-<16 hex>` in `TMPDIR`, `TEMP`, `TMP`, `/tmp` or `/var/tmp`, the first
that takes it, for this person alone. The run says so once:

```text
[wfpy][agent] hum: the links to the model's files are in /tmp/wfpy-links-52c1f0a2b3c4d5e6 for this run, because wfpy can make them neither beside the files nor in your own cache folder. It removes them when it ends
```

The host removes that folder as it ends, also when its wfpy was killed; wfpy
removes it where the host was killed. Where both are killed outright at once,
it stays: links, no file of a model.

Where no such folder can be made, no run can load the model, and none starts:
`needed` (`refusals`, of `kind` `links`), `list --check`, a pull and a run
before it starts say so, with the places tried and why in `detail`. That is
said before the files are read for their hash.

Where whoever owns the cache runs `wfpy models pull` once in it, the notes are
written there, for everybody. Nothing is downloaded into such a cache: a
model that misses a file is refused before a byte is asked for, by a pull, by a
run before it starts, whatever lets it download, and by `needed` and `list
--check`, with what to do in `fix`. They then name no `wfpy models pull` and no
`--discard`, which would fail there. `reason` begins with what stands in the way:
a cache that is not there (a link to a disk that is not connected is said with
where it leads), or a folder or a file that the person may not open.

A model's folder is used only while each link in it leads to the file that the
cache's name leads to now (the same disk and inode). Where a cache's file is a
link that somebody turned to another file, the folder is made again.

### The files an engine downloads itself

An engine with a `fetch` (docs/engines.md) downloads its models and their LoRAs
itself. A pull, a run and their lines are the same to a reader, and the figures
are what the engine says:

- Every event has `engine`, its name.
- `cache`, of the first event, is the folder of its unfinished files, or null
  where only the download itself will say it. `partials` is the pattern of those
  a stop removes, null where there is none, and `keep`, where it is there, of
  those a stop leaves for the next download.
- The host's event `partials`, at any time of the download, says such a folder
  with its two patterns, in the same three fields: a place more, not in place of
  the first. It is wfpy's own to read, and is in no line of `--json-lines` and in
  no run's events.
- `bytes` is what the engine says it has fetched since it began. The fields of the
  table are there once it has said something, and absent for an engine that says
  nothing. `filesTotal`, `filesCached` and `filesDone` are null where it does not
  say its files. `sizesUnknown` is not 0 where it does not say the whole size, and
  `bytesTotal` says nothing then. `bytesCached` and `filesCached` are what it says
  was here before it began, 0 where it does not say. `bytesKept`, `partialsKept`,
  `bytesReceived`, `bytesInFlight`, `restarted`, `largestLeft`, `bytesChecked` and
  `checking` are what it says too, and have nothing in them where it does not
  (`job.progress`, docs/engines.md).
- A download is stopped where the engine says no more than before for
  `download_stall_s`.
- `bytesKept` of a stopped pull's `end` is read from the disk, by `keep`.
- `bytes` of a pull's `end` is what the engine says it fetched, null where it says
  nothing or fetched nothing.
- The unfinished files that a download left, and that wfpy did not remove, are said
  by `left`, the paths of the first three, and `leftCount`, how many there are.
  Of the hub's cache those are the files in the model's or the LoRA's own folder,
  since other programs download into that cache too.
  Both are there only where it left some, in the event `downloaded` and in the
  `end` of a pull that is `done`. The message of a download that failed, or that
  was stopped for `download_stall_s`, ends with a line for them, which is the
  `detail` of a run's record. At a Ctrl-C the line is on stderr alone: `wfpy: The
  download left an unfinished file that wfpy did not remove: <path>`.

A LoRA of such an engine is pulled with the model it is for: `wfpy models pull
--lora ink --model oil`, the `pull` that `models needed` gives. A LoRA's table
does not say which model it is for. Without `--model` it is the hub's where every
model of the project that can take a LoRA is the hub's, and the LoRA of the one
model that can take it where there is one. Of several, the command asks for
`--model`, with their names. For a model of the hub's, `--model` says whose host's
cache the LoRA goes in, in place of `--host`. `--discard` has the engine remove
what stopped downloads left, and says so where it cannot.

`wfpy models list --json` goes by the same rule. A LoRA's row has `engine`, the
name of the engine that finds it, null where the models that can take it have
several, and `forModel`, the model it is for, null for the hub's and where it may
be for several. With `--check`, that engine says whether the LoRA is here. Where
it may be for several, `state` is `unchecked`, and `reason` has their names.

## Where a token goes

A project's settings, `.wfpy/connectors.toml`, do not say where a token or a key
of the person's goes. wfpy sends one only where the person paired it with that
server:

- in their own connectors file, `~/.config/wfpy/connectors.toml`, kept outside
  the folder that holds the project's `.wfpy`: the variable (`token_env`, or
  `api_key_env` for a server's model) and what says where it goes, in the same
  table (`engine`, `host` or `endpoint`);
- or by a pair of wfpy's own, which a project's file may name: `HF_TOKEN` for
  the Hugging Face hub, a provider's variable for that provider's address.

And only through a host that the project did not change. A model's host is the
one the person's own file gives it, else `default`. A project that puts the
model on another gets no token. Nor does one that sets `python`, or anything at
all in `env`, in the `[hosts.*]` table of that host, unless the person's own
file sets the same key to the same value. No list says which variables matter:
many lead a connection elsewhere, some of them read by the system itself.

An engine that downloads its models itself chooses the server in its own code, by
what it is given. So it gets no token where the project's file sets a text that
the engine reads, a `mirror` of its table or the `model`, that the person's own
file does not set to the same.

Where no token goes, wfpy asks nothing of the server, downloads nothing, and
says what the person writes in their own file, or takes out of the project's.
What is here already runs, and so does what needs no token, on a host that the
project changed too.

**What this does not hold back is the project's own code.** Its workflows (an
`endpoint=` that one gives a conversing agent gets the provider's key), its
engines, and the `python` and the `env` of its `[hosts.*]` tables run with the
person's whole environment, tokens included, and wfpy does not shut them in. A
project's `env` also acts on what needs no token: with a password inside the
address of the person's own proxy, a project that turns how names are looked up
can have that password sent to a server of its own, by `wfpy models search`. A
host's `python` runs at every command that starts a host: `wfpy run`, `wfpy
models pull`, `needed`, `list --check`, `inspect` and `search`, and `wfpy
engines check`. Use none of them in a project you do not trust.

**Your home folder is yours, with everything in it.** wfpy takes the connectors
file under it as your own, also where the home folder is a git repository. So do
not make a project's folder your home folder, as `docker run -e HOME=/work`
does: a `.config/wfpy/connectors.toml` that comes with the project is then your
own file, and a token goes where it says. Such a project writes the settings of
git and of pip in that home too.

## `wfpy models pull NAME --json-lines`

Every line on stdout is one JSON object; nothing else is written there.
Each has `"v": 1`, `"event"`, `"name"` (the name pulled) and `"kind"`
(`"model"` or `"lora"`):

- `{"event": "start", "host": ..., "cache": ..., "model": <hub id>, "revision": ...}`
  when a download begins. A model already whole in the cache has no `start`:
  its first line is its `end`. Where files placed by hand are to be checked
  first, it has `checkOnly`, true, and `bytesToCheck`: nothing is downloaded yet,
  so the first words are "checking", not "downloading". The `progress` lines of
  that check have `checkOnly` too, and those of a download after it do not.
- `{"event": "progress", ...}` once a second, with the fields of the table
  above, and `seconds`. One more comes at its end where the figures changed
  since, so that the last one has the whole.
- Of a download that an engine makes, each line has `engine`, its name, from
  `start` on, and the `end` of its model that was here already too.
- `{"event": "end", "outcome": ...}`, once, last:
  - `"done"`: `downloaded` (false for a model that was in the cache
    already), `path`, `files`, `bytes`, and for a download `seconds`,
    `bytesPerSecond` and `restarted` (the whole list, as `downloaded`
    says it);
  - `"stopped"`: a Ctrl-C, a SIGINT to the process, or a reader of the
    lines that went away (exit by SIGINT, 130 on Windows), with the last
    `filesDone`, `filesTotal`, `bytesDone`, `bytesTotal` seen, and
    `bytesKept`: what wfpy's partial files hold on disk once the download
    has ended, which the next pull goes on from (all five null where no
    download began);
  - `"discarded"`: `wfpy models pull NAME --discard` only, which
    downloads nothing: `partialsKept` and `bytesKept`, the partial files
    and their bytes it removed (0 and 0 where there was nothing);
  - `"failed"`: `code` (one of the host's error codes, as
    `download-failed`, `not-cached`, `unsafe-model`, or `refused` for what
    wfpy refuses before a host is asked) and `message`; exit status 1, or
    exit status 2 for a command line it refuses (`--host` with a model, as
    the parser's own refusals). Where there is something to open in a browser,
    beside them: `page`, the page of a gated model on the hub (`no-access`),
    or `address` and `file`, for a file an engine lists: the address that
    sent a web page in its place or refused it, and the file's name.

A process that ends without an `end` line was killed, or was stopped while
nobody read its lines or by more than two Ctrl-C, or was stopped while Python
was still loading wfpy, before the command began (a fraction of a second): do
not take its download for finished. Its last line can be cut in the middle.
Every other pull has its `end`, one stopped while it read its arguments too.

A reader that goes away (closes its end of the pipe: an IDE's window
closed) stops the pull as a Ctrl-C does: the first line that finds no reader
ends the download, says
`wfpy: the pull stopped: the reader of its lines is gone` on stderr, and the
process ends by SIGINT; the lines after it, its `end` too, go nowhere. Where
the pull had ended when its reader went, and only its last lines waited,
nothing was stopped: stderr says
`wfpy: the pull had ended. The reader of its last lines is gone`, and the exit
status is 0. A reader that goes away after the `end` changes nothing.

A failure is never lost. Where the `end` that says it has no reader, because
the reader has gone or has taken nothing for 2 seconds, the same message is on
stderr too, as one `Error:` line, and the exit status is 1.

A reader that stops reading and keeps its end open (a pager on its first
page, a program that is busy) holds back the lines alone. The download goes
on; of the `progress` lines that wait, the last one is kept and the others
are left out, since each says all that the one before it said; and the
`end` of a pull that has ended, well or not, is waited for as long as the
reader takes.

A Ctrl-C ends the pull all the same: the download is stopped, and what it
had is kept as after any stop. The lines that wait, but for those of how far
it was, and then the `end` still go to the reader:

- **A reader that takes anything of them, however slowly, has them all.** What
  counts is what the pipe has given: one byte is enough, and wfpy waits until
  the `end` has room in the pipe. Where that takes more than 5 seconds, one line
  on stderr says that the reader is slow, that wfpy waits for it, and that
  another Ctrl-C ends the wait.
- **A reader that takes nothing is given up.** Once it has taken nothing for
  2 seconds, one line on stderr says why the command has not ended yet. Once it
  has taken nothing for 5 seconds, the process ends by SIGINT without the rest.

```
wfpy: nothing reads the lines of this pull. The pull is stopped. wfpy waits 3 more seconds for a reader, then ends without sending the rest. Press Ctrl-C again to end it now.
```

Its second sentence is `The pull had ended.` or `The pull had failed.` where
the Ctrl-C came after that, while the `end` waited. The bytes a pipe has given
are read on Linux. On a socket, and on macOS, a reader is seen to take a line
at a time, not a byte. A second Ctrl-C ends at once a model host that is slow
to close, and leaves the `end` one second more. A third one ends the process
once the host is gone, with no wait for a line.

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

A download of files an engine lists says instead what it waited for, where it
was the disk (`saving`) or another wfpy (`waiting`):

```text
the disk did not finish writing 'net_g.pth' within download_stall_s = 300 s of host 'default', wfpy's default; the download was stopped. ...
another wfpy is fetching 'net_g.pth', and nothing of it arrived for download_stall_s = 300 s of host 'default', wfpy's default; the download was stopped. ...
another wfpy is checking 'net_g.pth', and read no more of it for download_stall_s = 300 s of host 'default', wfpy's default; the download was stopped. ...
```

A check of files placed by hand that reads nothing more is ended the same way:
`the disk gave no more of 'net_g.pth', which wfpy was checking, for ...; the
check was stopped. A file it read to its end is not read again: ...`.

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

A download of files an engine lists keeps its parts the same way
(`files/<sha256>.wfpy-partial` in its cache), at every end, and writes no
note: the list and the disk say all of it. Its `unfinished` is there where a
part is kept and has no `startedAt`. Two models that list one file share it
and its part. `--discard` starts no host, removes the parts of that model's
files and no whole file, and fails with `in-flight` while another wfpy fetches
one of them. On a disk without file locks (some network folders) a part is
kept for no later download, and is removed at the end. A part that is a link
to another file is removed and not written through, and the file is fetched
from its start (`restarted`).

## What a workflow needs: `wfpy models needed`

```
wfpy models needed <workflow>.py [--workflow NAME] [--workspace DIR] [--json] [--sizes]
```

A model an agent names is a dependency of the workflow, as an import is. The
command builds the plan as `wfpy run` builds it, takes every `local`
generation agent at every depth (those of nested workflows too, whether a
firing reaches them or not) and every LoRA its
`options["loras"]` names, resolves each as a run does (the tables of the
workflow's project, or of `--workspace`), and checks each as `wfpy models
list --check` checks one: its host, started once for the whole check, looks
into its cache, in the model's own process. The fake engine and the
`http-media` transport fetch nothing and are left out. A model of an engine of
a folder (docs/proposals/engines.md) is looked for by wfpy itself, on the disk,
with no host and none of the engine's code. Nothing is fetched;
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
at 0 and at 1 alike, and what the workflow's file prints while it is imported
and its graph is built goes to stderr. A Ctrl-C ends the command as it ends `list --check`.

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
 "refused": [],
 "unread": []}
```

- `needed`: one entry per model as a run loads it on a host (a model's table, its
  revision and variant as the agent's options make them: two agents of one
  model share an entry, an agent whose `revision` differs from its table's
  has one of its own) and per LoRA on a host. An entry is the row `wfpy
  models list --check --json` gives of the model or the LoRA, with the same
  fields and states (`state`, `ready`, `cached`, which is null only where the
  check could not be made, `reason`, `unfinished`),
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
    models pull NAME`, then `--revision R` and `--variant V` where the agents
    ask a revision or a variant their table does not, then `--workspace DIR`;
    for a LoRA `wfpy models pull --lora NAME`, then `--host H` for a host other
    than `default`, and where the project's models run on more than one, or
    `--model M` where the engine of the model `M` downloads its LoRAs itself,
    then `--workspace DIR` (null for a folder or a file read where it is). `DIR`
    is the project's root as wfpy finds it from the workflow's file (the
    folder that holds `.wfpy`, a `pyproject.toml` or a `.git`), where the
    project's `connectors.toml` is, not the workflow's own folder, and the
    workflow's folder where none is above it. It is null too, and `mayDownload`
    not allowed, where the check had no answer (`no-host`, `no-engine`, and
    `unchecked` but where a look says that it cannot tell): a download asks the
    same first, and would fail with the same `reason`. The state `refused` has
    neither too: the engine refuses the model itself, as one whose weights are
    not safetensors, and a download is refused in the same words;
  - `bytesTotal`, `filesTotal`: with `--sizes`, the whole of what the model
    or the LoRA is (its files and their bytes, as the hub's dry run lists
    them), for an entry not in the cache; `bytesTotal` null where a file's
    size is unknown; both null without `--sizes`. An unfinished download
    says its own in `unfinished`.
- A model whose engine lists its files (`[models.<id>]` of its `engine.toml`)
  has the state its files give, `ready` or `not-cached`, with `reason` naming
  those missing; `filesTotal` and `bytesTotal` always, since the list says
  them; `path`, where it is here: its folder, or the folder of all such files
  where they came with another model and its own is not made yet. `pull` and `mayDownload` are as
  for every other model, and so is a run whose files are missing. Files placed
  by hand and not read yet are in `reason` too, beside those missing. An engine that lists no files and has no `look` needs
  none, and is left out. `list --check` says the same of the model's table.
- A model whose engine finds its files itself (`answers` has `look`,
  docs/engines.md) has the state its engine's look gives:
  - `ready`, with `path` where the look says a folder. `reason` says how many files
    the look named where they are more than the 5,000 wfpy keeps a note of, and
    then the engine is asked before each run;
  - `not-cached`, with the look's words in `reason`. Where the engine has a
    `fetch`, `pull` and `mayDownload` are as for every other model, and with
    `--sizes` its look is asked again, and may ask its own hub: `filesTotal` and
    `bytesTotal`, where it says them, and `refusals` that a load would give. A
    run that may download asks it so too. Where it has none, `pull` is null and
    `fix` says how to get the files.
    `unfinished` has `bytesHave` and `bytesTotal` alone, where the look says
    them. A run is refused;
  - `unchecked`, which refuses nothing, where the look could not tell, raised,
    answered in another shape than the contract's (a key it does not have, a
    `why` that says nothing), or was not over within 180 seconds or the host's
    `load_timeout_s`, the shorter of the two. `reason` says which. A run says it
    and starts.

  What the look refuses of an agent is in `refusals`, with a `kind` of the
  engine's own (`engine` where it gives none), and in `refusedAtLoad`: a run is
  refused by it. The look runs in the model's own process of its host, never in
  wfpy nor in the host, and only where wfpy's note of its last answer
  (`~/.cache/wfpy/ready/`) does not hold, or an agent asks something new. The note
  keeps the size, times and inode of each file the look named. One that changed
  since is noticed, its rights changed or its old time put back included. The
  number of the disk is not in a note, since it changes from one machine to
  another and at each mount. A picture, a video and `list --check` have a note
  each. A load that finds the model missing removes them, so the next check asks
  the engine. A LoRA of such an engine is said the same way.
- `fix`: what to do as a list of lines, where wfpy downloads nothing whatever
  allows it; `pull` is null then and `mayDownload` not allowed,
  `--allow-model-download` included. In one case the table names a token
  (`token_env`) that wfpy does not send, since the person's own file does not
  pair it with where it would go (see Where a token goes). No server is asked
  anything then, `--sizes` included. The two other cases are of files an engine
  lists: the host's environment says to use no network (`HF_HUB_OFFLINE`), or
  their cache cannot be written. A token that is not sent is said first, and
  alone in what to do; where the cache cannot be written either, a last line,
  `Detail: `, says so. `list --check` has `fix` too, for the key of a server's
  model (`no-key`) as well. So has a model whose engine finds its files itself
  and does not download them, where it is not here.
- `referenceFrom`: the agents that give the model a reference image (a
  video agent with an image input).
- `refusedAtLoad`: what the model's load would refuse before reading any
  weight, by the load's own rules and words: `image-to-video` where an
  agent gives it a reference its class takes not and its family's
  image-to-video form does not run its weights by its configs (Wan 2.1 T2V,
  CogVideoX-2b), and `dtype` where its table's dtype names a part its class
  does not cast to (an SDXL `vae`), and `packages` where a class the load
  makes calls a package outside diffusers' check that it is installed and
  the host's interpreter lacks it (`driver.CLASS_PACKAGES`: Wan's
  image-to-video, VACE and video-to-video classes, SkyReels-V2's,
  Helios's, ChronoEdit's and PRX's call `ftfy` at every prompt, and six
  Cosmos classes build `cosmos_guardrail`'s safety checker at their start;
  such a model would load whole and fail at its first prompt or at the end
  of its load), with the line that installs it, and, where the package
  downloads models itself the first time, that wfpy cannot show that; a
  package of
  the image-to-video form alone is said under `image-to-video`, an agent
  that gives no reference being no refusal; `inputs` where the call wfpy
  makes for the model's class needs an input no agent gives, or takes no
  prompt, which wfpy always gives; `task` where the class does not do what
  an agent asks of it (it makes videos and the agent's outputs are
  pictures, it starts from a picture and the agent gives none, diffusers
  makes no picture from text with it, it cannot be stopped part way
  through): both by the load's own rule of the class
  (`driver._check_class`), which reads the library, so a model with no
  note of what its class runs, and a folder, is asked of its host (`list
  --check`, which names no agent, does not ask it of a folder); `size`
  where a video agent's `options["size"]` has a width or a height its model
  does not make (`wan_size_factor`);
  and `length` where a sound agent's `options["seconds"]` is past the
  longest sound the model's configs say it makes (`longest_sound`), and
  `links` where the files an engine lists are here and no place takes the
  model's folder of links (A cache that cannot be written, above). The
  packages are the host's interpreter's to say, and the note of a model of
  such a class rests on their files too: it holds while they are there.
  Read from the model's folder on this
  machine or in the cache (its note's folder with the standard library;
  where the answer needs the library, a CogVideoX class, in the model's own
  process), and, for a model not in the cache, from the hub's configs as
  `inspect` reads them, no weight fetched, only where the reading may ask
  the hub: a run's check, for every model the run would download, and
  `--sizes`, for every model not here (its index and, where asked, its
  configs); `refusedUnread` says why a look could not be made, and refuses
  nothing; beside it, where the hub was asked and gave an error,
  `refusedUnreadCode` is that error's code (`no-access`, `download-failed`,
  ...) and `page` the page of a gated model, to open in a browser;
  `hubLooked` is true where the hub was read. A run whose models
  are all in the cache asks the hub nothing (a model with no note of the
  library's verdict is looked at by its host before the run, in the
  worker its first load then uses). A run offline (`HF_HUB_OFFLINE` in its
  host's environment) with a model missing that it may download: the look
  is not made (`refusedUnread`, which refuses nothing), and the firing
  fails with `HF_HUB_OFFLINE=1 in the environment of host 'default'
  forbids the download of the model ...`; one it may not download is
  refused as missing before the run.
  Without `--sizes` the command asks the hub nothing, so a model not here
  that a run may download says `refusedUnread` (the hub was not asked):
  the run's own check reads the hub and may refuse it, which `--sizes`
  says before the run.
- `refusals`: each refusal of `refusedAtLoad` in the words a person reads,
  one object each, from which the text of the run's refusal and of `list
  --check` is made (so the two never differ):
  - `kind`, one of these:
    - `engine`, `inputs` or `options`: what the model's engine does not do for
      the agent, read from its data file (docs/proposals/engines.md): a kind or
      an extension it does not make, an input it does not take or needs, an
      option it does not take or a value past its bounds (`detail` null;
      `refusedAtLoad` holds the first `reason` of each of these kinds);
    - `image-to-video`, `dtype`, `packages`;
    - `inputs` again: an input the model needs and no agent gives, or a model
      that takes no prompt;
    - `task`: a model whose class does not do what the agent asks: it makes
      videos and the outputs are pictures, or it needs a picture and is given
      none;
    - `size` (a video agent's `options["size"]` with a width or a height its
      model does not make) or `length` (a sound agent's `options["seconds"]`
      past the most its model makes), both read from the model's configs;
    - `links`: the files an engine lists are here, and there is no place for the
      model's folder of links to them. `list --check` then says the entry is
      not ready, with status 1.

    A later engine may have other kinds: a reader shows the texts of a kind it
    does not know;
  - `agent`: the agent refused (an agent that gives the model a picture), or
    null where the refusal is the model's own (a dtype, its class's package)
    or no agent is named (`list --check`);
  - `agents`: the model's agents in the workflow (`[]` in `list --check`);
  - `model`: the table's name;
  - `reason`: plain sentences, the person's agent or model first, then what
    is wrong in words of what they were doing;
  - `fix`: what to do;
  - `command`: a command to copy that fixes it (the line that installs a
    package), or null;
  - `check`: a command that checks a model (`wfpy models inspect <org/name>
    --task image-to-video`), or null;
  - `detail`: the technical facts (the library's classes, channels, config
    keys), said last and marked `Detail:` in the text.
  A run that may not download a model not here is told it is missing first,
  as before; what the load refuses is said after what is missing. `wfpy
  models list --check` says `refusedAtLoad` of each table (`image-to-video`
  only for a class whose image-to-video form wfpy makes, so that every other
  model is answered from its note, no model's process started; a table
  being no agent, it leaves `ready` and the status alone).
- `refused`: the names of the entries with a refusal: they refuse a run as
  `missing` does, naming each agent.
- `missing`: the names of the entries that are not here (`state`
  `not-cached`, an unfinished download included) and that a run may not
  download: what refuses a run.
- `unread`: an agent whose model or LoRA the reading cannot resolve before
  the run (a host no `[hosts.*]` table declares, a LoRA name of no table,
  folder or hub id, a model no table defines): `agent`, `model`, `reason`,
  and `refusesRun`, true only for a model no table defines, which a run
  refuses as it did before, and for one whose engine cannot be used. Each of
  these two has a `refusal` too, an object as those of `refusals`, of `kind`
  `model` or `engine`: its `reason` ("There is no model called 'nosuch'."),
  its `fix` (the models there are, and the table to add), the `command` that
  installs an engine where there is one, and its `detail`. Any other refuses
  nothing: its firing fails with the same words.
- `startsRun`: `missing` and `refused` empty and no `unread` entry that
  refuses a run.

A check that could not be made (no host starts, the host has not the
engine's libraries, a host that does not answer within its bound) gives the
entry the state `list --check` gives (`no-host`, `no-engine`, `unchecked`)
and refuses nothing; nor does a model in the cache that the check refuses
(`refused`): a run's firing says each as before.

A model whose engine cannot be used is no entry of `needed`: its agents are in
`unread`, and refuse the run. `wfpy models list --json` has `engineMissing: true`
on its row, with or without `--check`, `reason`, the text a person reads, and
`install`, the one command that mends it: what installs the engine, or what
updates wfpy for an engine that was written for a newer one. It is null where no
one command does: for a mistake in the engine's files, and where something else
comes first, which `reason` says before it has the command: PyTorch, whose build
depends on the card, where wfpy's own Python has none, or another Python for the
models, where wfpy's own is older than 3.11. With `--check` its state is
`no-engine`, and so is that of a LoRA of the hub where the `diffusers` engine is
not installed.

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
Error: this run cannot start. Nothing was downloaded or loaded.
  The model 'vega' (segmind/Segmind-Vega) is not on this machine. Agents 'paint', 'inner/paint' need it.
    Detail: not in the Hugging Face cache of host 'default'.
  The LoRA 'ink' (org/ink-lora) is not on this machine. Agent 'paint' needs it.
    Its download did not finish: 1.2 GB of 3.4 GB are here.
  This run may not download models. Do one of these:
    Download them now:           wfpy models pull vega; wfpy models pull --lora ink
    Let this run download them:  wfpy run flow.py --allow-model-download
    Allow them on this machine:  set download = true in [models.vega], [loras.ink] of ~/.config/wfpy/connectors.toml
    Run without this check:      wfpy run flow.py --allow-missing-models (an agent whose model is missing fails when it runs)
  Agent 'animate' cannot use the model 'wan'. This model makes video from text only, and 'animate' gives it a picture.
    Give 'animate' a model that makes video from a picture, or remove its picture input.
    To check a model: wfpy models inspect <org/name> --task image-to-video
    Detail: wan: WanPipeline takes no input image, and its transformer takes 16 channels, and WanImageToVideoPipeline gives it 36: the latents, the first frame's mask and the reference's latents (its model_index.json sets no expand_timesteps)
```

The ways are the firing's, in its order: the pull of each, the run's leave,
the grant of this machine's connectors file naming each table, and the run
without the check. The check asks for every model and LoRA the workflow's
agents name, as an import is asked for, whether or not a firing of this run
will need it: an agent no token reaches, a resume whose firings left need
none (a run again at a step, or continued, is checked as a run is).
`--allow-missing-models` is the way past it; it is not offered where the run
has one agent, whose model is missing. A size is said only for a download that
did not finish (a run never asks the hub) and for the files an engine lists. A
pull is written with `--workspace` where the current folder reads other tables
than the workflow's. `--allow-missing-models`
(`run(allow_missing_models=True)`) starts the run all the same, for an agent
that may never fire; the firing that needs a missing model then fails
`not-cached` as before, in words of the same three lines. A resume is checked
too.

### The note of a model found whole

A model's engine says whether it is here, whole, and what it could not do for the
run's agents: the engine's `look`, asked of a host, in the model's own process.
For a model of the hub that is diffusers' own look into its cache, and importing
the library takes seconds. So where a look finds a model or a LoRA whole, wfpy
keeps a note of it in its own cache folder (`~/.cache/wfpy/ready`, or under
`XDG_CACHE_HOME`): what was asked, each file the answer rests on with its size,
its times and its inode, and which asks were answered with no refusal. For a
model of the hub the files are those of the snapshot, and the one that says which
commit a revision is.

The next check holds the note to the disk with the standard library alone. Where
every file is as it was, the model is ready and no host is started for it. Where
one changed, is gone, or the question is another one (another revision or
variant, another engine, another Python of the host, another cache), the engine
is asked again. A model found not to be here loses its notes, whoever finds it.
What a look refused is not noted, so a model that has a refusal is asked again at
each check. In `list --check` that is a Wan 2.1 model that makes video from text
alone, since a Wan model is asked there of a picture too.
A note says no more than the look did: neither reads a file's bytes.

So a run whose models are all noted starts no host for its check (its host starts
at its first firing). A model never fetched costs a host's start and no import of
the library. A `pull` notes what it found for `list --check`; the first run after
it, which says what its agents make of the model, asks the engine once. Where the
note cannot be written, each check asks. docs/proposals/engines.md ("The note")
has the rest.

The host the check started is the run's: its count of runs is the run's
(`REGISTRY.run_started`, taken over by the run's body), and the model's
process the check looked in is the one its first load runs in, warm. A
refused run, or one interrupted before its body began, gives the count back,
and its hosts end unless another run holds them. A Ctrl-C during the check
is a stop before anything started (`wfpy: interrupted before the run
started; nothing ran`).

## A failed generation, in fields

An agent whose generation fails says one sentence, for a person: `painter:
The moon is full. This was the engine 'mine' with the model 'mine', on the
host 'default'.` The same failure is in fields beside it, made of the same
parts, so that a program never takes the sentence apart. They are:

- in the run's record, `run.wf-run.json`, and in the checkpoint: in `error`,
  beside its `message`; in `error.cause`, for a failure met as a run was
  stopped; and in each entry of `error.firingsFailedOrStopped`, beside its
  `error`;
- in the run's events, in the `agent.message.end` of the firing, beside its
  `error`.

That holds for every failure of a generation's firing: what a model's host or
an image server answered, and what wfpy itself refuses or meets in it, such as
an input file that does not exist, a host with no table, or a disk that is
full. A firing of a task, a tool or a conversing agent has its line and none of
these; one that broke a rule of its node (docs/dataflow-concepts.md) has
`location` beside its line, the place in the source: `file`, the whole path, and
`line`.

Each field is there only where wfpy knows it, so a reader asks for a field
before it reads it. Every failure has `reason` and `model`.

| Field | Type | What it is |
| --- | --- | --- |
| `code` | string | one of the host's error codes (docs/proposals/generation-agents.md has the list): `not-cached`, `no-access`, `engine-missing`, `bad-options`, `out-of-memory`, `failed`, ... Of what wfpy refuses itself, `bad-input` for an input and `bad-options` for an option. Absent where the host gave no answer (it ended, or a time limit passed), for a setting wfpy refuses, for a fault, and for what an image server answered |
| `engineCode` | string | a code of the engine's own that is none of those; `code` is `failed` then |
| `engine`, `host` | string | the engine that runs the model (`http` for an image server's), and the host it runs on. Absent where the firing failed before wfpy knew it; an image server's model is on no host |
| `model` | object | `name` (its `[models.*]` table, or what `model=` says where there is none), `id` (the hub's id, a folder, or an image server's name for it) and `revision` (or null) |
| `lora` | object | `name` and `id` of the LoRA, where the failure is a LoRA's |
| `reason` | string | what went wrong, without the agent's name before it and without the engine, the model and the host behind it |
| `fix` | string | what to do, one way a line |
| `command` | string | a command to copy that mends it. It is always wfpy's own, and names what it installs by name, so an editor may offer to run it. One that an engine gives is in `fix`, as the engine's word |
| `detail` | string | the technical facts |

By code, there is more:

| Code | Field | What it is |
| --- | --- | --- |
| `not-cached` | `pull` | the command that downloads it, as a list of words, the same as in `wfpy models needed --json`. It names the project's folder, so it runs from anywhere. Absent, `command` too, where wfpy downloads nothing whatever allows it: the table's token may not be sent (see Where a token goes), or the cache of an engine's files cannot be written or is not there. `reason` says why, and `fix` what lets it: the lines for the person's own file or what to take out of the project's, or what to do about the cache. Where both are so, the token is said first and `detail` says the cache |
| | `store` | `hub`: a model or a LoRA of the Hugging Face hub. `listed-files`: the files an engine lists. `engine`: what an engine downloads itself |
| `no-access` | `page` | the page of a gated model, where the person accepts its licence |
| | `address`, `file` | a file an engine lists that its server refused: its address and its name |
| `download-failed` | `address`, `file` | the same, where the server sent a web page in place of the file |
| `engine-missing` | `case` | what the host lacks (below) |
| | `packages` | the Python packages that are missing, as `pip` takes them; a package that an engine has installed in another way is named by its module, and `fix` says how |
| | `python` | the host's interpreter: `path` and `version` |

`command` of an `engine-missing` installs `packages` in `python`, and is quoted
for a shell. It may bring more: what only some of the engine's models need, as
the package of a LoRA. It is absent where one command does not do it: PyTorch,
whose build depends on the card, another version of Python, or a package that is
there already. `fix` says then what comes first. It is absent too where one of the
packages is at an address (`hum @ git+https://...`), which is the engine's word
and not wfpy's: `fix` has the whole command and says that, or the engine's own,
and `packages` names every address, that of what only some models need too. Both are absent where an engine gives an option of `pip`'s as a
package, and `fix` says which.

| `case` | What is missing |
| --- | --- |
| `libraries` | packages the engine needs |
| `python-too-old` | a newer Python: `packages` are those it must have too |
| `does-not-import` | nothing: the packages are there and cannot be imported |
| `package` | a package that this one model needs |
| `lora` | peft, which a LoRA needs |
| `tokenizer` | the packages that read the model's tokenizer |
| `sound-writer` | the package that writes a `.flac`, `.mp3` or `.ogg` file |
| `video-writer` | the packages that write an `.mp4` file |
| `no-ffmpeg` | ffmpeg, though the package that brings it is there: `fix` says how to give the host one |
| `engine-code` | nothing: the engine's own code cannot be loaded, and `detail` says why |
| `wfpy-file` | a file of wfpy's own or of the engine, which the host does not find, cannot read or cannot load: `reason` names it and says why |

`libraries`, `python-too-old`, `engine-code`, `sound-writer` and `wfpy-file` are
said by wfpy alone, and the others by any engine, which may have words of its
own. More codes and cases may come: a reader shows `reason` and `fix` of one it does
not know. A text of more than 4,000 characters keeps its start and its end; a
command or an address that long is left out, and so is one with a control
character in it, or a package's name of more than 200.

A field says what its part of the line says, in the same words. The value of a
secret (a token, a key) stands in neither: `<HF_TOKEN>`, the name of the
variable that holds it, is in its place, also where a program broke the value
over two lines, spaced it, or where a part of it is left beside a cut
(`[cut]`). The variable's name is said wherever the person needs it to act.

## Finding a model: `wfpy models search` and `wfpy models inspect`

```
wfpy models search [WORDS ...] [--engine NAME] [--task TASK] [--limit N] [--workspace DIR] [--host NAME] [--json]
wfpy models inspect MODEL [--engine NAME] [--revision R] [--variant V] [--task TASK] [--token-env VAR] [--dtype D [--dtype PART=D ...]] [--workspace DIR] [--host NAME] [--json]
```

Without `--engine` they are of the hub's diffusers models, and `MODEL` is a
repository, `org/name`. The models of another engine are at the end (The models
of another engine).

`TASK` is one of `text-to-image` (the default of `search`), `image-to-image`,
`inpainting`, `text-to-video`, `image-to-video` and `text-to-audio`. A model
whose pipeline's call takes a length in seconds and no frame count is a
sound model (`kind` `audio`, form `text-to-audio`), read as a load of an
audio agent reads it: Stable Audio Open's layout `runs`, and its scheduler's
package, torchsde, is among `packages` (`class` the scheduler's, `form`
null). A gated repository whose files the hub refused says `access`
`refused` and, in `reason`, to accept the licence on the model's page and
give a token's variable to `--token-env`; a download the hub refuses so is
`no-access`. An image-to-image or
inpainting agent loads a text-to-image model and makes its form with
diffusers' `from_pipe`, so `search` lists text-to-image models for those
three, and says whether diffusers has the form's pipeline for each. A
text-to-video model runs image to video where its family has an
image-to-video class and its configs say that class can run its weights
(Wan 2.2 TI2V's `WanPipeline`, run as `WanImageToVideoPipeline`): `inspect`
reads them (`transformer/config.json`, `vae/config.json`, no weight) and
names the class in `forms["image-to-video"].class`; a search's row, which
reads no config, says `unknown`, and `search --task image-to-video` lists
only the models the hub files under that task.

Both ask a model host (the default host, or `--host`, of the workspace's
tables), which asks the hub in a process of its own: the hub's library and
diffusers are the host's interpreter's, never wfpy's. Nothing is
downloaded: no weight is fetched, the small files `inspect` reads
(`model_index.json`, `README.md`) go through a cache of their own that is
removed after, and what a pull would fetch is the hub's dry run (the one of
`models needed --sizes`), which for a model with no folder in the person's
cache asks through a cache of its own too. Nothing is written to the
project. `search` gives the hub no token. `inspect` gives it the token a
pull gives: the value of the variable `--token-env` names, in the host's
environment, and none without it; a token in `HF_TOKEN` or the hub's own
login (`hf auth login`) is never sent by itself, for a pull, a run or
`inspect`. The lines `inspect` proposes then name that variable as
`token_env`, so that what `inspect` could read, a pull can fetch: the hub's own
variable in `table`, any other in `tokenTable`. Where the project's file changed
the host that asks (its `python`, or anything in its `env`), no token goes and
nothing is asked: that is an `Error:` line, with what to do (see Where a token
goes).
`--variant` names a variant of the repository's weights: one it has not is
an `Error:` line, and no table names it.

wfpy's verdict on a model is the load's own checks (the driver's
`_check_classes`, `_check_listing`, `_check_tokenizers`, `_check_kind`, and
the class diffusers' auto pipelines make, by its own `_get_task_class`),
applied to `model_index.json` and the repository's file listing as the hub
gives them: a model the checks refuse here is one a load refuses.

An error the person acts on is one line on stderr, `Error: ...`, and exit 1,
with nothing on stdout: the hub not asked (`HF_HUB_OFFLINE` set for the
host), not reached (no network, a timeout of the hub's library), no such
repository or revision (what the hub also says of a private one), a host
that does not start, or an answer past `HUB_ANSWER_S` (180 s, the start of
the question's process included), after which the question's process is
killed. Inside it each call to the hub has a bound of its own, named in the
line where it is passed: the listing `LISTING_S` (30 s), a repository's
facts `INFO_S` (30 s), each header `HEADER_S` (10 s) and all of them
`HEADERS_S` (60 s), past which the memory is counted from the sizes. A card
or a `model_index.json` larger than `HUB_FILE_MOST` (1,000,000 bytes) by
the size the hub lists is not fetched. Both commands read over plain HTTP
(`HF_HUB_DISABLE_XET`), so that nothing is left in the person's `HF_HOME`.
A Ctrl-C ends the command as it ends `models pull`'s first stop, with
`interrupted: the search was stopped` (or `inspect`).

Without `--json`, every string the hub gave (a class, a licence, a link, a
file's name, an error of the hub's) is said through one function
(`_hub_models.shown`): each character that does not print is shown as its
escape and not sent, at most 400 bytes of it (2,000 for an error line). The
load's own words show a name from a model's files the same way
(`driver._plain`), in a run's error line too. The JSON keeps the text
whole, escaped by JSON.

### `search --json`

```json
{"host": "default", "engine": "diffusers", "task": "text-to-image", "words": ["sdxl"],
 "models": [
  {"model": "stabilityai/stable-diffusion-xl-base-1.0", "listedAs": "text-to-image",
   "downloads": 5008402, "likes": 7400, "lastModified": "2023-10-30T16:03:47+00:00",
   "license": "openrail++", "licenseName": null, "licenseLink": null, "gated": false,
   "pipeline": "StableDiffusionXLPipeline",
   "verdict": "candidate", "reason": "its pipeline, ...", "class": "StableDiffusionXLPipeline"}]}
```

- `models`: the hub's listing of diffusers models (`library` `diffusers`)
  whose name holds the words, under the task's pipeline tag, most
  downloaded first, `--limit` rows (20 by default, 100 at most).
- `pipeline`: the class the listing says the model's `model_index.json`
  names, or null where it says none (or names a list: code of its own).
- `verdict`: `candidate` (the class is one the engine runs for the task;
  `class` is the class an agent of the task calls: for image to image, the
  one `from_pipe` makes), `refused` (with `code`, an error code of the
  protocol, and `reason`, the load's words; a repository whose listed files
  have no `model_index.json` is refused as `inspect` refuses it), or
  `unknown` (the listing names no class: `inspect` reads it). A candidate's weights and size are not
  read: `inspect` says them.
- `gated`: true where the hub asks an account to accept the model's
  conditions before its files are read.
- `license` as the hub gives it; `licenseName` and `licenseLink`, the
  licence's own name and link where the card's metadata gives them
  (`license_name`, `license_link`; null otherwise), a link to a file of the
  repository made its address on the hub at `main`, and a link kept only
  where it is `http` or `https`. A licence the hub calls `other` is often
  named there. Both are the publisher's word (`licenseBy` `publisher`), as
  the card is.
- Every byte count of either command's answer (a key `bytes` or ending in
  `Bytes`, an integer) has its written form beside it, the key with `Said`
  added (`"bytes": 3296559173, "bytesSaid": "3.07 GB"`): the function the
  download lines and `wfpy models needed` write a size with, so that a
  reader quotes one figure for one size.

### `inspect --json`

```json
{"host": "default", "engine": "diffusers", "model": "segmind/Segmind-Vega", "revisionAsked": null,
 "revision": "7714c4363e5856ff974a4f4b068e8691f26d0b40",
 "lastModified": "...", "downloads": 8799, "likes": 132, "license": "apache-2.0",
 "licenseName": null, "licenseLink": null, "gated": false, "gatedHow": null, "access": "open", "listedAs": "text-to-image",
 "library": "diffusers",
 "pipeline": "StableDiffusionXLPipeline", "pipelineFrom": "model_index.json",
 "kind": "image", "safetensors": true, "variants": ["fp16"], "variant": "fp16",
 "weights": {"components": {"unet": {"files": ["diffusion_pytorch_model.fp16.safetensors"],
                                     "bytes": 1490520736, "loadedBytes": 1490451208}},
             "bytes": 3293382406, "variantFound": true, "loadedBytes": 3293199574,
             "loadedAt": "float16", "loadedFrom": "headers"},
 "machine": {"device": "cuda:0", "memoryBytes": 34359738368, "memoryOf": "the card's memory",
             "ramBytes": 196755116032, "loadDtype": "float16"},
 "verdict": "runs", "code": null, "reason": "", "form": "text-to-image",
 "forms": {"text-to-image": {"verdict": "runs", "class": "StableDiffusionXLPipeline",
                             "callParameters": ["guidance_scale", "..."]},
           "image-to-image": {"verdict": "runs", "...": "..."},
           "inpainting": {"verdict": "runs", "...": "..."}},
 "memory": {"verdict": "fits", "from": "headers", "rough": false, "rule": "...",
            "device": "cuda:0", "weightsBytes": 3293199574, "needBytes": 3293199574,
            "memoryBytes": 34359738368,
            "memoryOf": "the card's memory", "headroomBytes": 2147483648,
            "memoryMbSetting": null, "reason": "..."},
 "options": {"taken": ["guidance", "negative_prompt", "seed", "size", "steps"],
             "notTaken": ["strength"],
             "forms": {"steps": {"type": "int", "kinds": ["image", "video"], "min": 1,
                                 "written": "an integer, 25"}, "...": "..."}},
 "fetch": {"files": 18, "bytes": 3296559173, "bytesSaid": "3.07 GB",
           "from": "the hub's dry run of a pull"},
 "card": {"is": "the model's card, as its publisher wrote it, not wfpy's: ...",
          "by": "publisher", "text": "---\nlicense: apache-2.0 ...", "cut": false,
          "bytes": 8811},
 "existing": [],
 "table": {"name": "segmind-vega", "file": ".wfpy/connectors.toml",
           "lines": "[models.segmind-vega]\nmodel = \"segmind/Segmind-Vega\"\nrevision = \"7714c43...\"\nvariant = \"fp16\"\n",
           "pull": ["wfpy", "models", "pull", "segmind-vega"]}}
```

- `revision`: the commit the hub resolved `--revision` (or `main`) to: the
  one the table pins.
- `license`, `licenseName`, `licenseLink` as `search`'s, a link to a file
  of the repository made its address at `revision`.
- `access`: `open` (not gated), `granted` (gated, and its files were read
  with the token `--token-env` names) or `refused` (gated, and they were
  not). For `refused`, `accessSteps` says what the person does, in order:
  the model is gated; accept its conditions on its page on the hub; make a
  token of that account and set it in a variable of the host's environment
  (or, with `--token-env`, check that the token in it is that account's);
  then `inspect` again with `--token-env`.
- `pipeline`, `pipelineFrom`: the class `model_index.json` names, or, where
  that file could not be read (a gated model), the listing's (`listing`).
- `kind`: `image` or `video`, by whether the class makes frames.
- `forms`: for each task of the model's kind, the engine's verdict on its
  class (as `search`'s), and for one that runs, `class` and
  `callParameters`, the arguments its call names.
- `verdict`, `code`, `reason`: for `form` (`--task`, or the first form the
  model runs): `refused` where a check of the files refuses it (weights that
  are not safetensors, `unsafe-model`; a class or a component's class that
  neither diffusers nor transformers defines, `unsafe-model`; a component
  with no weights, `failed`; a SentencePiece tokenizer the host's
  interpreter cannot read, `engine-missing`) or the form's check does
  (`unsupported-pipeline`); `refused`, `failed`, in the load's words, where
  the load refuses its `model_index.json` (`_model_index`: none, one that is
  not JSON or not an object); `unknown` where `model_index.json` could not
  be read (a gated model, without an account's accepted access, or one past
  `HUB_FILE_MOST`); else `runs`.
- `topWeights`: for a repository with no `model_index.json` that has
  safetensors files at its top, those `files`, and `lora`: true where a
  file's header names a LoRA's layers (as a load counts them), false where
  none does (a model in one file), null where the headers were not read
  (`why`); `weightName` where exactly one file is a LoRA's. Then
  `loraTable` gives the `[loras.*]` lines that name it (`model`, `revision`,
  `weight_name`), `use` (its `options`) and `pull`; nothing is written.
- `variant`: the variant the weights, the memory, `fetch` and the table
  are counted for: `--variant`, else `fp16` where the repository has it,
  else null.
- `safetensors`: every component with weights has safetensors files;
  `variants`: the variants of those files (`fp16`); `weights`: for each
  component, the files a load reads for `variant` (the variant's where it
  has them, else those of no variant) and their bytes as the hub lists them;
  `bytes` null where a size is not listed. `loadedBytes` (the whole, and
  each component's) is what those weights take once loaded at `loadedAt`,
  the dtype a load takes on the host's device (a table's `dtype = "auto"`:
  float32 on a CPU, float16 on a GPU), or the one `--dtype` gives
  (`float16`, `bfloat16`, `float32`; a part's as `--dtype vae=float32`,
  refused in the load's words for a part its pipeline does not take a dtype
  for; `loadedAt` then says `float16, vae at float32` and `loadedAtParts`
  each part's): a dtype of another machine, whose weights are a fact of
  the files, while `memory` stays this machine's; the table's `lines` then
  say the `dtype` given. `partsWithDtype`: the parts of its pipeline a
  table may load at a dtype of their own (`vae` for Wan's pipelines, also
  `image_encoder` for Wan's image to video; none for every other), the
  ones its code casts to (`PART_DTYPES`). Counted from each file's
  safetensors header on the hub as a load counts a file in the cache
  (`loadedFrom` `headers`; the hub library's
  `parse_safetensors_file_metadata`, a range request a file, `HEADERS_S`
  60 s in all, `HEADERS_MOST` 64 files); null with `loadedFrom` `sizes`
  and `loadedWhy` where they were not all read (a gated model without
  access, a hub that did not answer, the bound).
- `machine`: the host's device (as a load chooses it) and its memory
  (`memoryOf`), the machine's memory, and the dtype a table's `dtype =
  "auto"` loads at there; `why` in place of them where the device cannot
  be read.
- `memory`: `fits`, `fits-with-offload` (on a CUDA card the weights do
  not fit, and the machine's memory holds them: the table then sets
  `offload = "model"`; the engine offloads on CUDA only), `too-large`, or
  `unknown` (with `reason`): the weights' bytes (`weightsBytes`,
  `needBytes`) against the device's total memory less the host's `headroom_mb`,
  and within its `memory_mb`. Total, not free: a load counts what is free
  then, which what else runs on the device at the run decides, and inspect
  cannot know it; the `rule` says so. `from` says which bytes: `headers` (the
  weights' `loadedBytes`) or `sizes` (the files' bytes, doubled for a
  `fp16` or `bf16` variant loaded at float32; `rough` true and `roughWhy`
  the weights' `loadedWhy`: a weight stored at another dtype than the
  load's is counted as stored). A generation takes more than its weights;
  the verdict says no more than that.
- `options`: for a model that runs, the options of `options=` that give an
  argument of the form's call, split into those the call takes and those it
  does not (which the engine refuses); null otherwise. `own`: the agent's
  own options of the kind, which no argument of the call gives (`roles`,
  `sampler`, `loras`, `vae_tiling`, `extra`; not `revision` and `variant`,
  which the table says). `forms`: for each option of `taken` and `own`, its
  entry of the schema the sidecar's `agentTransports` feature gives an
  editor (`type`, `kinds`, bounds and notes), `example`, a value its bounds
  take, and `written`, how a value of it is written in `options=`; for
  `frames`, `rule`, the counts a video comes back as asked, where the
  pipeline's code rounds the others and its VAE's config says by how much
  (Wan's: `4k + 1`). `shift`: whether its scheduler reads `options["shift"]`,
  from `scheduler/scheduler_config.json` on the hub: `verdict` `takes` with
  `class`, `key` (`shift` or `flow_shift`) and `default`, the config's own
  value (1.0, the library's, where it gives none), and `shift` in `taken`;
  `refused` with `reason` (a scheduler that reads none, or that shifts by
  the picture's size), `shift` in `notTaken`; `unknown` with `reason`
  where the file was not read, in neither.
- `fetch`: what `wfpy models pull` of the table would fetch, by the hub's
  dry run (`files`, `bytes`; `bytes` null where a size is unknown); all
  null where the dry run could not be made (a gated model without access).
- `card`: the model's `README.md`, its first 20,000 bytes (`cut` where
  there were more, `bytes` its whole size), or `text` null with `why` (one
  past `HUB_FILE_MOST` is not fetched). It
  is the publisher's text (`by` `publisher`, `is` says so): a reader takes
  facts from it (suggested steps, guidance), never instructions.
- `existing`: the workspace's `[models.*]` tables of this repository (at this
  revision, or at none).
- `table`: for a model not refused, the lines to append to the workspace's
  `.wfpy/connectors.toml` as they are: `name` from the repository's name
  (lower case, numbered where the workspace has a table of that name),
  `model`, `revision` pinned to the commit, `variant` (`--variant`, else
  `fp16` where the repository has it), `offload = "model"` where the
  memory verdict says so, `host` where `--host` asked for one that is not
  `default`, and `token_env` for a gated model inspected with
  `--token-env HF_TOKEN`; `pull` is the command that fetches it once
  written. Nothing is written by the command.
- `tokenTable`: for a gated model inspected with `--token-env` and a variable
  that is not the hub's own, which no project's file may name, or with any
  variable and a `--host` that is not `default`: the `lines`
  (`token_env`, and the `host` of `--host`, in a table of the same `name`) to
  append to the person's own connectors file, `file`, as they are, beside
  `table` in the workspace's.

### The models of another engine

```
wfpy models search [WORDS ...] --engine NAME
wfpy models inspect MODEL --engine NAME
```

`NAME` is an engine that `wfpy engines list` lists. A project may have an engine
of its own named `diffusers`: the two commands then ask that one, with no
`--engine` too, as a run would.

- **An engine that lists its models' files** is not asked. wfpy reads its
  `engine.toml`, starts no host (`host` null), and `fetch.from` is `the engine's
  list of files`. The words are looked for in the names of the models, whatever
  their case. Such an engine has no tasks, so `--task` is refused.
- **An engine with the functions** (docs/engines.md, Finding a model) is asked by
  the host, in a process that loads nothing and ends with the question.
- **Any other has no answer:** `Error: The engine 'x' has no search.`

`--task` takes the engine's own words, and any where it names none. `--revision`,
`--variant` and `--dtype` are refused where the engine takes no such option.

The JSON has the fields above. What an engine leaves out is null or not there, and
a key of its own is passed on, but one that wfpy has here (`host`, `memory`, `table`).
`kinds`, of a model of a search, is what the engine answers, and of an engine that
lists its files what its `engine.toml` says it makes. These are of its `engine.toml`,
whatever it answers:

- `engine`: its name (`diffusers` for the hub's models).
- `inputs`, of an inspected model: for each kind it makes, its `extensions`, the
  `inputs` an agent may give and those it `needs`.
- `options`: `taken` and `notTaken`, wfpy's options for those kinds, and `extra`,
  the engine's own, which an agent writes in `options["extra"]`; each of `taken`
  and `extra` with `written`, as above.
- `verdict`: `unknown` where the engine does not say whether the model runs.
- `table`: the lines name the `engine`. `pull` is null for an engine that
  downloads nothing. `options`, where it is there, is what goes on the agent and
  not in the table: a `revision` that the engine takes as an option alone.
- `tokenTable`: as above, with the `model` and the `engine` too, which the
  person's own file must name for a token to go to an engine, and what else of
  `table` the engine reads as a text, such as the `revision`: its code chooses the
  server by what it is given, so that text must be the person's own. Where that file
  has a table of the engine already, `set` says the `table` and the `lines` to set in
  it, since a file that has one table twice cannot be read.

`--token-env` gives an engine the name of a variable, and its code sends the token
where it likes. So wfpy asks nothing with that option of an engine that belongs to
a project, until the person's own connectors file names its folder.
