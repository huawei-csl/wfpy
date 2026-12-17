# Proposal: wfpy as a service

**Status:** proposed. Nothing here is implemented.
**Affects:** wfpy (a new `wfpy serve`, the worker a run becomes, the launcher of
every process a run starts); wfpy-ide and dialogram become clients of one
contract, at their own pace.
**Release:** 2.0.0, with [time on tokens](timed-tokens.md). The phases are at
the end.

A workflow that waits needs something to wait in. With timers in the graph
([timed-tokens.md](timed-tokens.md)), a workflow acts at 02:00, waits for an
approval until tomorrow, and reports at 17:00; and the people who run such
workflows ask what ran last night, what is waiting for them, and what it cost.
More than one front end will ask these questions: the VS Code extension does
today, and a workbench of its own is being discussed.

`wfpy run` is a sound unit to build on. It is one process with one run folder,
and the folder is the complete record: the run record, the journal, the
checkpoint, the queue trace. Moreover, a run can be watched live over a local
event stream, and resumed at any step. An IDE drives all of it today.

However, everything around a run is done by whoever started it:

- **A run is a process somebody must hold.** It lives in a terminal or under
  the IDE. A run that waits until tomorrow ends with the terminal.
- **Runs are found by path.** There is no list of executions. A reader looks in
  `wf-out/`, or under the roots `WFPY_RUN_ROOTS` names.
- **An observer reads the disk.** The live files are polled, and the port of
  the event stream is discovered from `run.wf-stream.live.json` in the run
  folder. The observer has to share a file system with the run.
- **A question blocks a thread.** `ask_user` holds the firing that asked until
  somebody answers. An approval cannot outlive the process.
- **Nothing bounds a run.** The workflow, its tools and its agents run with
  every right of the user who typed the command, and with no limit on memory,
  time or cost beyond a few timeouts.
- **Each front end repeats the work.** Starting, stopping, listing and
  answering are written in the extension, and a second front end would write
  them again.

We propose to make wfpy a service: `wfpy serve`, a server on which wfpy
applications run. It is local in 2.0 (one user, one machine). However, we
design it so that accounts, TLS and quotas are later additions and not a second
design. In particular, we propose:

- nine rules the design holds from its first version (The rules);
- the application and its manifest, and the instance and the activation it
  runs as (What runs);
- the worker, one process per activation, and its protocol (The worker);
- the supervisor that wakes, starts and restarts workers (The supervisor);
- the index of executions and the ledger of what they used (The index and the
  ledger);
- the contract every front end speaks (The API);
- identity and authorization, with one user now (Identity);
- isolation in three levels, and the one place every process is started from
  (Isolation and sandboxing).

## What already exists

| piece | today | in the service |
| --- | --- | --- |
| `run()`, `wfpy run` | one process, about fifty options, ends at quiescence | the worker, with its options as one object |
| the run folder | record, journal, checkpoint, queue trace, context, viewer files | stays the record, one per activation |
| the event stream (`_run_event_stream.py`) | one SSE server per run on loopback, a token, agent events, oldest dropped for a slow reader | one endpoint for all, resumable from the journal |
| elicitation (`_elicitation_runtime.py`) | a handler that blocks: the console, `--elicit-socket`, or one given to `run()` | a question sent out and an answer sent in |
| permission requests | events of an ACP agent, answered live | a policy, and a pending list for the rest |
| the sidecar | graph export and edits over stdio, read from the source and never run | unchanged, and reachable through the API |
| connectors | discovered, then the user's file, then the workspace's | the same, and per account later |
| resume | from a checkpoint, at any step of the journal | how every activation after the first starts |

## The rules

We hold nine rules from the first version, since each is cheap now and
expensive to add later.

1. **Every record has an owner and a namespace.** An application, an
   activation, a question, a secret and a line of the ledger each carry both.
   The local server has one owner, `local`, and one namespace, `default`.
2. **Every request passes one authorization point**, a function of the
   principal, the action and the resource. The local rule is that the holder
   of the token may do everything. Accounts replace the rule, and the code
   around it stays.
3. **The server never imports or runs workflow code.** A workflow is arbitrary
   Python. Only a worker loads it, and the server reads what the worker
   reports.
4. **A client never reads the server's disk.** Everything in a run folder is
   served by the API. No request carries a secret in its URL.
5. **Whatever a quota could limit is metered from the first version**: time,
   firings, model tokens and cost, storage, the number of activations at once.
   A quota is later a rule over that ledger.
6. **Every process is started in one place**, the launcher: the worker, a tool,
   an agent, a language server. Thus, a sandbox is a backend of the launcher.
7. **A secret is a reference.** It is resolved when a process is started, and
   it is never written to a token, to the journal or to a run folder.
8. **A worker listens on no port.** It speaks to the server over a channel it
   inherits, so that a sandbox may take its network away.
9. **The control API and the webhook listener are two listeners.** They face
   different callers and are exposed differently.

## What runs

**An application** is a workflow made deployable: an entry workflow, the Python
environment it needs, its parameters, its secrets, its sandbox policy and its
limits. It is described by a manifest beside the code:

```toml
[application]
name = "nightly-report"
entry = "flows/nightly.py:daily"

[environment]
python = ".venv"

[sandbox]
read = ["$ORFS_HOME", "/opt/tools"]
write = ["work"]
network = true
memory = "64G"
time = "6h"

[secrets]
MODEL_API_KEY = { from = "env" }

[limits]
concurrent = 1
```

An application has versions. A version is what was registered: a path on the
server's machine in the local server, a git revision or an uploaded archive
later.

**An instance** is the live state of an application's graph: its queues, the
state of its actors, its timers. It is what a checkpoint holds.

**An activation** is the work of an instance between two idle points: from a
wake (a start, a tick of a timer, an event from outside) to the moment nothing
can fire. An activation has one run folder, in today's format, and one worker.
It is the "execution" of n8n: the list of executions is the list of
activations.

In other words, a workflow with no timer and no outside source is an instance
with one activation (today's run), and nothing changes for it.

**A new version and an old state.** A checkpoint is tied to the graph it was
taken from. When a new version is registered while an instance holds state, the
manifest says which of three things happens: the instance finishes on the old
version, it resumes on the new one (refused when the graph changed where state
is held), or it starts again empty.

## The worker

A worker is the process of one activation. It is `wfpy run` with its console
taken away: it loads the application in the application's environment, restores
the instance from its checkpoint, takes the tokens that woke it, fires until
nothing can fire, writes the checkpoint with the time of the next wake, and
exits.

It speaks one protocol with whatever started it, JSON lines over an inherited
channel:

| to the worker | meaning |
| --- | --- |
| `start` | the options, the checkpoint to restore, the tokens to inject |
| `inject` | a token for an outside source, with its arrival time |
| `answer` | the reply to a question the worker asked |
| `decide` | the decision on a permission request |
| `cancel` | cancel one firing, by the actor's path |
| `stop` | finish the firings in flight, write the checkpoint, exit |

| from the worker | meaning |
| --- | --- |
| `event` | a firing started or ended (with its tags, its duration and its usage), an agent's message, a tool call |
| `question` | a question for a person, with its choices |
| `permission` | a permission request of an agent |
| `idle` | nothing can fire: the checkpoint, and the next wake |
| `finished` | nothing can fire or produce: the outputs |
| `failed` | the error, the failing actor, the checkpoint |

As a result, a question no longer holds a thread for days. The firing that
asked ends when
its question is sent, the instance goes idle, and the answer comes back as a
token of an outside source, which wakes it.

**`wfpy run` stays, and it is the same worker.** Without a server, the command
starts the worker in its own process and plays the other side of the protocol
on the console: it prints the events, asks the questions at the terminal, and
writes the run folder beside the workflow (as today). Thus, there is one code
path, and the server is an addition to it.

## The supervisor

The server's supervisor keeps, for every instance, its state (running, idle,
finished, failed) and its next wake. It does four things:

- **It wakes.** It sleeps until the earliest next wake of any instance, or
  until an event arrives for one, then starts a worker for that instance.
- **It admits.** A start waits when the limits say so: the number of
  activations at once, an application's own `concurrent`, and named resources
  an application declares (one place-and-route at a time, the seats of a
  licence).
- **It restarts.** A worker that dies leaves the checkpoint of its last idle
  point and the journal since. The instance is marked failed, and it resumes
  from there when asked, or by itself if the manifest says so.
- **It relays.** Events go to the clients that follow them, questions and
  permission requests to the pending lists, usage to the ledger.

An idle instance has no process. As a result, the server survives a reboot
without losing a tick, upgrades an application between two activations, and
holds many applications that mostly wait. However, a worker whose next wake is
seconds away may stay, so that an application polling every minute does not
start a process each time (how long is an open question).

## The index and the ledger

We keep the run folders as the record. In addition, the server keeps an index
(one SQLite file) that can be rebuilt from the folders:

- **the applications**, their versions, their instances and the state of each;
- **the activations**: what woke each one and at which tag, when it started and
  ended, how it ended, where its folder is;
- **the pending questions and permission requests**;
- **the ledger**: per activation, the wall time, the processor time, the
  firings, the model tokens and the cost (with where each number comes from, as
  the observability proposal requires), and the bytes on disk;
- **the audit log**: who started, stopped, answered or changed what, and when.

We lay storage out by namespace from the first version, under the state
directory of the user (`$XDG_STATE_HOME/wfpy`):

    server.json                      the address and the token, mode 0600
    index.sqlite
    namespaces/default/applications/<name>/
        versions/<n>/                what was registered
        instances/<id>/
            checkpoint.json          the instance's state
            activations/<n>/         a run folder

## The API

We define one contract, versioned in its path, JSON over HTTP. The CLI, the
extension and any other front end are clients of it.

| resource | calls |
| --- | --- |
| `/v1/applications` | register, list, read, remove; the versions; the graph of a version |
| `/v1/instances` | start one of an application, list, read its state and next wake, stop, resume |
| `/v1/activations` | list (the executions), read the record, cancel a firing |
| `/v1/activations/{id}/events` | the events, as a stream that resumes from the last one seen |
| `/v1/activations/{id}/files/{path}` | a file of the run folder: a report, a layout, a log |
| `/v1/questions`, `/v1/permissions` | what is pending, and the answer or the decision |
| `/v1/usage` | the ledger, by application, by instance, by day |
| `/v1/whoami`, `/v1/health` | the principal of the token, the state of the server |

Every resource lives in a namespace, taken from the principal now and from the
path when there is more than one. Lists are paged. A start carries a key of the
caller's choosing, so that a start sent twice starts once. Finally, the event
stream is read from the journal, so a client that reconnects misses nothing.

**Webhooks** are on the second listener: `/hooks/{id}`, each with a secret of
its own. A call is turned into a token of the outside source it names.

**The CLI** gains the client side: `wfpy serve`, `wfpy apps` (add, list,
remove), `wfpy runs` (list, show, follow, stop, resume, cancel), `wfpy answer`.

## Identity

Every request resolves to a principal: an identifier, a namespace, and roles.
The local server has one, and it authenticates by the token in `server.json`,
over a Unix socket or loopback.

What comes after 2.0 fits behind the rules:

- **Accounts.** An authenticator maps a credential (an API key, a session of an
  identity provider) to a principal. The roles (one who reads, one who
  operates, one who owns) become rules at the authorization point of rule 2.
- **TLS.** The server terminates it, or a proxy in front does. Nothing in the
  contract assumes loopback: no port is discovered from a file, and no client
  names a path on the server, except to register a local application.
- **Quotas.** A quota is a limit on a column of the ledger, per namespace: the
  activations at once, the processor time and the cost in a period, the bytes
  kept. The supervisor's admission is where a start is refused or queued, and a
  time budget inside a run is a deadline, which the timed tokens give.
- **Agent credentials.** An ACP agent logs in with files in a home directory.
  With accounts, each account needs its own, and the launcher is where the
  home of an agent is chosen.

## Isolation and sandboxing

We split isolation into three levels, and each is a step of its own.

**The process.** Every activation is a process of its own, in the application's
Python environment, with a work folder of its own and an environment that holds
only what the manifest declares. Two applications with conflicting dependencies
run side by side, a workflow that crashes takes nothing else with it, and a
firing that will not end can be killed. This is the worker, and it is the
baseline.

**The run.** The worker is started inside a sandbox of the operating system:
the folders the manifest names, read-only or writable, and nothing else of the
file system; the network on or off; a limit on memory, on processors, on the
number of processes and on time. The first backend is for Linux: bubblewrap
(the file system, the network) and control groups (the limits).

**The node.** Each tool and each agent of a run gets a sandbox of its own: its
work folder writable, its inputs read-only. A tool and an agent are processes
already; hence, the launcher is where this happens. This level belongs with
remote use (after 2.0).

**The launcher** is what makes the second and third levels a matter of
configuration. wfpy starts a process in about twenty places today, in a dozen
modules: tools, function tools, ACP agents, the agents' own CLIs, MCP servers,
language servers, validators, skill hooks. We move all of them to one function
that takes the command, the folders, the environment and the limits, and
returns the process. Its first backend starts the process as today. The sandbox
is a second backend.

The threat we design for is an agent with a shell on a machine that holds
tools, licences and designs. A sandbox around the run bounds what a workflow
can reach; a sandbox around the node bounds what one agent can.

**Secrets** are named in the manifest and resolved by the server when it starts
the worker. However, a workflow can still copy a secret it was given into a
token. Therefore, the journal and the run record mask the values of the secrets
a worker received, which catches the plain case (not an encoded one).

## What is not here

- **The front end.** The workbench, its canvas and its chat are a proposal of
  their own. This one gives them a contract.
- **An agent harness of wfpy's own.** Agents stay behind their transports. The
  worker is built so that many agent sessions can live in it.
- **Workers on other machines.** The worker's protocol runs over a channel, so
  it could cross a network. Nothing here does.
- **Accounts, TLS and quotas themselves.** The rules make room for them, and
  the section on identity says where each goes.

## Phasing

1. **The worker and the supervisor.** `wfpy run` as the worker with a console
   front, the protocol, the options as one object, the launcher with its first
   backend, one process per activation, idle instances with no process. Done
   when two applications with conflicting dependencies run side by side, and a
   worker killed in mid-activation loses nothing it had committed.
2. **The server, local.** `wfpy serve` under the extra `wfpy[server]`, the
   index, the ledger, the audit log, the API, the CLI as a client. Done when
   the whole loop (register, start, follow, answer, stop, resume, read a
   report) works from a client that never touches the disk.
3. **The sandbox of a run.** The policy in the manifest and the Linux backend.
   Done when a workflow that reaches outside its policy fails, and its limits
   hold.
4. **Events from outside.** The webhook listener, answers as tokens, the
   permission policy for runs nobody watches. Done when an approval survives a
   restart of the server.

Phase 1 needs the run that waits, phase 2 of the timed tokens. 2.0.0 fixes
three contracts: the API, the worker's protocol and the manifest, each at its
version 1.

## Open questions

- **The server's stack.** We propose an ASGI framework under the extra, since
  TLS and authentication should not be written by hand. Which one is not
  decided. The core of wfpy keeps its one dependency (`libcst`).
- **Does the sandbox hold the tools?** The EDA tools need large read-only
  installations and a licence server, and the agents' CLIs need their login
  files and their model's endpoint. Neither has been tried under bubblewrap. A
  spike precedes phase 3.
- **A network allow-list.** The first backend turns the network on or off. An
  allow-list of hosts needs a proxy, and it is what an agent's sandbox
  eventually wants.
- **Other systems.** macOS and Windows have no sandbox backend in 2.0. An
  application whose manifest asks for one is refused there, with the reason.
- **Where the manifest lives.** We propose a `wfpy.toml` at the project's
  root. The workspace already has `.wfpy/connectors.toml` and `.wf/skills`,
  and one home for all three would be better than three.
- **How long an idle worker stays.** Long enough that a workflow polling every
  minute keeps its process and its agents' sessions; short enough that a
  hundred waiting applications cost nothing.
- **Workflow instances by path.** `child(instance="wf-out/<run>")` names a run
  by its folder. Under the server a run has an identifier, and the two have to
  meet.
