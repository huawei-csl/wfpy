---
name: wfpy-agent-nodes
description: "Put an LLM, or an image or video model, in a wfpy graph as an @agent - transport and connector, the model name, loading an Agent Skill into it, mapping that skill's declared inputs and outputs onto ports, and never trusting what it returns. Use when adding an agent node, wiring a skill into one, building an agentic loop, saying how many times an agent with no input fires, deciding whether an agent keeps its conversation, or debugging an agent that returned nothing. Triggers: @agent, acp, connector, mock_outputs, agent skill, WF_SKILLS_ROOT, agentic loop, model, transport, fireable_without_input, agent with no input, agent returned nothing, stateful, conversation, context_budget, generation agent, image model, video model, transport local, http-media, model host, models table, residency, prompt template, roles."
---

# Putting an agent in the graph

An `@agent` is an actor like any other: tokens in, tokens out, and the graph decides what
happens next. The decisions belong to the graph (guards, budgets, gates) and the agent
only analyses, proposes or edits. If an agent is choosing control flow, that control flow
should be a guard.

## The decorator

```python
@agent(
    prompt=PROMPT,
    transport="acp",            # the real thing; see below
    connector="claude",         # which coding agent wfpy spawns
    model="opus",               # a name the CONNECTOR offers; see below
    timeout_ms=600_000,         # a file-sized reply exceeds the 120s default
    skill=SKILL_NAME,           # or None
    mock_outputs={"Patched": "..."},
)
class RepairAgent:
    class Ports:
        Failure = Port[str](direction="in")
        Patched = Port[str](direction="out")
```

**State the transport, and make `acp` your project's default.** With `transport=` left
out, wfpy calls a model API directly (`http`), which is not what a graph built to drive a
coding agent wants. A project usually reads the transport from its configuration so that
tests can run offline; let that setting default to `acp` and ask for `mock` by name in
tests, CI and offline work. A default that quietly is not the real thing is how a mock run
gets mistaken for a real one. Because a default run then spends tokens, print transport,
connector and model before any work starts.

**Give every agent `mock_outputs`.** It is the test double, and only `transport="mock"`
reads it. wfpy does not ask for it: a port it does not list is filled in from its declared
type (`"mock:<Port>"` for a `str`, `0` for an `int`, a real file for a `File`), and every
one of those looks like a usable answer. Make the mock reply deliberately *unusable* (not
a valid patch, not a parseable plan) so the reject path is what gets exercised offline. An
agent proposing something wrong is the normal case; a mock that returns a perfect answer
tests nothing.

**The model is a name the connector offers.** wfpy asks the agent for its `model` config
option and matches `model=` against its choices by value, then by name, then by the start
of a value, case-insensitively. Which choices there are is the connector's to say, and it
changes with the connector's version: Claude Code's connector offered `default`, `opus`,
`sonnet`, `haiku` and a list of full model ids when this was measured. A name that matches
nothing does not fail the run. wfpy logs a warning, printed with no logging set up,

```text
The agent's model option has no 'no-such-model'; it offers ['default', 'opus', ...]
```

and the turn runs on the session's default model. A name that matches logs
`Session model set to <value>` at INFO; look for one of the two lines.

**An agent that names no connector runs OpenCode.** When the run names none either
(`--acp-connector`), wfpy applies the `[connectors.opencode]` table of a connectors file,
`~/.config/wfpy/connectors.toml` or the project's `.wfpy/connectors.toml`, if one has it:
its `model` is the model of such an agent that names no model, from a terminal as from the
IDE. Without that table, OpenCode runs on the default model of its own configuration, which
wfpy does not see; name `model=` on an agent whose run must not depend on the machine.

## Loading a skill

`skill="<name>"` puts that skill's instructions (the body of its `<name>/SKILL.md`) at the
head of the prompt. wfpy takes the first folder that holds the name, in this order:

1. the directories `WF_SKILLS_ROOT` names (an `os.pathsep` list), each holding skill
   folders directly;
2. `.wf/skills`, then `.claude/skills`, in the workflow's directory and in each directory
   above it up to the top of the project (the top of its git repository), and no higher;
3. `.wf/skills` and `.claude/skills` in the directory the run was started in;
4. `~/.claude/skills`;
5. the folders other agent tools install into: `.agents/skills`, `.codex/skills` and
   `.opencode/skills` in the project, then their user-level folders.

`wfpy skills <workflow.py>` prints the skills a run of that file finds, and the folder
each comes from. Run it instead of working the order out by hand.

- **A skill name is one folder name.** A `/` raises `ValueError: Skill name must not
  include path separators.`, and a name that starts with `.` is refused as a hidden
  entry. A sub-skill at `parent/child/SKILL.md` is only nameable as `child` when `parent`
  is itself a skills root. Add it to `WF_SKILLS_ROOT`.
- **Append to `WF_SKILLS_ROOT`, never `setdefault` it.** A wrapper script often exports it
  before the interpreter starts, so a default never applies, and then your on-disk check
  says the skill is available while wfpy cannot resolve it. Append rather than prepend:
  the first directory in the list that exists is also the run's runtime root, where a
  skill's hooks run.
- **Several roots need a wfpy that has `wfpy skills`.** wfpy 1.1.0 and earlier read the
  whole value as one path, which exists nowhere, and then *no* skill named through the
  variable resolves, not only the new one. `wfpy skills path` is the probe: an older wfpy
  answers `invalid choice: 'skills'`.
- **A skill that is not found fails the run when its agent first fires**, not when the
  graph is built: `FileNotFoundError: Skill '<name>' was not found. Searched roots: ...`.
  On a node deep in the graph that is after the nodes before it have spent their turns,
  so check with `wfpy skills <workflow.py>` before the run.
- A Markdown link or an inline code span that names an existing file of the skill,
  relative to its folder, is rewritten to an absolute path in the injected text, so the
  files under a skill's own `references/` and `scripts/` are readable by an agent with
  file access. A path that does not exist is left as written.

## Match the node's contract to the skill's contract

**Read what the skill declares it takes and produces, and make the ports that.** This is
the step that is easiest to skip and most expensive to get wrong.

A skill whose contract is "analyse first, then edit one item at a time" cannot be served by
one node asked for a finished file. Measured: an agent loaded with such a skill produced
two outputs the compiler rejected, because the prompt demanded a complete file while the
skill demanded staged analysis. Split the phase to match:

```
ScorePerf --Request--> Planner(skill=...) --Plan--> ArtifactGate --Directive--> Applier --Candidate-->
```

- the **planner** loads the skill and produces the artifacts it declares, writing no code
- the **gate** is a `@task` that checks those artifacts exist, which is the only thing an
  orchestrator in such a flow actually does
- the **applier** transcribes the one decided change, and loads no skill: the analysis is
  done, and re-loading it would reopen what the gate just checked

A skill that reads a directory of measurements wants the **path to that directory** on an
input port, not a prose summary of it.

## Ask the same agent for a revision

A firing of an agent consumes one token from every declared input port, so separate
`Initial` and `Retry` inputs would make it wait for both. Give the agent a single request
port. Let an upstream task send the first brief and each revision through the same
output, and decide when to emit the final result.

```python
connect(editor.ToWriter, writer.In)  # first brief, then the draft and feedback
connect(writer.Out, editor.Draft)
```

In `examples/17_writer_critic.py`, the editor enforces the round limit, and each request
makes the writer fire again. The writer has its own draft from the conversation it keeps
(next section). Keep the current target and verdict in the request all the same: a
conversation longer than its budget loses its oldest messages.

**Everything one agent needs must reach it in the tokens it consumes**, or in its own
conversation. When you split one agent into two, re-check that each still receives every
input. A plan is not a substitute for the artifact it describes: a planner given the
source produces a plan, and that plan does not contain the source, so an applier
downstream of only the plan has not been shown the file it is supposed to edit.

## An agent keeps its conversation

An agent is stateful by default. Each firing sends the requests and replies of its earlier
firings with the new request, the newest `context_budget` messages of them (50 unless
set). Over a CLI transport (`claude-cli`, `codex-cli`) they are text in the prompt. An
`acp` agent resumes its session instead when its connector offers `session/load` and the
load succeeds. When it does not, wfpy opens a new session and puts the conversation in the
prompt.

**Set `stateful=False` on an agent whose inputs are unrelated items**: a classifier, a
summariser, one reply per ticket. With the default, the third ticket is classified with
the first two in its prompt, and a large file in an earlier request fills the prompt. Keep
the default for an agent that is asked again about its own work, such as a writer that
gets feedback.

```python
@agent(prompt="Classify the sentiment of the ticket.", stateful=False)
```

To see the conversation, run with `--agent-debug`. Each
`agent-debug/<agent>__chat_history__<n>.json` holds the messages that firing `<n>`
(counted from 0) added to it. Over `acp`, a firing that had a session to resume says in
its `agent-debug/<agent>__response_raw__<n>.json` whether it did: `acpSessionResumed` is
true, or false when it opened a new one. `agentSession.id` is the session it used.

## Check what reaches the connector

For a `File` brief, put the target, previous verdict and reason for retry first.
Link bulky measurements from the brief. With `--agent-debug`, inspect the request
under `agent-debug/`. Its `payload` gives each file input under `fileInputs`: its
`path`, and the start of its text as `content`, with `truncated: true` when the file
was longer. A binary file that wfpy recognises is not read: one that starts with the
signature of a common image, audio, video, archive, PDF or model format, or whose
first 8000 bytes hold a NUL byte and are not all UTF-8. It has no `content`, and
gives `binary: true`, its `mediaType` and `sizeBytes`. A binary file of a format wfpy
does not recognise, whose first 8000 bytes are UTF-8, is read as text, as before.
Under the defaults the agent knows the path, size and media type of a binary file and
nothing of its content. It can read the file at `path` only with a tool that reads
files: `cli_tools_mode="native"` on `acp` and the CLI transports, or a file tool given
to an `http` agent and allowed by `--agent-tool-auth`. wfpy does not enforce a prompt
for it: in `native` mode an agent may open the path unprompted, and wfpy's own
instruction tells it to use only the JSON payload, which the workflow's prompt has to
override. Check that the decision fields are visible there. `agentSpec.skillDebug`
and `agentSpec.effectivePromptWithRuntime` show which skill resolved and which
instructions reached the request.

If a phase depends on a tool, make one known query through each connector the
workflow will use, with the run's working directory and permission settings.
Check the returned data against a known property. A registered server can serve
an empty index, and a connector that can read a file may still deny a shell command.

## An agent with no input port fires once

Nothing arrives at it, so nothing triggers it. wfpy fires it once in a run, and the
decorator says how many times instead:

```python
@agent(prompt="Propose a kernel.", fireable_without_input=3)   # three candidates
class Propose:
    class Ports:
        Candidate = Port[File](direction="out", ext=".cpp")
```

- The count is for the run, not for each token of the workflow around it. Measured: such
  an agent inside a sub-workflow that received three tokens fired once, and the node that
  joined its output with them fired once too. A `loop()` body is the same: over three
  items, one firing. An agent that has to answer each token needs that token on an input
  port.
- The count is 1 or more. Writing 0 on such an agent is refused when the class is made,
  since the agent would never fire: `TypeError: Propose: fireable_without_input=0 on an
  agent with no input port.` Leave the option out for one firing.
- A run that is resumed does not give the firing again: the checkpoint carries what is left.
- On an agent that **has** input ports the option means something else: how many times it
  may fire with nothing on them, besides once for each token. With
  `fireable_without_input=2` and one token it fires three times. There 0 is allowed, and is
  what the agent says by default.

## Never trust the output

Treat a reply as a proposal and let the graph judge it:

1. Write it to a **new** file, never over the input.
2. Run it, or compile it, or check it.
3. Adopt it only if it passes **and** improves the objective by a stated margin.
4. Keep the incumbent otherwise, and record why.

Distinguish a **rejected** candidate from a **worse** one. A compiler or validation failure
is a constraint problem and deserves its own agent, its own skill and its own budget; a
slower result is a different lever. Scoring both as "infinitely bad" and discarding the
diagnostic lets the next round repeat the same illegal change.

Strip a code fence the agent added despite the prompt, and re-check the result still looks
like what you asked for.

## An empty reply logs as success

A reply travels as `{"outputs": {"<PortName>": "..."}}`. An empty payload produces exactly
the log of a successful call (`Prompt completed with stop reason: end_turn`,
`ACP invocation succeeded`), the empty string is emitted as a token like any other, and
the only tell is the length:

```text
ACP invocation succeeded: end_turn (text length: 28, ...)   # {"outputs": {"Out": "pong"}}
ACP invocation succeeded: end_turn (text length: 30, ...)   # {"outputs": {"Candidate": ""}}
```

An agent on `transport="http"` says it: a reply with no text, or one cut at the token
limit (a thinking model can spend every token of the limit on its reasoning), prints
`[wfpy][agent] <instance> (<Class>) warning: ...` with the reason and whose limit it was,
and the firing still gives what the reply gave.

So **check reply lengths** before believing an agent step worked. Those lines are logged
at INFO:

```python
logging.basicConfig(level=logging.INFO)
logging.getLogger("wfpy").setLevel(logging.INFO)
```

That also surfaces `Session model set to <x>`. For large code payloads, prefer returning the
few values to change (module-level constants, say) and applying them in a deterministic
task, rather than a whole file through the envelope.

## A model that draws is an agent

An image or video model is an `@agent` whose transport runs it. `transport="local"` loads
the model in a model host, a process that wfpy starts at the first firing that needs it and
ends when the last run of the process ends, so that the next firing finds the model
loaded; `transport="http-media"` asks an image server or a hosted API, for images only. The agent is an actor with ports like any other, and it does not converse:

```python
@agent(prompt="a poster of {in.Subject}", transport="local", model="vega",
       options={"seed": 7, "size": "768x768", "negative_prompt": "{in.Avoid}"})
class Painter:
    class Ports:
        Subject = Port[str](direction="in")
        Avoid = Port[str](direction="in")
        Image = Port[File](direction="out", ext=".png")
```

- **The prompt is a template.** `{in.Port}` is the text of an input, `{in}` that of the
  only text input, `{param.name}` a parameter. A placeholder that names no text input, and
  `{out.Port}`, are refused when the class is made. A template that names an input must,
  with the negative prompt (`options["negative_prompt"]`, a template too), name every
  text input. A template that names none is followed by the text inputs, comma
  separated; with no prompt at all, the text inputs are the prompt.
- **An empty prompt is not refused.** A template that fills to nothing, or text inputs
  that are all blank, give the model the empty prompt, and the run prints
  `[wfpy][agent] <instance> warning: the prompt is empty: ...` once for that firing,
  however many times a validator has it generate again.
- **Inputs.** A `File` input with an image extension (`.png`, `.jpg`, `.jpeg`, `.webp`)
  is given to the model by its path. A single one is the `reference`, for image to image
  (`strength` on `local`); two or more need a role each in `options["roles"]`
  (`reference`, `mask`). Every other input is text: a `str`, another type as JSON, a text
  file's content.
- **Outputs.** Every output port is a `File` of one medium, image (`.png`, `.jpg`,
  `.jpeg`, `.webp`) or video (`.mp4`, `.gif`, with the options `frames` and `fps`; `local` only),
  and gets one file a firing.
- **`options` is checked when the class is made.** An unknown key is refused with the list
  of the keys the transport takes, and a key of the other medium is refused too. Each
  firing's seed is derived from `options["seed"]`, the node, the firing, the attempt and
  the port, so a run gives the seeds of the run before it. An output validator that fails
  makes the agent generate again with a new seed; no repair prompt is sent.
- **What a conversing agent has, a model has not.** `skill=`, `mcp_servers=`,
  `connector=`, `mock_outputs=` and the other fields of a conversation or of tools are
  refused, all in one message; `stateful` is always false; `context_budget`,
  `truncation_strategy` and the LSP settings are accepted and do nothing. To test
  offline, write `model="fake"`: it writes a small PNG or GIF with the prompt in it, and
  needs no extra (`examples/18_generation_agents.py`).
- **Where the model lives.** `model=` names a `[models.<name>]` table of
  `~/.config/wfpy/connectors.toml` or of the project's `.wfpy/connectors.toml`; without a
  table, it is a hub id or a folder on `local`, and `openai/<model>` on `http-media`. A
  `[hosts.<name>]` table gives a host its Python, its device and its memory. `residency`,
  in either table, says what the host does with a model between firings: `auto` releases
  an idle model when a load does not fit, `firing` releases a model after its
  generation, and `run` keeps every model, so that a load that does not fit is refused.
  A run downloads no model unless allowed: a model that is not in the cache fails its
  firing, and the message names `wfpy models pull <name>` and `--allow-model-download`.
- **What a run prints.** A start line with the transport, the model, the engine and the
  host; at the first firing on a host `model host '<name>' started` and
  `loaded <model> in <time>`; then for each port `<instance> generated <Port>:
  <W>x<H>, seed <n>, ...`.

## Check the connector before blaming the model

`wfpy connectors` lists the connectors and says which are available; one is available when
its command is on `PATH`. The ACP SDK (`agent-client-protocol`, imported as `acp`) has to be
one this wfpy runs on, and `pip` holds it to the range the `agent` extra gives. A mismatch
fails at the first prompt, not at import: wfpy 1.1.0 on SDK 1.0 gave
`ImportError: cannot import name 'text_block' from 'acp'`.
