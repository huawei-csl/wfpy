---
name: wfpy-actor-authoring
description: "Write one wfpy node correctly - a @task, @tool, @source or @viewer, its fields, ports and actions, and the Schedule and Priority that say which action fires. Covers what a run refuses and what fails silently: a firing sends a value on every port it produces, a returned dict is a port map, a value is of its port's type, a guard returns True or False and changes nothing, a field with a default is state not a parameter, File ports need ext=, a @source emits a File object, an action left out of a schedule never fires. Use when adding or fixing a single actor, or when a task has several actions. Triggers: write a task, add an actor, @task, @tool, @source, @viewer, Port, action, guard, schedule, priority, action selection, state machine, produces, consumes, actor state, constructor parameter."
---

# Writing one wfpy actor

A rule a node breaks is an error that stops the run: at its class, as the workflow is
built, or at the firing. The message names the node, what is wrong and what to write. What
still fails without a word is said to be so below, with the evidence, so that you can check
it rather than trust it.

## Fields: a default decides what the field *is*

```python
@task
class Prepare:
    run_mode: str          # no default -> CONSTRUCTOR PARAMETER: Prepare(run_mode="sim")
    timeout_s: int = 900   # default     -> PER-ACTOR STATE, not a parameter
    _n: int = 0            # leading _   -> per-actor state
```

`Prepare(run_mode="sim", timeout_s=5)` raises
`TypeError: Prepare() got unexpected parameter(s): 'timeout_s'`, and `Prepare()` raises
`TypeError: Prepare() missing required parameter 'run_mode'`. **A parameter with a default
is not expressible.** Decide which you want and write it that way.

State is per instance: each instance starts from its own deep copy of the default, so
`_history: list = []` is not shared between two nodes of the class, as a plain class
attribute would be. What the default cannot do is differ between two nodes; that takes a
parameter.

A parameter keeps the value the node is made with: an action that writes one
(`self.run_mode = "hw"`) fails the run (`prepare.run changed self.run_mode, a parameter of
the node. ...`). Keep what changes in state. Not caught: a change inside the value
(`self.paths.append(...)` on a list given as a parameter), or one the workflow's body makes
once the node is there (`p.run_mode = "hw"`): give the value where the node is made.

## Actions: a returned dict is a port map

**An action sends one value on every port of its `produces`, at every firing.** A dict it
returns is read as `{port: value}`, with one output port as with several. So a dict with no
key for a port, or with a key that is no port the action sends on, fails the firing and
stops the run:

```python
@action(consumes={"Kernel": 1}, produces={"Job": 1})
def prepare(self, kernel: str) -> dict:
    return {"kernel": kernel, "name": "x"}      # WRONG: no "Job" key
```

```
Error: prepare.prepare returned a dict with no value for its port "Job". See line 12 of
flow.py. wfpy reads a returned dict as {port: value}, and its keys are "kernel" and "name".
To send the dict itself, return {"Job": value}.
```

Three correct shapes:

```python
return JobSpec(kernel=kernel, name="x")         # a frozen dataclass token
return {"Job": JobSpec(...)}                    # explicit port map
return str(path)                                # a plain value, for a scalar port
```

A port whose token *is* a dict (`Port[dict]`, `Port[Map]`) gets it only through the port
map: `return {"Out": {"name": "x"}}`.

With **several** output ports, return the dict. Two more shapes are accepted, and neither
says which port gets what: a tuple or a list is handed out by position, in the order
`produces` names the ports, and must have a value for each; any other value is sent to
**every** port.

**A firing sends on every port it produces.** One that leaves a port out fails: its consumer
would wait for ever. When there may be nothing to send, do not fire:

- a node that sends some values and then stops has a guard that says when there is one more
  (`@guard(lambda self: self._sent < self.n)`), or a schedule; one that sends one file is
  a `@source`;
- an outcome with two exits is two actions, a guard for each and one port in each
  `produces` (see `Decide` below). An action that keeps its result inside has no
  `produces`, and returns nothing.
- a value that is sometimes unavailable is sent as a fallback (a stub file, or a note).

**`None` is a value, never "nothing to send".** On a port whose type takes it
(`Port[str | None]`, `Port[object]`, `Port[Any]`) it is a token, and it fires the consumer,
whose port declares it too. On any other port it fails the firing (`look.go returned None for
its port "Found", which takes str. ...`). An action that comes to its end returned `None`: one
whose code returns nothing at all, for a port that takes no `None`, is refused before the run.
Returning `None` does not end a source: on a port that takes it, a `None` goes out at every
firing, for ever. Give the source a guard that turns `False` after its last value.

An action with no `produces=` sends nothing, so one that returns a value is refused.

Use **frozen dataclasses as tokens**, not dicts. A dataclass arrives as a dataclass equal
to the one sent; a dict invites the rule above.

### A method named `action` needs its return type

A task with no `@action` and one method named `action` has that method as its action, its
inputs taken from the parameters in port order. It sends **only if the method has a
return annotation**.

```python
def action(self, In):            # WRONG: a firing that returns a value fails the run
    return In.upper()

def action(self, In) -> str:     # sends on every output port
    return In.upper()
```

wfpy warns of the first where the class is made (`Show.action says no return type, so wfpy
takes it to send nothing, and Show.Ports.Out is never written. ...`), and refuses it there
when the source shows that it returns a value (`return [In]`). Prefer `@action` with `consumes` and
`produces`: it says the rates.

## Ports

```python
class Ports:
    Kernel = Port[str](direction="in")
    Report = Port[File](direction="out", ext=".md")
```

- `Port[...]()` defaults to `direction="inout"`, and the name then decides: `out`,
  `output`, `result`, `report` and `summary` are outputs, every other name is an input.
  A port named `Verdict` with no direction is an input. **Always state the direction.**
  A port without `direction="in"` or `direction="out"` is deprecated: wfpy warns of it
  at the line that declares it (a `FutureWarning`), and wfpy 2.0 will refuse it.
- **Declare the type a port really gives or takes.** wfpy compares the two types of every
  connection, and a workflow that connects a `Port[str]` into a `Port[int]` does not start.
  See `wfpy-graph-composition` for what goes with what.
- **Declare `ext=` on every `File` port, and return a path that ends in it.**
  `Port[File(ext=".md")]` says the same as `Port[File](ext=".md")`; give it once, since
  two that differ are refused when the class is made. The copy
  wfpy makes of a file a task returns keeps that path's own suffix, and `ext` names it
  only when the path has none. Measured on ports of one task: `ext=".md"` handed `a` came
  out `writer__Bare__0.md`, `ext=".md"` handed `b.txt` came out `writer__Suffixed__0.txt`,
  and no `ext` handed `c` came out `writer__NoExt__0`. At a workflow boundary `ext` is the
  only thing that names the copy (see `wfpy-graph-composition`). What the IDE hands to an
  editor or a viewer command is that filename, so a correct run with no suffix opens as
  plain text. On an `@agent`, `ext` names the file wfpy writes and reaches the prompt as
  `Port (format: json)`.
- **The rest of a copy's name is wfpy's, `<node>__<port>__<firing>`**, for a file the task
  found outside the run as for one it made: `inputs/photos/teapot.png` sent on `Images` by
  the node `folder` reaches the next node as `work/folder__Images__0.png`. A node that needs
  the file's own name gets it on a port of its own. A file already in the run's work folder
  is not copied: it reaches the next node as it is, its name kept.
- **A task that makes a file writes it in its run's folder**, which `wfpy.run_out_dir()`
  gives the firing as a `Path`, under `wfpy run`, `run()` and a resume alike (a resume is a
  run of its own, with a folder of its own), in a nested workflow too. Call it in the action
  itself: a thread the action starts does not have it, so pass the path on. The current
  folder is the one the command was typed in, not the run's. Write under
  `run_out_dir() / "work" / <a folder of the task's>` to have the file handed on by its own
  name (the work folder is elsewhere only with `--work-dir`). A `@tool`'s process finds the
  same folder in its own environment variable `WF_RUN_OUT_DIR`. A `@tool` has no terminal
  (`/dev/tty` fails, stdin is empty) unless it is given it with `inherit_stdio=True`: then
  it shares wfpy's terminal, and the terminal's Ctrl-C reaches it too. A task reads
  `run_out_dir()`, not `os.environ["WF_RUN_OUT_DIR"]`: the process's variable, which `run()`
  still sets, names only the run started last when two runs are at once in one process.
- **A value is of the type its port declares**, or the firing fails: text on a `Port[int]`
  (`count.Out takes int, and was given the text "4". ...`), a number on a `Port[File]`.
  A `File` port takes a `File`, a `Path` or a path as text, and the file need not be there.
  An `int` is a `float` too; a `bool` is no number. A list is held to be a list, and its
  items are not looked at. `Port[object]` and `Port[Any]` take anything. Not checked: a
  Python value given to `run(inputs=...)`, which goes in as it is unless it is text.
- An output port **broadcasts**: wiring it to three consumers gives each its own copy of
  the token. An input port takes **one** connection: a second one is an error, and the
  workflow does not start. For two producers, give the node an input port for each; see
  `wfpy-graph-composition`.
- **A token is a value of its own.** It is copied as it is sent and again for each task
  that reads it, so changing a list after it was sent, or the list an action was given,
  changes nothing another node reads. A number, text, `bytes`, a path, a date and a tuple of
  these go as they are. A class is copied by `copy.deepcopy`'s rules; one whose `__deepcopy__`
  returns `self` says its values never change, and is not copied (a large value that is
  only read). A copy is not the same object: mark the end of a stream with `None` (on a
  `Port[str | None]`), an enum member or a bare `object()`. An instance of a class is not found by `is`, nor by `==`
  unless the class has an `__eq__` (a dataclass has one).
- **A value that cannot be copied stops the run**: a generator (send a list of its items),
  an open file (send its path), a picture opened from a file of several frames, as an
  animated GIF (send its path), a lock, a socket, a database connection, or an object that
  holds one (make it in the node that uses it).
- One firing emits exactly **one** token per output port, so a count in `produces` is 1:
  `{"Out": 2}` is refused where the class is made. To send several values, send one a
  firing, or send them as one list. A count in `consumes` is 1 or more; an action that
  reads no port has `consumes={}`.
- **An action that reads no port has a guard, or a schedule that leaves its state.** With
  neither it would fire for ever, and it is refused before the run (`Tick.go would never
  stop firing: it reads no port and has no guard. ...`), one that only sets a field too.
  One that goes on until Ctrl-C, or ends by what it calls (`next(self.items)`, a helper
  that raises), says so with `@guard(lambda self: True)`.
- **A key of `consumes`, `produces` or a returned dict names a port of the node.** One that
  names none is an error (`Count.add consumes "Inn", which is no port of Count. See line 9
  of flow.py. Its input port is "In".`). A base class may name ports that only its
  subclasses declare: it is the node that is held to its keys.
- A `@task` with ports needs an action. One with none is refused as its node joins the
  workflow, not at its class, since a base may leave its action to a subclass.

## Which action fires: a schedule, then guards, then a priority

A task with several actions may have more than one ready. The model resolves it in three
stages:

1. **Eligible**: allowed by the task's `Schedule` in the state it is in (every action,
   when there is no schedule).
2. **Activated**: eligible, its tokens are there, and its guard passes.
3. **Firable**: activated, with no activated action above it in the task's `Priority`.

When several actions are firable, the model does not say which fires. This runtime takes
the one declared first, and that is not something to build on: moving a method up in the
file would change what the task does. Say the order with the two declarations below, and
keep guards for what depends on the token.

### Prefer a `Schedule` for what happens in sequence

A schedule is a finite state machine on the task: a nested class with an `initial` state
and `(state, action, next_state)` transitions. In a state, only the actions with a
transition out of it can fire, and firing one moves the task to its next state.

```python
@task
class RunKernel:
    class Ports:
        Initial = Port[str](direction="in")      # from the boundary
        Retry   = Port[str](direction="in")      # from the feedback edge
        Result  = Port[Outcome](direction="out")

    class Schedule:
        initial = "fresh"
        transitions = [
            ("fresh",   "from_initial", "looping"),   # the first kernel, once
            ("looping", "from_retry",   "looping"),   # then only what comes back
        ]

    @action(consumes={"Initial": 1}, produces={"Result": 1})
    def from_initial(self, kernel): return self._run(kernel)

    @action(consumes={"Retry": 1}, produces={"Result": 1})
    def from_retry(self, kernel): return self._run(kernel)
```

Reach for it whenever a guard would test a field that only records where the task is
(`_started`, `_phase`, `_done`). Such a field is a schedule written by hand: every action
that moves the task has to set it, and the one that forgets fails without a word. A
schedule is also data: `wfpy plan --format graph` prints it under the node's
`meta.schedule`, so the phases of a task can be read without reading its actions.

A schedule is the latch of a node with no input too. One transition out of the initial
state, `("armed", "emit", "spent")`, and an action that consumes nothing fires once
instead of without end.

### Give a state with several actions a `Priority`

`rules` is a list of groups, each a list of action names from high to low. An earlier
group outranks a later one, and an action in no group ranks below every listed one.

```python
@task
class Decide:
    budget: int                 # a parameter
    _rounds: int = 0            # state: a counter, not a phase

    class Ports:
        Result = Port[Outcome](direction="in")
        Retry  = Port[str](direction="out")
        Done   = Port[Outcome](direction="out")

    class Schedule:
        initial = "deciding"
        transitions = [
            ("deciding", "accept",    "done"),
            ("deciding", "ask_again", "deciding"),
            ("deciding", "give_up",   "done"),
        ]

    class Priority:
        rules = [["accept", "ask_again", "give_up"]]

    @action(consumes={"Result": 1}, produces={"Done": 1})
    @guard(lambda self, r: r.ok)
    def accept(self, r): return r

    @action(consumes={"Result": 1}, produces={"Retry": 1})
    @guard(lambda self, r: self._rounds < self.budget)
    def ask_again(self, r):
        self._rounds += 1
        return r.kernel

    @action(consumes={"Result": 1}, produces={"Done": 1})
    def give_up(self, r): return r          # no guard: what is left
```

Three actions read the same port in the state `deciding`, and the priority makes them a
case statement: the guards may overlap, and the last action needs none. Without it each
guard has to exclude the others by hand (`not r.ok and self._rounds < self.budget`, then
`not r.ok and self._rounds >= self.budget`), and the first one that drifts leaves two
firable actions, or none. A state with one action needs no priority.

`done` has no transition out of it, so the task ends there: one decision a run, and a
result that arrives later is left in its queue. A task that serves a stream sends its
exits back to `deciding` and resets its counter there.

### What a schedule and a priority do not check

- **An action in no transition never fires.** A schedule lists what may fire. Adding an
  action to the class and not to `transitions` adds nothing, with no error.
- **State names are not checked.** A next state that is spelled wrong is a state with no
  way out. Measured with `("ready", "go", "raedy")`: three tokens in, one firing, and the
  task never fired again.
- What does raise, when the class is made: an `initial` that no transition starts from (the
  task would never fire), an action name the class does not have
  (`TypeError: X.Schedule references unknown action 'nope'`, and the same for `Priority`),
  two transitions for one state and action, and `rules` written flat (`["a", "b"]` where
  `[["a", "b"]]` is meant).
- Both are for the actions of a `@task`. An `@agent` has no actions to order.

### Guards

A guard takes the tokens its action would consume, and says whether this action is for
them: `@guard(lambda self, outcome: outcome.ok)`.

**It returns `True` or `False`.** Any other answer fails the run (`The guard of gate.passes
returned a list, not True or False. ...`): write the test out, `len(self._queue) > 0`,
`found is not None`. So does an error it raises, with its traceback, as an error of an
action does.

**It changes nothing.** A guard is called to *test* the action, not to fire it, and it is
called again on every pass of the scheduler while the token waits (measured: three calls
for one token). One that gives a field of its node another value fails the run (`The guard
of gate.passes changed self._rounds, and a guard changes nothing. ...`). Count in the
action, on the way round. Not caught: a change inside a value (`self._seen.append(...)`), of
a class attribute or of a global. The value it reads is a copy: what it does to that, no
action and no other node reads.

## Choosing the decorator

- **`@task`** for anything that can fail. A `@tool` raises on non-zero exit
  (`RuntimeError: External tool 'sh' (actor 'f') exited with code 3`) and aborts the whole
  graph, which prevents a gate from routing the failure into a repair loop. Run the
  fallible thing as a subprocess inside a `@task` and return its outcome as a token.
- **`@source`** for the head of a run: no inputs, so nothing can trigger it and nothing can
  stop it, and wfpy writes the emit-once latch (a plain method named `action` is never
  called there, and wfpy warns of it; one under `@action` replaces the latch). Its `path` is a **parameter**, so one class
  serves many files.
- **`@viewer`** is a sink: no output port (one is refused where the class is made), no
  action of its own (a method it has for one is never called, and wfpy warns of it), and it
  opens a file **on disk**. An upstream task must have written that file, so the port is
  `Port[File]`, never a string that only exists in memory. A viewer class holding no state
  can be instantiated several times, once per artifact to show.

## When the generated artifact is itself a checker

Before a generated checker can reject candidates, exercise its production entry point
with the real input format. Give it a known-good fixture and a known-bad fixture
and assert both verdicts. This catches checkers that reject valid output as well as
checkers that pass everything.

If either control fails, route the failing fixture, expected verdict and observed
diagnostic to the checker author. Keep the candidate repair budget for failures
reported by a checker that passed its controls.

## A @source emits a File object, not a path

`wfpy/types.py` says a `File` value is "simply the resolved path string", but that is only
true of tokens the runtime *materialises*. A `@source` emits its configured `path` as the
`File` **dataclass**, and `Path(token)` on it raises (the first wording from Python 3.12,
the second before it):

```
TypeError: argument should be a str or an os.PathLike object where
__fspath__ returns a str, not 'File'
TypeError: expected str, bytes or os.PathLike object, not File
```

This is deliberate: the runtime recognises a re-emitted configured path and leaves it
alone, so a source file's sibling imports keep resolving instead of being copied into a
work dir. **Coerce with `Path(str(token))` in every node that can receive a file token.**
`File.__str__` returns its path, so that handles `File`, `str` and `Path` alike. A
`Port[File]` output can legitimately feed a `Port[str]` input once the consumer coerces.
