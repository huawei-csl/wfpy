# wfpy sidecar

The sidecar is a JSONL service that applies semantic diagram edits to Python
workflow source using libcst. It reads one JSON object per line on stdin and
emits one JSON response per line on stdout.

## Run

```bash
wfpy-sidecar
```

## One-shot helper

```bash
wfpy-sidecar-op --file workflow.py --op wfpy.createNode --args '{"workflow": "MyWorkflow", "type": "TaskA", "name": "a1"}'
```

## Request format

```json
{
  "file": "path/to/workflow.py",
  "op": "wfpy.createNode",
  "args": {
    "workflow": "MyWorkflow",
    "type": "Doubler",
    "name": "d1",
    "params": {"factor": 2}
  }
}
```

## Response format

```json
{
  "status": "ok",
  "file": "path/to/workflow.py",
  "revision": "sha256:...",
  "message": "ok"
}
```

A request that is refused has `"status": "error"`, a `message` for a person and
a `diagnostic` with its `code`; nothing is written. Two refusals say which field
of an `@agent` they are of, so that an editor shows them beside it:

| `code` | When | Fields |
| --- | --- | --- |
| `invalid_agent` | wfpy's decorator would refuse the class as the edit leaves it, and took it before | `entity`, `exception`, `file`; `argument` and `option` |
| `invalid_expression` | a value is not Python | `expression`, `details`; `argument` |

`argument` is the argument of the decorator, as the file or the edit spells it
(`prompt`, `skill`, `claudeAgent`, `options`), and `option` the key of
`options` (`steps`, `negative_prompt`, `roles`). `option` is there only where
the refusal is of one option. Both are absent where the refusal is of no one
argument: the ports of the class, or a value that is no argument's.

## Which text of a file an edit is made on

The id of a block is its number in the workflow's body (`block:1`). Where the file
has changed since a diagram was drawn, that number may be another block's, so an
edit says which text of the file it was made on:

- Every drawing has a word for the text of each file that its workflows are written
  in, in the graph's `meta`: the graph of `wfpy plan --format graph`, with any of its
  options, and the one of `exportWorkflowGraph`.

  ```json
  "meta": {"sourceRevisions": {"/path/to/flow.py": "sha256:...", "/path/to/child.py": "sha256:..."}}
  ```

  The path is the one that the `source` of the frames has. The graph of the whole
  has the files of its nested workflows too, where the drawing has those
  (`--hierarchy`, `children`), and the graph of a nested one has its own.
- It is the word of the text that is drawn, read before the file is imported. So a
  file that is saved while it is being drawn has the older word, and an edit made on
  that drawing is refused. All that the drawing shows of a file is of that one text:
  its nodes, their lines and expressions, its frames and the parts that were not built.
- An edit gives the word of its file back as `expectedRevision`, in its `args`. Every
  op that edits takes it, and so does `checkConnection`. Where the file is another by
  then, nothing is written, and the answer is an error with the `code`
  `concurrent_source_modification`, the fields `expectedRevision` and
  `actualRevision`, and this message:

  ```text
  The file has changed since this diagram was drawn. Wait for the new drawing, then try again.
  ```

- The `revision` of every answer is the word for the file as it is after the op. An
  edit that follows another, before the new drawing is there, gives that one.
- An edit without `expectedRevision` is made on the file as it is.

The word is `sha256:` and the SHA-256 of the file's text as UTF-8, without a byte
order mark and with `\n` line ends. Compare it, and do not compute it. A workflow of
an installed package has no entry, nor has one that a program of your own imported
and exported.

## Supported ops

### Workflow graph export (nested)

`wfpy.exportWorkflowGraph` returns the selected workflow graph and, when
possible, recursively includes nested workflow children under `children`.

- Same-file nested workflows are discovered automatically.
- Imported nested workflows are resolved from `from ... import ...` statements
  to local module files and exported recursively.
- Recursive references are guarded to avoid infinite loops.

The graph is read from the source and nothing is run, so it is there for a
file that does not import. It is one a reader can draw:

- `nodes` lists the workflow's own inputs and outputs first (inputs by name,
  then outputs by name), then the instances, in the order written. An
  instance is a call assigned to a name: `a = A()`, or each of
  `a, b = A(), B()`. `wfpy plan --format graph` and the drawing of a file that
  does not import list them in the same order.
- Every node has `ports`. An instance's are those its class declares in
  `class Ports:` (a nested workflow's `inputs` and `outputs`), followed
  through the project's imports, then any port a connection names that the
  declaration does not have. A port that declares an extension, by `ext=` or
  by its type (`Port[File(ext=".png")]`), says it as `ext` beside its `type`
  (`"type": "File", "ext": ".png"`), as the runtime's graph does; one written
  by a name (`ext=PNG`) is not followed, and a port of none has no `ext`.
- The `id` of a port is the `portId` an edge ends on, so each end of each edge
  is a port of a node of the graph, and no two ports of a graph share an id.
  A port of a node is `n:<node>:p:<port>`, the workflow's own `wf:<port>`. A
  workflow may have an input and an output of one name (an image in, an image
  out). Only then does the id say the side: `n:<node>:in:p:<port>` and
  `n:<node>:out:p:<port>` on a node of that workflow, `wf:in:<port>` (its
  input) and `wf:out:<port>` (its output) inside it. A workflow's own port
  whose name holds a `:` always says its side (`wf:in:a:b`). Take the name of
  a port from its `name`, not from its id. This holds for a file no run takes
  too: two inputs of one class with one `name=`, which wfpy refuses where the
  class is made, are drawn as two ports, each with an id of its own.
- A port has a name and an attribute, one word unless the class gives the
  name: `A = Port[str](name="X")` is reached as `node.A`, and drawn as `X`. An
  action's `consumes` and `produces` may use either word, and where a word is
  one port's name and another's attribute it is the name. The edits that
  rename or delete a port read those keys the same way. `name` is the name.
  The `<port>` of the id here is the attribute (`n:<node>:p:A`), and in `wfpy plan --format graph`
  the name. Two attributes of one port (`Input = In` in `class Ports`) are
  that port, drawn once.
- `wfpy plan --format graph` has ids of its own, by the same rule:
  `port:<node id>:<port>`, and for a name on both sides
  `port:in:<node id>:<port>` and `port:out:<node id>:<port>`. An edge's id is
  made of the ids of its ends. The queues of a run, its trace, its checkpoint
  and its journal are named `a.Image-->b.Image` as before: the arrow says the
  side.
- `wfpy plan` runs the code of the file, and prints the document on stdout. What the
  file prints while it is imported, and its workflow's body while the graph is built,
  goes to stderr. With `--output`, where the document goes to a file, it stays on
  stdout.
- `wfpy plan --format graph` says each `if` and each `for` of the body as a
  frame, in `subgraphs` ("The frames of an `if` and a `for`" below). The
  `scope` of a node is the frame it is in, and its `id` does not change.
- An end written as a string is a port of the workflow, whatever the string
  holds, as in a run: `connect("a.b", up.In)` starts at the port `a.b`, not at
  a port `b` of a node `a`. An edit is read the same way: `"a.b"` in quotes,
  `wf:a.b` or `{"type": "workflow", "name": "a.b"}` is the workflow's port,
  and the expression `a.b` is the port of a node.
- `getattr(a, "Out")` is the end `a.Out`, in every reading. An end that only
  a run can say (`getattr(a, NAME)`, `ends["x"]`, an f-string, `src` of
  `src = a.Out`) is not drawn, nor is a port made of its text: the graph says
  the connection is missing, as a warning in its `errors` (`"severity":
  "warning"`, code `end_not_read`, at the line of the `connect()`: "The
  connection at line 20 is not drawn: `getattr(a, NAME)` says which port only
  when the file runs."), and so does each node the connection is known to be
  on, in its `metadata.diagnostics`. The document of a file that does not
  import says the same. The runtime's graph draws them all.
- A node given for one of its ports (`connect("In", a)`), or a value that is no
  port (`connect("In", 3)`), is refused by a run. Where the source shows that
  every run refuses it, the graph says so in the run's words, as an error of
  code `node_not_port` or `not_a_port` at that line, on the node too, and is
  `partial`. So it does of a `connect()` not given a source and a target
  (`connect(a.Out, to=b.In)`), code `wrong_arguments`, on each node it names.
- A connection is drawn, and edited, by whatever name the file has for wfpy's
  `connect` (`wfpy.connect(...)`, `from wfpy import connect as link`, `link =
  connect`, an import in the body), and wherever a statement makes it: `c =
  connect(...)`, `return connect(...)`, two of a tuple, a comprehension over a
  list written out. Where only a run says whether, or how often, a statement
  makes it (`many and connect(...)`, a comprehension over a name), or whether
  the name is wfpy's, it is not drawn, and the graph says so with a warning of
  code `block_not_read` at that line. The connections of a workflow that the
  called function defines (`stage(3)()`) are of that workflow's own graph, and
  are no reason to say it.
  `deleteEdge` and `deleteNode` refuse to take out one of the connections that
  one comprehension makes (code `edge_not_alone`).
- The statements of the builder's own body are read, with those of its `if`s, of
  its `for`s and of a `with` block, and those of a helper function of the project
  it calls, never a `while`, a `try` or a `match` block: a node made or a
  `connect()` written inside one is not in the graph, though a run makes it.
- The `if`s and the `for`s of the body are in `scopes`, as `wfpy plan --format
  graph` has them in `subgraphs` ("The frames of an `if` and a `for`" below), with
  the ids that the nodes and the edges have here. A workflow that has none of them
  has no `scopes`.

```json
{
  "nodes": [
    {
      "id": "wf:input:A", "nodeId": "wf:input:A", "kind": "wf-input",
      "label": "A", "scope": "scope:root",
      "ports": [
        {"id": "wf:A", "name": "A", "direction": "out", "type": "int", "role": "data"}
      ]
    },
    {
      "id": "scale_a", "nodeId": "n:scale_a", "kind": "task", "ref": "Scale",
      "args": [], "kwargs": {"scale": "2"}, "scope": "scope:root",
      "ports": [
        {"id": "n:scale_a:p:In", "name": "In", "direction": "in", "type": "int",
         "role": "data", "location": {"file": "/abs/path/to/workflow.py", "line": 39}},
        {"id": "n:scale_a:p:Out", "name": "Out", "direction": "out", "type": "int",
         "role": "data", "location": {"file": "/abs/path/to/workflow.py", "line": 40}}
      ]
    }
  ],
  "edges": [
    {
      "id": "e1", "edgeId": "e:wf:A->n:scale_a:p:In", "scope": "scope:root",
      "from": {"kind": "workflow", "port": "A", "portId": "wf:A"},
      "to": {"kind": "node", "nodeId": "scale_a", "port": "In", "ref": "Scale",
             "portId": "n:scale_a:p:In"}
    }
  ]
}
```

A workflow input has direction `out` and an output `in`: inside the workflow
an input is where tokens come out. A port whose direction the source leaves
open (`Port[int]()`) is an output by the names `out`, `output`, `result`,
`report` and `summary`, and an input by any other, as at run time.

Such a port is deprecated, and the graph says so as the runtime does when the
class is defined. Every node of a class that declares one has a warning for
it under `metadata.diagnostics`, with the runtime's text and the place of the
declaration:

```json
{
  "id": "a", "ref": "Up", "kind": "task",
  "metadata": {
    "diagnostics": [
      {
        "severity": "warning", "code": "port_without_direction",
        "message": "Up.Ports.Out: a port declared without direction=\"in\" or direction=\"out\" is deprecated, and wfpy 2.0 will refuse it. wfpy takes this one for an output, by its name: write direction=\"out\" to keep that.",
        "location": {"file": "/abs/path/to/workflow.py", "line": 8}
      }
    ]
  }
}
```

A warning is no fault: the node is not `isErrored`, the graph is not
`partial` and has no `errors` entry for it. It is given for the classes of
tasks (`@task`, `@agent`, `@tool`, ...), whose ports the runtime reads by
name; a workflow written as a class gets it from the runtime alone.

For a connection such a port has the side its name gives, which is the side
it is drawn on and the direction the warning says to write: `Out = Port[str]()`
is a source and no target, and a port named otherwise is the reverse. A port
that states `direction="inout"` has the runtime's warning too, is drawn by its
name, and is taken on either side.

A direction written by a name (`direction=OUT`) is stated, and this reading
does not follow the name: the port is drawn by its name, no warning is given
for it, and no connection is refused for it.

A run refuses a workflow for a connection that breaks one of these rules, and
the graph says it as an error, in the run's words and at the `connect()`:

| Code | The connection |
|---|---|
| `invalid_source_direction` | comes from a port that only takes |
| `invalid_target_direction` | goes into a port that only gives |
| `port_not_declared` | names a port of the workflow by a string that is none of its `inputs=` (a source) or its `outputs=` (a target); a workflow that declares none of a side has those it connects |
| `type_mismatch` | joins two types that do not go together, or two extensions of which the source's does not end in the target's (a `.tar.gz` file goes into a `.gz` port, a `.gz` file into no `.tar.gz` port) |
| `second_producer` | goes into a port that has a connection: an input of a node of any kind, a viewer included, or an output of the workflow |
| `duplicate_connection` | joins two ports that are connected already |

The graph is then `partial`. The error is in its `errors`, in
`metadata.diagnostics` of the node the connection goes into (the output's own
node for an output of the workflow) and of its edge, and both have
`metadata.isErrored` and `metadata.errorMessage`. Every edge is still drawn, one
for two ports connected twice: that edge is the marked one. A connection that
breaks several of these rules is said once, by the first in the order a run
asks: declared, direction, type, one producer.

One in a helper function is said at the line of the body's call of the helper,
as the run says it.

Only what the source shows is said: nothing of a `connect()` in a block or a
helper this reading does not read, nor of one below a `return` or a `raise`,
which a run may not come to, and nothing of a port, a type or a
direction the source does not wholly tell (a class of an installed package, an
extension written by a name, `inputs=INPUTS`). The run says those. The document
of a file that imports (`wfpy plan --format graph --best-effort`) is the run's
own graph, and has them all.

The body is read in the order it runs, and a name stands, at each statement,
for the node it holds there: `q = p` makes `q` stand for `p`'s node, and a
name bound again (`p = Up()` once more, further down) for the new one,
so that each `connect()` is on the node it names when it runs. Each node
is named as the run names it, by one rule: the name the statement that makes
it binds it to (`p = Up()`, `p: Up = Up()`, `(p := Up())`, `a = b = Up()`
gives `a`, `e = helper(8)` where the helper returns the node it makes, or a
name it binds that node to), never a later second name (`q = p`, a loop
variable, a tuple). Where that name no longer holds the node at the end of the
body, or the statement binds no single name (a `for`'s list, a call's
argument, a tuple), the node takes, of the names that hold it at the end, the
one bound first in the body's text; with none, the name the runtime made it
with (`up`, `up_1`, ... by class; a name the body writes wins, and such a node
is numbered on). A global or a nonlocal is no name of the body's. A name bound
or deleted inside a `while`, a `try` or a `match` is one this reading does not
follow (a name only read there is not): a node whose name depends on one has
its name withheld (it is called by the name it was made with, and its
`metadata.nameWithheld` and a diagnostic of code `name_withheld` say which name
and where), and an edge written through such a name ends on that name, on no
node. So has a node that a run gives one name or another by the `if`s and the
`for`s it goes through, or one number or another (`x_1`): how many nodes a `for`
makes is a run's to say. A node made in the `connect()` itself
(`connect(Src().Out, p.In)`) or in a `for`'s list (`for x in [Up()]:`) is a node
of the graph.

**The `if`s and `for`s of the body.** Nothing is run, so every arm of an `if` is
drawn, its lines read as the body's own. The body of a `for` is drawn once, as its
first turn has it: one node for each call in it, with the name that a run gives the
first of them. Where the header writes a list or a tuple out (`for x in (a, b):`,
with `enumerate` and `zip` too), the connections of each item are drawn. A
connection from one turn to the next is not: here the two are one node.

- A name that two parts bind is a node for each. Both have the name as their
  `label`, and the part in their `id`:

  ```python
  if fast:
      model = Small()       # id block:1.then:model, label model
  else:
      model = Large()       # id block:1.else:model, label model
  connect("Text", model.In)   # two edges, one to each
  ```

  Their `nodeId` is `n:block:1.then:model`, a port of them
  `n:block:1.then:model:p:In`, and the end of an edge says the `label` too. In the
  plan of a file that does not import their ids are
  `node:scope:root:block:1.then:model`. A node whose name no other part has is
  `model`, as a run has it.
- Below a block, a name may hold what one part gave it, or another, or what it held
  above, and a connection that uses it is drawn to each. Names that go together are
  kept together: of `a, b = A(), B()` in one part and `a, b = C(), D()` in another,
  `connect(a.Out, b.In)` is two edges and not four. Where a part gives the name what
  only a run can say, the graph says so beside them, a warning of code
  `end_not_read`: "This drawing may lack a connection at line 20: ...".
- A part that ends in `return`, `raise`, `break` or `continue` gives nothing to the
  lines below it.
- A line in a part is not one that every run comes to, so nothing of it is an
  error: what a run would say there is a warning or is not said, and neither is a
  second producer of a port among such connections.

Other blocks are not read, since the file does not run: a `while`, a `try`, a
`match`, a `with` written on one line, a `def` or a `class` written in the body,
and an `if` or a `for` inside one of these, or in a helper function. The block of
any other `with` is read, as lines of the body, and so is a helper function a
statement calls ("Helper functions" below). Where a block that is not read writes
anything of the graph (a `connect()`, or a call that may make a node, as below),
the graph says so: one warning in its `errors` (`"severity": "warning"`, code
`block_not_read`, at the block's line: "The connections written in the `while` at
line 20 are not read without running the file: this drawing may lack them."),
which does not make the graph `partial`, and the same code in
`metadata.diagnostics` of each node the block uses by a name that holds it there.
Nothing is drawn for such a block: no node, no edge. A block that writes nothing
of the graph says nothing. The runtime's graph, which runs the body, has none of
these. The document of a file that does not import (`wfpy plan --format graph
--best-effort`) says the same, in its `errors` and in the nodes'
`meta.diagnostics`.

**Helper functions.** A function of the project that the body calls
(`wire(a, b)`) is read once for each call. Its parameters stand for what that
call gives them, bound as Python binds them: by position, by keyword, a
default where the call gives none. So the graph has an edge between the nodes
of the body for each `connect()` a call makes, whatever the helper calls them:

```python
def wire(x, y):
    connect(x.Out, y.In)

@workflow
def flow():
    a, b, c, d = Src(), Dst(), Src(), Dst()
    wire(a, b)          # a.Out -> b.In
    wire(y=d, x=c)      # c.Out -> d.In
```

A helper may make nodes and return them, call another helper, be given a port
(`wire(a.Out, "Out")`), and be a method, or a function of another file of
the project. `line(locals())` is read too, with
`n = SimpleNamespace(**nodes)` and `n.a.Out` in the helper. An edge's
`location` is the helper's own `connect()`.

A call that is not known is not guessed. Its connections are left out, and
the graph says so with one warning, `block_not_read`, at the line of the
body's call ("This drawing may lack the connections of `wire(...)` at line 20:
they are not read without running the file."), and so do the nodes it is given
("This node may lack connections: those of `wire(...)` at line 20 are not read
without running the file."). So it is for:

- a call with a spread (`wire(*pair)`), and one a run may not make (`many and
  wire(a, b)`);
- a helper that calls itself, is a context manager (`with wiring(a, b):`) or
  is defined twice in the branches of an `if` or a `try`;
- a helper under a decorator, but `functools.wraps(...)` and a function of the
  project that gives back the function it is given (`return f`);
- a helper of another file that makes a node;
- a lambda, a class whose `__init__` connects (`Pair(a, b)`), `super().wire(...)`,
  a function imported in the body, and a function that is given a helper, or
  `connect`, to call (`partial(wire, a)`, `map(connect, ...)`);
- a function or a method that the file may put another in the place of
  (`kit.wire = other`, `setattr(...)`, `patch.object(...)`);
- a node the helper takes from a list or gives a name in a block, and what a
  helper writes below an `if` that may have returned, or in a
  `with suppress(...)`;
- a helper past the 1,000th that one workflow's body calls, through the
  helpers it calls.

A helper that may give `None` or the node it makes (`if n < 1: return None`,
then `return Dst()`) is drawn with that node, and a decorated one with the
node its own code makes; where several `return`s make one, it is the last.
Where a name of the body holds what only a run says, a run may call one of
the nodes by that name: the node says so (`name_not_sure`). A warning of a
line in another file names the file ("at line 7 of kit.py").

Three forms are left out with no warning, since the file's text shows no call
of a function that connects: a property that connects (`kit.wired`), an
operator of a class of yours (`kit >> b`, by its `__rshift__`), and a name that
`exec` makes.

An end on what an object holds (`n.first.In`, `nodes[0].In`) is read only for
such a `SimpleNamespace`, `dict(...)` or `locals()` that nothing changes.
Otherwise the connection is left out with the warning `end_not_read`: which
node it is, only a run says.

A call of the body is a node of this reading only where it can make one,
read without importing anything, from what its name is bound to
(`_unread_blocks.Reader.makes_node`, the reader of the blocks above, so that
what a block's warning counts as a node is what is drawn outside a block).
It makes one: a class or a function with wfpy's `@task`, `@agent`, `@tool`,
`@viewer`, `@streamblocks`, `@workflow`, `@source` or `@context`, a class
derived from one, a function of the project that writes the graph itself (a
helper, a factory), a workflow called by its name or an alias, the call of
what a factory returns (`factory(...)()`) where the factory makes a node's
type. It makes none,
and is no node: a builtin (`len`, `dict`, `open`), a name of the standard
library (a function, a class such as `Path`, a module's attribute such as
`os.getcwd`), wfpy's own names that are no node's type (`Port[str](...)`), a
method of a value (`home.join(...)`, `Path("x").with_suffix(".y")`), a class
or a function of the project that is no node's type and writes nothing of the
graph (a dataclass, a plain class, `plain(2)`). Such a name is no node
anywhere: no edge is drawn through it, no name is withheld for it, it is not
among the names the edit ops know, and an edit that names it (`connect` and
`checkConnection` by an expression or an id, `updateNodeParameter`,
`deleteNode`, `renameNode`, `moveNode`) is refused with `unknown node: n`. Where
it is not known (a name a module outside the project and the standard library
binds, a name of the body called by itself, a module's name bound to anything
but a definition, a method of a node's type, which may be a factory), the call
is drawn as a node, since withheld it would drop its connections, of kind
`task` with the ports its connections name, and says so: a diagnostic of code
`type_not_read` in its `metadata.diagnostics` (in the document of a file that
does not import, its `meta.diagnostics`) names the name and why it is not
read. No type is guessed. These are read in the text the engine holds, and a
file of the project with a syntax fault in its repaired text, as the ports of
its classes are; in `errors`, a file's `syntax_error`s come before the
warnings.

Two ports of one side of a class cannot have one name: a connection could not
tell them apart, and wfpy refuses the class where it is made. The graph is
`partial` then, and says so in the words of the refusal, code
`port_name_shared`, in its `errors` and on each node of the class. Each of the
two is still drawn, with an id and the edges of its own.

A node is held to what its class declares, and the graph says each rule it breaks
as an error, in the words a run refuses the workflow with, at the action or the
class, in its `errors` and on each node of the class. The graph is `partial` then,
and the node is still drawn, with its edges. A node that a run may not make (its
helper may return before it, or give another; the body may end above it) has the
same words as a warning, and the graph has no error for it. Two codes:

- `action_key`: a key of `consumes` or `produces` that names no port of the class,
  or one of the other side;
- `node_rule`: an action that returns a value and sends on no port, or that returns
  nothing for a port that takes no `None`, one that reads no port and that nothing
  could stop, a count of `consumes` below 1 or of `produces` that is not 1, a
  schedule whose `initial` no transition starts from, a `@viewer` with an output
  port, a task with ports and no action, a port of an agent that takes a class of
  the project's own, which no reply can be, and an `@action`, a `@guard`, a method
  named `action`, a `Schedule` or a `Priority` of an `@agent` class, which no
  firing of an agent runs (the same words, alone, where the check of an edit reads
  the class: `agent_refused` or `agent_broken_by_edit`, whose `exception` is
  `NodeRuleBroken`).

Only a node is held to a rule its subclasses may meet: a class with `@task` may
name ports that its subclasses declare, or leave its action to them. The graph says
nothing of a class the source does not wholly tell: one with a decorator that is
not wfpy's, with a metaclass, with several bases or one from another package, or
one that another line changes; and nothing of an action whose keys are written by a
name. What only a firing can tell (a value of the wrong type, a port left without
one, what a guard answers) is the run's to say.

A class whose one method named `action` says no return type sends nothing: the node
says it as a warning, code `inferred_action_without_output`.

The codes of a graph's warnings: `port_without_direction`, `name_withheld`,
`name_not_sure`, `block_not_read`, `type_not_read`, `end_not_read`, for a class whose `action` wfpy
infers, `inferred_action_without_output` (it says no return type, so its outputs
are never written) and `inferred_action_reads_less` (it has fewer parameters than
the class has inputs, so it never reads some of them), `construct_gone` where a run
may not come to the call (below), and
`port_never_the_same` (a port asked whether it is True, False or another value or
port, by the word "is": it runs, and has one answer whatever is sent; on the
node the statement makes, else on the port's node).
The codes of its errors: `syntax_error`, `port_name_shared`, `node_not_port`,
`not_a_port`, `wrong_arguments`, `action_key`, `node_rule`, `construct_gone`,
`port_not_a_value` (a port compared, tested, computed with, or gone over by a loop, in a
workflow's body, or joined to another by `>>` or `<<`, which connects nothing; on the
node the statement makes, else on the port's node), and those of a refused connection
above.

A file written for an earlier wfpy may still call `if_()` or `loop()`, which are gone: a
branch is Python's own `if`, a loop its own `for`. A run stops at such a call, and the
graph says it there, in the run's words, code `construct_gone`: an error where every run
comes to the call, a warning where one may not (a call under an `if`, or below another
such call). Nothing is drawn for the call, and nothing more is said of the lines that use
what it would have given (`with c.then:`, `connect(c.result, p.In)`): those connections
are left out. What the file writes beside it is drawn.

Each node says where it is written in its `location` (`file`, `line`), here and in
`wfpy plan --format graph`: a node at the line that makes it, in a block of the body too
(the nodes that a `for` makes have one line), and a workflow's input or output where it is
declared. A node that a helper makes is at the line of the body that calls the helper.
The line that makes it, in the helper, is beside that: in `madeAt` here, which no other
node has, and in a plan in `meta.source`, which is the line that makes the node for every
node. A warning or an error of a node may be about another line, which is its own
`location` in `diagnostics`: a `node_rule` is at a line of the node's class. In the plan of
a workflow that a run refuses for a connection, the `location` of the node that has the
error is the line of that `connect()`, with a `column`.

A nested workflow's node says the `*args` and `**kwargs` its body ran with in
`meta.variadicParameters` (`name`, `variadic`: `positional` or `keyword`,
`type`, `value`, `expression`), read only: they are not in `parameters` or
`definitionParams`, whose every name an editor offers to set. `expression`
is the call's own text of the arguments each takes, in their order (`2, 3`;
`z=9`; `""` for none); it is left out where the source does not say which
arguments those are (`child(*xs)`, `**kw` for `**extra`) and for a node a
helper's call makes. The static export says the same entries in the node's
`metadata.variadicParameters`, without `value`, which only a run knows.
`updateNodeParameter` and `createNode` refuse to write one of them by its
name, with code `variadic_parameter` and a message an editor can show:
`rest=(4, 5)` written in the call is no value of `*rest` but one more keyword
for `**extra`.

`updateDefinitionParameter` edits a signature as Python reads it: a
parameter that exists is changed where it is, whatever its kind
(positional-only, positional-or-keyword, `*args`, keyword-only, `**kwargs`),
and its uses in the body are renamed with it; a new one goes where no call
binds otherwise (keyword-only, last, where the signature has `*args` or a
bare `*`; else the last positional-or-keyword parameter; one without a
default after a bare `*` written for it where a positional parameter has a
default). The edit accounts for every use of the callable's name in the
file, and of each class of the file that takes its `__init__` or its fields
from it: a use is either a call it binds (through the names bound to it, `g =
f` and `h = g = f` in any scope, the spreads it reads, the calls of a
subclass that takes the `__init__`, a subclass's `super().__init__(...)` and
`Base.__init__(self, ...)`), or a use it cannot read (the name passed as a
value, `functools.partial(f, ...)`, kept in a list or an object, a decorator,
`cls(...)` in a classmethod). A read of an attribute (`f.__name__`, `C.make`),
an annotation and an `isinstance` call nothing. With a use it cannot read, an
edit that could change a caller (a rename, a parameter without a default, one
a positional argument could reach, a default taken away) is refused with that
use's line; one that cannot (a keyword-only parameter with a default, a
default, a type) is written. A name a scope binds otherwise (a parameter `f`
of another function) is no use. A rename renames each binding of the old name
in the body with its reads (an assignment, a loop's, a `with`'s, an
`except`'s, a `:=`, a `match` capture, an import's name, written `as <new>`
where it had none; a function inside that declares it `nonlocal`), and is
refused where the body binds it by a `def` or a `class` (whose `__name__`
would change), by `import pkg.sub`, or reads names by their text
(`locals()`, `vars()`, `eval`, `exec`). An `__init__` is written into a class
that has none only where nothing else makes its instances: not where a
decorator (a dataclass's, attrs', wfpy's `@workflow`, whose class takes no
parameters), a base (a class's, a `NamedTuple`'s), a metaclass or a
`__new__` does. It is refused, nothing written, with one of these codes:
`duplicate_parameter`, `parameter_order` (a positional parameter without a
default after one with), `variadic_default`, `parameter_name_taken` (the
body uses the new name, or binds the old one in a way the rename cannot
keep), `call_binding_changed` (a call of the file would give an argument to
another parameter, or no longer bind: `details.call` and `details.line` name
it), `call_unread` (a use the edit cannot read, or a call that spreads too
many arguments to be read: `details.call` and `details.line`),
`init_made_elsewhere`, `invalid_signature`. A task's field is renamed the
same way (its methods' `self.<old>` too), in its class and in each subclass's
nodes, and refused where a node of the file gives the old name or a use of
the class is one the edit cannot read; a new field is written with a
`parameter_not_given` warning for each node of the file that does not give
it. Calls in other files are not read.

A workflow written as a class (`@workflow class W`) is drawn from its `Ports`
and the `connections` it writes as a list of name pairs.

`connect` and `checkConnection` refuse a connection a run would refuse, by the
codes above, in every form of an end and with the file as it was. The message is
the run's, but for the line of the `connect()` that was not written (`b.Out
cannot go into n.In: a.Out is already connected to it. See line 20 of flow.py.
Only one connection can go into a port. ...`). `details` has the `source` and
the `target` asked for, and:

- for a second producer, the `producer` that is connected already and the `line`
  of its `connect()`. To move a connection to another producer, delete it first
  (`deleteEdge`), then `connect`;
- for a connection the workflow already writes, the `line` of that `connect()`,
  and for one that a helper function writes, the line of the body's call;
- for a wrong side, the `endpoint`, the end that stands on it;
- for two blocks, `sourceScope` and `targetScope`;
- for two types, `sourceType` and `targetType`, and for two extensions
  `sourceExt` and `targetExt` beside them.

An op that is given a port writes the attribute that reaches it, whichever
word it is given: `connect` with `{"type": "actor", "actor": "b", "port":
"X"}` writes `b.A` where the class has `A = Port[str](name="X")`, and of an
input and an output named `X` the one of the end's side. So do
`checkConnection` and `deleteEdge`. The `port` of a `from_port` or a `to_port`
is the name a diagram shows; an
expression (`from_expr`, `b.A`) and an id are read as the attribute first.
Nothing is guessed. Refused, with the file as it was: a word that is no port
of the class (`port_not_found`); a name of a class whose ports the sidecar
cannot read, as one of an installed package, unless a connection of the
workflow writes it already (`port_not_read`: write the connection in the
file); a word that is two ports (`ambiguous_port`); and a port of a nested
workflow whose name Python cannot write after a dot, as `a-b` or `in`
(`invalid_expression`: give the port another name, or write the connection in
the file with `getattr`).

A node that the sidecar's graph does not draw, since a block makes it (an `if`,
a loop, a `try`, a `match`), has its port written by the attribute too, where
each line that makes the node makes one of a class the sidecar reads, and they
agree on the attribute. Nothing is refused for what the source does not tell.
Such a port is written with the word given, which is right where it has no
`name=`, and the reply has a warning in `diagnostic.warnings`, code
`port_not_read`, with the node as `name` and the line that makes it as `line`
(none where no line is found). That is so where a line does not say the class
(`x, y = pair()`, `with open_one() as x`); where the class is found and may have
more ports than its source shows (one written twice, one of an installed
package, one under a decorator that is not wfpy's, of a metaclass, or of a base
with `__init_subclass__`); and where two classes write the port with different
words:

```text
Connected, but wfpy cannot read how 'x' is made (line 31). The line says 'x.X'. If the class writes that port with another word, the line fails or connects another port: use that word.
Connected, but wfpy cannot read every port of 'x', made by 'Make' (line 31). The line says 'x.X'. If the class writes that port with another word, the line fails or connects another port: use that word.
Connected, but 'X' is 'x.A' for Make (line 31) and 'x.P' for Other (line 33), and the line says 'x.X'. Put one connection below each of those lines instead, with its own word.
```

`checkConnection` says the same, from "Can be connected". An expression or an id of
a connection gives the attribute, so it has this warning only for a class that is
found and does not show the port.

`deleteEdge` takes an end in every form `connect` does (`sourceId` and
`targetId`, `from_port` and `to_port`, `from_expr` and `to_expr`). By the ids
of its ends it deletes the connection those two ports have. It takes out that
one `connect(...)`; what else stands on its line stays, with the line's
comments. An expression is read as a diagram's name too, and is refused where it
may be either of two connections (`ambiguous_port`). A connection the wrong way round
can be deleted. Ends that name no connection are `edge_not_found`, and so is an
id that says a side its port does not have. A connection that a helper
function writes is not deleted, since other calls of the helper use the same
line: it is refused with code `connection_elsewhere`, the line of the body's
call in `line`, and the message `wire(...) at line 20 writes this connection:
change it in the file, there or in the function it calls`. So is one whose line
names the port by a name of its own (`previous = stage.Out`, then
`connect(previous, "Result")`), since that line may connect other ports too; the
name is in `name`:

```text
This connection is written with the name 'previous' (line 21), so it cannot be deleted here. Change that line in the file.
```

An end given by an id is the port that has that id, whatever its name holds.
An end of a port that is declared on the other side is refused in every form of
an end, the port form an editor sends included (`invalid_source_direction`,
`invalid_target_direction`), and so is an id of an older drawing that says a
side the port no longer has. A side that only the connections written so far
tell of refuses nothing, and neither does a direction written by a name.

`checkConnection` answers the same (see "Connect ports" below). Its
`sourceExpr` and `targetExpr` are the two ends as `connect` would write them.

#### The frames of an `if` and a `for`

A workflow's branch is Python's own `if` and its loop is Python's own `for`. The
body runs once, when the network is built, and `wfpy plan --format graph` gives
the network that was built. It says each of these blocks too, as entries of
`subgraphs` with `kind` `group`, which an editor draws as frames. A frame has no
port: nothing is connected to it.

```python
@workflow(inputs={"Text": str}, outputs={"Result": str})
def flow(limit: int = 5, fast: bool = True):
    if fast and limit > 3:
        shorten = Shorten()
        connect("Text", shorten.In)
        connect(shorten.Out, "Result")
    else:
        praise = Praise()
        connect("Text", praise.In)
        connect(praise.Out, "Result")
```

```json
"subgraphs": [
  {"id": "scope:root", "kind": "root", "parent": null, "controlNodeId": null,
   "children": ["block:1"], "nodes": ["wf:input:Text", "wf:output:Result"],
   "edges": ["..."]},
  {"id": "block:1", "kind": "group", "parent": "scope:root",
   "label": "if fast and limit > 3", "titled": true, "edgesThrough": true,
   "source": {"file": "/abs/path/to/flow.py", "line": 26, "endLine": 33},
   "titleStyle": "code", "titleLead": "if",
   "editTitle": "fast and limit > 3", "editTitlePrompt": "Condition",
   "column": true,
   "edits": [{"id": "add-elif", "label": "Add elif…", "ask": "Condition, for example: n > 1"}],
   "children": ["block:1.then", "block:1.else"], "nodes": []},
  {"id": "block:1.then", "kind": "group", "parent": "block:1", "label": "then",
   "titled": true, "edgesThrough": true,
   "source": {"file": "/abs/path/to/flow.py", "line": 27, "endLine": 29},
   "accepts": true, "children": [], "nodes": ["node:scope:root:shorten"]},
  {"id": "block:1.else", "kind": "group", "parent": "block:1", "label": "else",
   "titled": true, "edgesThrough": true,
   "source": {"file": "/abs/path/to/flow.py", "line": 31, "endLine": 33},
   "inactive": true, "note": "not built: the condition is true",
   "accepts": true, "edits": [{"id": "delete-part", "label": "Delete this part"}],
   "children": [], "nodes": []}
]
```

| Field | What it says |
| --- | --- |
| `id` | `block:<n>`, the place of the block among the `if`s and `for`s of the body, and for an arm `.then`, `.elif1`, `.elif2` or `.else` behind it. It holds no line, since a line moves with each edit |
| `parent` | the frame it is in, or `scope:root` for the body itself |
| `label` | the title: the header as the file writes it, or `then` and `else` |
| `titled` | on every frame: draw the title as written, not in capitals |
| `titleStyle`, `titleLead`, `editTitle`, `editTitlePrompt` | on a title that is Python: draw it as code; the word it begins with; the rest, which a person may change; what to ask the person who changes it |
| `titleKeywords` | on a `for`: the other words of the title that are Python's own, `["in"]`, drawn as the first one is |
| `edgesThrough` | on every frame: a connection crosses its border with no mark, since a frame has no port |
| `column` | on an `if`: its arms are drawn one under another, in the order the file has them |
| `source` | the file, the first line and the last one. Those of an arm are the lines in it, without its `else:` |
| `accepts` | a node can be put in it. An `if` has none, since its arms hold the nodes |
| `edits` | what `editScope` can do to the frame now (see "Branches and loops"), in the order of a menu: the `id` to send, the `label` of the menu's line and, where the edit needs a text, what to `ask` the person for. An `if` has `add-elif`, and `add-else` while it has no `else`. An `elif` and an `else` have `delete-part`, built or not, and so has the `else` of a `for`. A frame that takes none has no `edits`, and neither has any frame of a file with a fault in it, which no edit takes |
| `inactive`, `note` | on an arm that was not built, and why |
| `note` on a `for` | the workflow's own parameters that the header names, and what they were given: `n = 3` |
| `children`, `nodes` | the frames and the nodes that are in it, and in no frame inside it |

- There is one frame for each block of the file. A `for` is one frame, which
  holds the nodes of all its turns, and an `elif` is one more arm of its `if`.
- A node is in the frame that holds the line of the body where it was made. For
  a node that a helper makes, this is the line of the call. Every connection is
  in `scope:root`.
- A block that only connects is a frame, and so is one that is only `pass`. A
  block that writes nothing of the graph (`if verbose: print(...)`) is not said,
  but it is counted in the numbers of the others.
- An arm was built where a node or a connection was made at a line of it. Every
  other arm of that `if` was then not built, whatever it holds, a `pass` alone too.
  An `if` in a `for` or a `while` is another matter, since each turn may take another
  arm: there, and where no arm made anything, an arm was not built only if it is sure
  to make something. Of any other arm wfpy does not know, and says nothing.
- The reason is said for an `if` and its `else` where one of the two was built.
  Otherwise `note` is `not built`, e.g. for an `elif`, or below a `return`.
- The value of a parameter is said where it is short and plain (a number, a
  text, a list of them) and the body gives the name no other value.
- With `--hierarchy`, each workflow has the frames of its own body, with the
  arguments that its parent's call gave.
- A file that does not import has the same frames (`--best-effort`), and so has the
  sidecar's own drawing, in `scopes`. Nothing was run, so every arm holds its nodes
  and none is `inactive`, and the `note` of a `for` is `drawn once: the file does
  not run`. Of a body that stopped at an error, the frames hold what it made until
  then, and no arm is said to be not built.

The nodes of an arm that was not built are not in the graph, unless they are asked
for: `wfpy plan FILE --format graph --unbuilt` gives them too, as the source writes
them. It goes with `--hierarchy`, where each workflow has those of its own body, and
with `--best-effort`. The sidecar's feature `unbuiltSide` is `true` where the
installed wfpy takes the option. Each part that is `inactive`,
and a `for` that made no turn, then has its nodes in its `nodes`, and the connections
written in it are among the edges:

```json
{"id": "unbuilt:block:1.else:praise", "label": "praise", "type": "Praise",
 "scope": "block:1.else", "inactive": true, "...": "..."},

{"id": "edge:port:wf:input:Text:out->port:unbuilt:block:1.else:praise:In",
 "fromNode": "wf:input:Text", "toNode": "unbuilt:block:1.else:praise",
 "scope": "scope:root", "inactive": true, "...": "..."}
```

- Each of these nodes and edges says `"inactive": true`, and all else of it is as
  for one of a file that does not import. Nothing else in the document changes.
- A node has `parameters` and `definitionParams` in its `meta`, as one that was made
  has them, so that an editor can offer to change them. Each says its type and the
  text that the call gives it (`expression`), as the file writes them, and no `value`,
  which only a run knows.
- A node may have a `note`, a text of what the source does not say of it without a
  run, e.g. ``The connection of this node at line 18 is not drawn: `last[0].Out` says
  which port only in a run that builds this part.`` The file ran, so this is no fault
  of it, and it is not among the node's `meta.diagnostics`, which hold what a run that
  builds the part would say of it.
- The id of such a node is `unbuilt:`, its part and its name there, and the ids of
  its ports follow (`port:<node id>:<port>`), so that none is the id of a node that
  was made.
- A connection from such a part to something outside it ends on the node that was
  made, or on the workflow's own port. Of the nodes that a `for` above it made, that
  is the last one, which the name holds there. A connection that the run made too is
  not given a second time.
- A connection written below the block is the run's own, and goes to the node that
  was made.
- What the source does not say without a run is left out: a node that a helper may
  make or not, a block that is not read, a nested workflow's own graph in
  `hierarchy`.

#### A file that does not parse

A file with a syntax fault is drawn too, from a repaired copy of its text:
each statement Python refuses is replaced, the rest is the file's own, and
every line keeps its number. The copy is for this op only. Nothing is run, the
file is not written, and every other op refuses a file that does not parse:
`status: "error"`, `diagnostic.code` `source_does_not_parse`, nothing
written, and `diagnostic.errors` the same `syntax_error` entries the drawing
gives (each fault, its message, line and column), the message
`<file> does not parse (line N: <message>): <op> edits nothing until the
file parses`. Before, an edit answered `internal_error` with the parser's
text.

- The graph has `"partial": true` and an `errors` entry of code `syntax_error`
  for each fault, with the message, the line and the column Python gives for
  it (`'(' was never closed`, at the bracket). Python itself names only the
  first; the others are found as each one before is repaired.
- A node or an edge written on a faulty line is still drawn where the start of
  its statement can be read: `scale_a = Scale(scale=2` is the node `scale_a`
  of `Scale` with no arguments, `a, b = A(), B(` is two nodes,
  `connect(a.Out b.In)` is the edge, and `with stream` (its colon missing)
  still holds the connections under it. Such a node has
  `"metadata": {"isErrored": true, "errorMessage": "..."}` and such an edge the
  same under `"meta"`. The fault is reported once, in `errors`.
- A fault elsewhere (in a task's class, in a decorator, in the header of the
  workflow) leaves the graph whole. A port whose declaration is lost is drawn
  when a connection names it. A fault in a class of the file flags every node
  of that class the same way, so the diagram shows which nodes it concerns.
- A nested workflow of another file that does not parse is drawn the same way,
  and it is its own graph under `children` that is `partial` and carries the
  errors, with that file's path.
- A task class imported from a file that does not parse is read from the
  repaired text of that file, so it keeps the ports it declares on its good
  lines. A fault in the body of that class is said on this graph: it is
  `partial`, `errors` has the `syntax_error` with the path and the line of the
  other file, and every node of the class is flagged. A fault elsewhere in
  that file is not this graph's.

```json
{
  "workflow": "scaled_sum",
  "file": "/abs/path/to/workflow.py",
  "partial": true,
  "errors": [
    {
      "severity": "error", "code": "syntax_error",
      "message": "'(' was never closed",
      "location": {"file": "/abs/path/to/workflow.py", "line": 63, "column": 20}
    }
  ],
  "nodes": [
    {
      "id": "scale_a", "ref": "Scale", "kind": "task", "args": [], "kwargs": {},
      "metadata": {"isErrored": true, "errorMessage": "'(' was never closed"}
    }
  ],
  "edges": []
}
```

When no copy can be made that parses, or the copy has no workflow left to
draw, the graph has no nodes and no edges and carries the errors.

`wfpy plan <file> --format graph --best-effort` gives the same reading in the
runtime's document when it cannot import the file, for a syntax fault and for
an error raised by the import (a misspelt name, a module that is not
installed). The document is `partial`, its `errors` are `{message, file, line,
column}`, and the nodes an error belongs to carry `isErrored` and
`errorMessage` in `meta`.

Response shape includes:

```json
{
  "workflow": "ParentWorkflow",
  "file": "/abs/path/to/workflow.py",
  "nodes": [],
  "edges": [],
  "children": [
    {
      "instance": "child1",
      "workflow": "ChildWorkflow",
      "source": "same-file|import",
      "graph": {
        "workflow": "ChildWorkflow",
        "file": "/abs/path/to/child_module.py",
        "nodes": [],
        "edges": []
      }
    }
  ]
}
```

### Create node

```json
{
  "op": "wfpy.createNode",
  "args": {
    "workflow": "MyWorkflow",
    "type": "TaskA",
    "name": "a1",
    "params": {"x": 1}
  }
}
```

A type the file does not bind is imported: from `importFrom` (a dotted
module) when given, else from where the project defines it. A name that two
modules of the project define is refused (`type_ambiguous`) unless
`definedIn` names the file of the one meant:

```json
{"op": "wfpy.createNode",
 "args": {"workflow": "flow", "type": "Text", "name": "t",
          "definedIn": "/abs/path/to/compile/other/text.py"}}
```

`definedIn` is the path of the file as `typeParameters` answers it in `file`
and as a port's `location.file` gives another file: absolute (a relative one
is read from the sidecar's working folder, as the request's `file`). The
import is written from that file's module, or from the shortest package that
re-exports that same definition. Refused, with nothing written: a file that
defines no task or workflow of the name (`type_not_in_file`); a file that
does not parse (`source_does_not_parse`, with that file's faults in `errors`,
as for the diagram's own file); a file outside
the project or not importable from it by a dotted name (`type_not_importable`);
an `importFrom` given too that is not a module that definition is imported
from (`import_from_disagrees`; one that is, is written); and a file that
already binds the name to the definition of another file
(`type_bound_elsewhere`). Feature `createNodeDefinedIn`.

### Create a class from a template

```json
{ "op": "wfpy.listTypeTemplates", "args": {"kind": "agent"} }
{ "op": "wfpy.createTaskType", "args": {"kind": "agent", "name": "Plotter", "template": "plotter"} }
```

`listTypeTemplates` answers the templates a class of `kind` (default
`agent`) can be made from, as `wfpy templates <file> --kind <kind> --json`
lists them: `roots`, the folders searched nearest first (the workspace's
`.wfpy/templates/<kind>/`, the user's `$XDG_CONFIG_HOME/wfpy/templates/<kind>/`,
wfpy's own), and `templates`, each with its `id`, `label`, `className`,
`description`, `folder`, `path`, the folders it hides (`shadows`) and its
`problem`, if any. `choices` holds the usable ones as an IDE offers them:

```json
{"label": "Plotter", "description": "Draws a plot ...", "typeName": "Plotter", "args": {"template": "plotter"}}
```

The blank comes first, with `args: {}`. `createTaskType` with `template`
copies the class of the template, renamed `name`, before the first workflow,
and folds the names it imports into the imports of the file. A name the file
already defines, or that the template itself imports, is refused
(`name_taken`), as is an import the file binds to something else
(`template_import_conflict`). With no template, an agent is the nearest
blank that can be used. The query is answered for a file that does not parse
too. Feature `typeTemplates`.

### Connect ports

Use either `from_expr` / `to_expr` or structured `from_port` / `to_port`:

```json
{
  "op": "wfpy.connect",
  "args": {
    "workflow": "MyWorkflow",
    "from_port": {"type": "actor", "actor": "a1", "port": "Out"},
    "to_port": {"type": "actor", "actor": "b1", "port": "In"}
  }
}
```

The line is written below what makes both nodes, however the body names them
(`x: Make = Make()`, `x, y = pair()`, `with open_one() as x`, `case x:`), in
the workflow's own body. A file that does not import `connect` yet gets the import; one written on many lines keeps its lines and
its comments.

The diagram is the runtime's graph, so a node made inside an `if`, a loop, a
`try` or a `match` is in it when that block ran. An edge to a node of one arm of
an `if` is written in that arm. An edge to a node of a loop, a `try` or a
`match` is written below the outermost block that makes it. Where the body gives
the name more than one node, the last is meant, as in the diagram. Where it
gives the name something else below (`x = 3`, `for x in range(2)`, `import os as
x`), the line goes above that. Where a run may come
to the line without the node, the reply is `ok` with a warning in
`diagnostic.warnings`: its `code` is `node_not_sure`, its `message` a sentence
to show, its `name` the node and its `line` the block's:

```text
Connected, but 'x' is made inside a 'try' block (line 31). If that block stops before it, this line fails.
Connected, but the 'for' block (line 41) uses 'x' again. If it puts no node in 'x', this line fails.
```

There is no warning where every run makes the node: `while True:` that makes
it and breaks, an `else` that ends in a `raise`, `if True:`, a `case _:`, a
`match` with a `case True:` and a `case False:`.

Limits: three things are taken as given, and a file that does otherwise fails
as it is built with no warning said. A call comes back (`sys.exit()` and its
like are known not to). A `with` lets an exception out: only
`contextlib.suppress` is known to stop it, by the name the file imports it by,
not by one it is given later (`quiet = suppress`), nor a `with` of the file's
own that stops one. A name a function binds through `global` or `nonlocal` is
bound. And a file with a `connect` function of its own gets the line and the
answer `ok`, and no edge where that function makes none: the line calls it.

A connection is refused for its nodes, with nothing written, only where no line
could make it (what is refused of a port is said above, with the graph's ids):

- a name the workflow's body binds nowhere: `unknown node: <name>`, code
  `parse_error`, the end in `details.endpoint`;
- a name alone (`"source": "Text"`) that is no port of the workflow and that
  nothing in the file binds, code `name_not_bound`. One that is such a port, and
  that the body does not bind, is written as the port, `connect("Text", a.In)`;
- a node wfpy named itself, because the code gives it no name (one of
  `[Take() for ...]`, or one made inside a `connect()`) or uses its name again
  below, with the same code. The sidecar does not run the file: it says this
  of any name wfpy would give a node of such a call, whichever number it has:

  ```text
  'take_1' has no name in the code. Name it, then connect it again. For example, write 'take_1 = Take()'.
  'take' has no name of its own: the code uses 'x' again. Give each its own name in the file, then connect it again.
  ```

- a file where the name `connect` is a node of the workflow, or is deleted
  (`del connect`), code `name_exists`:

  ```text
  A node of this workflow is named 'connect'. Give it another name, then try again.
  This file deletes the name 'connect'. Take it out of that line, then try again.
  ```

- two nodes that are never there in one place (one made below the body's last
  `return`, or in the two branches of one `if`), code `node_not_sure`:

  ```text
  'x' cannot be connected: what makes it never runs (line 40). Move the line that makes 'x' up in the file, then try again.
  'x' cannot be connected: after line 38 the code ends or drops it. Write the connection in the file, right below what makes 'x'.
  'x' and 'c' cannot be connected: no place in the code has both. Make both in one place in the file, then try again.
  ```

- a node of a loop that is not its last one, code `not_the_last_of_a_loop`, and
  two nodes that one loop made on two of its turns, code `made_by_one_loop`.

An editor that shows one line of a message has its point in the first 65
characters or so.

**The nodes of a loop.** A line of a `for` makes a node on each turn, and the
diagram of a run names them in the order they are made: `x`, `x_1`, `x_2`. Below
the loop, Python's `x` is the last of them, so that one alone can be connected
to a node outside the loop: the line says `connect(x.Out, d.In)`. For another
one, and for two of different turns, nothing is written:

```text
Only the last node of the loop, 'x_2', can be connected here. A line below the loop names the node its last turn made.
One loop makes 'x' and 'x_1': only its own lines join them. Change those lines in the file (line 31).
```

Two nodes of one turn (`x_1` and `y_1`) are joined by a line in the loop, which
joins them on every turn: the reply has a warning that says so, code
`more_nodes_changed`. A loop that makes one node has it connected as any other.
`deleteEdge` reads the same names: it takes out the line below the loop for the
last node, and a line in the loop with the same warning, since every turn made
it.

Other lines may give that name to a node too: one above the loop, one below it,
or one in the other part of an `if`. An edit is then of the node that the drawing
calls so. Where the line above the loop makes `z`, the drawing calls that node by
its class (`a`) and those of the loop `z`, `z_1` and `z_2`, and the last one of
them all can be connected. Where a line below the loop made the last one, the
refusal says that line:

```text
Only 'z' can be connected here. Line 36 gives the name 'z' to another node. Give each a name of its own in the file, then connect it again.
```

Where two parts of an `if` give the name, one of them in a loop, the line is
written in the part that makes the node named.

The sidecar does not run the file, so it counts the turns the source shows:
`range(3)`, a list that is written out, and `range(n)` with the default of `n`. It
reads the test of an `if` in the same way (`if fast:`, `if n > 2:`). A workflow
that is given another `n` has other nodes, so an answer that rests on a default
says it: a line that is written has a warning, code `node_not_sure`, and
a refusal names the value.

```text
This joins the last node the loop makes, whatever 'n' is. With n = 3 that is 'x_2'; another value gives another node.
Only the last node of the loop, 'x_2' with n = 3, can be connected here. A line below the loop names the node its last turn made. The turns are counted with the defaults in the file.
```

Where the source shows no count, the line is written with a warning of the same
code:

```text
A line below the loop names the node its last turn made. That may not be 'x_1'.
```

An end given by an id of the sidecar's own graph (`n:x:p:Out`) is the node the
line makes: that graph has one node for a line, as the code has one name.

`checkConnection` takes the same forms and gives the answer `connect` would to
the same request, with nothing written: its refusals, an `expectedRevision`
that is no longer the file's and a file `connect` may not write
(`nonUtf8Writes`) included. Its warnings of code `node_not_sure` begin "Can be
connected, but". It also refuses a request that leaves an end out. In both, an
end in any form is held to the side its port may stand on, as said above. The
type of the ports is checked only where both ends come as
expressions or ids, and only an end that comes so is refused for a name known
to hold no node (`size = len(text)`).

### Branches and loops

A branch of a workflow is Python's own `if` and a loop its own `for`. The body
runs once, as the network is built, so a condition is a Python expression of the
workflow's arguments, never a port. The drawing has each block as a frame (see
the entries of `subgraphs` above), and these requests edit them by the frame's
id. The feature `blockFrames` says that the sidecar takes them.

```json
{"op": "wfpy.createScope",
 "args": {"workflow": "flow", "kind": "if", "title": "fast and n > 3"}}
{"op": "wfpy.createScope",
 "args": {"workflow": "flow", "kind": "for", "title": "i in range(n)", "scope": "block:1.then"}}
{"op": "wfpy.updateScope",
 "args": {"workflow": "flow", "scope": "block:1", "title": "n > 5"}}
{"op": "wfpy.editScope",
 "args": {"workflow": "flow", "scope": "block:1", "edit": "add-elif", "title": "n > 1"}}
{"op": "wfpy.editScope",
 "args": {"workflow": "flow", "scope": "block:1.elif1", "edit": "delete-part"}}
{"op": "wfpy.createNode",
 "args": {"workflow": "flow", "type": "Shorten", "name": "s", "scope": "block:1.then"}}
{"op": "wfpy.moveNode",
 "args": {"workflow": "flow", "name": "s", "scope": "block:1.else",
          "nodeId": "node:scope:root:s", "nodeScope": "block:1.then",
          "nodeSource": {"file": "/abs/path/to/flow.py", "line": 27}}}
```

- `createScope` writes `if <title>:` or `for <title>:` with a `pass` in it, at
  the end of the part `scope` names, or else of the workflow's own body: above a
  `return` that ends it, and above a line that deletes a name the title uses. The
  reply has the new block's id in `diagnostic.scope`. So a new block of the body
  leaves the ids of the others as they were. One in a part of a block changes the
  numbers of the blocks below it, and the reply says them (see below).
- `updateScope` changes what stands after the keyword of an `if`, a `for` or an
  `elif` (`block:1.elif1`), and nothing else of the file.
- `editScope` does one of the `edits` of a frame, by its `id`. `title` is the
  person's text, for an edit that has an `ask`.
  - `add-else` writes an `else:` with a `pass` in it.
  - `add-elif` writes an `elif <title>:` with a `pass` in it, below the last `elif`
    and above the `else`. The title is held to the rules of `createScope`'s.
  - `delete-part` takes an `elif` or an `else` out, with all that is in it and the
    comments right above it. A line outside it that uses a node made only there goes
    as in `deleteNode`: a connection is taken out, and any other line refuses the
    edit (`node_in_use`).

  A new `elif` takes runs from the `else`, and the runs of a part that is gone go to
  the next one, or past the `if`. Where a line below then finds no node in some
  runs, and found one before, the reply has a warning for each such line (code
  `node_not_sure`):

  ```text
  Line 31 still uses 'model', and some runs do not make it now. In those, that line fails.
  ```

  Where the part changed a value and did not make it (`made.append(a)`), the warning
  says the first line after the block that reads it.
- `createNode` and `moveNode` put the node in the part `scope` names, in place of
  a lone `pass`, whose comments stay above it. An `if` itself holds no node: name one of its parts. A
  connection to the node is then written in that part too.
- A name that only the other arms of the same `if` give a node is free in a part,
  for `createNode` and for `renameNode`: one arm runs, and a line below the `if`
  reads its node. Any other name of the body is taken (`name_exists`).
  `listInstanceNames` gives the names of the nodes of every block, whichever parts
  a run builds. Where some arms already have a connection, `connect` writes it in
  each of the others that gives the name a node.
- `connect` and `checkConnection` refuse a second connection into a port, and the
  same one twice, where the one that is there runs whenever the new line does: it
  is in the same part, or in the body or a part around it. Where no run has both
  (two arms of one `if`, or a `return` between them), the line is written. Where
  some run has both and some run has one alone (one in an arm and the other in the
  body), it is written with a warning of code `second_producer`, or
  `duplicate_connection` for the same one twice. The warning says which runs are
  refused, where the source tells, and then the words of such a run:

  ```text
  Some runs are refused: those that build the 'if' at line 20. "Text" cannot go into shorten.In: "Other" is already connected to it. See lines 19 and 21 of flow.py. ...
  ```

  Its lines are those of the file with the new line in it, for `checkConnection`
  too, and its `line` is the later one's. `createNode` with a `scope` and
  `moveNode`, which move one node at a time, are written with such a warning also
  where every run has both. So are `updateScope`, `editScope` and `deleteNode`, and
  all five say it where the run with the default arguments has both alone: a line of
  a loop may join the same port on two turns.

| In `diagnostic` of `createScope` and `editScope` | What it is |
| --- | --- |
| `scope` | the id of the block or the part that the edit made, and of nothing else, so that an editor can give it a place. `delete-part` makes none, and its reply has no `scope` |
| `renamedScopes` | the new id of each block and each part whose id the edit changed, by its old one (`{"block:2": "block:3", "block:2.then": "block:3.then"}`); left out where none changed. An `elif` that has the number of a deleted one is here (`{"block:1.elif2": "block:1.elif1"}`), and what was deleted is not. No other edit changes an id |

`title` is the frame's `editTitle`. Refused, with nothing written:

| `code` | when |
| --- | --- |
| `invalid_expression` | Python cannot read the title: "Python cannot read 'fast and' as a condition. Write one like 'fast and limit > 3'." |
| `name_not_bound` | it uses a name that nothing gives a value there |
| `port_not_a_value` | it uses a port, or an input of the workflow |
| `name_exists`, `name_in_use` | it gives a value to a node's name, or no longer gives a name that a line uses |
| `scope_has_no_title` | `then` and `else` have no text of their own |
| `scope_edit_not_offered` | `editScope` is asked for what is not among the frame's `edits`: a second `else`, or to delete `then` |
| `node_in_use` | `delete-part`, and a line outside the part uses what is made only in it |
| `scope_not_found` | the workflow has no such block now |
| `scope_holds_no_nodes` | a node is put in an `if` itself |
| `scope_on_one_line` | the block is written on one line (`if fast: a = A()`), and a node goes into it, is moved out of it or is deleted. A node made there is renamed, and its parameter changed, as any other |

`createIf`, `createLoop`,
`wrapInIf`, `wrapInLoop` and `unwrapControl`, which wrote the `if_()` and the
`loop()` of an earlier wfpy, are still among the supported ops, so that an
editor that sends one is told what to do: each is refused, with the code
`construct_gone` and the file as it was. So is an op that names such a block to
write in (`scope_control` of `createNode`, `connect` and `checkConnection`,
`target_control` of `moveNode`); empty, those arguments are taken and change
nothing. The feature `controlFlow` is `false`.

**Which node an edit means.** Two arms may each make a node of one name, and a
loop makes several by one line, so a name does not always say which node a
person has in view. Every edit that names a node may say it, by what the drawing
has of the node:

| Field | What it is |
| --- | --- |
| `nodeSource` | its `location`, `{file, line}`: the line of the body that made it |
| `nodeScope` | the id of the part it is in, left out for the workflow's own body |
| `nodeId` | its id in the drawing |

`deleteNode`, `renameNode`, `updateNodeParameter` and `moveNode` edit the
statement at that line, or else the one that gives the name in that part. Every
other op takes the three fields and has no use for them. A request with a
`nodeId` and no `nodeScope` is of a node in no block. The three are of one
drawing. Where the line makes another node now, or is in another part than the
request says, the edit is refused (`node_not_found`). So is one with no line
where that part does not make the node and another does: it is never made by the
name alone. An editor whose drawing is older than the file leaves `nodeSource`
out. A line that is not in the workflow's body, as the `meta.source` of a node
that a helper makes, says nothing of which statement is meant: the edit goes as
with no line. Where the line makes the node among other things
(`a, b = A(), B()`), the edit is refused too (`node_not_alone`), but
`renameNode`, which changes the name. Under a
decorator of the person's that does not use `functools.wraps`, a run sees the
lines of the decorator alone, and the drawing has them: an edit of such a node is
refused, and the message says to add `functools.wraps`.

Without the three fields, an edit is of the node that the drawing of a run with
the default arguments calls so. Where several lines give the name and the source
does not show which of them made that one, it is refused (code `ambiguous_node`):

```text
Lines 24 and 27 each make a node named 'model'. Change the one you mean in the file.
```

- `deleteNode` takes out that node and its own connections. A connection below
  the `if` that may also read the node of the other arm stays, with the warning
  `node_not_sure` where some runs now have no node for it. `moveNode` has the same
  warning for a line that more runs now come to with no node.
- `renameNode` changes the name wherever the body has it, since a line below the
  `if` reads the node of either arm by it. The warning `more_nodes_changed`
  names each other line that makes a node of that name.
- An edit of one of the nodes a loop made changes the line that made them all,
  with the warning `more_nodes_changed`.

```text
Line 24 makes every copy of this node, so all of them changed.
```

`connect` and `deleteEdge` name their ends by the node's name. Where both arms of
an `if` write the connection, `deleteEdge` takes out the one of the part that a
run with the default arguments builds, or else the first, and says so, code
`connection_still_there`: "The connection of line 24 is gone. Line 27 makes the
same one, and it stays." An id of the sidecar's own graph names the part, and
`deleteEdge` takes out the one of that part.

`deleteNode` never leaves a line that uses the node and would fail without it,
in a block or outside one, with the three fields or without them. Where such a
line is more than a connection, nothing is written (code `node_in_use`):

```text
Not deleted: line 26 still uses 'stage' ('previous = stage.Out'). Change that line in the file, then try again.
```

The `expressions` of `createNode` and the arguments of a node `moveNode` moves
follow the rule of a connection: written where what they name is made, with the
warning `node_not_sure` where a block may not make it ("Added, but ..."), and
refused where it is made elsewhere or gone. An expression that uses a port as a
value (`p.Out == "PASS"`, `not p.Out`, `[*p.Out]`) is refused with the code
`port_not_a_value`, by every edit that writes an expression in a workflow's
body: a choice on a token's value is a node's work. So is `p.Out >> q.In`, which
connects nothing: the `connect` op writes a connection.

### Port edits

```json
{ "op": "wfpy.renamePort", "args": {"entity": "TaskA", "portDirection": "input", "portName": "In", "newValue": "Input"} }
{ "op": "wfpy.updatePortType", "args": {"entity": "TaskA", "portDirection": "output", "portName": "Out", "newValue": "int"} }
{ "op": "wfpy.reorderEntityPorts", "args": {"entity": "TaskA", "order": ["Model", "Image", "Program", "Network"]} }
```

`renamePort` changes the word of the port in the text of its class's decorator
too: `{in.In}` and `{out.Out}` in a tool's `cmd` and `args`, as in the templates
of a generation agent, `{input_In}` in the `args` of an agent's
`output_validators`, and `In` in the `inputs` of a `@viewer` or a
`@streamblocks`. Where the file computes a part of these (a name, a call, an
f-string), its value is followed through the files of the project, a list that a
loop, a `with` or a function fills among them. The rename is refused
(`port_used_by_name`, with the `line` that names the port or is not read, and the
`file` where it is another) where that part names the port, or where wfpy cannot
tell.

`deleteEntityPort` (`{"entityType": "TaskA", "portName": "Out"}`) takes the port
out of its agent's `mock_outputs`, out of the `ports` of its `output_validators`
and `lsp_servers`, and out of the `inputs` of a `@viewer` or a `@streamblocks`. A
word it cannot take out does not refuse it. The edit is written, and
`diagnostic.warnings` has one entry of code `deleted_port_named` for each place
that still names the port: a tool's `cmd` or `args`, the `args` of an agent's
`output_validators`, or a part of these settings that the file computes. An entry
has the `entity` (the class), the `port`, the `line` in the edited file, the
`file` where it is another, and a `message` for the person:

    The command of 'Copy' still uses {in.Doc}, on line 12. Change it: a run gives
    the tool that text in place of a file.

A check left with no port reads every `File` output, and is said in the same way.

Both follow the port on the nodes of its class (`x.In`, `getattr(x, "In")`,
`TaskA.Ports.In`), in the workflows of the file and in the functions they call,
and in each file that the request names (`usedIn`, as `portUses` gives it: a file
where only a function makes the node, or connects it, has `workflow` `""` and no
instances). Whether `x` is a node of the class is read from the lines that may
have given it what it holds there: a call in a tuple, another name, a helper of
the file, a block, or what a function is given.

- It is one: `renamePort` renames the word, and `deleteEntityPort` is refused
  (`port_in_use`, with the `line` and the `file`).
- It is a node of another class, a name that held one of `TaskA` above included:
  the word is left.
- wfpy cannot tell: the word is left, the edit is written, and
  `diagnostic.warnings` has an entry for the place, of code `renamed_port_named`
  or `deleted_port_named`, with the `line`, and the `file` where it is another.
  So it is for `x, z = pair()`, an item of a list, a class in a name, a field of
  an object that is given the node, a function that is given `locals()`, and a
  helper that the file defines twice or that a decorator may turn into another.
- It is one on one way through the workflow and another class's on the other: it
  is renamed, and said. A deletion is refused at that line. So it is for a name
  that `usedIn` has and a line that wfpy does not read gives, where another line
  gives it too, or that one is in a loop or in a workflow with parameters:
  `usedIn` does not say which line, or which turn, made the node.
- The word itself is computed (`getattr(x, p)`): the entry's `line` is the one
  that gives the word, or the `getattr`'s where no line has it written whole.

```text
Line 31 still names 'In' of 'x', which may be a node of 'TaskA'. If so, write 'Input' there.
Line 31 now names 'Input' of 'x', which may be a node of another class. If so, write 'In' there.
Line 29 gives 'In' to getattr(x, p) of line 31. If that is a port of 'TaskA', write 'Input' on line 29.
Line 31 may name 'In' of 'x', by getattr(x, p). If so, write 'Input' where that is given.
```

`portUses` names a file that reaches the class by its imports, those written in a
function included: the class, a function, a method, a `lambda`, an object or a
dict of another file that has it or was given it, and the class got by its name's
text (`getattr(tasks, kind)()`, `import_module("tasks").TaskA()`).

These are not followed, and no entry says them:

- in a file other than the class's, a class of a module that is imported by a
  text which the file computes (`import_module(name)`) or got from `sys.modules`;
- a port got by a `getattr` or an `attrgetter` that the file hands on
  (`partial(getattr, x)("In")`, `map(attrgetter("In"), nodes)`), or by another
  call that gives an attribute (`operator.methodcaller("__getattr__", "In")(x)`);
- a class that another file imports beside another thing of that name (`try: from
  tasks import TaskA`, `except ImportError: TaskA = None`) or gets from a registry
  which a third file keeps, and in any file a node that a `for` takes from a `map`
  of a `lambda`, an `attrgetter` of two names or a dotted one, `case
  TaskA(In=port)`, and what `exec` runs;
- a file that is not in `usedIn`, and one outside the project.

`reorderEntityPorts` puts a definition's ports in the order a diagram draws
them: the lines of a class's `class Ports`, each with its comments, or the
entries of a `@workflow` decorator's `inputs=` / `outputs=` dicts, each dict
in the order its names have in `order`. `order` names every port once,
by the name the diagram shows (`Port[int]("Output")` is `Output`). Nothing
else of the file changes. Refused, with the file left as it was: an order
that leaves out a port or names one twice, ports sharing a line or declared
twice, and a dict comment that would have no line to go to.

### Move a node

```json
{ "op": "wfpy.moveNode", "args": {"workflow": "MyWorkflow", "name": "a1"} }
```

`moveNode` puts the line that makes the node at the end of the nodes of the
workflow's own body, out of the block it stands in. Every connection of the node
that would then stand above it is put below it. Another line that uses the node
(`print(x)`) stays where it is: the edit is refused if that line always runs,
and has a warning if it is in a block that may not:

```text
Not moved: 'print(x)' uses 'x', and would be above it. Put that line below 'x' in the file, then try again.
Moved, but line 48 uses 'x' above where it is made now. If that line runs, it fails.
```

Where one of those connections would then come below a line that uses the name of
its other node again, the reply has the warning of a connection: "Moved, but line
41 uses 'x' again."

With `scope`, or with the fields that say which node is meant (see Branches and
loops), the node goes to that part, or to the workflow's own body where `scope`
is left out. The connections that read only this node go with it, where they can
be written there. Each line that stays has to read what it read before: where one
would find another node by the name, or none, nothing is written (code
`node_in_use`). A node already in that part stays where it is.

```text
Not moved: 'a' may then be missing at line 25 ('last = a.Out'). Change that line in the file, then try again.
Not moved: it uses 'i', and nothing gives it a value there.
Not moved: 'stage' is used on every turn of the loop, by line 26 ('previous = stage.Out'). Change that line in the file, then try again.
```
