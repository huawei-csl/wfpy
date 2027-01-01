"""`if_` and `loop` in a run: two actors, with nothing that is ever "open".

Each fires as any other node does: whole or not at all, with its line in the
journal and its step in the trace, beside whatever else is ready.

- **An `if_` that a connection feeds** takes one condition, and one token of
  each connection that goes into one of its branches from outside it. The branch
  that is chosen gets its own, and the other tokens are dropped.
- **An `if_` with a value written in its call** is a choice made as the plan is
  built. What goes into the branch that is chosen goes there, as on any other
  connection, and what goes into the other is dropped as it is sent.
- **What the two branches give** comes back through the `if_`: for each
  condition, in their order, one token of `from_then` or of `from_else` goes out
  on `result`. Where nothing is connected to the side that was chosen, nothing
  goes out.
- **A `loop`** takes one list and gives its items.
- **The nodes of a branch or of a body** are ordinary nodes. None fires before
  its branch was taken once, or its loop has given an item (`held`).
- **A value written in a construct that is inside another** is read each time
  that one takes the branch, or gives an item.

So a construct keeps nothing between two of its firings: what is left to do is on
queues, which a checkpoint, a journal and a firing that fails keep whole as they
do any other. `wire` puts in those that are no connection of the person's. They
are on `FifoPlan.inner_queues`, and never on `all_queues`, which has one queue for
each connection:

- the part of a connection that waits at an `if_` (``s.Out-->a.In@c``), whose
  other part is the connection's own queue (`Queue.before`, `Queue.waiting`);
- the branches an `if_` has chosen and not yet given a result for
  (``c.cond-->c.result``);
- the branches a construct has taken, each once (``c-->``), which nobody takes
  off: what `held` reads;
- the turns of a construct with a written value (``c.then-->d``), one for each
  time the branch around it is taken, and a single one (``-->d``) where there is
  none around it.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterator, Mapping, Sequence, Sized
from typing import TYPE_CHECKING, Any

from wfpy import _tokens
from wfpy._action_keys import listed, quoted
from wfpy._connection_rules import RESULT, RESULT_OF, see
from wfpy.core import TaskMeta
from wfpy.graph import (
    ControlPortInstance,
    ControlRefused,
    WorkflowGraph,
    _blocks,
    _endpoint_text,
    _said_at,
    endless_list_message,
    no_truth_message,
    not_a_list_message,
    sent_no_list_message,
)

if TYPE_CHECKING:
    from wfpy.runner import FifoPlan, Queue, RuntimeActor

#: The code of an `if_` that waits for itself (`waiting_for_itself`).
WAITS_FOR_ITSELF = "waits_for_itself"

#: How many items a `loop` takes of a value that does not say its length (an
#: iterator, a generator). It gives a list whole, in one firing, and nothing
#: says whether an iterator ends.
MOST_OF_AN_ITERATOR = 100_000

#: The names a construct's own queues have among its ports, which no port of a
#: person's can have.
_ENTERS, _ORDER, _TURNS, _TAKEN = "(enters)", "(order)", "(turns)", "(taken)"

#: A branch or a body, by its construct and its name (`then`, `else`, `body`).
Block = tuple["RuntimeActor", str]


class Wiring:
    """What `wire` found of one construct."""

    def __init__(self, taken: Queue) -> None:
        #: The branches it has taken, each once.
        self.taken = taken
        #: The branch a written value chooses; None where a connection feeds it.
        self.choice: str | None = None
        #: What waits for its choice: the queue it waits on, the one it goes to,
        #: and the branch it goes into.
        self.enters: list[tuple[Queue, Queue, str]] = []
        #: The branches it has chosen and not yet given a result for.
        self.order: Queue | None = None
        #: The turns of its written value.
        self.turns: Queue | None = None
        #: The turns of the constructs directly in each of its branches.
        self.gives_turns: dict[str, list[Queue]] = {}


def wire(plan: FifoPlan) -> None:
    """Join the constructs of *plan*, whose queues are its connections, to what
    is in their branches. Before the sub-plans are built, which put their output
    on the queues as they are here."""
    constructs = [actor for actor in plan.actors if actor.control is not None]
    if not constructs:
        return
    blocks: dict[str, Block] = {
        scope: (construct, branch)
        for construct in constructs
        for branch, scope in _record(construct).scopes.items()
    }
    for actor in plan.actors:
        actor.block = blocks.get(actor.scope_id)
    for construct in constructs:
        taken = _inner(plan, f"{construct.name}-->")
        construct.wiring = Wiring(taken)
        construct.out_queues[_TAKEN] = [taken]
        record = _record(construct)
        if record.condition is not None:
            construct.wiring.choice = _choice(record)
    actors = {actor.name: actor for actor in plan.actors}
    for queue in list(plan.all_queues):
        _wire_connection(plan, queue, actors)
    for construct in constructs:
        _wire_itself(plan, construct)


def _record(construct: RuntimeActor) -> Any:
    return construct.control


def _wiring(construct: RuntimeActor) -> Wiring:
    assert construct.wiring is not None
    return construct.wiring


def _choice(record: Any) -> str:
    """The branch the value written in an `if_` chooses."""
    try:
        return "then" if record.condition else "else"
    except Exception as exc:
        raise ControlRefused(no_truth_message(record.condition, record.source)) from exc


def _blocks_around(actor: RuntimeActor | None) -> list[Block]:
    """The branches and bodies *actor* is in, the outermost first."""
    around: list[Block] = []
    while actor is not None and actor.block is not None:
        around.append(actor.block)
        actor = actor.block[0]
    return around[::-1]


def _wire_connection(plan: FifoPlan, queue: Queue, actors: dict[str, RuntimeActor]) -> None:
    """Have *queue* wait at each `if_` whose branch it goes into from outside,
    the outermost first. Into a loop's body it goes as it is: a node of a body
    waits for the loop itself (`held`)."""
    sender, reader = actors.get(queue.from_actor), actors.get(queue.to_actor)
    if reader is None:
        return  # an output of the workflow, which is in no branch
    came_from, goes_into = _blocks_around(sender), _blocks_around(reader)
    if reader.kind == "control-if":
        # What a branch gives is in the branch, wherever it was made.
        goes_into += [(reader, branch) for branch, p in RESULT_OF.items() if p == queue.to_port]

    waits: list[tuple[RuntimeActor, str, Queue]] = []
    last = queue
    for construct, branch in goes_into:
        if (construct, branch) in came_from or construct.kind == "control-loop":
            continue
        choice = _wiring(construct).choice
        if choice is not None and choice != branch:
            last = _nowhere(plan, queue, reader)
            break
        if choice is None and construct.in_queues.get("cond"):
            part = _inner(plan, f"{queue.id}@{construct.name}", queue)
            part.waits_at = construct.name
            waits.append((construct, branch, part))

    parts = [part for _construct, _branch, part in waits] + [last]
    for index, part in enumerate(parts):
        part.before = tuple(parts[:index])
    for index, (construct, branch, part) in enumerate(waits):
        onward = parts[index + 1]
        _wiring(construct).enters.append((part, onward, branch))
        construct.in_queues.setdefault(_ENTERS, []).append(part)
        construct.out_queues.setdefault(_ENTERS, []).append(onward)
    if parts[0] is not queue:
        sends = plan.wf_input_queues if sender is None else sender.out_queues
        _put_in_its_place(sends[queue.from_port], queue, parts[0])


def _wire_itself(plan: FifoPlan, construct: RuntimeActor) -> None:
    """The queues *construct* keeps its own work on."""
    wiring, record = _wiring(construct), _record(construct)
    if construct.in_queues.get("cond") and any(
        construct.in_queues.get(port) for port in RESULT_OF.values()
    ):
        wiring.order = _inner(plan, f"{construct.name}.cond-->{construct.name}.{RESULT}")
        wiring.order.waits_at = construct.name
        construct.in_queues[_ORDER] = construct.out_queues[_ORDER] = [wiring.order]
    if record.condition is None and record.iterable is None:
        return  # a connection feeds it, or nothing does
    around = construct.block
    said = f"{around[0].name}.{around[1]}" if around is not None else ""
    wiring.turns = _inner(plan, f"{said}-->{construct.name}")
    construct.in_queues[_TURNS] = [wiring.turns]
    if around is None:
        wiring.turns.items.append(True)
    else:
        holder, branch = around
        _wiring(holder).gives_turns.setdefault(branch, []).append(wiring.turns)
        holder.out_queues.setdefault(_TURNS, []).append(wiring.turns)


def _inner(plan: FifoPlan, name: str, of: Queue | None = None) -> Queue:
    """A queue that is no connection of the person's: a part of the connection
    *of*, or a construct's own. Its id is no other's."""
    from wfpy.runner import Queue

    taken = {queue.id for queue in (*plan.all_queues, *plan.inner_queues)}
    while name in taken:
        name += "@"
    if of is None:
        queue = Queue(name)
        queue.edge_id = None
    else:
        queue = Queue(name, of.from_actor, of.from_port, of.to_actor, of.to_port)
        queue.edge_id = of.id
    plan.inner_queues.append(queue)
    return queue


def _nowhere(plan: FifoPlan, queue: Queue, reader: RuntimeActor) -> Queue:
    """*queue*, a connection into a branch that is never taken, as one that keeps
    nothing of what is sent on it."""
    from wfpy.runner import NoQueue

    drops = NoQueue(queue.id, queue.from_actor, queue.from_port, queue.to_actor, queue.to_port)
    _put_in_its_place(plan.all_queues, queue, drops)
    _put_in_its_place(reader.in_queues[queue.to_port], queue, drops)
    return drops


def _put_in_its_place(queues: list[Queue], old: Queue, new: Queue) -> None:
    queues[:] = [new if queue is old else queue for queue in queues]


# ── What the scheduler asks ──────────────────────────────────────────────


def held(actor: RuntimeActor) -> bool:
    """Whether *actor* is in a branch that was not taken yet, or in the body of a
    loop that gave no item yet."""
    if actor.block is None:
        return False
    construct, branch = actor.block
    return branch not in _wiring(construct).taken.peek(2)


def ready(construct: RuntimeActor) -> bool:
    """Whether *construct* has what one of its firings takes."""
    return _due(construct) is not None


# ── A firing ─────────────────────────────────────────────────────────────


def fire(construct: RuntimeActor, plan: FifoPlan) -> bool:
    """One firing of *construct*, if it has what one takes."""
    due = _due(construct)
    if due == "result":
        _give_a_result(construct, plan)
    elif due == "choose":
        _choose(construct, plan)
    elif due == "items":
        _give_the_items(construct, plan)
    elif due == "turn":
        wiring = _wiring(construct)
        assert wiring.turns is not None and wiring.choice is not None
        wiring.turns.dequeue()
        _take(construct, wiring.choice)
    else:
        return False
    construct.fire_count += 1
    return True


def _due(construct: RuntimeActor) -> str | None:
    """What the next firing of *construct* does; None where it waits."""
    wiring = construct.wiring
    if wiring is None:
        return None
    turn = wiring.turns is not None and wiring.turns.size() > 0
    if construct.kind == "control-loop":
        fed = construct.in_queues.get("iter")
        return "items" if turn or (fed and fed[0].size()) else None
    if _result_due(construct) is not None:
        return "result"
    if turn:
        return "turn"
    fed = construct.in_queues.get("cond")
    if fed and fed[0].size() and all(part.size() for part, _onward, _branch in wiring.enters):
        return "choose"
    return None


def waiting_for_itself(
    joins: Sequence[tuple[str, str, str]],
    inside: Mapping[str, Collection[str]],
    only_reads: Callable[[str], bool],
) -> Iterator[tuple[int, str, bool]]:
    """Each connection under which an `if_` never chooses, by its number in
    ``joins``, with the `if_` and whether it goes into its ``cond``: one into a
    branch of it, or into its ``cond``, whose first value can only come of that
    `if_`. That is its own result, or what a node outside it gives that reads
    nothing but what comes of its branches; for its ``cond``, what any node in a
    branch gives too, since none fires before the branch was taken once. It takes
    a condition and a value of every connection into its branches before it
    chooses one, so it never does.

    ``joins`` are a graph's connections, each the node that gives, the node that
    takes, ``""`` for the workflow itself, and the port it goes into. ``inside``
    has the nodes in the branches of each `if_` that reads its conditions, and
    ``only_reads`` says whether a node is known to give nothing before it is
    given something."""
    gives: dict[str, set[str]] = {}
    readers: dict[str, list[str]] = {}
    for giver, taker, _port in joins:
        if taker:
            gives.setdefault(taker, set()).add(giver)
            readers.setdefault(giver, []).append(taker)
    for name, branches in inside.items():
        own = set(branches)
        after, left = {name}, [name, *own]
        while left:
            for of in readers.get(left.pop(), ()):
                if of not in after | own and gives[of] <= after | own and only_reads(of):
                    after.add(of)
                    left.append(of)
        for number, (giver, taker, port) in enumerate(joins):
            if (taker, port) == (name, "cond"):
                if giver in after | own:
                    yield number, name, True
            elif giver in after and (
                taker in own or (taker == name and port in RESULT_OF.values())
            ):
                yield number, name, False


def waits_for_itself_notice(
    name: str, gives: str, takes: str, into_cond: bool, at: Mapping[str, Any]
) -> str:
    """What is said of the `if_` ``name`` and the connection of ``gives`` to
    ``takes``, made ``at`` a line, for which it waits for itself."""
    does = "gives its conditions" if into_cond else f"goes into a branch of {name}"
    return (
        f"{name} waits for itself: {gives} {does}, and has no value until one branch has "
        f"run.{see((at.get('line'),), at.get('file'))} So neither branch ever runs. Connect to "
        f"{takes} a port that does not wait for {name}."
    )


def note_waiting_for_itself(graph: WorkflowGraph) -> None:
    """Keep for the drawing of ``graph``, whose builder has returned, each `if_`
    that waits for itself (`waiting_for_itself`). A run says it at its end
    (`still_waiting`)."""

    def node_of(port: object) -> str:
        if isinstance(port, ControlPortInstance):
            return port.control_node_id
        owner = getattr(port, "actor_instance", None)
        return str(id(owner)) if owner is not None else ""

    joins = [
        (node_of(conn.from_port), node_of(conn.to_port), getattr(conn.to_port, "port_name", ""))
        for conn in graph.connections
    ]
    inside: dict[str, set[str]] = {
        taker: set()
        for _giver, taker, port in joins
        if port == "cond" and taker in graph.control_nodes
    }
    if not inside:
        return
    nodes = {str(id(record.instance)): record for record in graph.actors.values()}
    scopes = {name: record.scope_id for name, record in nodes.items()}
    scopes.update((name, made.parent_scope_id) for name, made in graph.control_nodes.items())
    for name, scope in scopes.items():
        for block in _blocks(graph, scope):
            if (around := block.partition(":if-")[0]) in inside:
                inside[around].add(name)

    def only_reads(name: str) -> bool:
        if name in graph.control_nodes:
            return True
        meta = nodes[name].meta if name in nodes else None
        if not isinstance(meta, TaskMeta):
            return False  # a nested workflow, which may have a source of its own
        if meta.agent_spec is not None:
            return not meta.agent_spec.fireable_without_input
        return bool(meta.actions) and all(one.consumes != {} for one in meta.actions)

    for number, name, into_cond in waiting_for_itself(joins, inside, only_reads):
        conn, made = graph.connections[number], graph.control_nodes[name]
        names, at = graph.control_local_names, _said_at(conn)
        said = waits_for_itself_notice(
            names.get(name, made.name),
            _endpoint_text(conn.from_port, names),
            _endpoint_text(conn.to_port, names),
            into_cond,
            at,
        )
        made.notices.append(
            {"severity": "warning", "code": WAITS_FOR_ITSELF, "message": said, "location": at}
        )


def waits_for(plan: FifoPlan) -> list[tuple[RuntimeActor, Queue, list[Queue]]]:
    """Each `if_` of *plan* that has a condition and cannot choose, the queue the
    condition waits on, and the parts of the connections into its branches that
    have no value for it."""
    return [
        (actor, fed[0], lacks)
        for actor in plan.actors
        if actor.wiring is not None and (fed := actor.in_queues.get("cond")) and fed[0].size()
        if (lacks := [part for part, _onward, _branch in actor.wiring.enters if not part.size()])
    ]


def _came_round(plan: FifoPlan, construct: RuntimeActor, queue: Queue) -> bool:
    """Whether what waits on *queue* was sent for what *construct* did before: the
    last token of a feedback, which a run that did all its work leaves there."""
    if not _wiring(construct).taken.size():
        return False  # it chose nothing yet
    goes_to: dict[str, list[str]] = {}
    for one in plan.all_queues:
        goes_to.setdefault(one.from_actor, []).append(one.to_actor)
    for actor in plan.actors:
        if actor.block is not None:
            goes_to.setdefault(actor.block[0].name, []).append(actor.name)
    found, left = {construct.name}, [construct.name]
    while left:
        for name in goes_to.get(left.pop(), ()):
            if name and name not in found:  # "": an output of the workflow
                found.add(name)
                left.append(name)
    return queue.from_actor in found


def still_waiting(plan: FifoPlan, within: tuple[str, ...] = ()) -> Iterator[str]:
    """What `wfpy run` says at its end of each `if_`, at any depth, that still
    waits, for which nothing more comes: one line each. Nothing of what came
    round to it by a feedback (`_came_round`), whose last token waits at every
    end."""
    lacking = {id(actor): (condition, lacks) for actor, condition, lacks in waits_for(plan)}
    for actor in plan.actors:
        if actor.kind == "workflow" and actor.sub_plan:
            yield from still_waiting(actor.sub_plan, (*within, actor.name))
        if actor.wiring is None or actor.kind != "control-if":
            continue
        inside = f" in {quoted('/'.join(within))}" if within else ""
        name, waits = actor.name, f"The if_ {quoted(actor.name)}{inside} still waits:"
        if id(actor) in lacking:
            condition, lacks = lacking[id(actor)]
            if _came_round(plan, actor, condition):
                continue
            froms = listed(dict.fromkeys(_end_said(q.from_actor, q.from_port) for q in lacks))
            yield (
                f"{waits} no value came from {froms} for "
                f"{_counted(condition.size(), 'condition')}. For each condition, the if_ takes one "
                f"value of every connection into its branches. Let {froms} send one each time, "
                f"or connect another port that does."
            )
            continue
        enters = {
            part.size(): part
            for part, _onward, _branch in actor.wiring.enters
            if part.size() and not _came_round(plan, actor, part)
        }
        if most := max(enters, default=0):
            sent = _end_said(enters[most].from_actor, enters[most].from_port)
            yield (
                f"{waits} no condition came for {_counted(most, 'value')} of {sent}. "
                f"Each condition lets one value of a connection into a branch. Connect a port "
                f"to {name}.cond that sends one condition for each value."
            )
            continue
        # With one side connected, a result that did not come moves no other.
        order = actor.wiring.order
        if order is not None and all(actor.in_queues.get(p) for p in RESULT_OF.values()):
            owed = order.peek(order.size())
            if owed:
                few = _counted(owed.count(owed[0]), "value")
                yield (
                    f"{waits} its {owed[0]} branch gave {few} too few. Its next value is used "
                    f"in the place of the missing one, so the results may not match the "
                    f"conditions. Have each branch give one value for each condition."
                )
                continue
        for branch, port in RESULT_OF.items():
            over = sum(fed.size() for fed in actor.in_queues.get(port, ()))
            if over and not (order is not None and order.size()):
                yield (
                    f"{waits} its {branch} branch gave {_counted(over, 'value')} too many, "
                    f"so the results may not match the conditions. "
                    f"Have each branch give one value for each condition."
                )
                break


def _end_said(actor: str, port: str) -> str:
    """A port as the workflow's body writes it: a node's, or the workflow's own."""
    return f"{actor}.{port}" if actor else quoted(port)


def _counted(number: int, of: str) -> str:
    return f"{number} {of}{'' if number == 1 else 's'}"


def _result_due(construct: RuntimeActor) -> Queue | None:
    """The queue of the next result, which is there: of the branch whose turn it
    is, or of the one that a written value chose."""
    wiring = _wiring(construct)
    branch = wiring.choice
    if wiring.order is not None:
        branch = next(iter(wiring.order.peek()), None)
    queues = construct.in_queues.get(RESULT_OF[branch]) if branch is not None else None
    return queues[0] if queues and queues[0].size() else None


def _give_a_result(construct: RuntimeActor, plan: FifoPlan) -> None:
    given, order = _result_due(construct), _wiring(construct).order
    assert given is not None
    if order is not None:
        order.dequeue()
    _tokens.hand_on(plan, construct.out_queues.get(RESULT, []), given.dequeue())


def _choose(construct: RuntimeActor, plan: FifoPlan) -> None:
    wiring = _wiring(construct)
    condition = construct.in_queues["cond"][0].dequeue()
    # Any token is a condition, None too, which is false. One with no truth of
    # its own (an array) fails the firing, which gives it back.
    branch = "then" if condition else "else"
    for waits, onward, into in wiring.enters:
        token = waits.dequeue()
        if into == branch:
            onward.enqueue(token)
    if wiring.order is not None and construct.in_queues.get(RESULT_OF[branch]):
        wiring.order.enqueue(branch)
    _take(construct, branch)


def _take(construct: RuntimeActor, branch: str, times: int = 1) -> None:
    """Let what is in *branch* go: the constructs in it have a turn for each of
    *times*, and its nodes fire once this firing has ended."""
    for turns in _wiring(construct).gives_turns.get(branch, []):
        for _ in range(times):
            turns.enqueue(True)
    taken = _wiring(construct).taken
    if branch not in taken.peek(2):
        taken.enqueue(branch)


def _give_the_items(construct: RuntimeActor, plan: FifoPlan) -> None:
    given = 0
    for item in _items(construct, plan):
        # Sent, and so copied, as it is given: a generator may change it for the
        # next one. A firing that is refused at a later one sends none.
        _tokens.send(plan, construct, "item", item)
        given += 1
    if given:
        _take(construct, "body", given)


def _items(construct: RuntimeActor, plan: FifoPlan) -> Iterator[Any]:
    """The items of the next list of a loop: of the value written in its call,
    whose turn it is, or of the one it is sent."""
    record, turns = _record(construct), _wiring(construct).turns
    if turns is not None:
        turns.dequeue()
        value, at = record.iterable, record.source
        try:
            iterator = iter(value)
        except TypeError as exc:
            raise ControlRefused(not_a_list_message(value, at)) from exc
        said = endless_list_message(construct.name, MOST_OF_AN_ITERATOR, at)
        yield from _every_item(value, iterator, ControlRefused(said))
        return

    queue, at = construct.in_queues["iter"][0], record.fed_at
    waits = (tuple(plan.overlay_path_prefix), queue.id, queue.size())
    # A copy, since going through a value may change it (an iterator). A firing
    # that fails gives the token back, so the run stops with it on the queue.
    value = _tokens.sealed(queue.dequeue(), _tokens.port_said(plan, construct.name, "iter"))

    def refused(said: str, why: str) -> ControlRefused:
        # A class of the person's may be given an `__iter__` or a `__len__`; no
        # change of theirs makes a number a list.
        if type(value).__module__ not in ("builtins", "itertools"):
            return ControlRefused(said)
        stays = (
            f"what {record.fed_by} sent to the loop {construct.name} {why}, and it is still on "
            "the loop's queue, so the run would stop there again"
        )
        return ControlRefused(said, stays, waits)

    try:
        iterator = iter(value)
    except TypeError as exc:
        said = sent_no_list_message(value, record.fed_by, construct.name, at)
        raise refused(said, "is no list") from exc
    said = endless_list_message(construct.name, MOST_OF_AN_ITERATOR, at)
    why = f"is an iterator of more than {MOST_OF_AN_ITERATOR} items"
    yield from _every_item(value, iterator, refused(said, why))


def _every_item(value: Any, iterator: Iterator[Any], endless: ControlRefused) -> Iterator[Any]:
    """Every item of *value*, whatever its length, where it says one; *endless*
    where it says none and gives more than `MOST_OF_AN_ITERATOR`."""
    says_its_length = isinstance(value, Sized)
    for number, item in enumerate(iterator, 1):
        if number > MOST_OF_AN_ITERATOR and not says_its_length:
            raise endless
        yield item
