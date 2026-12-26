"""Two mistakes that run as written and are said.

A second producer connected into one input port: the node reads the one
connected first, and the other's tokens are never read. wfpy warns when the
graph is built, at the second `connect()`, and the sidecar's graph puts the
same text on the node.

An action with one output port that returns a dict with no key of that port:
wfpy reads the dict as a port map, so nothing is emitted. The run prints one
line, the first time each action of a node does it.

Neither changes what runs; both were silent before.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import pytest

from wfpy import Port, action, connect, run, task, workflow
from wfpy.cli import _load_module
from wfpy.graph import duplicate_connection_notice, second_producer_notice
from wfpy.sidecar import _handle_request

FLOW = """\
from wfpy import Port, action, connect, task, viewer, workflow


@task
class Up:
    tag: str

    class Ports:
        In = Port[str](direction="in")
        Out = Port[str](direction="out")

    @action(consumes={"In": 1}, produces={"Out": 1})
    def go(self, value):
        return f"{self.tag}:{value}"


@viewer
class Show:
    class Ports:
        In = Port[str](direction="in")


@workflow(inputs={"A": str, "B": str}, outputs={"Out": str})
def flow():
    a, b, t, show = Up(tag="a"), Up(tag="b"), Up(tag="t"), Show()
    connect("A", a.In)
    connect("B", b.In)
    connect(a.Out, t.In)
    connect(b.Out, t.In)
    connect("A", t.In)
    connect(a.Out, show.In)
    connect(b.Out, show.In)
    connect(t.Out, "Out")
"""


def _file(tmp_path: Path, text: str = FLOW) -> Path:
    path = tmp_path / "flow.py"
    path.write_text(text, encoding="utf-8")
    return path


def _line(path: Path, text: str) -> int:
    lines = path.read_text(encoding="utf-8").splitlines()
    return lines.index(text) + 1


def _built(path: Path) -> list[warnings.WarningMessage]:
    """What building the workflow of `path` warns of, as `wfpy run` builds it."""
    from wfpy.runner import _build_workflow_graph

    module = _load_module(str(path))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _build_workflow_graph(module.flow._wfpy_workflow)
    return [w for w in caught if "connected into this input port" in str(w.message)]


def test_a_second_producer_is_warned_of_at_its_connect(tmp_path: Path) -> None:
    path = _file(tmp_path)
    second, third = _built(path)
    assert (second.category, second.filename, second.lineno) == (
        UserWarning,
        str(path),
        _line(path, "    connect(b.Out, t.In)"),
    )
    assert str(second.message) == second_producer_notice("t.In", "a.Out", "b.Out")
    assert str(second.message) == (
        "t.In: b.Out is connected into this input port after a.Out. An input port reads "
        "one producer: the node reads a.Out and never reads what b.Out sends. Give the "
        "node an input port for each producer, or put a node that merges them in front "
        "of it."
    )
    # A boundary input is named as the `connect()` writes it.
    assert third.lineno == _line(path, '    connect("A", t.In)')
    assert str(third.message) == second_producer_notice("t.In", "a.Out", '"A"')


def test_the_run_is_unchanged(tmp_path: Path) -> None:
    module = _load_module(str(_file(tmp_path)))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        outputs = run(module.flow, {"A": "x", "B": "y"}, out_dir=tmp_path / "out")
    assert outputs == {"Out": ["t:a:x"]}


def test_one_producer_connected_into_several_inputs_is_no_second_producer(
    tmp_path: Path,
) -> None:
    text = FLOW.replace("    connect(b.Out, t.In)\n", "").replace('    connect("A", t.In)\n', "")
    text = text.replace(
        '    connect(t.Out, "Out")\n', '    connect(a.Out, b.In)\n    connect(t.Out, "Out")\n'
    )
    path = _file(tmp_path, text)
    # `b.In` is fed by "B" and by `a.Out`: one warning, of `b.In`; the fan-out
    # of `a.Out` to three inputs and the viewer's two producers are none.
    [said] = _built(path)
    assert str(said.message) == second_producer_notice("b.In", '"B"', "a.Out")


def test_a_nested_workflow_s_input_and_a_child_s_own_wiring_are_warned_of(
    tmp_path: Path,
) -> None:
    @task
    class Up:
        class Ports:
            In = Port[str](direction="in")
            Out = Port[str](direction="out")

        @action(consumes={"In": 1}, produces={"Out": 1})
        def go(self, value: str) -> str:
            return value

    @workflow(inputs={"X": str}, outputs={"Out": str})
    def child() -> None:
        u, v, w = Up(), Up(), Up()
        connect("X", u.In)
        connect("X", v.In)
        connect(u.Out, w.In)
        connect(v.Out, w.In)  # the child's own
        connect(w.Out, "Out")

    @workflow(inputs={"A": str, "B": str}, outputs={"Out": str})
    def parent() -> None:
        c = child()
        connect("A", c.X)
        connect("B", c.X)  # into the child's boundary
        connect(c.Out, "Out")

    with pytest.warns(UserWarning) as warned:
        run(parent, {"A": "a", "B": "b"}, out_dir=tmp_path)
    said = {str(w.message).split(":")[0] for w in warned if "connected into" in str(w.message)}
    assert said == {"c.X", "w.In"}


# --- the sidecar ----------------------------------------------------------


def _graph(path: Path) -> dict[str, Any]:
    answer = _handle_request(
        {"file": str(path), "op": "wfpy.exportWorkflowGraph", "args": {"workflow": "flow"}}
    )
    assert answer.status == "ok", answer
    return (answer.diagnostic or {})["graph"]


def test_the_graph_says_it_on_the_node_in_the_runtime_s_words(tmp_path: Path) -> None:
    path = _file(tmp_path)
    warned = _built(path)
    nodes = {n["id"]: n for n in _graph(path)["nodes"]}
    notices = nodes["t"]["metadata"]["diagnostics"]
    assert [(n["severity"], n["code"], n["message"], n["location"]["line"]) for n in notices] == [
        ("warning", "second_producer", str(w.message), w.lineno) for w in warned
    ]
    assert all(n["location"]["file"] == str(path) for n in notices)
    # The viewer reads both of its producers: nothing on it, nor elsewhere.
    assert [name for name, n in nodes.items() if "metadata" in n] == ["t"]


def test_a_node_whose_class_is_not_read_is_not_said_to_be_wrong(tmp_path: Path) -> None:
    """A class the sidecar does not follow may be a viewer, which reads every
    producer: it is not warned of."""
    text = FLOW.replace(
        "from wfpy import Port, action, connect, task, viewer, workflow\n",
        "from wfpy import Port, action, connect, task, viewer, workflow\n"
        "from elsewhere import Unknown\n",
    ).replace('Up(tag="t")', "Unknown()")
    nodes = {n["id"]: n for n in _graph(_file(tmp_path, text))["nodes"]}
    # It says only that its type is not read (`type_not_read`).
    said = (nodes["t"].get("metadata") or {}).get("diagnostics") or []
    assert [d["code"] for d in said] == ["type_not_read"]


# --- a dict with no key of the only output port ----------------------------


@task
class Prepare:
    class Ports:
        Kernel = Port[str](direction="in")
        Job = Port[object](direction="out")

    @action(consumes={"Kernel": 1}, produces={"Job": 1})
    def prepare(self, kernel: str) -> Any:
        return {"kernel": kernel, "name": "x"}


@task
class Keyed:
    class Ports:
        Kernel = Port[str](direction="in")
        Job = Port[object](direction="out")

    @action(consumes={"Kernel": 1}, produces={"Job": 1})
    def prepare(self, kernel: str) -> Any:
        return {"Job": None} if kernel == "none" else None


@task
class Quiet:
    class Ports:
        Kernel = Port[str](direction="in")

    @action(consumes={"Kernel": 1}, produces={})
    def note(self, kernel: str) -> Any:
        return {"kernel": kernel}


def _said(out: str) -> list[str]:
    return [line for line in out.splitlines() if "no key" in line]


def test_said_once_for_each_node_and_action_in_a_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    @workflow(inputs={"K": str}, outputs={})
    def inner() -> None:
        p = Prepare()
        connect("K", p.Kernel)

    @workflow(inputs={"K": str, "L": str}, outputs={})
    def flow() -> None:
        p, q, c = Prepare(), Prepare(), inner()
        connect("K", p.Kernel)
        connect("L", q.Kernel)
        connect("K", c.K)

    from wfpy.runner import _build_workflow_graph, build_plan, execute_plan

    plan = build_plan(_build_workflow_graph(flow._wfpy_workflow), flow._wfpy_workflow)
    for kernels in (["k1", "k2"], ["k3"]):
        for kernel in kernels:
            execute_plan(plan, out_dir=tmp_path, inputs={"K": kernel, "L": kernel})
    said = _said(capsys.readouterr().out)
    assert sorted(line.split(" returned")[0] for line in said) == [
        "[wfpy][task] c/p.prepare",
        "[wfpy][task] p.prepare",
        "[wfpy][task] q.prepare",
    ]

    # Another run says it again.
    run(flow, {"K": "k", "L": "l"}, out_dir=tmp_path / "again")
    assert len(_said(capsys.readouterr().out)) == 3


def test_not_said_of_none_of_a_keyed_dict_or_of_an_action_with_no_output(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    @workflow(inputs={"K": str}, outputs={"Out": object})
    def flow() -> None:
        keyed, quiet = Keyed(), Quiet()
        connect("K", keyed.Kernel)
        connect("K", quiet.Kernel)
        connect(keyed.Job, "Out")

    for kernel in ("none", "other"):
        assert run(flow, {"K": kernel}, out_dir=tmp_path / kernel) == {"Out": None}
    assert _said(capsys.readouterr().out) == []


# --- two ports joined twice -------------------------------------------------

TWICE = """\
from wfpy import Port, action, connect, task, workflow


@task
class Up:
    tag: str

    class Ports:
        In = Port[str](direction="in")
        Out = Port[str](direction="out")

    @action(consumes={"In": 1}, produces={"Out": 1})
    def go(self, value):
        if value == "boom":
            raise ValueError("boom")
        return f"{self.tag}:{value}"


@workflow(inputs={"A": str}, outputs={"Out": str})
def flow():
    a, t = Up(tag="a"), Up(tag="t")
    connect("A", a.In)
    connect(a.Out, t.In)
    connect(a.Out, t.In)
    connect(t.Out, "Out")
    connect(t.Out, "Out")
"""


def _twice(tmp_path: Path) -> tuple[Path, Any]:
    path = _file(tmp_path, TWICE)
    return path, _load_module(str(path))


def _joined_twice(path: Path) -> list[warnings.WarningMessage]:
    from wfpy.runner import _build_workflow_graph

    module = _load_module(str(path))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        graph = _build_workflow_graph(module.flow._wfpy_workflow)
    assert len(graph.connections) == 3
    return [w for w in caught if "a second time" in str(w.message)]


def test_a_pair_joined_twice_is_one_edge_and_is_said_at_the_second_connect(
    tmp_path: Path,
) -> None:
    path, _module = _twice(tmp_path)
    into_t, into_out = _joined_twice(path)
    # One producer twice is no second producer.
    assert _built(path) == []
    first = _line(path, "    connect(a.Out, t.In)")
    assert (into_t.category, into_t.filename, into_t.lineno) == (UserWarning, str(path), first + 1)
    assert str(into_t.message) == duplicate_connection_notice("t.In", "a.Out", first)
    assert str(into_t.message) == (
        f"t.In: a.Out is connected into this port a second time; it was connected at line "
        f"{first} already. One connection joins two ports: wfpy keeps the first and ignores "
        "this one. Remove one of the two."
    )
    first_out = _line(path, '    connect(t.Out, "Out")')
    assert into_out.lineno == first_out + 1
    assert str(into_out.message) == duplicate_connection_notice('"Out"', "t.Out", first_out)


def _quiet_run(flow: Any, inputs: dict[str, Any] | None = None, **options: Any) -> Any:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return run(flow, inputs, **options)


def test_a_pair_joined_twice_runs_as_one_edge(tmp_path: Path) -> None:
    """Before, the second queue held a copy of every token: `t` never read
    it, and its token was left under the id of the queue `t` read; the
    boundary output had each token twice."""
    import json

    _path, module = _twice(tmp_path)
    out = tmp_path / "out"
    assert _quiet_run(module.flow, {"A": "x"}, out_dir=out, run_id="r") == {"Out": ["t:a:x"]}
    trace = json.loads((out / "r" / "run.wf-queues.json").read_text())
    assert trace["leftovers"] == []
    for step in trace["steps"]:
        ids = [q["queueId"] for q in step["queueSizes"]]
        assert len(ids) == len(set(ids)), ids
    for line in (out / "r" / "run.wf-journal.jsonl").read_text().splitlines():
        produced = [queue for queue, _tokens in json.loads(line).get("produced", [])]
        assert len(produced) == len(set(produced)), line


def test_a_run_with_a_pair_joined_twice_is_replayed_at_every_step(tmp_path: Path) -> None:
    """Before, the replay put both of the journal's tokens of `a.Out-->t.In`
    into the second queue, which `t` does not read: from step 1 on, the
    replayed run gave no output."""
    import json

    _path, module = _twice(tmp_path)
    out = tmp_path / "out"
    assert _quiet_run(module.flow, {"A": "x"}, out_dir=out, run_id="first") == {"Out": ["t:a:x"]}
    steps = json.loads((out / "first" / "run.wf-queues.json").read_text())["steps"]
    for step in range(len(steps) + 1):
        outputs = _quiet_run(
            module.flow,
            out_dir=out,
            run_id=f"at{step}",
            resume_from=str(out / "first"),
            at_step=step,
        )
        assert outputs == {"Out": ["t:a:x"]}, step


def test_the_checkpoint_of_a_pair_joined_twice_has_one_queue_of_each_id(tmp_path: Path) -> None:
    import json

    _path, module = _twice(tmp_path)
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="boom"):
        _quiet_run(module.flow, {"A": "boom"}, out_dir=out, run_id="failed")
    saved = json.loads((out / "failed" / "run.wf-checkpoint.json").read_text())
    text = json.dumps(saved)
    assert text.count('"a.Out-->t.In"') <= 1
    assert text.count('"t.Out-->WF.Out"') <= 1


def test_the_graph_says_a_pair_joined_twice_on_the_node_in_the_runtime_s_words(
    tmp_path: Path,
) -> None:
    path, _module = _twice(tmp_path)
    warned = _joined_twice(path)
    nodes = {n["id"]: n for n in _graph(path)["nodes"]}
    said = [
        (n["code"], n["message"], n["location"]["line"])
        for name in ("t",)
        for n in nodes[name]["metadata"]["diagnostics"]
    ]
    # Into `t.In` on `t`, and into the boundary output on its producer, `t`.
    assert said == [("duplicate_connection", str(w.message), w.lineno) for w in warned]
    assert "metadata" not in nodes["a"]


def test_two_pairs_that_would_share_a_queue_id_are_refused() -> None:
    @task
    class Up:
        class Ports:
            In = Port[str](direction="in")
            Out = Port[str](direction="out")

        @action(consumes={"In": 1}, produces={"Out": 1})
        def go(self, value: str) -> str:
            return value

    @workflow(inputs={"Out": str}, outputs={"R": str})
    def flow() -> None:
        WF, t = Up(), Up()  # noqa: N806 - the name is the case
        connect(WF.Out, t.In)
        connect("Out", t.In)
        connect(t.Out, "R")

    from wfpy.runner import _build_workflow_graph, build_plan

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        graph = _build_workflow_graph(flow._wfpy_workflow)
    with pytest.raises(ValueError, match=r"one queue id, 'WF\.Out-->t\.In'"):
        build_plan(graph, flow._wfpy_workflow)


def test_the_graph_has_one_edge_for_a_pair_joined_twice(tmp_path: Path) -> None:
    path, _module = _twice(tmp_path)
    edge_ids = [edge["edgeId"] for edge in _graph(path)["edges"]]
    assert edge_ids == [
        "e:wf:A->n:a:p:In",
        "e:n:a:p:Out->n:t:p:In",
        "e:n:t:p:Out->wf:Out",
    ]


# --- what is one node, what reads its first producer, and where it is said ---

MORE = """\
from wfpy import Port, action, connect, if_, loop, task, workflow


@task
class Src:
    value: int

    class Ports:
        Out = Port[int](direction="out")

    @action(consumes={}, produces={"Out": 1})
    def go(self):
        return None


@task
class Pass:
    class Ports:
        In = Port[int](direction="in")
        Out = Port[int](direction="out")

    @action(consumes={"In": 1}, produces={"Out": 1})
    def go(self, x):
        return x


@workflow(outputs={"Output": int})
def samename():
    a = Src(value=1); b = Src(value=2)
    cond = if_(True)
    with cond.then:
        p = Pass()
        connect(a.Out, p.In)
        connect(p.Out, "Output")
    with cond.else_:
        p = Pass()
        connect(b.Out, p.In)
        connect(p.Out, "Output")


@workflow(outputs={"Output": int})
def rebound():
    a = Src(value=1); b = Src(value=2)
    p = Pass()
    connect(a.Out, p.In)
    connect(p.Out, "Output")
    p = Pass()
    connect(b.Out, p.In)
    connect(p.Out, "Output")


@workflow(outputs={"Output": int})
def twoloops():
    p = Pass()
    l1 = loop([1, 2])
    with l1:
        connect(l1.item, p.In)
    l2 = loop([10, 20])
    with l2:
        connect(l2.item, p.In)
    connect(p.Out, "Output")


@workflow(outputs={"Output": int})
def into_cond():
    a = Src(value=1); b = Src(value=2)
    c = if_(True)
    connect(a.Out, c.cond)
    connect(b.Out, c.cond)
    with c.then:
        p = Pass()
        connect(a.Out, p.In)
        connect(p.Out, "Output")


@workflow(outputs={"Output": int})
def into_iter():
    a = Src(value=1); b = Src(value=2)
    each = loop([])
    connect(a.Out, each.iter)
    connect(b.Out, each.iter)
    with each:
        p = Pass()
        connect(each.item, p.In)
    connect(p.Out, "Output")


def wire(x, y):
    connect(x.Out, y.In)


@workflow(outputs={"Output": int})
def via_helper():
    a = Src(value=1); b = Src(value=2); p = Pass()
    wire(a, p)
    wire(b, p)
    connect(p.Out, "Output")


@workflow(outputs={"Output": int})
def anonymous():
    p = Pass()
    connect(Src(value=1).Out, p.In)
    connect(Src(value=2).Out, p.In)
    connect(p.Out, "Output")


@workflow(outputs={"Output": int})
def alias():
    a = Src(value=1); b = Src(value=2); p = Pass()
    q = p
    connect(a.Out, q.In)
    connect(b.Out, p.In)
    connect(p.Out, "Output")
"""


def _warned(path: Path, name: str) -> list[tuple[int, str]]:
    from wfpy.runner import _build_workflow_graph

    module = _load_module(str(path))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _build_workflow_graph(getattr(module, name)._wfpy_workflow)
    return [(w.lineno, str(w.message)) for w in caught if "connected into this" in str(w.message)]


def _noticed(path: Path, name: str) -> list[tuple[str, int, str]]:
    answer = _handle_request(
        {"file": str(path), "op": "wfpy.exportWorkflowGraph", "args": {"workflow": name}}
    )
    assert answer.status == "ok", answer
    return [
        (node["id"], notice["location"]["line"], notice["message"])
        for node in (answer.diagnostic or {})["graph"]["nodes"]
        for notice in (node.get("metadata") or {}).get("diagnostics", [])
        if notice["code"] in ("second_producer", "duplicate_connection")
    ]


@pytest.fixture
def more(tmp_path: Path) -> Path:
    path = tmp_path / "more.py"
    path.write_text(MORE, encoding="utf-8")
    return path


@pytest.mark.parametrize("name", ["samename", "rebound"])
def test_one_name_bound_to_two_nodes_is_two_nodes(more: Path, name: str) -> None:
    """Each `p` reads one producer. Before, the sidecar's graph said a
    second producer and a duplicate connection on both, and kept one edge of
    the two `p.Out --> "Output"`."""
    assert _warned(more, name) == []
    assert _noticed(more, name) == []
    answer = _handle_request(
        {"file": str(more), "op": "wfpy.exportWorkflowGraph", "args": {"workflow": name}}
    )
    edges = (answer.diagnostic or {})["graph"]["edges"]
    assert len(edges) == 4


def test_a_control_construct_is_named_as_the_body_names_it(more: Path) -> None:
    """Before, the runtime said `after loop.item` (the construct's label)
    where the sidecar said `after l1.item`, the name the person wrote."""
    line = _line(more, "        connect(l2.item, p.In)")
    text = second_producer_notice("p.In", "l1.item", "l2.item")
    assert _warned(more, "twoloops") == [(line, text)]
    assert _noticed(more, "twoloops") == [("p", line, text)]


@pytest.mark.parametrize(
    ("name", "port", "written"),
    [
        ("into_cond", "c.cond", "    connect(b.Out, c.cond)"),
        ("into_iter", "each.iter", "    connect(b.Out, each.iter)"),
    ],
)
def test_a_control_construct_s_input_reads_its_first_producer(
    more: Path, name: str, port: str, written: str
) -> None:
    line = _line(more, written)
    text = second_producer_notice(port, "a.Out", "b.Out")
    assert _warned(more, name) == [(line, text)]
    node = port.split(".")[0]
    assert _noticed(more, name) == [(node, line, text)]


def test_a_connect_in_a_helper_is_said_at_the_body_s_call(more: Path) -> None:
    """Before, every call was said at the helper's own `connect()` line."""
    line = _line(more, "    wire(b, p)")
    assert _warned(more, "via_helper") == [(line, second_producer_notice("p.In", "a.Out", "b.Out"))]
    # The static reading reads the helper with its parameters: it withholds.
    assert _noticed(more, "via_helper") == []


def test_an_alias_is_warned_of_by_the_run_and_by_the_static_graph(more: Path) -> None:
    """`q = p` names no node: the node is `p`'s, in the run and in the
    drawing, and `q.In` is its port. Before, the static graph withheld the
    warning, and drew neither edge `q` was written in."""
    [(line, text)] = _warned(more, "alias")
    lines = more.read_text(encoding="utf-8").splitlines()
    assert lines[line - 1] == "    connect(b.Out, p.In)"
    assert lines[line - 3] == "    q = p"
    assert _noticed(more, "alias") == [("p", line, text)]


def test_a_streamblocks_node_reads_every_producer() -> None:
    from wfpy import streamblocks
    from wfpy.runner import _build_workflow_graph

    @task
    class Feed:
        class Ports:
            Out = Port[str](direction="out")

        @action(consumes={}, produces={"Out": 1})
        def go(self) -> None:
            return None

    @streamblocks(facade="instance", network="n.py")
    class Design:
        class Ports:
            stimulus = Port[str](direction="in")
            out = Port[str](direction="out")

    @workflow(outputs={"Out": str})
    def flow() -> None:
        a, b, d = Feed(), Feed(), Design()
        connect(a.Out, d.stimulus)
        connect(b.Out, d.stimulus)
        connect(d.out, "Out")

    # Only the warning this is about: any other one given meanwhile, from
    # this thread or another, is not this test's.
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        _build_workflow_graph(flow._wfpy_workflow)
    assert [str(w.message) for w in said if "d.stimulus" in str(w.message)] == []


def test_a_class_workflow_s_connection_written_twice_is_said_at_its_line(
    tmp_path: Path,
) -> None:
    path = tmp_path / "boxed.py"
    path.write_text(
        "from wfpy import Port, workflow\n"
        "\n"
        "@workflow\n"
        "class Boxed:\n"
        "    class Ports:\n"
        '        A = Port[int](direction="in")\n'
        '        Out = Port[int](direction="out")\n'
        "\n"
        '    connections = [("A", "Out"), ("A", "Out")]\n',
        encoding="utf-8",
    )
    module = _load_module(str(path))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = run(module.Boxed, {"A": 3}, out_dir=tmp_path / "out")
    assert result == {"Out": [3]}
    [said] = [w for w in caught if "a second time" in str(w.message)]
    assert (said.filename, said.lineno) == (str(path), 9)
    assert str(said.message) == duplicate_connection_notice('"Out"', '"A"', 9)


def test_a_node_made_in_a_connect_has_the_runtime_s_name_in_both(more: Path) -> None:
    """Before, the runtime said `source_1.Out` (here `src_1.Out`) and the
    sidecar's graph `Src(value=2).Out`, with no node of that name."""
    line = _line(more, "    connect(Src(value=2).Out, p.In)")
    text = second_producer_notice("p.In", "src.Out", "src_1.Out")
    assert _warned(more, "anonymous") == [(line, text)]
    assert _noticed(more, "anonymous") == [("p", line, text)]
    answer = _handle_request(
        {"file": str(more), "op": "wfpy.exportWorkflowGraph", "args": {"workflow": "anonymous"}}
    )
    graph = (answer.diagnostic or {})["graph"]
    assert {n["id"]: n.get("ref") for n in graph["nodes"] if n.get("ref")} == {
        "p": "Pass",
        "src": "Src",
        "src_1": "Src",
    }
    assert [e["edgeId"] for e in graph["edges"]] == [
        "e:n:src:p:Out->n:p:p:In",
        "e:n:src_1:p:Out->n:p:p:In",
        "e:n:p:p:Out->wf:Output",
    ]


def test_a_control_construct_has_its_body_s_name_in_every_text(more: Path, tmp_path: Path) -> None:
    """Before, the warning said `l2.item` while the leftovers, the queue ids
    and the run's records said `loop_1.item-->p.In`."""
    import json

    from wfpy.runner import _build_workflow_graph, build_plan

    module = _load_module(str(more))
    wf_def = module.twoloops._wfpy_workflow
    [said] = _warned(more, "twoloops")
    assert said[1].startswith("p.In: l2.item is connected into this input port after l1.item.")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # said above, by `_warned`
        plan = build_plan(_build_workflow_graph(wf_def), wf_def)
    assert sorted(q.id for q in plan.all_queues) == [
        "l1.item-->p.In",
        "l2.item-->p.In",
        "p.Out-->WF.Output",
    ]
    assert sorted(a.name for a in plan.actors) == ["l1", "l2", "p"]
    out = tmp_path / "out"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        run(module.twoloops, out_dir=out, run_id="r")
    trace = json.loads((out / "r" / "run.wf-queues.json").read_text(encoding="utf-8"))
    assert [left["queueId"] for left in trace["leftovers"]] == ["l2.item-->p.In"]
    from wfpy.graph import export_graph_json

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        graph = export_graph_json(_build_workflow_graph(wf_def))["graph"]
    assert sorted(n["label"] for n in graph["nodes"] if n["kind"] == "loop") == ["l1", "l2"]
