"""Two mistakes that run as written and are said.

A `connect()` of two ports already joined: one connection joins two ports, so
the second is ignored. wfpy warns when the graph is built, at the second
`connect()`, and the sidecar's graph puts the same text on the node. (Another
producer into the same port is an error: `tests/test_a_port_has_one_producer.py`.)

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
from wfpy.graph import duplicate_connection_notice
from wfpy.sidecar import _handle_request


def _file(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "flow.py"
    path.write_text(text, encoding="utf-8")
    return path


def _line(path: Path, text: str) -> int:
    lines = path.read_text(encoding="utf-8").splitlines()
    return lines.index(text) + 1


def _graph(path: Path) -> dict[str, Any]:
    answer = _handle_request(
        {"file": str(path), "op": "wfpy.exportWorkflowGraph", "args": {"workflow": "flow"}}
    )
    assert answer.status == "ok", answer
    return (answer.diagnostic or {})["graph"]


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

    @workflow(inputs={"A": str}, outputs={"In": str})
    def flow() -> None:
        a, WF = Up(), Up()  # noqa: N806 - the name is the case
        connect("A", a.In)
        connect(a.Out, WF.In)
        connect(a.Out, "In")

    from wfpy.runner import _build_workflow_graph, build_plan

    graph = _build_workflow_graph(flow._wfpy_workflow)
    with pytest.raises(ValueError, match=r"one queue id, 'a\.Out-->WF\.In'"):
        build_plan(graph, flow._wfpy_workflow)


def test_the_graph_has_one_edge_for_a_pair_joined_twice(tmp_path: Path) -> None:
    path, _module = _twice(tmp_path)
    edge_ids = [edge["edgeId"] for edge in _graph(path)["edges"]]
    assert edge_ids == [
        "e:wf:A->n:a:p:In",
        "e:n:a:p:Out->n:t:p:In",
        "e:n:t:p:Out->wf:Out",
    ]


# --- what is one node, and how a node and a construct are named --------------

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


@task
class Reads:
    class Ports:
        In = Port[int](direction="in")
        Also = Port[int](direction="in")
        Out = Port[int](direction="out")

    @action(consumes={"In": 1}, produces={"Out": 1})
    def go(self, x):
        return x


@workflow(outputs={"Output": int, "Other": int})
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
        connect(p.Out, "Other")


@workflow(outputs={"Output": int, "Other": int})
def rebound():
    a = Src(value=1); b = Src(value=2)
    p = Pass()
    connect(a.Out, p.In)
    connect(p.Out, "Output")
    p = Pass()
    connect(b.Out, p.In)
    connect(p.Out, "Other")


@workflow(outputs={"Output": int})
def twoloops():
    p = Reads()
    l1 = loop([1, 2])
    with l1:
        connect(l1.item, p.In)
    l2 = loop([10, 20])
    with l2:
        connect(l2.item, p.Also)
    connect(p.Out, "Output")


def wire(x, y):
    connect(x.Out, y.In)


@workflow(outputs={"Output": int})
def via_helper():
    a = Src(value=1); p = Pass()
    wire(a, p)
    wire(a, p)
    connect(p.Out, "Output")


@workflow(outputs={"Output": int})
def anonymous():
    p = Reads()
    connect(Src(value=1).Out, p.In)
    connect(Src(value=2).Out, p.Also)
    connect(p.Out, "Output")


@workflow(outputs={"Output": int})
def alias():
    a = Src(value=1); p = Pass()
    q = p
    connect(a.Out, q.In)
    connect(a.Out, p.In)
    connect(p.Out, "Output")
"""


def _warned(path: Path, name: str) -> list[tuple[int, str]]:
    from wfpy.runner import _build_workflow_graph

    module = _load_module(str(path))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _build_workflow_graph(getattr(module, name)._wfpy_workflow)
    return [(w.lineno, str(w.message)) for w in caught if "a second time" in str(w.message)]


def _noticed(path: Path, name: str) -> list[tuple[str, int, str]]:
    answer = _handle_request(
        {"file": str(path), "op": "wfpy.exportWorkflowGraph", "args": {"workflow": name}}
    )
    assert answer.status == "ok", answer
    return [
        (node["id"], notice["location"]["line"], notice["message"])
        for node in (answer.diagnostic or {})["graph"]["nodes"]
        for notice in (node.get("metadata") or {}).get("diagnostics", [])
        if notice["code"] == "duplicate_connection"
    ]


@pytest.fixture
def more(tmp_path: Path) -> Path:
    path = tmp_path / "more.py"
    path.write_text(MORE, encoding="utf-8")
    return path


@pytest.mark.parametrize("name", ["samename", "rebound"])
def test_one_name_bound_to_two_nodes_is_two_nodes(more: Path, name: str) -> None:
    """Each `p` has one producer. Before, the sidecar's graph said a second
    producer on both."""
    assert _warned(more, name) == []
    assert _noticed(more, name) == []
    answer = _handle_request(
        {"file": str(more), "op": "wfpy.exportWorkflowGraph", "args": {"workflow": name}}
    )
    edges = (answer.diagnostic or {})["graph"]["edges"]
    assert len(edges) == 4


def test_a_connect_in_a_helper_is_said_at_the_body_s_call(more: Path) -> None:
    """Before, every call was said at the helper's own `connect()` line."""
    first = _line(more, "    wire(a, p)")
    text = duplicate_connection_notice("p.In", "a.Out", first)
    assert _warned(more, "via_helper") == [(first + 1, text)]
    # The static reading reads the helper with its parameters: it withholds.
    assert _noticed(more, "via_helper") == []


def test_an_alias_is_warned_of_by_the_run_and_by_the_static_graph(more: Path) -> None:
    """`q = p` names no node: the node is `p`'s, in the run and in the
    drawing, and `q.In` is its port. Before, the static graph withheld the
    warning, and drew neither edge `q` was written in."""
    [(line, text)] = _warned(more, "alias")
    lines = more.read_text(encoding="utf-8").splitlines()
    assert lines[line - 1] == "    connect(a.Out, p.In)"
    assert lines[line - 3] == "    q = p"
    assert _noticed(more, "alias") == [("p", line, text)]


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
    from wfpy.runner import _build_workflow_graph

    built = _build_workflow_graph(_load_module(str(more)).anonymous._wfpy_workflow)
    assert sorted(built.actors) == ["p", "src", "src_1"]
    answer = _handle_request(
        {"file": str(more), "op": "wfpy.exportWorkflowGraph", "args": {"workflow": "anonymous"}}
    )
    graph = (answer.diagnostic or {})["graph"]
    assert {n["id"]: n.get("ref") for n in graph["nodes"] if n.get("ref")} == {
        "p": "Reads",
        "src": "Src",
        "src_1": "Src",
    }
    assert [e["edgeId"] for e in graph["edges"]] == [
        "e:n:src:p:Out->n:p:p:In",
        "e:n:src_1:p:Out->n:p:p:Also",
        "e:n:p:p:Out->wf:Output",
    ]


def test_a_control_construct_has_its_body_s_name_in_every_text(more: Path, tmp_path: Path) -> None:
    """Before, the leftovers, the queue ids and the run's records said
    `loop_1.item-->p.In` of the loop the body names `l2`."""
    import json

    from wfpy.runner import _build_workflow_graph, build_plan

    module = _load_module(str(more))
    wf_def = module.twoloops._wfpy_workflow
    plan = build_plan(_build_workflow_graph(wf_def), wf_def)
    assert sorted(q.id for q in plan.all_queues) == [
        "l1.item-->p.In",
        "l2.item-->p.Also",
        "p.Out-->WF.Output",
    ]
    assert sorted(a.name for a in plan.actors) == ["l1", "l2", "p"]
    out = tmp_path / "out"
    run(module.twoloops, out_dir=out, run_id="r")
    trace = json.loads((out / "r" / "run.wf-queues.json").read_text(encoding="utf-8"))
    assert [left["queueId"] for left in trace["leftovers"]] == ["l2.item-->p.Also"]
    from wfpy.graph import export_graph_json

    graph = export_graph_json(_build_workflow_graph(wf_def))["graph"]
    assert sorted(n["label"] for n in graph["nodes"] if n["kind"] == "loop") == ["l1", "l2"]
