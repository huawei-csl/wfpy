from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from wfpy.rewrite import RewriteEngine, RewriteError, load_module
from wfpy.sidecar import _MUTATION_OPS, SUPPORTED_OPS, _handle_request


def test_sidecar_update_node_parameter_rewrites_source(tmp_path: Path) -> None:
    src = tmp_path / "wf.py"
    src.write_text(
        '''
from wfpy import workflow


@workflow
def demo():
    worker = Worker(scale=3)
'''.lstrip(),
        encoding="utf-8",
    )

    resp = _handle_request(
        {
            "file": str(src),
            "op": "wfpy.updateNodeParameter",
            "args": {
                "workflow": "demo",
                "entity": "worker",
                "parameterName": "scale",
                "newValue": "7",
            },
        }
    )

    assert resp.status == "ok"
    assert "worker = Worker(scale=7)" in src.read_text(encoding="utf-8")


def test_sidecar_update_definition_parameter_rewrites_source(tmp_path: Path) -> None:
    src = tmp_path / "wf.py"
    src.write_text(
        '''
class Worker:
    pass
'''.lstrip(),
        encoding="utf-8",
    )

    resp = _handle_request(
        {
            "file": str(src),
            "op": "wfpy.updateDefinitionParameter",
            "args": {
                "entityType": "Worker",
                "parameterName": "scale",
                "parameterText": "scale: int = 7",
            },
        }
    )

    updated = src.read_text(encoding="utf-8")
    assert resp.status == "ok"
    assert "def __init__(self, scale: int = 7):" in updated


def test_sidecar_update_factory_parameter_rewrites_source(tmp_path: Path) -> None:
    src = tmp_path / "wf.py"
    src.write_text(
        '''
from wfpy import workflow


def make_demo(scale: int = 3):
    @workflow
    def demo():
        _ = scale
        return None

    return demo
'''.lstrip(),
        encoding="utf-8",
    )

    resp = _handle_request(
        {
            "file": str(src),
            "op": "wfpy.updateDefinitionParameter",
            "args": {
                "entityType": "make_demo",
                "parameterName": "scale",
                "parameterText": "scale: int = 7",
            },
        }
    )

    updated = src.read_text(encoding="utf-8")
    assert resp.status == "ok"
    assert "def make_demo(scale: int = 7):" in updated


def test_sidecar_rejects_oversized_definition_parameter_text(tmp_path: Path) -> None:
    src = tmp_path / "wf.py"
    src.write_text(
        '''
from wfpy import workflow


def make_demo(scale: int = 3):
    @workflow
    def demo():
        _ = scale
        return None

    return demo
'''.lstrip(),
        encoding="utf-8",
    )

    resp = _handle_request(
        {
            "file": str(src),
            "op": "wfpy.updateDefinitionParameter",
            "args": {
                "entityType": "make_demo",
                "parameterName": "scale",
                "parameterText": f"scale: int = {'x' * 5000}",
            },
        }
    )

    assert resp.status == "error"
    assert (resp.diagnostic or {}).get("code") == "payload_too_large"


def test_rewrite_engine_rejects_stale_save(tmp_path: Path) -> None:
    src = tmp_path / "wf.py"
    src.write_text(
        '''
class Worker:
    pass
'''.lstrip(),
        encoding="utf-8",
    )

    module, source_text, _revision = load_module(str(src))
    engine = RewriteEngine(str(src), module, source_text)
    engine.update_definition_parameter(
        entityType="Worker",
        parameterName="scale",
        parameterText="scale: int = 7",
    )

    src.write_text(
        '''
class Worker:
    other = 1
'''.lstrip(),
        encoding="utf-8",
    )

    with pytest.raises(RewriteError, match="source changed during rewrite"):
        engine.save()

# ── contract v2: capabilities, stable graph ids, checkConnection, connect-by-id ──


_WF_WITH_EDGE = '''
from wfpy import workflow


@workflow
def demo():
    producer = Producer()
    consumer = Consumer()
    connect(producer.Out, consumer.In)
'''.lstrip()


def test_sidecar_get_capabilities_reports_v2_contract() -> None:
    resp = _handle_request({"op": "wfpy.getCapabilities"})
    assert resp.status == "ok"
    diag = resp.diagnostic or {}
    assert diag.get("protocolVersion") == 2
    # supportedOps is generated + canonical (exportGraph, not exportWorkflowGraph).
    assert "exportGraph" in diag["supportedOps"]
    assert "exportWorkflowGraph" not in diag["supportedOps"]
    assert "getCapabilities" in diag["supportedOps"]
    assert "checkConnection" in diag["supportedOps"]
    assert diag["features"]["stableIds"] is True
    assert diag["features"]["checkConnection"] is True


def test_sidecar_protocol_contracts_alias_matches_capabilities() -> None:
    a = _handle_request({"op": "wfpy.getCapabilities"}).diagnostic
    b = _handle_request({"op": "wfpy.protocolContracts"}).diagnostic
    assert a == b


def test_sidecar_export_graph_has_additive_stable_ids(tmp_path: Path) -> None:
    src = tmp_path / "wf.py"
    src.write_text(_WF_WITH_EDGE, encoding="utf-8")

    # The canonical `exportGraph` alias resolves to the graph export.
    resp = _handle_request({"file": str(src), "op": "wfpy.exportGraph", "args": {}})
    assert resp.status == "ok"
    graph = (resp.diagnostic or {})["graph"]

    node = next(n for n in graph["nodes"] if n["id"] == "producer")
    # Existing field kept (diagram-safe) + canonical id added.
    assert node["id"] == "producer"
    assert node["nodeId"] == "n:producer"

    edge = graph["edges"][0]
    assert edge["id"] == "e1"  # legacy id preserved
    assert edge["edgeId"] == "e:n:producer:p:Out->n:consumer:p:In"
    assert edge["from"]["portId"] == "n:producer:p:Out"
    assert edge["to"]["portId"] == "n:consumer:p:In"

    # Source locations (contract v2): nodes/edges carry {file, line}.
    assert node["location"]["file"] == str(src)
    assert node["location"]["line"] == 6  # `producer = Producer()`
    assert edge["location"]["line"] == 8  # `connect(producer.Out, consumer.In)`


def test_sidecar_check_connection_validates_existence(tmp_path: Path) -> None:
    src = tmp_path / "wf.py"
    # The pair not yet joined: one the file has is refused as written already
    # (`test_a_connection_the_workflow_already_has_is_refused`).
    src.write_text(
        _WF_WITH_EDGE.replace("    connect(producer.Out, consumer.In)\n", ""), encoding="utf-8"
    )

    ok = _handle_request(
        {
            "file": str(src),
            "op": "wfpy.checkConnection",
            "args": {"workflow": "demo", "sourceId": "n:producer:p:Out", "targetId": "n:consumer:p:In"},
        }
    )
    assert ok.status == "ok"
    assert (ok.diagnostic or {}).get("code") == "connection_ok"
    assert (ok.diagnostic or {}).get("preflightToken")

    bad = _handle_request(
        {
            "file": str(src),
            "op": "wfpy.checkConnection",
            "args": {"workflow": "demo", "sourceId": "n:missing:p:Out", "targetId": "n:consumer:p:In"},
        }
    )
    assert bad.status == "error"
    assert (bad.diagnostic or {}).get("code") == "parse_error"


def test_sidecar_connect_accepts_canonical_ids(tmp_path: Path) -> None:
    src = tmp_path / "wf.py"
    src.write_text(
        '''
from wfpy import workflow


@workflow
def demo():
    producer = Producer()
    consumer = Consumer()
'''.lstrip(),
        encoding="utf-8",
    )

    resp = _handle_request(
        {
            "file": str(src),
            "op": "wfpy.connect",
            "args": {"workflow": "demo", "sourceId": "n:producer:p:Out", "targetId": "n:consumer:p:In"},
        }
    )
    assert resp.status == "ok"
    assert "connect(producer.Out, consumer.In)" in src.read_text(encoding="utf-8")


def test_sidecar_error_has_code_and_revision(tmp_path: Path) -> None:
    src = tmp_path / "wf.py"
    src.write_text(_WF_WITH_EDGE, encoding="utf-8")

    resp = _handle_request(
        {"file": str(src), "op": "wfpy.deleteNode", "args": {"workflow": "demo", "name": "ghost"}}
    )
    assert resp.status == "error"
    assert (resp.diagnostic or {}).get("code")  # always present now
    assert resp.revision  # on-disk revision reported, not empty


_WF_TYPED = '''
from wfpy import guard, workflow, task


@task
class Producer:
    class Ports:
        Out = Port[int](direction="out")

    @guard(lambda self: True)
    def action(self) -> int:
        return 1


@task
class Consumer:
    class Ports:
        In = Port[int](direction="in")

    def action(self, value) -> None:
        print(value)


@workflow
def demo():
    p = Producer()
    c = Consumer()
'''.lstrip()


def test_sidecar_check_connection_validates_direction_and_type(tmp_path: Path) -> None:
    src = tmp_path / "wf.py"
    src.write_text(_WF_TYPED, encoding="utf-8")

    def check(source_id: str, target_id: str):
        return _handle_request(
            {
                "file": str(src),
                "op": "wfpy.checkConnection",
                "args": {"workflow": "demo", "sourceId": source_id, "targetId": target_id},
            }
        )

    ok = check("n:p:p:Out", "n:c:p:In")
    assert ok.status == "ok"
    assert (ok.diagnostic or {}).get("semanticValidation") == "type"  # port metadata resolved

    # Wrong direction: In is an input, can't be a source.
    bad_dir = check("n:c:p:In", "n:p:p:Out")
    assert bad_dir.status == "error"
    assert (bad_dir.diagnostic or {}).get("code") == "invalid_source_direction"

    # Type mismatch.
    src.write_text(_WF_TYPED.replace('In = Port[int]', 'In = Port[str]'), encoding="utf-8")
    mismatch = check("n:p:p:Out", "n:c:p:In")
    assert mismatch.status == "error"
    assert (mismatch.diagnostic or {}).get("code") == "type_mismatch"


def test_sidecar_expected_revision_optimistic_concurrency(tmp_path: Path) -> None:
    src = tmp_path / "wf.py"
    src.write_text(
        '''
from wfpy import workflow


@workflow
def demo():
    worker = Worker(scale=1)
'''.lstrip(),
        encoding="utf-8",
    )

    rev = _handle_request({"file": str(src), "op": "wfpy.exportGraph", "args": {}}).revision
    assert rev

    # Matching revision → the mutation proceeds.
    ok = _handle_request(
        {
            "file": str(src),
            "op": "wfpy.updateNodeParameter",
            "args": {
                "workflow": "demo", "entity": "worker", "parameterName": "scale",
                "newValue": "5", "expectedRevision": rev,
            },
        }
    )
    assert ok.status == "ok"
    assert "worker = Worker(scale=5)" in src.read_text(encoding="utf-8")

    # Stale revision → rejected (the file changed since the client last read it).
    stale = _handle_request(
        {
            "file": str(src),
            "op": "wfpy.updateNodeParameter",
            "args": {
                "workflow": "demo", "entity": "worker", "parameterName": "scale",
                "newValue": "9", "expectedRevision": "sha256:deadbeef",
            },
        }
    )
    assert stale.status == "error"
    assert (stale.diagnostic or {}).get("code") == "concurrent_source_modification"
    assert "worker = Worker(scale=5)" in src.read_text(encoding="utf-8")  # unchanged


_WF_SCOPED = '''
from wfpy import workflow, task


@task
class P:
    class Ports:
        Out = Port[int](direction="out")
        In = Port[int](direction="in")


@workflow
def demo():
    ctrl = wfpy.if_(flag)
    with ctrl.then:
        a = P()
    with ctrl.else_:
        b = P()
    top = P()
'''.lstrip()


def test_sidecar_check_connection_rejects_cross_scope(tmp_path: Path) -> None:
    src = tmp_path / "wf.py"
    src.write_text(_WF_SCOPED, encoding="utf-8")

    def check(s: str, t: str):
        return _handle_request(
            {"file": str(src), "op": "wfpy.checkConnection",
             "args": {"workflow": "demo", "sourceId": s, "targetId": t}}
        )

    # `then` vs `else` branch → cross-scope, rejected.
    bad = check("n:a:p:Out", "n:b:p:In")
    assert bad.status == "error"
    assert (bad.diagnostic or {}).get("code") == "cross_scope_disallowed"

    # root → nested (ancestor relationship) is allowed.
    assert check("n:top:p:Out", "n:a:p:In").status == "ok"
    # same scope is allowed.
    assert check("n:a:p:Out", "n:a:p:In").status == "ok"


def test_sidecar_graph_emits_control_flow_scopes(tmp_path: Path) -> None:
    src = tmp_path / "wf.py"
    src.write_text(_WF_SCOPED, encoding="utf-8")
    graph = (_handle_request({"file": str(src), "op": "wfpy.exportGraph", "args": {}}).diagnostic or {})["graph"]
    by_id = {n["id"]: n.get("scope") for n in graph["nodes"]}
    assert by_id["a"] == "scope:ctrl:then"
    assert by_id["b"] == "scope:ctrl:else"
    assert by_id["top"] == "scope:root"


#: The ops that wrote an `if_()` or a `loop()`, and a move into a block of one
#: that an old file has.
_CONSTRUCT_OPS = {
    "createIf": {"name": "c", "condition_expr": "flag"},
    "createLoop": {"name": "c", "iterable_expr": "[1]"},
    "wrapInIf": {"node_names": ["top"], "condition_expr": "flag"},
    "wrapInLoop": {"node_names": ["top"], "iterable_expr": "[1]"},
    "unwrapControl": {"name": "ctrl"},
    "moveNode": {"name": "top", "target_control": "ctrl", "target_scope": "then"},
}


@pytest.mark.parametrize("op", _CONSTRUCT_OPS)
def test_an_op_that_wrote_an_if_or_a_loop_is_refused_in_words(tmp_path: Path, op: str) -> None:
    src = tmp_path / "wf.py"
    src.write_text(_WF_SCOPED, encoding="utf-8")
    args = {"workflow": "demo", **_CONSTRUCT_OPS[op]}
    reply = _handle_request({"file": str(src), "op": f"wfpy.{op}", "args": args})
    assert (reply.status, reply.diagnostic) == ("error", {"code": "construct_gone"})
    assert reply.message == (
        "wfpy has no if_() or loop() any more. Write Python's own \"if\" or \"for\" in the "
        "workflow's file."
    )
    assert src.read_text(encoding="utf-8") == _WF_SCOPED
    # An editor that asks for it is told so, and not that the op is unknown.
    assert op in SUPPORTED_OPS


def test_a_node_of_an_old_file_s_branch_is_moved_out_of_it(tmp_path: Path) -> None:
    src = tmp_path / "wf.py"
    src.write_text(_WF_SCOPED, encoding="utf-8")
    args = {"workflow": "demo", "name": "a", "target_control": "", "target_scope": "root"}
    reply = _handle_request({"file": str(src), "op": "wfpy.moveNode", "args": args})
    assert reply.status == "ok", reply.message
    assert "\n    a = P()\n" in src.read_text(encoding="utf-8")


_WF_BAD_EDGE = '''
from wfpy import guard, workflow, task


@task
class Producer:
    class Ports:
        Out = Port[int](direction="out")

    @guard(lambda self: True)
    def action(self) -> int:
        return 1


@task
class Consumer:
    class Ports:
        In = Port[str](direction="in")

    def action(self, value) -> None:
        print(value)


@workflow
def demo():
    producer = Producer()
    consumer = Consumer()
    connect(producer.Out, consumer.In)
'''.lstrip()


def test_sidecar_export_graph_flags_bad_edge(tmp_path: Path) -> None:
    src = tmp_path / "wf.py"
    src.write_text(_WF_BAD_EDGE, encoding="utf-8")

    graph = (_handle_request({"file": str(src), "op": "wfpy.exportGraph", "args": {}}).diagnostic or {})["graph"]

    # Partial flag set because a diagnostic exists.
    assert graph.get("partial") is True
    # The type-mismatched edge is still emitted (renders, marked) and carries diagnostics.
    edge = graph["edges"][0]
    meta = edge["meta"]
    assert meta["isErrored"] is True
    assert meta["errorMessage"]
    assert meta["diagnostics"][0]["code"] == "type_mismatch"
    assert meta["diagnostics"][0]["severity"] == "error"
    # The edge itself is not dropped.
    assert edge["from"]["nodeId"] == "producer"
    assert edge["to"]["nodeId"] == "consumer"


def test_sidecar_export_graph_does_not_flag_valid_edge(tmp_path: Path) -> None:
    src = tmp_path / "wf.py"
    src.write_text(_WF_BAD_EDGE.replace('In = Port[str]', 'In = Port[int]'), encoding="utf-8")

    graph = (_handle_request({"file": str(src), "op": "wfpy.exportGraph", "args": {}}).diagnostic or {})["graph"]

    # A clean graph adds nothing: no partial flag, no errors, no edge diagnostics.
    assert "partial" not in graph
    assert "errors" not in graph
    for edge in graph["edges"]:
        assert "meta" not in edge or "diagnostics" not in edge.get("meta", {})


def test_sidecar_export_graph_clean_file_is_additive_only(tmp_path: Path) -> None:
    """Regression guard: a clean file's exported graph must be byte-identical to the bare
    engine export — no partial/errors/meta.diagnostics keys added."""
    src = tmp_path / "wf.py"
    src.write_text(_WF_TYPED + "    connect(p.Out, c.In)\n", encoding="utf-8")

    module, source_text, _rev = load_module(str(src))
    bare = RewriteEngine(str(src), module, source_text).export_workflow_graph(workflow=None)

    graph = (_handle_request({"file": str(src), "op": "wfpy.exportGraph", "args": {}}).diagnostic or {})["graph"]

    import json as _json

    assert _json.dumps(graph, sort_keys=True) == _json.dumps(bare, sort_keys=True)
    assert "partial" not in graph
    assert "errors" not in graph
    for node in graph["nodes"]:
        assert "diagnostics" not in node.get("meta", {})
    for edge in graph["edges"]:
        assert "diagnostics" not in edge.get("meta", {})


def test_sidecar_export_graph_syntax_error_is_partial_not_catastrophic(tmp_path: Path) -> None:
    src = tmp_path / "wf.py"
    src.write_text("def f(:\n    x = 1\n", encoding="utf-8")

    resp = _handle_request({"file": str(src), "op": "wfpy.exportGraph", "args": {}})

    # A syntax error degrades to a partial graph, NOT a catastrophic status: error.
    assert resp.status == "ok"
    graph = (resp.diagnostic or {})["graph"]
    assert graph["partial"] is True
    assert graph["nodes"] == []
    assert graph["edges"] == []
    err = graph["errors"][0]
    assert err["code"] == "syntax_error"
    assert err["severity"] == "error"
    assert err["location"]["file"] == str(src)
    # The line of the fault, which is the one Python names. It was 2: the
    # line libcst stops at, one past the header that is at fault.
    assert err["location"]["line"] == 1


def test_sidecar_export_graph_reports_partial_graph_feature() -> None:
    diag = _handle_request({"op": "wfpy.getCapabilities"}).diagnostic or {}
    assert diag["features"]["partialGraph"] is True


def test_sidecar_connect_enforces_preflight(tmp_path: Path) -> None:
    src = tmp_path / "wf.py"
    src.write_text(_WF_SCOPED, encoding="utf-8")

    # The actual connect mutation (not just checkConnection) rejects a cross-scope edge
    # and writes nothing.
    resp = _handle_request(
        {"file": str(src), "op": "wfpy.connect",
         "args": {"workflow": "demo", "sourceId": "n:a:p:Out", "targetId": "n:b:p:In"}}
    )
    assert resp.status == "error"
    assert (resp.diagnostic or {}).get("code") == "cross_scope_disallowed"
    assert "connect(" not in src.read_text(encoding="utf-8")


# wfpy plan --best-effort uses build_partial_graph, which (on a failed connect to
# a non-existent port) keeps the node flagged AND now renders the dropped edge as a
# broken edge to a synthesized phantom port.
_WF_PARTIAL_BAD_PORT = '''
from wfpy import workflow, task, connect, Port


@task
class Producer:
    class Ports:
        Out = Port[int](direction="out")

    def action(self) -> int:
        return 1


@task
class Consumer:
    class Ports:
        In = Port[int](direction="in")

    def action(self, value: int) -> None:
        print(value)


@workflow
def demo():
    producer = Producer()
    consumer = Consumer()
    connect(producer.Out, consumer.Nope)
'''.lstrip()


def test_partial_graph_renders_broken_edge_and_phantom_port(tmp_path: Path) -> None:
    from wfpy.partial import build_partial_graph

    src = tmp_path / "wf.py"
    src.write_text(_WF_PARTIAL_BAD_PORT, encoding="utf-8")

    data = build_partial_graph(str(src), "demo", RuntimeError("elaboration failed"))
    g = data["graph"]
    assert data["partial"] is True

    nodes = {n["label"]: n for n in g["nodes"]}
    node_by_id = {n["id"]: n for n in g["nodes"]}
    consumer = nodes["consumer"]

    # (a) The consumer node grew a phantom port named "Nope" (the bad target port).
    phantom = [p for p in consumer["ports"] if p["name"] == "Nope"]
    assert len(phantom) == 1
    assert phantom[0]["direction"] == "in"
    assert phantom[0]["id"] == f"port:{consumer['id']}:Nope"
    assert phantom[0]["isErrored"] is True

    # (b) A broken edge lands on that phantom port, marked errored with the message.
    broken = [e for e in g["edges"] if e.get("meta", {}).get("isErrored")]
    assert len(broken) == 1
    edge = broken[0]
    assert node_by_id[edge["toNode"]]["label"] == "consumer"
    assert edge["to"] == f"port:{consumer['id']}:Nope"
    assert edge["from"] == f"port:{nodes['producer']['id']}:Out"
    assert edge["meta"]["errorMessage"]
    assert edge["meta"]["diagnostics"][0]["code"] == "unknown_port"
    assert edge["meta"]["diagnostics"][0]["severity"] == "error"

    # (c) The consumer node still carries its node-level error flag.
    assert consumer["meta"]["isErrored"] is True


def test_partial_graph_flags_a_node_given_whole_to_connect(tmp_path: Path) -> None:
    """``connect(producer.Out, consumer)``: the message is the consumer's, not lost."""
    from wfpy.partial import build_partial_graph

    src = tmp_path / "wf.py"
    src.write_text(_WF_PARTIAL_BAD_PORT.replace("consumer.Nope", "consumer"), encoding="utf-8")

    data = build_partial_graph(str(src), "demo", RuntimeError("elaboration failed"))
    consumer = next(n for n in data["graph"]["nodes"] if n["label"] == "consumer")
    diagnostics = consumer["meta"]["diagnostics"]
    assert [d["code"] for d in diagnostics] == ["node_not_port"]
    assert "target is the node 'consumer'" in diagnostics[0]["message"]
    assert "consumer.In" in diagnostics[0]["message"]
    assert consumer["location"]["line"] == 26


def test_python_environment_names_the_interpreter_and_the_files_import_roots(tmp_path):
    import sys

    from wfpy.sidecar import SUPPORTED_OPS, _handle_request

    project = tmp_path / "project"
    package = project / "flows"
    package.mkdir(parents=True)
    (project / "pyproject.toml").write_text("[project]\nname = 'p'\n", encoding="utf-8")
    (package / "__init__.py").write_text("", encoding="utf-8")
    # Not a file that parses: the answer is the interpreter's, not the source's.
    workflow = package / "main.py"
    workflow.write_text("def broken(:\n", encoding="utf-8")

    response = _handle_request({"op": "wfpy.pythonEnvironment", "file": str(workflow)})

    assert response.status == "ok"
    answer = response.diagnostic
    assert answer["interpreter"] == sys.executable
    assert answer["prefix"] == sys.prefix
    assert answer["roots"][0] == str(package.resolve())
    assert str(project.resolve()) in answer["roots"]
    # Where wfpy itself is imported from, and no folder of the standard library.
    import os
    import sysconfig

    import wfpy

    wfpy_root = str(Path(wfpy.__file__).resolve().parent.parent)
    assert wfpy_root in answer["libraryPaths"] or wfpy_root in answer["roots"]
    assert os.path.realpath(sysconfig.get_paths()["stdlib"]) not in answer["libraryPaths"]
    assert all(os.path.isdir(entry) for entry in answer["libraryPaths"])
    assert not set(answer["roots"]) & set(answer["libraryPaths"])
    # Not the folder this process was started in, nor the interpreter's own.
    assert os.path.realpath(os.getcwd()) not in answer["libraryPaths"]
    assert os.path.realpath(sys.prefix) not in answer["libraryPaths"]
    assert "pythonEnvironment" in SUPPORTED_OPS


def test_python_environment_that_fails_is_an_error_answer_not_a_crash(monkeypatch, tmp_path):
    import wfpy.sidecar as sidecar

    def broken(file_path):
        raise RuntimeError("no interpreter today")

    monkeypatch.setattr(sidecar, "python_environment", broken)
    response = sidecar._handle_request({"op": "pythonEnvironment", "file": str(tmp_path / "w.py")})

    assert response.status == "error"
    assert response.diagnostic == {"code": "internal_error"}
    assert "no interpreter today" in response.message


def test_task_types_of_every_kind_without_a_kind(tmp_path: Path) -> None:
    """A chat tool asks with no kind, and with the workflow it scopes every query to."""
    src = tmp_path / "wf.py"
    src.write_text(
        """
from wfpy import agent, source, task, workflow


@task
class Split:
    pass


@agent(prompt="p")
class Summarize:
    pass


@source
class Text:
    pass


@workflow
def demo():
    pass
""",
        encoding="utf-8",
    )

    resp = _handle_request({"file": str(src), "op": "wfpy.listTaskTypes", "args": {"workflow": "demo"}})
    assert resp.status == "ok", resp
    assert resp.diagnostic["types"] == ["Split", "Summarize", "Text"]
    assert resp.diagnostic["byKind"] == {"task": ["Split"], "agent": ["Summarize"], "source": ["Text"]}

    one = _handle_request({"file": str(src), "op": "wfpy.listTaskTypes", "args": {"kind": "agent"}})
    assert one.diagnostic["types"] == ["Summarize"]


_WF_JOINED = """
from wfpy import Port, action, connect, if_, task, workflow


@task
class P:
    class Ports:
        In = Port[int](direction="in")
        Out = Port[int](direction="out")

    @action(consumes={"In": 1}, produces={"Out": 1})
    def step(self, value: int) -> int:
        return value


@workflow(inputs={"X": int}, outputs={"Y": int})
def demo() -> None:
    a = P()
    b = P()
    connect("X", a.In)
    connect(a.Out, b.In)
    ctrl = if_(True)
    with ctrl.then:
        z = P()
        connect(b.Out, z.In)
    with ctrl.else_:
        z = P()
    connect(b.Out, "Y")
""".lstrip()


@pytest.mark.parametrize("op", ["wfpy.connect", "wfpy.checkConnection"])
@pytest.mark.parametrize(
    ("source", "target", "line"),
    [
        ("n:a:p:Out", "n:b:p:In", 20),
        ("a.Out", "b.In", 20),
        ("wf:X", "n:a:p:In", 19),
        ("n:b:p:Out", "wf:Y", 27),
    ],
)
def test_a_connection_the_workflow_already_has_is_refused(
    tmp_path: Path, op: str, source: str, target: str, line: int
) -> None:
    """A run would refuse the second `connect()` of two ports already joined."""
    src = tmp_path / "wf.py"
    src.write_text(_WF_JOINED, encoding="utf-8")
    reply = _handle_request(
        {
            "file": str(src),
            "op": op,
            "args": {"workflow": "demo", "sourceId": source, "targetId": target},
        }
    )
    assert reply.status == "error"
    assert (reply.diagnostic or {})["code"] == "duplicate_connection"
    assert (reply.diagnostic or {})["details"]["line"] == line
    assert reply.message.endswith(
        f". See line {line} of wf.py. Only one connection can join two ports."
    )
    assert src.read_text(encoding="utf-8") == _WF_JOINED


def test_a_name_bound_twice_is_refused_only_where_the_connection_is_written(
    tmp_path: Path,
) -> None:
    """`z` of the `then` branch and `z` of the `else` branch are two nodes:
    `b.Out` into the `else` branch's `z` is a new connection."""
    src = tmp_path / "wf.py"
    src.write_text(_WF_JOINED, encoding="utf-8")

    def connect(branch: str) -> Any:
        return _handle_request(
            {
                "file": str(src),
                "op": "wfpy.connect",
                "args": {
                    "workflow": "demo",
                    "from_expr": "b.Out",
                    "to_expr": "z.In",
                    "scope_control": "ctrl",
                    "scope_branch": branch,
                },
            }
        )

    refused = connect("then")
    assert refused.status == "error"
    assert (refused.diagnostic or {})["code"] == "duplicate_connection"
    written = connect("else")
    assert written.status == "ok", written.message
    assert src.read_text(encoding="utf-8").count("connect(b.Out, z.In)") == 2


_DOES_NOT_PARSE = "from wfpy import workflow\n\n\n@workflow\ndef flow():\n    a = A(\n"


@pytest.mark.parametrize("op", sorted(_MUTATION_OPS))
def test_an_op_that_edits_a_file_that_does_not_parse_is_refused_in_words(
    tmp_path: Path, op: str
) -> None:
    """Every edit of a file that does not parse (drawn as a partial graph,
    "Add to Diagram" on it) answered ``internal_error`` with libcst's text:
    it is refused with ``source_does_not_parse``, each fault at its line as
    the drawing says it, and the file is left as it was."""
    src = tmp_path / "wf.py"
    src.write_text(_DOES_NOT_PARSE, encoding="utf-8")
    args = {"workflow": "flow", "type": "A", "name": "critic"}
    resp = _handle_request({"file": str(src), "op": f"wfpy.{op}", "args": args})
    drawn = _handle_request({"file": str(src), "op": "wfpy.exportGraph", "args": {}})
    assert resp.status == "error"
    assert (resp.diagnostic or {})["code"] == "source_does_not_parse", resp
    assert (resp.diagnostic or {})["errors"] == (drawn.diagnostic or {})["graph"]["errors"]
    assert resp.message == (
        f"wf.py does not parse (line 6: '(' was never closed): {op} edits nothing "
        "until the file parses"
    )
    assert src.read_text(encoding="utf-8") == _DOES_NOT_PARSE
