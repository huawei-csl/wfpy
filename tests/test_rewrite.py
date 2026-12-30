from __future__ import annotations

from pathlib import Path
from typing import Any

import libcst as cst
import pytest

from wfpy.rewrite import RewriteEngine, RewriteError, load_module


def _engine_from_source(tmp_path: Path, source: str) -> RewriteEngine:
    file_path = tmp_path / "wf.py"
    file_path.write_text(source, encoding="utf-8")
    module = cst.parse_module(source)
    return RewriteEngine(str(file_path), module, source)


def test_export_workflow_graph_includes_imported_nested_children(tmp_path: Path) -> None:
    helper = tmp_path / "helper.py"
    helper.write_text(
        '''
from wfpy import workflow, connect


@workflow
def grandchild():
    x = X()
    connect("In", x.In)
    connect(x.Out, "Out")


@workflow
def child():
    g = grandchild()
    connect("In", g.In)
    connect(g.Out, "Out")
''',
        encoding="utf-8",
    )

    source = '''
from wfpy import workflow, connect
from helper import child


@workflow
def parent():
    c = child()
    connect("In", c.In)
    connect(c.Out, "Out")
'''
    engine = _engine_from_source(tmp_path, source)
    graph = engine.export_workflow_graph(workflow="parent")

    assert graph["workflow"] == "parent"
    assert graph["file"].endswith("wf.py")
    children = graph.get("children")
    assert isinstance(children, list)
    assert len(children) == 1
    child = children[0]
    assert child["workflow"] == "child"
    assert child["source"] == "import"
    child_graph = child["graph"]
    assert child_graph["workflow"] == "child"
    assert child_graph["file"].endswith("helper.py")
    grand_children = child_graph.get("children")
    assert isinstance(grand_children, list)
    assert len(grand_children) == 1
    assert grand_children[0]["workflow"] == "grandchild"


def test_export_workflow_graph_resolves_sibling_module_import_for_nested(tmp_path: Path) -> None:
    pkg = tmp_path / "examples" / "streamblocks"
    pkg.mkdir(parents=True)
    (tmp_path / "examples" / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "__init__.py").write_text("", encoding="utf-8")

    cal = pkg / "cal_mlir_passes.py"
    cal.write_text(
        '''
from wfpy import workflow, connect


@workflow
def lower_to_llvm():
    x = X()
    connect("In", x.In)
    connect(x.Out, "Out")


@workflow
def cal_mlir_passes():
    l = lower_to_llvm()
    connect("In", l.In)
    connect(l.Out, "Out")
''',
        encoding="utf-8",
    )

    top = pkg / "test_passes_linux.py"
    top.write_text(
        '''
from wfpy import workflow, connect
from cal_mlir_passes import cal_mlir_passes


@workflow
def test_passes_linux():
    p = cal_mlir_passes()
    connect("In", p.In)
    connect(p.Out, "Out")
''',
        encoding="utf-8",
    )

    module, source_text, _rev = load_module(str(top))
    engine = RewriteEngine(str(top), module, source_text)
    graph = engine.export_workflow_graph(workflow="test_passes_linux")
    children = graph.get("children")
    assert isinstance(children, list)
    assert len(children) == 1
    assert children[0]["workflow"] == "cal_mlir_passes"
    child_graph = children[0]["graph"]
    assert child_graph["workflow"] == "cal_mlir_passes"
    grand_children = child_graph.get("children")
    assert isinstance(grand_children, list)
    assert len(grand_children) == 1
    assert grand_children[0]["workflow"] == "lower_to_llvm"


def test_export_workflow_graph_inlines_same_file_helper_calls(tmp_path: Path) -> None:
    source = '''
from wfpy import workflow, connect


def _wire(*, tries=3):
    a = A()
    b = B(tries=tries)
    connect("In", a.In)
    connect(a.Out, b.In)
    connect(b.Out, "Out")
    return a, b


@workflow
def demo():
    a, b = _wire(tries=7)
    _ = (a, b)
'''

    engine = _engine_from_source(tmp_path, source)
    graph = engine.export_workflow_graph(workflow="demo")

    assert graph["workflow"] == "demo"
    # The workflow's own ports its connections name, then the helper's nodes.
    assert [node["id"] for node in graph["nodes"]] == ["wf:input:In", "wf:output:Out", "a", "b"]
    assert graph["nodes"][3]["kwargs"] == {"tries": "7"}
    assert len(graph["edges"]) == 3
    assert engine.list_instance_names(workflow="demo") == ["a", "b"]


def test_export_workflow_graph_resolves_nested_factory_workflow_defaults(tmp_path: Path) -> None:
    source = '''
from wfpy import workflow, connect


def make_top(scale=1, mode="fast"):
    @workflow(inputs={"In": int}, outputs={"Out": int})
    def top():
        connect("In", "Out")

    return top
'''

    engine = _engine_from_source(tmp_path, source)
    graph = engine.export_workflow_graph(workflow="top")

    assert graph["workflow"] == "top"
    assert graph["factoryName"] == "make_top"
    assert graph["parameters"] == [
        {"name": "scale", "value": "1"},
        {"name": "mode", "value": '"fast"'},
    ]


def test_load_module_rejects_dynamic_workflow_name_mutation(tmp_path: Path) -> None:
    workflow_file = tmp_path / "dynamic_workflow.py"
    workflow_file.write_text(
        '''
from wfpy import workflow


def make_workflow():
    @workflow
    def _inner_workflow():
        pass

    _inner_workflow.__name__ = "inner_workflow"
    return _inner_workflow


inner_workflow = make_workflow()
''',
        encoding="utf-8",
    )

    with pytest.raises(RewriteError, match="Unsupported dynamic workflow naming"):
        load_module(str(workflow_file))


def test_create_node_in_nested_if_scope(tmp_path: Path) -> None:
    source = """
from wfpy import workflow, connect


class B:
    pass


@workflow
def demo():
    if flag:
        ctrl = wfpy.if_(flag)
        with ctrl.then:
            a = A()
            connect(a.out, b.inp)
"""
    engine = _engine_from_source(tmp_path, source)
    engine.create_node(workflow="demo", type="B", name="b", scope_control="ctrl", scope_branch="then")
    engine.save()
    updated = Path(engine.file_path).read_text(encoding="utf-8")
    assert "b = B()" in updated
    assert updated.index("a = A()") < updated.index("b = B()")


def test_connect_inserts_after_assigns(tmp_path: Path) -> None:
    source = """
from wfpy import workflow, connect


@workflow
def demo():
    a = A()
    b = B()
"""
    engine = _engine_from_source(tmp_path, source)
    engine.connect(workflow="demo", from_expr="a.out", to_expr="b.inp")
    engine.save()
    updated = Path(engine.file_path).read_text(encoding="utf-8")
    assert "connect(a.out, b.inp)" in updated
    assert updated.index("b = B()") < updated.index("connect(a.out, b.inp)")


def test_create_loop_removes_placeholder_pass(tmp_path: Path) -> None:
    source = """
from wfpy import workflow


A = object


@workflow
def demo():
    ctrl = wfpy.loop(items)
    with ctrl:
        pass
"""
    engine = _engine_from_source(tmp_path, source)
    engine.create_node(workflow="demo", type="A", name="a", scope_control="ctrl", scope_branch="body")
    engine.save()
    updated = Path(engine.file_path).read_text(encoding="utf-8")
    assert "pass" not in updated
    assert "a = A()" in updated


def test_delete_edge_matches_connect_expr(tmp_path: Path) -> None:
    source = """
from wfpy import workflow, connect


@workflow
def demo():
    a = A()
    b = B()
    connect(a.out, b.inp)
"""
    engine = _engine_from_source(tmp_path, source)
    engine.delete_edge(workflow="demo", from_expr="a.out", to_expr="b.inp")
    engine.save()
    updated = Path(engine.file_path).read_text(encoding="utf-8")
    assert "connect(a.out, b.inp)" not in updated


def test_unwrap_control_nested_in_if(tmp_path: Path) -> None:
    source = """
from wfpy import workflow


@workflow
def demo():
    if flag:
        ctrl = wfpy.if_(flag)
        with ctrl.then:
            a = A()
"""
    engine = _engine_from_source(tmp_path, source)
    engine.unwrap_control(workflow="demo", name="ctrl")
    engine.save()
    updated = Path(engine.file_path).read_text(encoding="utf-8")
    assert "with ctrl.then" not in updated
    assert "a = A()" in updated


def test_move_node_into_else_scope(tmp_path: Path) -> None:
    source = """
from wfpy import workflow


@workflow
def demo():
    ctrl = wfpy.if_(flag)
    with ctrl.then:
        pass
    with ctrl.else_:
        pass
    a = A()
"""
    engine = _engine_from_source(tmp_path, source)
    engine.move_node(workflow="demo", name="a", target_control="ctrl", target_scope="else")
    engine.save()
    updated = Path(engine.file_path).read_text(encoding="utf-8")
    assert "a = A()" in updated
    assert updated.index("with ctrl.else_:") < updated.index("a = A()")


def test_delete_node_scoped_to_workflow(tmp_path: Path) -> None:
    source = """
from wfpy import workflow


@workflow
def wf_a():
    n = A()


@workflow
def wf_b():
    n = B()
"""
    engine = _engine_from_source(tmp_path, source)
    engine.delete_node(workflow="wf_b", name="n")
    engine.save()
    updated = Path(engine.file_path).read_text(encoding="utf-8")
    assert "def wf_a" in updated and "n = A()" in updated
    assert "def wf_b" in updated and "n = B()" not in updated


def test_delete_node_removes_all_incident_edges(tmp_path: Path) -> None:
    source = """
from wfpy import workflow, connect


@workflow
def demo():
    a = A()
    b = B()
    c = C()
    connect("In", a.In)
    connect(c.Out, a.In)
    connect(a.Out, b.In)
    connect(a.Out, "Out")
    connect(c.Out, b.In)
"""
    engine = _engine_from_source(tmp_path, source)
    engine.delete_node(workflow="demo", name="a")
    engine.save()
    updated = Path(engine.file_path).read_text(encoding="utf-8")
    assert "a = A()" not in updated
    assert 'connect("In", a.In)' not in updated
    assert "connect(c.Out, a.In)" not in updated
    assert "connect(a.Out, b.In)" not in updated
    assert 'connect(a.Out, "Out")' not in updated
    assert "connect(c.Out, b.In)" in updated


def test_delete_edge_scoped_to_workflow(tmp_path: Path) -> None:
    source = """
from wfpy import workflow, connect


@workflow
def wf_a():
    a = A()
    b = B()
    connect(a.out, b.inp)


@workflow
def wf_b():
    a = C()
    b = D()
    connect(a.out, b.inp)
"""
    engine = _engine_from_source(tmp_path, source)
    engine.delete_edge(workflow="wf_b", from_expr="a.out", to_expr="b.inp")
    engine.save()
    updated = Path(engine.file_path).read_text(encoding="utf-8")
    assert updated.count("connect(a.out, b.inp)") == 1
    assert updated.index("def wf_a") < updated.index("connect(a.out, b.inp)") < updated.index("def wf_b")


def test_rename_node_scoped_and_targeted(tmp_path: Path) -> None:
    source = """
from lib import old
from wfpy import workflow, connect


@workflow
def wf_a():
    old = A()
    b = B()
    connect(old.out, b.inp)


@workflow
def wf_b():
    old = C()
    d = D()
    connect(old.out, d.inp)

value = old
"""
    engine = _engine_from_source(tmp_path, source)
    engine.rename_node(workflow="wf_b", old="old", new="renamed")
    engine.save()
    updated = Path(engine.file_path).read_text(encoding="utf-8")
    assert "from lib import old" in updated
    assert "value = old" in updated
    assert "def wf_a" in updated and "old = A()" in updated and "connect(old.out, b.inp)" in updated
    assert "def wf_b" in updated and "renamed = C()" in updated and "connect(renamed.out, d.inp)" in updated


def test_update_definition_annotation_normalizes_js_booleans_for_python(tmp_path: Path) -> None:
    source = """
from wfpy import agent


@agent(prompt="old")
class Analyze:
    pass
"""
    engine = _engine_from_source(tmp_path, source)
    engine.update_definition_annotation(
        entityType="Analyze",
        annotationName="agent",
        annotationText='@agent(prompt="new", useSkill=true, usePrompt=false, useClaudeAgent=false)'
    )
    engine.save()
    updated = Path(engine.file_path).read_text(encoding="utf-8")
    assert 'prompt="new"' in updated
    assert "useSkill=True" in updated
    assert "usePrompt=False" in updated
    assert "useClaudeAgent=False" in updated


def test_merge_definition_annotation_args_preserves_unlisted(tmp_path: Path) -> None:
    """Editing model via the GLSP panel must not drop outputValidators."""
    source = '''
from wfpy import agent


@agent(
    skill="pto-kernel-optimizer",
    model="openai/gpt-4o",
    provider="openrouter",
    timeoutMs=600000,
    outputValidators=[
        {
            "cmd": "bisheng",
            "args": ["-fsyntax-only", "{file}"],
            "ports": ["Optimized"],
            "maxRepairAttempts": 3,
        },
    ],
    mcpServers=[
        {"name": "pto-isa-mcp", "transport": "streamable-http", "url": "http://localhost:8080/mcp"},
    ],
)
class OptimizeAgent:
    pass
'''
    engine = _engine_from_source(tmp_path, source)
    engine.merge_definition_annotation_args(
        entityType="OptimizeAgent",
        annotationName="agent",
        argUpdates={"model": '"z-ai/glm-5-turbo"'},
    )
    engine.save()
    updated = Path(engine.file_path).read_text(encoding="utf-8")
    # Updated arg
    assert '"z-ai/glm-5-turbo"' in updated
    # Preserved args
    assert "outputValidators" in updated
    assert '"bisheng"' in updated
    assert '"maxRepairAttempts": 3' in updated
    assert "mcpServers" in updated
    assert '"pto-isa-mcp"' in updated
    assert 'skill="pto-kernel-optimizer"' in updated
    assert 'provider="openrouter"' in updated
    assert "timeoutMs=600000" in updated


_MCP_AGENT = '''
import os

from wfpy import agent


@agent(
    prompt="do it",
    mcpServers=[
        "github",
        {"name": "docs", "transport": "stdio", "command": "npx", "env": {"DOCS_TOKEN": os.environ["DOCS_TOKEN"]}},
        {"name": "web", "url": WEB_URL},
    ],
)
class McpAgent:
    pass
'''


def _merge_agent_args(tmp_path: Path, source: str, **merge: Any) -> str:
    engine = _engine_from_source(tmp_path, source)
    engine.merge_definition_annotation_args(entityType=next(
        line.split()[1].rstrip(":") for line in source.splitlines() if line.startswith("class ")
    ), annotationName="agent", **merge)
    engine.save()
    return Path(engine.file_path).read_text(encoding="utf-8")


def test_merge_keeps_a_configured_mcp_server_the_ide_names(tmp_path: Path) -> None:
    """An IDE writes a configured server it did not edit as its name: the file's
    dict is kept as written, what it computes included; a registry name stays one."""
    updated = _merge_agent_args(tmp_path, _MCP_AGENT, argUpdates={"mcpServers": '["github", "docs", "web", "fs"]'})
    assert '"github",' in updated or '["github",' in updated
    assert '{"name": "docs", "transport": "stdio", "command": "npx", "env": {"DOCS_TOKEN": os.environ["DOCS_TOKEN"]}}' in updated
    assert '{"name": "web", "url": WEB_URL}' in updated
    assert '"fs"]' in updated
    compile(updated, "wf.py", "exec")


def test_merge_keeps_the_env_of_a_configured_mcp_server_the_ide_edits(tmp_path: Path) -> None:
    """An edited server comes without its env, which the IDE is not given: the file's is kept."""
    updated = _merge_agent_args(tmp_path, _MCP_AGENT, argUpdates={
        "mcpServers": '["github", {"name": "docs", "transport": "stdio", "command": "uvx"}, "web"]'
    })
    assert '{"name": "docs", "transport": "stdio", "command": "uvx", "env": {"DOCS_TOKEN": os.environ["DOCS_TOKEN"]}}' in updated
    assert '"npx"' not in updated
    assert "WEB_URL" in updated
    compile(updated, "wf.py", "exec")


def test_merge_keeps_what_an_edited_mcp_server_does_not_give(tmp_path: Path) -> None:
    """An edited server comes with the fields the IDE changed: the file's dict is
    kept as laid out, each entry the IDE gives (emptied included) has its value, one
    the file does not have is added at the end."""
    updated = _merge_agent_args(tmp_path, _MCP_AGENT, argUpdates={
        "mcpServers": '["github", "docs", {"name": "web", "command": "web-mcp"}]'
    })
    assert '{"name": "web", "url": WEB_URL, "command": "web-mcp"}' in updated
    cleared = _merge_agent_args(tmp_path, _MCP_AGENT, argUpdates={
        "mcpServers": '[{"name": "web", "url": ""}]'
    })
    assert '[{"name": "web", "url": ""}]' in cleared


def test_merge_leaves_out_a_configured_mcp_server_the_ide_does_not_name(tmp_path: Path) -> None:
    updated = _merge_agent_args(tmp_path, _MCP_AGENT, argUpdates={"mcpServers": '["github", "web"]'})
    assert "docs" not in updated
    assert "WEB_URL" in updated


def test_merge_moves_mcp_server_configs_into_mcp_servers(tmp_path: Path) -> None:
    """The update is the whole list: servers the file gives as mcpServerConfigs are
    kept as written in mcpServers when named, left out when not, and the argument
    goes, whether or not the IDE removes it."""
    source = '''
import os

from wfpy import agent


@agent(prompt="do it", mcpServers=["github"], mcp_server_configs=[
    {"name": "docs", "command": "npx", "env": {"T": os.environ["T"]}},
    {"name": "old", "url": "http://old/mcp"},
])
class McpAgent:
    pass
'''
    updated = _merge_agent_args(tmp_path, source, argUpdates={"mcpServers": '["github", "docs"]'})
    assert 'mcpServers=["github", {"name": "docs", "command": "npx", "env": {"T": os.environ["T"]}}]' in updated
    assert "mcp_server_configs" not in updated
    assert "old" not in updated
    with_removal = _merge_agent_args(tmp_path, source, argUpdates={"mcpServers": '["github", "docs"]'},
                                     argRemovals=["mcpServerConfigs"])
    assert with_removal == updated


def test_merge_leaves_mcp_server_configs_the_file_computes(tmp_path: Path) -> None:
    """A computed mcpServerConfigs stays as written: a name in mcpServers is its
    server when the workflow runs, and the registry's names can still be edited."""
    source = '''
from wfpy import agent


@agent(prompt="do it", mcpServers=["github", "docs"], mcp_server_configs=CFGS)
class McpAgent:
    pass
'''
    updated = _merge_agent_args(tmp_path, source, argUpdates={"mcpServers": '["github", "docs", "fs"]'})
    assert 'mcpServers=["github", "docs", "fs"], mcp_server_configs=CFGS' in updated
    # A dict may be one of its servers, edited: its other entries are not in the file to keep.
    with pytest.raises(RewriteError, match="computes mcp_server_configs"):
        _merge_agent_args(tmp_path, source, argUpdates={"mcpServers": '["github", {"name": "docs", "command": "uvx"}]'})


def test_merge_refuses_mcp_servers_the_file_computes(tmp_path: Path) -> None:
    """A list the file computes, or a server in it, has nothing to keep it by."""
    source = '''
from wfpy import agent


@agent(prompt="do it", mcpServers=SERVERS)
class McpAgent:
    pass
'''
    for computed in ("SERVERS", '[*BASE, "x"]', '["github", DOCS]', '[{"name": DOCS_NAME, "command": "npx"}]',
                     '[{"name": f"{X}", "command": "npx"}]'):
        with pytest.raises(RewriteError, match="computes mcpServers"):
            _merge_agent_args(tmp_path, source.replace("SERVERS", computed),
                              argUpdates={"mcpServers": '["github", "docs"]'})


def test_merge_keeps_what_an_edited_mcp_server_spreads(tmp_path: Path) -> None:
    """The file's dict is kept as laid out, so what it spreads stays in its place."""
    source = '''
from wfpy import agent


@agent(prompt="do it", mcpServers=[{"name": "docs", **COMMON, "url": WEB_URL}])
class McpAgent:
    pass
'''
    updated = _merge_agent_args(tmp_path, source, argUpdates={
        "mcpServers": '[{"name": "docs", "url": "http://new/mcp", "command": "uvx"}]'
    })
    assert 'mcpServers=[{"name": "docs", **COMMON, "url": "http://new/mcp", "command": "uvx"}]' in updated


@pytest.mark.parametrize("annotation", ["agent", "wfpy.agent"])
def test_merge_keeps_the_mcp_servers_of_an_agent_written_with_its_module(tmp_path: Path, annotation: str) -> None:
    """The merge finds `@wfpy.agent(...)` under `agent` and under `wfpy.agent`.
    Under the second name the servers were not looked at: the file's dict was
    replaced by its name, and `mcpServerConfigs` was written."""
    source = '''
import wfpy


@wfpy.agent(prompt="do it", mcpServers=["github", {"name": "docs", "url": WEB_URL}])
class McpAgent:
    pass
'''

    def merge(**args: Any) -> str:
        engine = _engine_from_source(tmp_path, source)
        engine.merge_definition_annotation_args(entityType="McpAgent", annotationName=annotation, **args)
        engine.save()
        return Path(engine.file_path).read_text(encoding="utf-8")

    updated = merge(argUpdates={"mcpServers": '["docs", "github"]'})
    assert '@wfpy.agent(prompt="do it", mcpServers=[{"name": "docs", "url": WEB_URL}, "github"])' in updated
    with pytest.raises(RewriteError, match="write the servers in mcpServers"):
        merge(argUpdates={"mcpServerConfigs": '[{"name": "docs", "url": "http://w/mcp", "envKeys": []}]'})


def test_merge_reads_a_server_named_by_concatenated_strings(tmp_path: Path) -> None:
    source = _MCP_AGENT.replace('{"name": "docs",', '{"name": "do" "cs",')
    updated = _merge_agent_args(tmp_path, source, argUpdates={"mcpServers": '["docs"]'})
    assert '{"name": "do" "cs", "transport": "stdio", "command": "npx", "env": {"DOCS_TOKEN": os.environ["DOCS_TOKEN"]}}' in updated


def test_merge_writes_no_env_keys_the_export_gave(tmp_path: Path) -> None:
    updated = _merge_agent_args(tmp_path, _MCP_AGENT, argUpdates={
        "mcpServers": '[{"name": "docs", "command": "uvx", "envKeys": ["DOCS_TOKEN"]}]'
    })
    assert "envKeys" not in updated
    assert '{"name": "docs", "transport": "stdio", "command": "uvx", "env": {"DOCS_TOKEN": os.environ["DOCS_TOKEN"]}}' in updated


def test_merge_adds_an_entry_laid_out_as_the_file_lays_out_the_server(tmp_path: Path) -> None:
    source = '''
from wfpy import agent


@agent(prompt="do it", mcpServers=[
    {
        "name": "web",
        "url": WEB_URL,
    },
])
class McpAgent:
    pass
'''
    updated = _merge_agent_args(tmp_path, source, argUpdates={"mcpServers": '[{"name": "web", "command": "c"}]'})
    assert '''{
        "name": "web",
        "url": WEB_URL,
        "command": "c",
    }''' in updated


def test_merge_takes_a_renamed_mcp_server_as_a_new_one(tmp_path: Path) -> None:
    """A server is known by its name: one the IDE names anew is written as given,
    and the file's, no longer named, goes."""
    updated = _merge_agent_args(tmp_path, _MCP_AGENT, argUpdates={
        "mcpServers": '["github", "docs", {"name": "web2", "url": "http://web/mcp"}]'
    })
    assert '{"name": "web2", "url": "http://web/mcp"}' in updated
    assert "WEB_URL" not in updated


def test_merge_refuses_mcp_servers_it_cannot_tell_apart(tmp_path: Path) -> None:
    """A server with no name, one named twice, a file that configures one server
    twice, and one that gives an argument under both its spellings (the
    workflow reads one) are refused."""
    for servers, match in (('[{"envKeys": []}]', "needs a name"), ('[{"url": "http://x"}]', "needs a name"),
                           ('["docs", "docs"]', "gives 'docs' twice"),
                           ('[{"name": "x", "url": "u"}, "x"]', "gives 'x' twice")):
        with pytest.raises(RewriteError, match=match):
            _merge_agent_args(tmp_path, _MCP_AGENT, argUpdates={"mcpServers": servers})
    twice = _MCP_AGENT.replace('    prompt="do it",', '    prompt="do it", mcpServerConfigs=[{"name": "web", "url": "u"}],')
    for source in (twice, _MCP_AGENT.replace('"github",', '"github", {"name": "docs", "url": "u"},')):
        with pytest.raises(RewriteError, match="configures the MCP server '(web|docs)' twice"):
            _merge_agent_args(tmp_path, source, argUpdates={"mcpServers": '["github"]'})
    both = _MCP_AGENT.replace('    prompt="do it",', '    prompt="do it", mcp_server_configs=[{"name": "b", "url": "u"}],')
    with pytest.raises(RewriteError, match="gives both"):
        _merge_agent_args(tmp_path, both.replace("mcpServers=", "mcpServerConfigs=CFGS, mcpServers="),
                          argUpdates={"mcpServers": '["github"]'})


def test_merge_reads_no_mcp_servers_as_none(tmp_path: Path) -> None:
    source = _MCP_AGENT.replace('    prompt="do it",', '    prompt="do it", mcpServers=None,', 1)
    source = source[:source.index("    mcpServers=[")] + source[source.index("    ],\n") + len("    ],\n"):]
    updated = _merge_agent_args(tmp_path, source, argUpdates={"mcpServers": '["github"]'})
    assert 'mcpServers=["github"]' in updated


def test_merge_writes_no_env_keys_on_a_bare_agent(tmp_path: Path) -> None:
    source = '''
from wfpy import agent


@agent
class McpAgent:
    pass
'''
    updated = _merge_agent_args(tmp_path, source, argUpdates={
        "mcpServers": '[{"name": "n", "url": "u", "envKeys": ["K"]}]'
    })
    assert 'mcpServers=[{"name": "n", "url": "u"}]' in updated


def test_merge_refuses_writing_mcp_server_configs(tmp_path: Path) -> None:
    """The export's mcpServerConfigs names env and does not give it: written back,
    it would configure each server twice, without its env."""
    with pytest.raises(RewriteError, match="write the servers in mcpServers"):
        _merge_agent_args(tmp_path, _MCP_AGENT, argUpdates={
            "mcpServerConfigs": '[{"name": "docs", "command": "npx", "envKeys": ["DOCS_TOKEN"]}]'
        })


def test_merge_definition_annotation_args_adds_new_arg(tmp_path: Path) -> None:
    """Merge can add new args that weren't in the original decorator."""
    source = '''
from wfpy import agent


@agent(prompt="do it", model="openai/gpt-4o")
class MyAgent:
    pass
'''
    engine = _engine_from_source(tmp_path, source)
    engine.merge_definition_annotation_args(
        entityType="MyAgent",
        annotationName="agent",
        argUpdates={"model": '"new-model"', "provider": '"openrouter"'},
    )
    engine.save()
    updated = Path(engine.file_path).read_text(encoding="utf-8")
    assert '"new-model"' in updated
    assert 'provider="openrouter"' in updated
    assert 'prompt="do it"' in updated


def test_merge_definition_annotation_args_normalizes_js_booleans(tmp_path: Path) -> None:
    source = '''
from wfpy import agent


@agent(model="old", useSkill=True)
class A:
    pass
'''
    engine = _engine_from_source(tmp_path, source)
    engine.merge_definition_annotation_args(
        entityType="A",
        annotationName="agent",
        argUpdates={"useSkill": "false", "usePrompt": "true"},
    )
    engine.save()
    updated = Path(engine.file_path).read_text(encoding="utf-8")
    assert "useSkill=False" in updated
    assert "usePrompt=True" in updated
    assert 'model="old"' in updated


def _merged(tmp_path: Path, source: str, entity: str, updates: dict[str, str],
            removals: list[str] | None = None) -> str:
    engine = _engine_from_source(tmp_path, source)
    engine.merge_definition_annotation_args(
        entityType=entity, annotationName="agent", argUpdates=updates, argRemovals=removals
    )
    engine.save()
    return Path(engine.file_path).read_text(encoding="utf-8")


def test_merge_replaces_an_arg_written_in_the_other_spelling(tmp_path: Path) -> None:
    """The panel names args in camelCase; a file written in snake_case keeps
    its spelling, and gets no second copy of the arg."""
    updated = _merged(tmp_path, '''
from wfpy import agent


@agent(prompt="x", use_skill=True, timeout_ms=1000)
class A:
    pass
''', "A", {"useSkill": "false", "timeoutMs": "2000"})
    assert '@agent(prompt="x", use_skill=False, timeout_ms=2000)' in updated
    assert "useSkill" not in updated and "timeoutMs" not in updated


def test_merge_leaves_an_arg_it_does_not_change_as_written(tmp_path: Path) -> None:
    """Two spellings of an arg the save does not touch both stay: dropping
    one would change which value the decorator reads."""
    updated = _merged(tmp_path, '''
from wfpy import agent


@agent(prompt="x", use_skill=True, useSkill=False)
class A:
    pass
''', "A", {"model": '"m"'})
    assert '@agent(prompt="x", use_skill=True, useSkill=False, model="m")' in updated


def test_merge_refuses_one_arg_given_twice(tmp_path: Path) -> None:
    engine = _engine_from_source(tmp_path, '''
from wfpy import agent


@agent(prompt="x")
class A:
    pass
''')
    with pytest.raises(RewriteError, match="same argument"):
        engine.merge_definition_annotation_args(
            entityType="A", annotationName="agent", argUpdates={"useSkill": "false", "use_skill": "true"})


def test_merge_leaves_a_bare_decorator_alone_when_nothing_is_added(tmp_path: Path) -> None:
    source = '''
from wfpy import agent


@agent
class A:
    pass
'''
    assert "@agent\nclass A:" in _merged(tmp_path, source, "A", {}, ["mode"])


def test_merge_writes_ask_permissions_as_the_decorator_takes_it(tmp_path: Path) -> None:
    updated = _merged(tmp_path, '''
from wfpy import agent


@agent(prompt="x", transport="acp")
class A:
    pass
''', "A", {"askPermissions": "true"})
    assert '@agent(prompt="x", transport="acp", askPermissions=True)' in updated
    namespace: dict[str, object] = {}
    exec(compile(updated, "a.py", "exec"), namespace)
    assert namespace["A"]._wfpy_meta.agent_spec.ask_permissions is True  # type: ignore[attr-defined]


def test_merge_leaves_one_spelling_of_an_arg_written_twice(tmp_path: Path) -> None:
    updated = _merged(tmp_path, '''
from wfpy import agent


@agent(prompt="x", use_skill=True, model="m", useSkill=True)
class A:
    pass
''', "A", {"useSkill": "false"})
    assert '@agent(prompt="x", use_skill=False, model="m")' in updated


def test_merge_takes_reasoning_effort_for_variant(tmp_path: Path) -> None:
    updated = _merged(tmp_path, '''
from wfpy import agent


@agent(prompt="x", variant="high")
class A:
    pass
''', "A", {"reasoningEffort": '"max"'})
    assert '@agent(prompt="x", variant="max")' in updated


def test_merge_removes_args_in_either_spelling(tmp_path: Path) -> None:
    updated = _merged(tmp_path, '''
from wfpy import agent


@agent(prompt="x", mode="plan", timeout_ms=5, connector="claude")
class A:
    pass
''', "A", {}, ["mode", "timeoutMs"])
    assert '@agent(prompt="x", connector="claude")' in updated


def test_merge_appends_to_a_call_written_one_arg_per_line(tmp_path: Path) -> None:
    """Appended args are indented as the others, and the closing parenthesis
    stays on its own line, after a trailing comma as before."""
    updated = _merged(tmp_path, '''
from wfpy import agent


@agent(
    prompt="x",  # what it does
    stateful=True,
)
class A:
    pass
''', "A", {"askUser": "true", "mode": '"plan"'})
    assert '''@agent(
    prompt="x",  # what it does
    stateful=True,
    askUser=True,
    mode="plan",
)
class A:''' in updated


def test_merge_keeps_each_comment_with_its_arg(tmp_path: Path) -> None:
    """A comment ending the last arg's line stays on it when args are
    appended after it, and on an arg that becomes the last."""
    appended = _merged(tmp_path, '''
from wfpy import agent


@agent(
    prompt="x",
    stateful=True,  # keeps its history
)
class A:
    pass
''', "A", {"mode": '"plan"'})
    assert '''    stateful=True,  # keeps its history
    mode="plan",
)''' in appended
    removed = _merged(tmp_path, '''
from wfpy import agent


@agent(
    prompt="x",  # what it does
    mode="plan",  # read only
)
class B:
    pass
''', "B", {}, ["mode"])
    assert '''@agent(
    prompt="x",  # what it does
)
class B:''' in removed


def test_merge_keeps_the_comment_of_an_arg_that_becomes_the_last_on_the_closing_line(tmp_path: Path) -> None:
    updated = _merged(tmp_path, '''
from wfpy import agent


@agent(prompt="x",  # c
       model="m")
class A:
    pass
''', "A", {}, ["model"])
    assert '@agent(prompt="x"  # c\n)\nclass A:' in updated


def test_merge_keeps_the_break_before_the_arg_after_a_removed_one(tmp_path: Path) -> None:
    updated = _merged(tmp_path, '''
from wfpy import agent


@agent(prompt="x", model="m",
       mode="plan")
class A:
    pass
''', "A", {}, ["model"])
    assert '@agent(prompt="x",\n       mode="plan")' in updated


def test_merge_keeps_the_comments_when_it_removes_every_arg(tmp_path: Path) -> None:
    updated = _merged(tmp_path, '''
from wfpy import agent


@agent(  # note
    mode="plan",
    # keep me
)
class A:
    pass
''', "A", {}, ["mode"])
    assert "@agent(  # note\n    # keep me\n)\nclass A:" in updated


def test_merge_moves_the_comment_lines_above_an_arg_with_it(tmp_path: Path) -> None:
    source = '''
from wfpy import agent


@agent(
    prompt="x",
    # the model
    model="m",
    # trailing note
)
class A:
    pass
'''
    assert '''@agent(
    prompt="x",
    # trailing note
)''' in _merged(tmp_path, source, "A", {}, ["model"])
    assert '''@agent(
    # the model
    model="m",
    # trailing note
)''' in _merged(tmp_path, source, "A", {}, ["prompt"])
    assert '''@agent(
    prompt="x",
    # the model
    model="m",
    provider="p",
    # trailing note
)''' in _merged(tmp_path, source, "A", {"provider": '"p"'})


def test_merge_appends_to_a_lone_arg_on_its_own_line(tmp_path: Path) -> None:
    updated = _merged(tmp_path, '''
from wfpy import agent


@agent(
    prompt="x"
)
class A:
    pass
''', "A", {"model": '"m"'})
    assert '''@agent(
    prompt="x",
    model="m"
)
class A:''' in updated


def test_merge_appends_to_a_call_on_one_line(tmp_path: Path) -> None:
    updated = _merged(tmp_path, '''
from wfpy import agent


@agent(prompt="x", model="m")
class A:
    pass
''', "A", {"provider": '"p"'})
    assert '@agent(prompt="x", model="m", provider="p")' in updated


def test_merge_removing_the_last_arg_keeps_the_call_s_ending(tmp_path: Path) -> None:
    updated = _merged(tmp_path, '''
from wfpy import agent


@agent(
    prompt="x",
    model="m",
    mode="plan",
)
class A:
    pass
''', "A", {}, ["mode"])
    assert '''@agent(
    prompt="x",
    model="m",
)
class A:''' in updated


def test_merge_removing_every_arg_leaves_an_empty_call(tmp_path: Path) -> None:
    updated = _merged(tmp_path, '''
from wfpy import agent


@agent(
    mode="plan",
)
class A:
    pass
''', "A", {}, ["mode"])
    assert "@agent()\nclass A:" in updated


def test_merge_keeps_the_place_of_a_line_whose_first_arg_is_removed(tmp_path: Path) -> None:
    """The arg after the removed one stays on its line: it went to the
    decorator's column when the line above ended with a comment, and up onto
    that line when it did not."""
    source = '''
from wfpy import agent


@agent(
    prompt="x",{comment}
    model="m", mode="plan",
)
class A:
    pass
'''
    for comment in ("  # the task", ""):
        updated = _merged(tmp_path, source.replace("{comment}", comment), "A", {}, ["model"])
        assert f'@agent(\n    prompt="x",{comment}\n    mode="plan",\n)\nclass A:' in updated


def test_merge_keeps_the_place_of_a_line_whose_first_arg_was_a_second_spelling(tmp_path: Path) -> None:
    updated = _merged(tmp_path, '''
from wfpy import agent


@agent(
    use_skill=True,  # which skill
    useSkill=False, model="m",
)
class A:
    pass
''', "A", {"useSkill": "false"})
    assert '@agent(\n    use_skill=False,  # which skill\n    model="m",\n)\nclass A:' in updated


def test_merge_indents_an_arg_appended_after_a_comment_as_the_call_does(tmp_path: Path) -> None:
    """The comment keeps its arg's line, so the appended arg opens a line: at
    the indentation of the call's args, not at the decorator's column."""
    updated = _merged(tmp_path, '''
from wfpy import agent


@agent(
    prompt="x", model="m",
    mode="plan",  # read only
)
class A:
    pass
''', "A", {"provider": '"p"'})
    assert '    mode="plan",  # read only\n    provider="p",\n)\nclass A:' in updated

    hanging = _merged(tmp_path, '''
from wfpy import agent


@agent(prompt="x", model="m",
       mode="plan",  # read only
)
class A:
    pass
''', "A", {"provider": '"p"'})
    assert '       mode="plan",  # read only\n       provider="p",\n)\nclass A:' in hanging

    lone = _merged(tmp_path, '''
from wfpy import agent


@agent(prompt="x"  # the task
)
class A:
    pass
''', "A", {"model": '"m"'})
    assert '@agent(prompt="x",  # the task\n    model="m"\n)\nclass A:' in lone


LEADING_COMMAS = '''
from wfpy import agent


@agent(
    prompt="x"  # the task
    # which model
    , model="m"  # the model
    , mode="plan"  # read only
)
class A:
    pass
'''


def test_merge_appends_to_a_call_whose_commas_open_the_lines(tmp_path: Path) -> None:
    """Each comment is before the comma that follows its arg there: it stays
    on its arg, and is not written again on the args that are appended."""
    updated = _merged(tmp_path, LEADING_COMMAS, "A", {"provider": '"p"', "connector": '"claude"'})
    assert (
        '@agent(\n'
        '    prompt="x"  # the task\n'
        '    # which model\n'
        '    , model="m"  # the model\n'
        '    , mode="plan"  # read only\n'
        '    , provider="p"\n'
        '    , connector="claude"\n'
        ')\nclass A:'
    ) in updated


def test_merge_removes_from_a_call_whose_commas_open_the_lines(tmp_path: Path) -> None:
    """A removed arg takes its own comments, and no other arg's."""
    middle = _merged(tmp_path, LEADING_COMMAS, "A", {}, ["model"])
    assert '@agent(\n    prompt="x"  # the task\n    , mode="plan"  # read only\n)\nclass A:' in middle

    last = _merged(tmp_path, LEADING_COMMAS, "A", {}, ["mode"])
    assert (
        '@agent(\n    prompt="x"  # the task\n    # which model\n    , model="m"  # the model\n)\nclass A:'
    ) in last

    first = _merged(tmp_path, LEADING_COMMAS, "A", {}, ["prompt"])
    assert '@agent(\n    # which model\n    model="m"  # the model\n    , mode="plan"  # read only\n)\nclass A:' in first


def test_merge_refuses_removals_that_are_not_a_list_of_names(tmp_path: Path) -> None:
    """A bare string would be read letter by letter: "mode" took out `m` and `o`."""
    source = '''
from wfpy import agent


@agent(prompt="x", mode="plan", m=1, o=2)
class A:
    pass
'''
    for removals in ("mode", ["mode", 3]):
        engine = _engine_from_source(tmp_path, source)
        with pytest.raises(RewriteError, match="list of argument names"):
            engine.merge_definition_annotation_args(
                entityType="A", annotationName="agent", argUpdates={}, argRemovals=removals)  # type: ignore[arg-type]
        assert Path(engine.file_path).read_text(encoding="utf-8") == source


def test_merge_updates_a_name_given_to_update_and_to_remove(tmp_path: Path) -> None:
    updated = _merged(tmp_path, '''
from wfpy import agent


@agent(prompt="x", mode="plan")
class A:
    pass
''', "A", {"mode": '"build"'}, ["mode"])
    assert '@agent(prompt="x", mode="build")\nclass A:' in updated


class TestCreateStreamblocksType:
    """The sidecar has to write a node the file can actually run.

    Creating from the palette got as far as this op and was rejected, so the
    whole UI flow existed with nothing at the end of it.
    """

    SOURCE = (
        "from wfpy import workflow\n\n"
        "@workflow(inputs={}, outputs={})\n"
        "def top():\n"
        "    pass\n"
    )

    def test_a_design_needs_no_network(self, tmp_path):
        engine = _engine_from_source(tmp_path, self.SOURCE)
        engine.create_task_type(kind="streamblocks", name="MyDesign", facade="design")
        code = engine.module.code

        assert '@streamblocks(facade="design")' in code
        assert "class MyDesign:" in code

    def test_an_instance_carries_its_network(self, tmp_path):
        engine = _engine_from_source(tmp_path, self.SOURCE)
        engine.create_task_type(
            kind="streamblocks", name="FirRun", facade="instance", network="designs/adder.py"
        )

        assert 'network="designs/adder.py"' in engine.module.code

    def test_it_imports_what_the_class_needs(self, tmp_path):
        """The sidecar wrote the class, so the sidecar owes the imports —
        otherwise the author gets a NameError to fix by hand."""
        engine = _engine_from_source(tmp_path, self.SOURCE)
        engine.create_task_type(kind="streamblocks", name="MyDesign", facade="design")
        code = engine.module.code

        wfpy_import = next(line for line in code.split("\n") if line.startswith("from wfpy import"))
        assert "streamblocks" in wfpy_import  # folded into the wfpy import
        assert "Port" in code
        assert "from typing import Any" in code

    def test_an_instance_without_a_network_is_refused(self, tmp_path):
        """Caught here rather than written into the file for import time to
        report."""
        engine = _engine_from_source(tmp_path, self.SOURCE)
        with pytest.raises(RewriteError, match="needs network="):
            engine.create_task_type(kind="streamblocks", name="Bad", facade="instance")

    def test_a_missing_or_wrong_facade_is_refused(self, tmp_path):
        engine = _engine_from_source(tmp_path, self.SOURCE)
        with pytest.raises(RewriteError, match="facade="):
            engine.create_task_type(kind="streamblocks", name="Bad")
        with pytest.raises(RewriteError, match="facade="):
            engine.create_task_type(kind="streamblocks", name="Bad", facade="compile")

    def test_the_generated_class_actually_runs(self, tmp_path):
        """The point of all of the above: valid wfpy, not just valid Python."""
        engine = _engine_from_source(tmp_path, self.SOURCE)
        engine.create_task_type(
            kind="streamblocks", name="FirRun", facade="instance", network="designs/adder.py"
        )
        generated = tmp_path / "generated.py"
        generated.write_text(engine.module.code, encoding="utf-8")

        import importlib.util

        spec = importlib.util.spec_from_file_location("generated_wf", generated)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        meta = module.FirRun._wfpy_meta
        assert meta.kind == "streamblocks"
        assert meta.annotations["streamblocks"] == {
            "facade": "instance",
            "network": "designs/adder.py",
        }


class TestCreateSourceType:
    """Writing a source from the diagram.

    A source is the one task shape with no inputs, so the generated class must
    not carry the input port every other kind gets — the ports body is written
    per kind and the default is `In` + `Out`.
    """

    SOURCE = (
        "from wfpy import workflow\n\n"
        "@workflow(inputs={}, outputs={})\n"
        "def top():\n"
        "    pass\n"
    )

    def test_it_writes_a_source_class(self, tmp_path):
        engine = _engine_from_source(tmp_path, self.SOURCE)
        engine.create_task_type(kind="source", name="Frames")
        code = engine.module.code

        assert "class Frames:" in code
        assert "@source" in code

    def test_it_has_an_output_and_no_input(self, tmp_path):
        """A source with an input port is refused at import time, so writing
        one would produce a class that cannot be loaded."""
        engine = _engine_from_source(tmp_path, self.SOURCE)
        engine.create_task_type(kind="source", name="Frames")
        code = engine.module.code

        assert 'direction="out"' in code
        assert 'direction="in"' not in code
        assert "In = " not in code

    def test_it_declares_the_path_parameter(self, tmp_path):
        """Annotated with no default — a default would make it state shared by
        every node, which the decorator refuses."""
        engine = _engine_from_source(tmp_path, self.SOURCE)
        engine.create_task_type(kind="source", name="Frames")
        code = engine.module.code

        assert "path: File" in code
        assert "path: File =" not in code

    def test_it_carries_a_named_editor_when_given_one(self, tmp_path):
        engine = _engine_from_source(tmp_path, self.SOURCE)
        engine.create_task_type(kind="source", name="Design", viewType="product.diagram")

        assert 'viewType="product.diagram"' in engine.module.code

    def test_it_omits_the_editor_when_none_is_given(self, tmp_path):
        """No editor means the default one, which is a real choice — writing an
        empty viewType would ask the IDE to open with an editor named ''."""
        engine = _engine_from_source(tmp_path, self.SOURCE)
        engine.create_task_type(kind="source", name="Frames")

        assert "viewType" not in engine.module.code

    @pytest.mark.parametrize("blank", ["", "   "])
    def test_a_blank_editor_is_the_same_as_none(self, tmp_path, blank):
        """An empty viewType is not an empty choice — written out it asks the
        IDE to open the resource with an editor named "", which matches
        nothing. The wizard produces one whenever the user skips the question."""
        engine = _engine_from_source(tmp_path, self.SOURCE)
        engine.create_task_type(kind="source", name="Frames", viewType=blank)

        assert "viewType" not in engine.module.code
        assert "@source\n" in engine.module.code

    def test_it_imports_what_the_class_needs(self, tmp_path):
        engine = _engine_from_source(tmp_path, self.SOURCE)
        engine.create_task_type(kind="source", name="Frames")
        code = engine.module.code

        wfpy_import = next(line for line in code.split("\n") if line.startswith("from wfpy import"))
        assert "source" in wfpy_import
        assert "Port" in code
        assert "File" in code

    def test_the_written_class_actually_imports(self, tmp_path):
        """The point of the op. Every assertion above is about the text; this
        one runs it, which is what the author will do."""
        engine = _engine_from_source(tmp_path, self.SOURCE)
        engine.create_task_type(kind="source", name="Frames")

        module = tmp_path / "written.py"
        module.write_text(engine.module.code)
        namespace: dict = {}
        exec(compile(module.read_text(), str(module), "exec"), namespace)

        assert namespace["Frames"]._wfpy_meta.kind == "source"


class TestListableKinds:
    """Every kind the sidecar can create, it can also list.

    These are two hand-maintained lists of kinds, and they had already drifted:
    `streamblocks` could be created but never listed, so the picker could not
    show a type the picker itself had written.
    """

    def _engine(self, tmp_path, body):
        return _engine_from_source(tmp_path, body)

    def test_every_creatable_kind_is_listable(self, tmp_path):
        from wfpy.rewrite import TASK_TYPE_KINDS

        for kind in TASK_TYPE_KINDS:
            engine = self._engine(tmp_path, "from wfpy import workflow\n")
            assert engine.list_task_types(kind=kind) == [], (
                f"{kind!r} is creatable but not listable"
            )

    def test_it_lists_a_bare_decorator(self, tmp_path):
        engine = self._engine(
            tmp_path,
            "from wfpy import source, File, Port\n\n@source\nclass Frames:\n    pass\n",
        )

        assert engine.list_task_types(kind="source") == ["Frames"]

    def test_it_lists_a_called_decorator(self, tmp_path):
        engine = self._engine(
            tmp_path,
            'from wfpy import source\n\n@source(viewType="x")\nclass Frames:\n    pass\n',
        )

        assert engine.list_task_types(kind="source") == ["Frames"]

    def test_it_lists_a_streamblocks_type(self, tmp_path):
        """Creatable since the node shipped, listable only now."""
        engine = self._engine(
            tmp_path,
            'from wfpy import streamblocks\n\n@streamblocks(facade="design")\nclass D:\n    pass\n',
        )

        assert engine.list_task_types(kind="streamblocks") == ["D"]

    def test_it_does_not_confuse_kinds(self, tmp_path):
        engine = self._engine(
            tmp_path,
            "from wfpy import source, viewer\n\n"
            "@source\nclass Frames:\n    pass\n\n"
            "@viewer\nclass Show:\n    pass\n",
        )

        assert engine.list_task_types(kind="source") == ["Frames"]
        assert engine.list_task_types(kind="viewer") == ["Show"]

    def test_an_unknown_kind_lists_nothing(self, tmp_path):
        engine = self._engine(tmp_path, "from wfpy import task\n\n@task\nclass T:\n    pass\n")

        assert engine.list_task_types(kind="nonsense") == []


def test_delete_edge_names_a_workflow_port_in_either_quotes(tmp_path: Path) -> None:
    """The IDE names a workflow's port `'Out'`; a file a formatter keeps
    writes `"Out"`. The edge is the one named, whatever the quotes."""
    source = """
from wfpy import workflow, connect


@workflow
def demo():
    a = A()
    connect("In", a.inp)
    connect(a.out, "Out")
    connect(a.out, 'Done')
"""
    engine = _engine_from_source(tmp_path, source)
    engine.delete_edge(workflow="demo", from_expr="a.out", to_expr="'Out'")
    engine.delete_edge(workflow="demo", from_expr="'In'", to_expr="a .inp")
    engine.delete_edge(workflow="demo", from_expr="a.out", to_expr='"Done"')
    engine.save()
    updated = Path(engine.file_path).read_text(encoding="utf-8")
    assert "connect(" not in updated.split("def demo", 1)[1]


def test_delete_edge_does_not_take_another_port_of_the_same_name(tmp_path: Path) -> None:
    source = """
from wfpy import workflow, connect


@workflow
def demo():
    a = A()
    connect(a.out, "out")
"""
    engine = _engine_from_source(tmp_path, source)
    with pytest.raises(RewriteError, match="Edge not found"):
        engine.delete_edge(workflow="demo", from_expr="a.out", to_expr="a.out")
    with pytest.raises(RewriteError, match="Edge not found"):
        engine.delete_edge(workflow="demo", from_expr="a.out", to_expr="out")


def test_connect_and_create_node_write_strings_in_double_quotes(tmp_path: Path) -> None:
    source = """
from wfpy import Port, workflow, connect


class A:
    class Ports:
        inp = Port[str](direction="in")
        out = Port[str](direction="out")


class B:
    pass


@workflow
def demo():
    a = A()
"""
    engine = _engine_from_source(tmp_path, source)
    engine.connect(workflow="demo", from_port={"type": "workflow", "name": "In"}, to_port={
        "type": "actor", "actor": "a", "port": "inp"})
    engine.connect(workflow="demo", from_port={"type": "actor", "actor": "a", "port": "out"},
                   to_port={"type": "workflow", "name": "Out"})
    params = {"label": "it's", "tags": ["x", "y"], "pair": ("p",), "n": 2, "on": True}
    engine.create_node(workflow="demo", type="B", name="b", params=params)
    engine.save()
    body = Path(engine.file_path).read_text(encoding="utf-8").split("def demo", 1)[1]
    assert 'connect("In", a.inp)' in body
    assert 'connect(a.out, "Out")' in body
    assert 'b = B(label="it\'s", tags=["x", "y"], pair=("p",), n=2, on=True)' in body
    assert "'" not in body.replace("it's", "")


@pytest.mark.parametrize(
    "value",
    ["Out", "it's", 'say "hi"', "back\\slash", "two\nlines", "tab\there", "é ü 中", "\x01", "\x7f",
     "\ud800", "\U0001F600\ud800", "\U0001F600", "\x85\u2028", ["a", 1, None], ("a",), (),
     {"k": ["v", 2.5]}, True, None, -3],
)
def test_python_literal_reads_back_as_the_value(value: Any) -> None:
    import ast

    from wfpy._source_text import python_literal

    text = python_literal(value)
    text.encode("utf-8")  # a file can hold it
    assert ast.literal_eval(text) == value
    if isinstance(value, str):
        assert text.startswith('"')


def test_python_literal_writes_a_float_that_is_not_finite_as_the_call_that_makes_it() -> None:
    import math

    from wfpy._source_text import python_literal

    for value in (float("inf"), -float("inf"), float("nan")):
        back = eval(python_literal(value), {"__builtins__": {"float": float}})
        assert back == value or (math.isnan(value) and math.isnan(back))


def test_delete_edge_reads_a_port_name_written_in_parts_and_passes_over_one_python_cannot_read(
    tmp_path: Path,
) -> None:
    """A string Python refuses to read names no port, in the file or in what
    the IDE gives, and is no crash. libcst parses a NUL character in a
    string, 1.9 and 1.10 alike, and Python refuses it on every version."""
    source = r"""
from wfpy import workflow, connect


@workflow
def demo():
    a = A()
    connect(a.out, "Out<NUL>")
    connect(a.out, "O" "ut")
""".replace("<NUL>", "\x00")
    engine = _engine_from_source(tmp_path, source)
    # The IDE's string, which Python refuses, against "O" "ut", which it reads.
    with pytest.raises(RewriteError, match="Edge not found"):
        engine.delete_edge(workflow="demo", from_expr="a.out", to_expr="'Out\x00'")
    engine.delete_edge(workflow="demo", from_expr="a.out", to_expr="'Out'")
    engine.save()
    body = Path(engine.file_path).read_text(encoding="utf-8").split("def demo", 1)[1]
    assert '"O" "ut"' not in body
    assert '"Out\x00"' in body


def test_a_delete_passes_over_an_escape_python_refuses_or_refuses_the_file_as_python_does(
    tmp_path: Path,
) -> None:
    """`"\\N{NO SUCH NAME}"` is a literal Python refuses. libcst before 1.10
    parses it, and a delete passes over it. libcst 1.10 refuses it, and the
    file is one with a syntax fault: a delete is refused and nothing is
    written, and the export draws the rest of the file with Python's error
    at the line. Which of the two is asked of the parser, not its version."""
    from wfpy.sidecar import _handle_request

    source = r"""
from wfpy import workflow, connect


@workflow
def demo():
    a = A()
    connect(a.out, "\N{NO SUCH NAME}")
    connect(a.out, "O" "ut")
"""
    path = tmp_path / "wf.py"
    path.write_text(source, encoding="utf-8")
    try:
        cst.parse_module(source)
        parsed = True
    except cst.ParserSyntaxError:
        parsed = False

    delete = _handle_request(
        {
            "file": str(path),
            "op": "wfpy.deleteEdge",
            "args": {"workflow": "demo", "from_expr": "a.out", "to_expr": "'Out'"},
        }
    )
    body = path.read_text(encoding="utf-8")
    if parsed:
        assert delete.status == "ok"
        assert '"O" "ut"' not in body
        assert "NO SUCH NAME" in body
        return
    assert delete.status == "error"
    assert body == source

    export = _handle_request(
        {"file": str(path), "op": "wfpy.exportWorkflowGraph", "args": {"workflow": "demo"}}
    )
    assert export.status == "ok"
    graph = (export.diagnostic or {})["graph"]
    assert graph["partial"] is True
    errors = [(error["code"], error["location"]["line"]) for error in graph["errors"]]
    assert errors == [("syntax_error", 8)]
    assert "unknown Unicode character name" in graph["errors"][0]["message"]
    # The connect on the next line is drawn.
    assert [edge["location"]["line"] for edge in graph["edges"]] == [9]
    assert path.read_text(encoding="utf-8") == source


def test_delete_edge_takes_one_of_two_connects_of_one_pair(tmp_path: Path) -> None:
    """Two `connect` lines of one pair are two edges (two connections at
    runtime): a delete takes the first, whatever the quotes of either."""
    source = """
from wfpy import workflow, connect


@workflow
def demo():
    a = A()
    connect(a.out, "Out")
    connect(a.out, 'Out')
"""
    engine = _engine_from_source(tmp_path, source)
    engine.delete_edge(workflow="demo", from_expr="a.out", to_expr="'Out'")
    engine.save()
    body = Path(engine.file_path).read_text(encoding="utf-8").split("def demo", 1)[1]
    assert body.count("connect(") == 1
    assert "connect(a.out, 'Out')" in body


def test_delete_edge_reads_a_string_with_an_unknown_escape_without_a_warning(tmp_path: Path) -> None:
    import warnings

    source = r"""
from wfpy import workflow, connect


@workflow
def demo():
    a = A()
    connect(a.out, "x\d")
    connect(a.out, "Out")
"""
    engine = _engine_from_source(tmp_path, source)
    with warnings.catch_warnings(record=True) as heard:
        warnings.simplefilter("always")
        engine.delete_edge(workflow="demo", from_expr="a.out", to_expr="'Out'")
    assert [str(w.message) for w in heard] == []
    # Even with warnings made errors, the string is read as the file gives it.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        engine.delete_edge(workflow="demo", from_expr="a.out", to_expr=r"'x\\d'")


@pytest.mark.parametrize(
    ("written", "value", "expected"),
    [
        ("'x'", "plain", "'plain'"),
        ("'x'", 'say "hi"', "'say \"hi\"'"),
        ("'x'", "it's", '"it\'s"'),
        ("'x'", "two\nlines", '"two\\nlines"'),
        ("'x'", "\ud800", '"\\ud800"'),
        ('"x"', "back\\slash", '"back\\\\slash"'),
    ],
)
def test_a_renamed_string_keeps_its_quotes_unless_its_value_needs_an_escape(
    written: str, value: str, expected: str
) -> None:
    import ast

    import libcst as cst

    from wfpy.rewrite import _quoted_like

    original = cst.parse_expression(written)
    assert isinstance(original, cst.SimpleString)
    text = _quoted_like(original, value).value
    assert text == expected
    text.encode("utf-8")
    assert ast.literal_eval(text) == value
