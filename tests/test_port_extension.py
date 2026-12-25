"""A port's extension is the one its declaration gives, by ``ext=`` or by
its type: ``Port[File(ext=".md")]`` and ``Port[File](ext=".md")`` are one
fact written two ways.

Before, the type's extension was dropped without a word: the descriptor's
``ext`` was empty, an agent wrote and staged the port's file as ``.txt``, a
generation agent refused ``Port[File(ext=".png")]`` and the graph said no
``ext``. Both given and different is refused when the class is made.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from wfpy import File, Port, Resource, agent, task


@task
class Typed:
    class Ports:
        In = Port[File(ext=".md")](direction="in")
        Out = Port[File(ext=".md")](direction="out")
        Bare = Port[Resource(".csv")]
        Both = Port[File(ext=".md")](direction="out", ext=".md")
        Given = Port[File](direction="out", ext=".png")


def test_the_descriptor_has_the_type_s_extension() -> None:
    ports = Typed._wfpy_meta.ports
    assert {name: pd.ext for name, pd in ports.items()} == {
        "In": ".md",
        "Out": ".md",
        "Bare": ".csv",
        "Both": ".md",
        "Given": ".png",
    }


def test_two_different_extensions_are_refused_when_the_class_is_made() -> None:
    with pytest.raises(TypeError) as refused:

        @task
        class Twice:
            class Ports:
                Out = Port[File(ext=".md")](direction="out", ext=".png")

    assert str(refused.value) == (
        "Twice.Ports.Out: two extensions, ext='.png' and the type's '.md'. A port has "
        "one: give it by ext= or by the type, not both."
    )


def test_an_agent_writes_its_output_with_the_type_s_extension(tmp_path: Path) -> None:
    from wfpy._agent_io_runtime import _materialize_agent_file_outputs

    written = _materialize_agent_file_outputs(
        {"Out": Typed._wfpy_meta.ports["Out"]},
        {"Out": "# notes"},
        "# notes",
        "typed",
        0,
        tmp_path,
        {},
        None,
        is_multi_output=False,
    )
    assert Path(str(written["Out"])).suffix == ".md"


def test_an_agent_stages_its_input_with_the_type_s_extension() -> None:
    from wfpy._agent_staging_runtime import _safe_stage_name

    staged = _safe_stage_name("In", "/somewhere/notes", {"In": Typed._wfpy_meta.ports["In"]})
    assert staged == "In__notes.md"


def test_a_generation_agent_takes_the_type_s_image_extension() -> None:
    @agent(prompt="a {in.Prompt}", transport="local", model="fake")
    class Paint:
        class Ports:
            Prompt = Port[str](direction="in")
            Image = Port[File(ext=".png")](direction="out")

    assert Paint._wfpy_meta.output_ports["Image"].ext == ".png"


CLASS_WORKFLOW = """\
from wfpy import File, Port, workflow


@workflow
class Boxed:
    class Ports:
        Given = Port[File](direction="in", ext=".txt")
        Typed = Port[File(ext=".md")](direction="in")
        Out = Port[File](direction="out", ext=".png")
        TypedOut = Port[File(ext=".csv")](direction="out")

    connections = [("Given", "Out"), ("Typed", "TypedOut")]
"""


def test_a_class_workflow_s_ports_say_their_extension_in_every_reading(
    tmp_path: Path,
) -> None:
    """Before, the sidecar's export of a workflow written as a class was
    refused (`Workflow function not found`), and a file of one that did not
    import drew nothing of it."""
    from wfpy._static_plan import static_graph_document
    from wfpy.cli import _load_module
    from wfpy.graph import export_graph_json
    from wfpy.runner import _build_workflow_graph
    from wfpy.sidecar import _handle_request

    path = tmp_path / "boxed.py"
    path.write_text(CLASS_WORKFLOW, encoding="utf-8")
    broken = tmp_path / "boxed_broken.py"
    broken.write_text("import not_a_module_of_this_test\n" + CLASS_WORKFLOW, encoding="utf-8")
    want = {"Given": ".txt", "Typed": ".md", "Out": ".png", "TypedOut": ".csv"}

    def exts(graph: dict[str, Any]) -> dict[str, Any]:
        return {n["label"]: n["ports"][0].get("ext") for n in graph["nodes"]}

    module = _load_module(str(path))
    runtime = export_graph_json(_build_workflow_graph(module.Boxed._wfpy_workflow))["graph"]
    answer = _handle_request(
        {"file": str(path), "op": "wfpy.exportWorkflowGraph", "args": {"workflow": "Boxed"}}
    )
    assert answer.status == "ok", answer.message
    sidecar = (answer.diagnostic or {})["graph"]
    drawn = static_graph_document(str(broken), "Boxed", RuntimeError("not imported"))
    assert drawn is not None
    assert exts(runtime) == exts(sidecar) == exts(drawn["graph"]) == want
    assert [e["edgeId"] for e in sidecar["edges"]] == [
        "e:wf:Given->wf:Out",
        "e:wf:Typed->wf:TypedOut",
    ]
