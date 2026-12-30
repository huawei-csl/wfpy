"""A `File` or `Resource` port type reads as a file writes it.

The runtime gave `File(ext='.html')`, `repr`'s quotes, and the diagram read
from the source `File(ext=".html")`, as written: the two drawings of one file
disagreed, and example 14 went without its extension. The runtime now gives
the type in double quotes with the fields that are not the default, and the
source's text is read to the same, whatever quotes or shorthand it writes.
"""

from __future__ import annotations

from typing import Any

import pytest

from wfpy.types import File, Resource, resource_names, type_text


@pytest.mark.parametrize(
    ("value", "text"),
    [
        (File(ext=".html"), 'File(ext=".html")'),
        (File(), "File()"),
        (Resource(kind="folder"), 'Resource(kind="folder")'),
        (Resource(".md"), 'Resource(ext=".md")'),
        (File(ext=".md", validate=["lint"]), 'File(ext=".md", validate=["lint"])'),
        (Resource(ext=".md", kind="file"), 'Resource(ext=".md", kind="file")'),
        (File(ext='say "hi"'), 'File(ext="say \\"hi\\"")'),
    ],
)
def test_the_runtime_gives_the_type_as_a_file_writes_it(value: Resource, text: str) -> None:
    assert str(value) == text


def test_a_value_with_a_path_is_still_its_path() -> None:
    assert str(File("out/report.html")) == "out/report.html"


@pytest.mark.parametrize(
    ("source", "text"),
    [
        ("File(ext='.html')", 'File(ext=".html")'),
        ('File(ext=".html")', 'File(ext=".html")'),
        ("Resource('.md')", 'Resource(ext=".md")'),
        ("wfpy.File(ext='.x')", 'File(ext=".x")'),
        ("File(kind='file')", "File()"),
    ],
)
def test_the_source_s_text_reads_as_the_runtime_gives_it(source: str, text: str) -> None:
    assert type_text(source) == text


@pytest.mark.parametrize(
    "source",
    ["str", "list[str]", "File", "File(ext=EXT)", "File(**options)", "File(", "Other(ext='.x')"],
)
def test_any_other_type_is_its_source_text(source: str) -> None:
    assert type_text(source) == source


def test_a_type_too_deep_to_read_is_its_source_text() -> None:
    deep = "File(ext=" + "[" * 5000 + "]" * 5000 + ")"
    assert type_text(deep) == deep


def test_a_type_with_a_path_is_still_a_type_not_the_path() -> None:
    from wfpy._graph_export import _display_type

    assert File("out/report.html").as_type() == 'File(path="out/report.html")'
    assert type_text("File('out/report.html')") == 'File(path="out/report.html")'
    assert _display_type(File("out/report.html")) == 'File(path="out/report.html")'


def test_the_file_s_own_names_for_the_types_are_read() -> None:
    aliased = resource_names("from wfpy import File as F, Port\n")
    assert type_text("F(ext='.h')", aliased) == 'File(ext=".h")'
    # Another library's File is not wfpy's, nor is a File the file never imports.
    other = resource_names("import other\nfrom other import File\n")
    assert type_text("other.File(ext='.x')", other) == "other.File(ext='.x')"
    assert type_text("File(ext='.x')", other) == "File(ext='.x')"
    whole = resource_names("import wfpy as w\n")
    assert type_text("w.File(ext='.x')", whole) == 'File(ext=".x")'
    star = resource_names("from wfpy import *\n")
    assert type_text("Resource('.md')", star) == 'Resource(ext=".md")'


def _port_types(graph: dict[str, Any]) -> dict[str, str]:
    """The type of each port of a drawing, by the node's name and the port's."""
    return {
        f"{node['id']}.{port['name']}": port["type"]
        for node in graph["nodes"]
        for port in node["ports"]
    }


def test_two_ports_of_one_type_compare_alike_whatever_quotes_they_use(tmp_path) -> None:
    import libcst as cst

    from wfpy.rewrite import RewriteEngine

    text = """from wfpy import File, Port, action, connect, guard, task, workflow


@task
class A:
    class Ports:
        Out = Port[File(ext='.md')](direction="out")

    @action(consumes={}, produces={"Out": 1})
    @guard(lambda self: False)
    def go(self):
        return "a.md"


@task
class B:
    class Ports:
        In = Port[File(ext=".md")](direction="in")

    @action(consumes={"In": 1})
    def go(self, doc):
        pass


@workflow()
def flow():
    a, b = A(), B()
    connect(a.Out, b.In)
"""
    path = tmp_path / "flow.py"
    path.write_text(text, encoding="utf-8")
    engine = RewriteEngine(str(path), cst.parse_module(text), text)
    graph = engine.export_workflow_graph(workflow="flow")
    assert _port_types(graph) == {"a.Out": 'File(ext=".md")', "b.In": 'File(ext=".md")'}
    assert not graph.get("errors")


def test_a_file_that_does_not_parse_reads_the_types_by_their_own_names() -> None:
    # The project index reads a file with a syntax error from its text: its
    # types still read as the runtime gives them.
    names = resource_names("from wfpy import File\n\ndef broken(:\n")
    assert names is None
    assert type_text("File(ext='.md')", names) == 'File(ext=".md")'


@pytest.mark.parametrize(
    "header",
    [
        "try:\n    from wfpy import File\nexcept ImportError:\n    File = None\n",
        "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    from wfpy.types import File\n",
        "import wfpy.types\nFile = None\n",
    ],
)
def test_an_import_anywhere_in_the_file_names_the_type(header: str) -> None:
    names = resource_names(header)
    written = "wfpy.File(ext='.html')" if header.startswith("import wfpy.types") else "File(ext='.html')"
    assert type_text(written, names) == 'File(ext=".html")'


def test_a_type_the_file_makes_from_file_reads_as_the_runtime_gives_it() -> None:
    text = (
        "import dataclasses\n"
        "from wfpy import File\n\n\n"
        "@dataclasses.dataclass(frozen=True)\n"
        "class Html(File):\n"
        '    kind: str = "html"\n\n\n'
        "@dataclasses.dataclass(frozen=True)\n"
        "class Tagged(File):\n"
        "    tags: list = dataclasses.field(default_factory=list)\n\n\n"
        "class Report(File):\n"
        '    """A file of its own name."""\n\n\n'
        "@dataclasses.dataclass(frozen=True)\n"
        "class Page(Html):\n"
        '    lang: str = "en"\n'
    )
    made: dict[str, object] = {}
    exec(compile(text, "<own types>", "exec"), made)
    names = resource_names(text)
    assert names is not None
    report = made["Report"]
    page = made["Page"]
    assert type_text("Report(ext='.md')", names) == report(ext=".md").as_type() == 'Report(ext=".md")'  # type: ignore[operator]
    assert type_text("Page('.html', lang='fr')", names) == page(".html", lang="fr").as_type()  # type: ignore[operator]
    # A field whose default is no literal is not read from the text: shown as written.
    assert type_text("Tagged(ext='.h')", names) == "Tagged(ext='.h')"


def test_the_file_s_names_cannot_be_changed_by_a_caller() -> None:
    names = resource_names("from wfpy import File\n")
    assert names is not None
    with pytest.raises(TypeError):
        names.types["X"] = File  # type: ignore[index]


def test_a_field_that_is_no_argument_is_not_written() -> None:
    import dataclasses

    @dataclasses.dataclass(frozen=True)
    class Tagged(File):
        tag: str = dataclasses.field(init=False, default="")

        def __post_init__(self) -> None:
            super().__post_init__()
            object.__setattr__(self, "tag", "set")

    assert Tagged(ext=".x").as_type() == 'Tagged(ext=".x")'


def test_an_edit_not_yet_saved_reads_the_names_it_imports(tmp_path) -> None:
    import libcst as cst

    from wfpy.rewrite import RewriteEngine

    before = "from wfpy import Port, task, workflow\n\n\n@task\nclass A:\n    class Ports:\n        Out = Port[int](direction='out')\n"
    before += "\n\n@workflow()\ndef flow():\n    a = A()\n"
    after = before.replace("import Port, task", "import File as F, Port, task").replace(
        "Port[int]", "Port[F(ext='.md')]"
    )
    path = tmp_path / "flow.py"
    path.write_text(before, encoding="utf-8")
    engine = RewriteEngine(str(path), cst.parse_module(before), before)
    engine._set_module(cst.parse_module(after))
    assert _port_types(engine.export_workflow_graph(workflow="flow")) == {
        "a.Out": 'File(ext=".md")'
    }
