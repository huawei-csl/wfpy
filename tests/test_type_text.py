"""A `File` or `Resource` port type reads as a file writes it.

The runtime gave `File(ext='.html')`, `repr`'s quotes, and the diagram read
from the source `File(ext=".html")`, as written: the two drawings of one file
disagreed, and example 14 went without its extension. The runtime now gives
the type in double quotes with the fields that are not the default, and the
source's text is read to the same, whatever quotes or shorthand it writes.
"""

from __future__ import annotations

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


def test_two_ports_of_one_type_compare_alike_whatever_quotes_they_use(tmp_path) -> None:
    import libcst as cst

    from wfpy.rewrite import RewriteEngine

    text = """from wfpy import File, Port, task


@task
class A:
    class Ports:
        Out = Port[File(ext='.md')](direction="out")


@task
class B:
    class Ports:
        In = Port[File(ext=".md")](direction="in")
"""
    path = tmp_path / "flow.py"
    path.write_text(text, encoding="utf-8")
    engine = RewriteEngine(str(path), cst.parse_module(text), text)
    out, into = engine.port_metadata("A", "Out"), engine.port_metadata("B", "In")
    assert out is not None and into is not None
    assert out["type"] == into["type"] == 'File(ext=".md")'
