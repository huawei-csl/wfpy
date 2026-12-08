"""A `File` or `Resource` port type reads as a file writes it.

The runtime gave `File(ext='.html')`, `repr`'s quotes, and the diagram read
from the source `File(ext=".html")`, as written: the two drawings of one file
disagreed, and example 14 went without its extension. The runtime now gives
the type in double quotes with the fields that are not the default, and the
source's text is read to the same, whatever quotes or shorthand it writes.
"""

from __future__ import annotations

import pytest

from wfpy.types import File, Resource, type_text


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


@pytest.mark.parametrize("source", ["str", "list[str]", "File", "File(ext=EXT)", "File(**options)", "File(", "Other(ext='.x')"])
def test_any_other_type_is_its_source_text(source: str) -> None:
    assert type_text(source) == source
