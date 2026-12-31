"""Where a diagram node's definition is: the line of its ``class`` or ``def``.

Before Python 3.13 ``inspect`` found a class by parsing its whole file at
each call, and the graph asked it for every node a workflow made: a builder
in a file of some thousand lines took seconds before its first firing (the
stream test of `test_runner.py` waited past its bound on 3.10). The class is
now read from the parse of its file that `types.extract_ports` keeps.
"""

from __future__ import annotations

import ast
import importlib.util
import sys
from pathlib import Path
from typing import Any

import pytest

from wfpy.graph import _definition_location
from wfpy.runner import _build_workflow_graph

SOURCE = """\
from wfpy import Port, connect, task, workflow


def stage(cls):
    return cls


@task
class Source:  # class Source
    class Ports:
        Out = Port[int](direction="out")

    def action(self) -> int:
        raise NotImplementedError  # planned, never run


@task
@stage
class Twice:  # class Twice (first)
    class Ports:
        In = Port[int](direction="in")
        Out = Port[int](direction="out")

    def action(self, value: int) -> int:
        return value * 2


First = Twice


@task
class Twice:  # class Twice (second)
    class Ports:
        In = Port[int](direction="in")
        Out = Port[int](direction="out")

    def action(self, value: int) -> int:
        return value * 3


def made():
    @task
    class Inner:  # class Inner
        class Ports:
            In = Port[int](direction="in")
            Out = Port[int](direction="out")

        def action(self, value: int) -> int:
            return value + 1

    return Inner


Inner = made()


@workflow(outputs={"Out": int})
def flow():  # def flow
    a, b, c, d = Source(), First(), Twice(), Inner()
    connect(a.Out, b.In)
    connect(b.Out, c.In)
    connect(c.Out, d.In)
    connect(d.Out, "Out")
"""

PADDING = "".join(f"PAD_{i} = {i}\n" for i in range(3000))


def _module(tmp_path: Path, name: str) -> Any:
    path = tmp_path / f"{name}.py"
    path.write_text(SOURCE + "\n" + PADDING)
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        del sys.modules[name]
        raise
    return module


@pytest.fixture
def module(tmp_path: Path, request: pytest.FixtureRequest) -> Any:
    name = f"wfpy_definition_location_{request.node.name.replace('[', '_').replace(']', '_')}"
    try:
        yield _module(tmp_path, name)
    finally:
        sys.modules.pop(name, None)


def _line(marker: str) -> int:
    return SOURCE.splitlines().index(next(t for t in SOURCE.splitlines() if marker in t)) + 1


@pytest.mark.parametrize(
    ("attribute", "marker"),
    [
        ("Source", "# class Source"),
        # A decorator of its own beside wfpy's: the `class` line, not the first decorator's.
        ("First", "# class Twice (first)"),
        # The second class of a name: `inspect` before 3.13, and wfpy with it, says
        # the first of that name in the file; from 3.13 the class records its own.
        ("Twice", None),
        ("Inner", "# class Inner"),
        ("flow", "# def flow"),
    ],
)
def test_the_definition_is_the_line_of_the_class_or_def_statement(
    module: Any, attribute: str, marker: str | None
) -> None:
    definition = getattr(module, attribute)
    definition = getattr(definition, "_wfpy_workflow", None) or definition
    definition = getattr(definition, "builder_fn", None) or definition
    if marker is None:
        marker = (
            "# class Twice (second)" if sys.version_info >= (3, 13) else "# class Twice (first)"
        )
    assert _definition_location(definition) == {"file": module.__file__, "line": _line(marker)}


def test_a_workflow_s_nodes_are_found_with_one_parse_of_their_file(
    module: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    whole: list[int] = []
    parse = ast.parse

    def counting(source: Any, *args: Any, **kwargs: Any) -> Any:
        if isinstance(source, str) and "PAD_2999 = 2999" in source:
            whole.append(len(source))
        return parse(source, *args, **kwargs)

    monkeypatch.setattr(ast, "parse", counting)
    graph = _build_workflow_graph(module.flow._wfpy_workflow)
    assert {name: rec.instance._wfpy_definition["line"] for name, rec in graph.actors.items()} == {
        "a": _line("# class Source"),
        "b": _line("# class Twice (first)"),
        "c": _line(
            "# class Twice (second)" if sys.version_info >= (3, 13) else "# class Twice (first)"
        ),
        "d": _line("# class Inner"),
    }
    # Before 3.13 the parse `types` keeps (once, if the import's has gone);
    # from 3.13 none: `inspect` and `types` read the class's own lines.
    assert len(whole) <= (1 if sys.version_info < (3, 13) else 0)
