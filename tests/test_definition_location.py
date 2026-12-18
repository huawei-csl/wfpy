"""Where a diagram node's class is declared (`graph._definition_location`).

Before Python 3.13 a class does not know its line, and `inspect` finds it by
parsing the whole file and walking its tree for each class: a run paid that
for every actor before its first firing (0.14 s an actor in a file of 3,000
lines, 0.24 s on Python 3.10). wfpy reads the file once and keeps the line
of each class. What these check is that the line is the one `inspect` gave,
for every shape of declaration, and that the file is read once.
"""

from __future__ import annotations

import ast
import importlib.util
import inspect
import sys
import textwrap
from pathlib import Path
from typing import Any

import pytest

import wfpy.graph as graph
import wfpy.runner as runner
from wfpy import Port, connect, task, workflow

HERE = Path(__file__)


def _marked(mark: str) -> int:
    """The line of this file that carries ``# here: <mark>``."""
    (line,) = [
        number
        for number, text in enumerate(HERE.read_text().splitlines(), start=1)
        if text.rstrip().endswith(f"# here: {mark}")
    ]
    return line


def _by_inspect(definition: Any) -> dict[str, Any]:
    """The location as wfpy read it before: from `inspect` alone."""
    file = inspect.getsourcefile(definition) or ""
    lines, start = inspect.getsourcelines(definition)
    tree = ast.parse(textwrap.dedent("".join(lines)))
    return {"file": file, "line": start + tree.body[0].lineno - 1}


def _decorate(*_args: Any, **_kwargs: Any) -> Any:
    return lambda cls: cls


class Plain:  # here: plain
    class Inner:  # here: inner
        pass

    def method(self) -> type:
        class InMethod:  # here: in a method
            pass

        return InMethod


@_decorate(
    "a decorator",
    over="several lines",
)
@_decorate()
class Decorated:  # here: decorated
    pass


def _local() -> type:
    @_decorate()
    class Local:  # here: local
        pass

    return Local


async def _in_a_coroutine() -> type:
    class InCoroutine:  # here: in a coroutine
        pass

    return InCoroutine


def _twice(first: bool) -> type:
    if first:

        class Twice:  # here: twice, first
            def one(self) -> int:
                return 1

    else:

        class Twice:  # type: ignore[no-redef]  # here: twice, second
            def two(self) -> int:
                return 2

    return Twice


def _coroutine_class() -> type:
    coroutine = _in_a_coroutine()
    try:
        coroutine.send(None)
    except StopIteration as stop:
        return stop.value  # type: ignore[no-any-return]
    raise AssertionError("the coroutine did not return")


@pytest.mark.parametrize(
    ("cls", "mark"),
    [
        (Plain, "plain"),
        (Plain.Inner, "inner"),
        (Plain().method(), "in a method"),
        (Decorated, "decorated"),
        (_local(), "local"),
        (_coroutine_class(), "in a coroutine"),
    ],
)
def test_the_line_of_a_class_is_the_line_of_its_class_statement(cls: type, mark: str) -> None:
    # Not the line of its first decorator, which is where `inspect` starts.
    expected = {"file": str(HERE), "line": _marked(mark)}
    assert graph._definition_location(cls) == expected
    assert _by_inspect(cls) == expected
    # And the file's own reading says it on every Python, whether or not
    # this one needs it.
    assert graph._class_statement_line(cls, str(HERE)) == _marked(mark)


def test_a_name_given_to_two_classes_is_left_to_inspect() -> None:
    # One reading of the file cannot tell the two apart: nothing is said,
    # and the answer is the one `inspect` gives on this Python (the right
    # class since 3.13, where a class knows its line).
    for first in (True, False):
        cls = _twice(first)
        assert graph._class_statement_line(cls, str(HERE)) is None
        assert graph._definition_location(cls) == _by_inspect(cls)
    if sys.version_info >= (3, 13):
        assert graph._definition_location(_twice(False))["line"] == _marked("twice, second")


def test_a_function_is_read_as_before() -> None:
    assert graph._definition_location(_local) == _by_inspect(_local)


def test_the_file_is_read_once_for_all_its_classes(monkeypatch: pytest.MonkeyPatch) -> None:
    parsed: list[str] = []
    parse = ast.parse

    def counting(source: Any, filename: Any = "<unknown>", *args: Any, **kwargs: Any) -> Any:
        parsed.append(str(filename))
        return parse(source, filename, *args, **kwargs)

    graph._CLASS_LINES.pop(str(HERE), None)
    monkeypatch.setattr(ast, "parse", counting)
    for cls in (Plain, Plain.Inner, Decorated, _local(), Plain().method()):
        assert graph._class_statement_line(cls, str(HERE)) is not None
    assert parsed.count(str(HERE)) == 1


def _module(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def test_a_file_that_changed_is_read_again(tmp_path: Path) -> None:
    path = tmp_path / "moving.py"
    path.write_text("class Moving:\n    pass\n")
    first = _module(path, "wfpy_test_moving_one")
    assert graph._class_statement_line(first.Moving, str(path)) == 1

    path.write_text("# a line above\n\n\nclass Moving:\n    pass\n")
    second = _module(path, "wfpy_test_moving_two")
    assert graph._class_statement_line(second.Moving, str(path)) == 4


def test_a_class_with_no_file_to_read_is_left_to_inspect(tmp_path: Path) -> None:
    assert graph._class_statement_line(Plain, str(tmp_path / "gone.py")) is None
    broken = tmp_path / "broken.py"
    broken.write_text("class Broken(:\n")
    assert graph._class_statement_line(Plain, str(broken)) is None


@pytest.mark.skipif(sys.version_info >= (3, 13), reason="a class knows its line from Python 3.13")
def test_a_run_does_not_ask_inspect_for_each_actor(monkeypatch: pytest.MonkeyPatch) -> None:
    # What a run paid before its first firing: `inspect` parsed this whole
    # file for each actor of the workflow.
    @task
    class Source:
        class Ports:
            Out = Port[int](direction="out")

        def action(self) -> int:
            return 1

    @task
    class Stage:
        class Ports:
            In = Port[int](direction="in")
            Out = Port[int](direction="out")

        def action(self, value: int) -> int:
            return value

    @workflow(outputs={"Out": int})
    def flow() -> None:
        source = Source()
        one = Stage()
        two = Stage()
        three = Stage()
        connect(source.Out, one.In)
        connect(one.Out, two.In)
        connect(two.Out, three.In)
        connect(three.Out, "Out")

    asked: list[Any] = []
    getsourcelines = inspect.getsourcelines

    def counting(definition: Any) -> Any:
        asked.append(definition)
        return getsourcelines(definition)

    monkeypatch.setattr(inspect, "getsourcelines", counting)
    built = runner._build_workflow_graph(flow._wfpy_workflow)  # type: ignore[attr-defined]

    assert [cls for cls in asked if inspect.isclass(cls)] == []
    lines = {
        name: record.instance._wfpy_definition["line"] for name, record in built.actors.items()
    }
    assert lines["one"] == lines["two"] == lines["three"] != lines["source"]
    assert all(
        record.instance._wfpy_definition["file"] == str(HERE) for record in built.actors.values()
    )
