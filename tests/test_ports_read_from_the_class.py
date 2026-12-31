"""The ports of a class, in the order the class declares them.

wfpy took that order from the text of the ``Ports`` class: each line split at
its first ``=``, the left side taken for a port's name, then looked up on the
class. A port written over several lines (as a formatter writes a long one)
gave a port named ``direction`` and an ``AttributeError`` at the decorator; so
did a port under an ``if`` not taken. A class whose source could not be read
(made by ``exec`` of text, a script read from stdin, a file with a byte that is
not UTF-8 in a comment) had its ports in alphabetical order, and with them the
order of the arguments of an action inferred from its signature, of a
generation agent's prompt, of what an agent is given, and of the drawing.

The order is now the class's own: its namespace keeps the order its names were
first bound in, source or none. The source gives only the line of each port,
read by a parse. Ports a ``Ports`` class inherits follow its own, in
alphabetical order, as they did.
"""

from __future__ import annotations

import importlib.util
import inspect
import json
import os
import re
import struct
import subprocess
import sys
import types
import warnings
from pathlib import Path
from typing import Any

import pytest

from wfpy import run
from wfpy._graph_export import export_graph_json
from wfpy._static_plan import static_graph_document
from wfpy.cli import _load_module
from wfpy.runner import _build_workflow_graph
from wfpy.types import extract_ports

ROOT = Path(__file__).resolve().parent.parent

# Each form is a file that defines the task `T`. A comment `#@Name` ends the
# line a port's statement starts at; a port without one has no line.
FORMS: dict[str, tuple[str, list[str]]] = {
    "one line": (
        """\
from wfpy import Port, task


@task
class T:
    class Ports:
        Zed = Port[str](direction="in")  #@Zed
        Alpha = Port[str](direction="in")  #@Alpha
        Out = Port[str](direction="out")  #@Out
""",
        ["Zed", "Alpha", "Out"],
    ),
    "several lines": (
        """\
from wfpy import Port, task


@task
class T:
    class Ports:
        Zed = Port[str](  #@Zed
            direction="in",
        )
        Alpha = Port[str](direction="in")  #@Alpha
        Out = Port[str](  #@Out
            direction="out",
            ext=".txt",
        )
""",
        ["Zed", "Alpha", "Out"],
    ),
    "a comment and a blank line inside": (
        """\
from wfpy import Port, task


@task
class T:
    class Ports:
        # first = the subject
        Zed = Port[str](  #@Zed
            # name = a comment with an equals sign
            direction="in",

            ext=".txt",
        )

        Alpha = Port[str](direction="in")  #@Alpha
        Out = Port[str](direction="out")  #@Out
""",
        ["Zed", "Alpha", "Out"],
    ),
    "a string that goes on at column 0": (
        '''\
from wfpy import Port, task


@task
class T:
    class Ports:
        Zed = Port[str](direction="in")  #@Zed
        NOTE = """a note
written = at column 0"""
        Alpha = Port[str](direction="in")  #@Alpha
        Out = Port[str](direction="out")  #@Out
''',
        ["Zed", "Alpha", "Out"],
    ),
    "two names on one line": (
        """\
from wfpy import Port, task


@task
class T:
    class Ports:
        Zed = Port[str](direction="in")  #@Zed
        Mid, Alpha = Port[str](direction="in"), Port[str](direction="in")  #@Mid #@Alpha
        [Beta, Gamma] = [Port[str](direction="in"), Port[str](direction="in")]  #@Beta #@Gamma
        Delta = Eps = Port[str](direction="in")  #@Delta #@Eps
        Out = Port[str](direction="out")  #@Out
""",
        ["Zed", "Mid", "Alpha", "Beta", "Gamma", "Delta", "Eps", "Out"],
    ),
    "two statements on one line": (
        """\
from wfpy import Port, task


@task
class T:
    class Ports:
        Zed = Port[str](direction="in"); Alpha = Port[str](direction="in")  #@Zed #@Alpha
        Out = Port[str](direction="out"); Beta = Port[str](direction="in")  #@Out #@Beta
""",
        ["Zed", "Alpha", "Out", "Beta"],
    ),
    "a port assigned twice": (
        """\
from wfpy import Port, task


@task
class T:
    class Ports:
        Zed = Port[str](direction="in")
        Alpha = Port[str](direction="in")  #@Alpha
        Zed = Port[int](direction="in")  #@Zed
        Out = Port[str](direction="out")  #@Out
""",
        ["Zed", "Alpha", "Out"],
    ),
    "an annotated assignment": (
        """\
from wfpy import Port, task


@task
class T:
    class Ports:
        Zed: object = Port[str](direction="in")  #@Zed
        Alpha = Port[str](direction="in")  #@Alpha
        Mid: object = Port[str](  #@Mid
            direction="in",
        )
        Alpha: object
        Out = Port[str](direction="out")  #@Out
""",
        ["Zed", "Alpha", "Mid", "Out"],
    ),
    "a bare Port[T]": (
        """\
from wfpy import Port, task


@task
class T:
    class Ports:
        Zed = Port[str]  #@Zed
        Alpha = Port[str](direction="in")  #@Alpha
        Out = Port[str](direction="out")  #@Out
""",
        ["Zed", "Alpha", "Out"],
    ),
    "a port bound by :=": (
        """\
from wfpy import Port, task


@task
class T:
    class Ports:
        Zed = Port[str](direction="in")  #@Zed
        (Alpha := Port[str](direction="in"))  #@Alpha
        Out = Port[str](direction="out")  #@Out
""",
        ["Zed", "Alpha", "Out"],
    ),
    # A name no statement binds has no line; the others keep theirs.
    "a port put in the namespace by hand": (
        """\
from wfpy import Port, task


@task
class T:
    class Ports:
        Zed = Port[str](direction="in")  #@Zed
        locals()["Alpha"] = Port[str](direction="in")
        Out = Port[str](direction="out")  #@Out
""",
        ["Zed", "Alpha", "Out"],
    ),
    "under an if, taken and not": (
        """\
from wfpy import Port, task


@task
class T:
    class Ports:
        Zed = Port[str](direction="in")  #@Zed
        if True:
            Mid = Port[str](  #@Mid
                direction="in",
            )
        if False:
            Never = Port[str](direction="in")
        else:
            Beta = Port[str](direction="in")  #@Beta
        Alpha = Port[str](direction="in")  #@Alpha
        Out = Port[str](direction="out")  #@Out
""",
        ["Zed", "Mid", "Beta", "Alpha", "Out"],
    ),
    "under a for and a while": (
        """\
from wfpy import Port, task


@task
class T:
    class Ports:
        Zed = Port[str](direction="in")  #@Zed
        for _i in range(1):
            Mid = Port[str](direction="in")  #@Mid
        for _j in range(0):
            Never = Port[str](direction="in")
        for Beta in [Port[str](direction="in")]:  #@Beta
            pass
        while True:
            Gamma = Port[str](direction="in")  #@Gamma
            break
        Alpha = Port[str](direction="in")  #@Alpha
        Out = Port[str](direction="out")  #@Out
""",
        ["Zed", "Mid", "Beta", "Gamma", "Alpha", "Out"],
    ),
    "under a try": (
        """\
from wfpy import Port, task


@task
class T:
    class Ports:
        Zed = Port[str](direction="in")  #@Zed
        try:
            Mid = Port[str](direction="in")  #@Mid
        except ImportError:
            Never = Port[str](direction="in")
        try:
            raise ImportError
        except ImportError:
            Beta = Port[str](direction="in")  #@Beta
        finally:
            Gamma = Port[str](direction="in")  #@Gamma
        Alpha = Port[str](direction="in")  #@Alpha
        Out = Port[str](direction="out")  #@Out
""",
        ["Zed", "Mid", "Beta", "Gamma", "Alpha", "Out"],
    ),
    "under a with": (
        """\
import contextlib

from wfpy import Port, task


@task
class T:
    class Ports:
        Zed = Port[str](direction="in")  #@Zed
        with contextlib.suppress(ZeroDivisionError):
            Mid = Port[str](direction="in")  #@Mid
            1 / 0
            Never = Port[str](direction="in")
        with contextlib.nullcontext(Port[str](direction="in")) as Beta:  #@Beta
            pass
        Alpha = Port[str](direction="in")  #@Alpha
        Out = Port[str](direction="out")  #@Out
""",
        ["Zed", "Mid", "Beta", "Alpha", "Out"],
    ),
    "under a match": (
        """\
from wfpy import Port, task


@task
class T:
    class Ports:
        Zed = Port[str](direction="in")  #@Zed
        match 1:
            case 1:
                Mid = Port[str](direction="in")  #@Mid
            case _:
                Never = Port[str](direction="in")
        Alpha = Port[str](direction="in")  #@Alpha
        Out = Port[str](direction="out")  #@Out
""",
        ["Zed", "Mid", "Alpha", "Out"],
    ),
    "names that are not ports": (
        '''\
from wfpy import Port, task


@task
class T:
    class Ports:
        """Ports: subject = what is said."""

        import os
        LIMIT = 3
        Zed = Port[str](direction="in")  #@Zed

        def helper(self):
            Zed = 1
            local = 2
            return Zed + local

        class Inner:
            Alpha = 2
            hidden = 3

        Alpha = Port[str](direction="in")  #@Alpha

        class Later:
            Alpha = 4

        Out = Port[str](direction="out")  #@Out
''',
        ["Zed", "Alpha", "Out"],
    ),
    "a namespace of ports": (
        """\
import types

from wfpy import Port, task


@task
class T:
    Ports = types.SimpleNamespace(
        Zed=Port[str](direction="in"),
        Alpha=Port[str](direction="in"),
        Out=Port[str](direction="out"),
    )
""",
        ["Zed", "Alpha", "Out"],
    ),
    "a class given as Ports": (
        """\
from wfpy import Port, task


class Shared:
    Zed = Port[str](direction="in")  #@Zed
    Alpha = Port[str](direction="in")  #@Alpha
    Out = Port[str](direction="out")  #@Out


@task
class T:
    Ports = Shared
""",
        ["Zed", "Alpha", "Out"],
    ),
    "Ports inherited whole": (
        """\
from wfpy import Port, task


class Base:
    class Ports:
        Zed = Port[str](direction="in")  #@Zed
        Alpha = Port[str](  #@Alpha
            direction="in",
        )
        Out = Port[str](direction="out")  #@Out


@task
class T(Base):
    pass
""",
        ["Zed", "Alpha", "Out"],
    ),
    # A `Ports` that extends another: its own ports, then the inherited ones
    # in alphabetical order. An inherited port it names under an `if` not
    # taken keeps the line its base gives it.
    "Ports that extends a base's": (
        """\
from wfpy import Port, task


class Base:
    class Ports:
        Zed = Port[str](direction="in")  #@Zed
        Alpha = Port[str](direction="in")  #@Alpha
        Out = Port[str](direction="out")  #@Out


@task
class T(Base):
    class Ports(Base.Ports):
        Mid = Port[str](  #@Mid
            direction="in",
        )
        if False:
            Alpha = Port[str](direction="in")
        Beta = Port[str](direction="in")  #@Beta
""",
        ["Mid", "Beta", "Alpha", "Out", "Zed"],
    ),
}


def _expected_lines(text: str) -> dict[str, int]:
    found: dict[str, int] = {}
    for number, line in enumerate(text.splitlines(), start=1):
        for name in re.findall(r"#@(\w+)", line):
            found[name] = number
    return found


def _import(path: Path, monkeypatch: pytest.MonkeyPatch) -> types.ModuleType:
    name = f"ports_case_{abs(hash(str(path)))}"
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        spec.loader.exec_module(module)
    return module


def _exec(text: str, name: str = "ports_made_from_text") -> dict[str, Any]:
    """The text run by `exec`, as a module no file stands for: no source."""
    assert name not in sys.modules
    namespace: dict[str, Any] = {"__name__": name}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        exec(compile(text, "<text>", "exec"), namespace)
    return namespace


def _lines(cls: Any, path: Path | None = None) -> list[tuple[str, int | None]]:
    """Each port with its line, in the order of the ports: None for none, or
    for a line of another file than ``path``."""
    found: list[tuple[str, int | None]] = []
    for name, port in extract_ports(cls).items():
        same = path is not None and port.source_file == str(path)
        found.append((name, port.source_line if same else None))
    return found


@pytest.mark.parametrize("newline", ["\n", "\r\n"], ids=["lf", "crlf"])
@pytest.mark.parametrize("form", sorted(FORMS))
def test_the_ports_of_a_file_are_in_their_order_at_their_lines(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, form: str, newline: str
) -> None:
    text, order = FORMS[form]
    path = tmp_path / "form.py"
    path.write_bytes(text.replace("\n", newline).encode("utf-8"))

    module = _import(path, monkeypatch)
    if hasattr(module, "Base"):
        # The lines of a base's ports are given when its own are read.
        extract_ports(module.Base)

    expected = _expected_lines(text)
    assert _lines(module.T, path) == [(name, expected.get(name)) for name in order]


@pytest.mark.parametrize("form", sorted(FORMS))
def test_without_a_source_the_order_is_the_one_with_it(form: str) -> None:
    text, order = FORMS[form]
    made = _exec(text)
    with pytest.raises((OSError, TypeError)):
        inspect.getsourcelines(made["T"])
    assert list(extract_ports(made["T"])) == order


def test_a_bare_port_has_its_line_from_the_decorator_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The decorator replaces a bare `Port[T]` by a descriptor: the one the
    # task holds, read once.
    text, order = FORMS["a bare Port[T]"]
    path = tmp_path / "bare.py"
    path.write_text(text, encoding="utf-8")
    module = _import(path, monkeypatch)
    held = module.T._wfpy_meta.ports
    assert [(name, held[name].source_line) for name in held] == list(_expected_lines(text).items())


def test_a_class_made_by_type_has_its_ports_in_the_order_given() -> None:
    from wfpy import Port, task

    ports = type(
        "Ports",
        (),
        {
            "Zed": Port[str](direction="in"),
            "Alpha": Port[str](direction="in"),
            "Out": Port[str](direction="out"),
        },
    )
    made = task(type("Made", (), {"Ports": ports}))
    assert _lines(made) == [("Zed", None), ("Alpha", None), ("Out", None)]


def test_a_class_defined_in_a_function_has_its_ports_in_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    text = """\
from wfpy import Port, task


def make():
    @task
    class Local:
        class Ports:
            Zed = Port[str](  #@Zed
                direction="in",
            )
            Alpha = Port[str](direction="in")  #@Alpha
            Out = Port[str](direction="out")  #@Out

    return Local
"""
    path = tmp_path / "local.py"
    path.write_text(text, encoding="utf-8")
    module = _import(path, monkeypatch)
    assert _lines(module.make(), path) == list(_expected_lines(text).items())
    assert list(extract_ports(_exec(text)["make"]())) == ["Zed", "Alpha", "Out"]


def test_a_port_bound_by_an_import_is_at_the_import(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "shared_ports_of_this_test.py").write_text(
        'from wfpy import Port\n\nSHARED = Port[str](direction="in")\n', encoding="utf-8"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    text = """\
from wfpy import Port, task


@task
class T:
    class Ports:
        Zed = Port[str](direction="in")  #@Zed
        from shared_ports_of_this_test import SHARED as Alpha  #@Alpha
        Out = Port[str](direction="out")  #@Out
"""
    path = tmp_path / "imports.py"
    path.write_text(text, encoding="utf-8")
    module = _import(path, monkeypatch)
    assert _lines(module.T, path) == list(_expected_lines(text).items())


def test_a_class_defined_twice_in_a_file_gives_each_its_own_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    text = """\
from wfpy import Port, task


@task
class Again:
    class Ports:
        Zed = Port[str](direction="in")
        Alpha = Port[str](direction="in")
        Out = Port[str](direction="out")


First = Again


@task
class Again:
    class Ports:
        Out = Port[str](direction="out")
        Beta = Port[str](direction="in")
"""
    path = tmp_path / "twice.py"
    path.write_text(text, encoding="utf-8")
    module = _import(path, monkeypatch)

    first, second = _lines(module.First, path), _lines(module.Again, path)

    assert first == [("Zed", 7), ("Alpha", 8), ("Out", 9)]
    if sys.version_info >= (3, 13):
        assert second == [("Out", 18), ("Beta", 19)]
    else:
        # Before Python 3.13 the `class` statement of `Again.Ports` is the
        # first of that name, as `inspect` finds it: the second class has its
        # own order, and the first one's line for a name both bind.
        assert second == [("Out", 9), ("Beta", None)]


def test_a_source_of_another_class_gives_no_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A class made by `exec` in a module that has a file: from Python 3.13,
    # `inspect` reads that file at the line the class has in the text, here
    # the `class Other` that binds the same port.
    text = '''\
from wfpy import Port
class Other:
    Zed = Port[str](direction="in")

MADE = {}
exec(compile("""
class Ports:
    Zed = Port[str](direction="in")
""", "<text>", "exec"), MADE.setdefault("ns", {"Port": Port, "__name__": __name__}))
Ports = MADE["ns"]["Ports"]
'''
    path = tmp_path / "other.py"
    path.write_text(text, encoding="utf-8")
    module = _import(path, monkeypatch)

    holder = types.SimpleNamespace(Ports=module.Ports, __name__="Holder")
    assert _lines(holder, path) == [("Zed", None)]


def test_a_source_without_a_file_gives_no_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    text, order = FORMS["several lines"]
    path = tmp_path / "nofile.py"
    path.write_text(text, encoding="utf-8")
    module = _import(path, monkeypatch)
    lines = inspect.getsourcelines(module.T.Ports)
    for port in extract_ports(module.T).values():
        port.source_file = port.source_line = None
    # Lines that no file is named for (`inspect` takes them from `linecache`
    # under a name such as `<stdin>`).
    monkeypatch.setattr(inspect, "getsourcefile", lambda _: None)
    monkeypatch.setattr(inspect, "getsourcelines", lambda _: lines)

    found = {name: port.source_line for name, port in extract_ports(module.T).items()}
    assert found == dict.fromkeys(order)


def test_a_file_changed_after_the_import_keeps_the_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "changed.py"
    path.write_text(
        "from wfpy import Port\n"
        "\n"
        "class Talk:\n"
        "    class Ports:\n"
        '        Zed = Port[str](direction="in")\n'
        '        Alpha = Port[str](direction="in")\n'
        '        Out = Port[str](direction="out")\n',
        encoding="utf-8",
    )
    module = _import(path, monkeypatch)
    imported = [("Zed", 5), ("Alpha", 6), ("Out", 7)]
    assert _lines(module.Talk, path) == imported

    def rewrite(text: str) -> list[tuple[str, int | None]]:
        path.write_text(text, encoding="utf-8")
        os.utime(path, None)
        return _lines(module.Talk, path)

    # Where the new text has no line for a port, the port keeps the one it had.
    for text in [
        # Another port, over several lines: the first fault.
        "from wfpy import Port\n\nclass Talk:\n    class Ports:\n"
        '        Other = Port[str](\n            direction="in",\n        )\n',
        # Another statement where the class was.
        "# one\n# two\n# three\nfrom wfpy import Port\n",
        # A file that is no longer Python: it is not parsed.
        "from wfpy import Port\n\nclass Talk:\n    class Ports:\n        )\n",
        # Shorter than the class.
        "x = 1\n",
    ]:
        assert rewrite(text) == imported, text
    # The class where it was, a port at another line: the new text's line, as
    # `inspect` reads the new text too.
    moved = rewrite(
        "from wfpy import Port\n\nclass Talk:\n    class Ports:\n"
        '        # moved\n        Zed = Port[str](direction="in")\n'
    )
    assert moved == [("Zed", 6), ("Alpha", 6), ("Out", 7)]


def test_a_ports_object_without_a_namespace_is_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    text = """\
from wfpy import Port, task


class Slotted:
    __slots__ = ()
    Zed = Port[str](direction="in")
    Alpha = Port[str](direction="in")
    Out = Port[str](direction="out")


@task
class T:
    Ports = Slotted()
"""
    path = tmp_path / "slotted.py"
    path.write_text(text, encoding="utf-8")
    module = _import(path, monkeypatch)
    # No namespace of its own: the names `dir()` gives, as before.
    assert list(extract_ports(module.T)) == ["Alpha", "Out", "Zed"]


def _stdin_ports(text: str, tmp_path: Path) -> list[str]:
    done = subprocess.run(
        [sys.executable, "-"],
        input=text + "\nimport json\nfrom wfpy.types import extract_ports\n"
        "print(json.dumps(list(extract_ports(T))))\n",
        capture_output=True,
        text=True,
        cwd=str(tmp_path),
        env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
    )
    assert done.returncode == 0, done.stderr
    ports: list[str] = json.loads(done.stdout.splitlines()[-1])
    return ports


@pytest.mark.parametrize("form", ["one line", "several lines", "names that are not ports"])
def test_a_script_read_from_stdin_has_its_ports_in_order(tmp_path: Path, form: str) -> None:
    text, order = FORMS[form]
    assert _stdin_ports(text, tmp_path) == order


@pytest.mark.skipif(
    sys.version_info >= (3, 14), reason="Python 3.14 refuses a file with a byte that is not UTF-8"
)
def test_a_file_with_a_byte_that_is_not_utf8_has_its_ports_in_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    text, order = FORMS["several lines"]
    path = tmp_path / "latin.py"
    path.write_bytes(text.encode("utf-8").replace(b"class T:", b"# caf\xe9\nclass T:"))
    module = _import(path, monkeypatch)
    with pytest.raises(OSError):
        inspect.getsourcelines(module.T)
    assert list(extract_ports(module.T)) == order


def _marks(text: str) -> dict[str, int]:
    """The line of each `#@Class.Name` mark (`splitlines` would take a form
    feed for the end of a line too)."""
    found: dict[str, int] = {}
    for number, line in enumerate(text.split("\n"), start=1):
        for mark in re.findall(r"#@([\w.]+)", line):
            found[mark] = number
    return found


SET_AFTER = """\
from wfpy import Port, task


class P:
    Zed = Port[str](direction="in")  #@P.Zed
    Alpha = Port[str]  #@P.Alpha
    Out = Port[str](direction="out")  #@P.Out


P.Yak = Port[str](direction="in")
P.Bee = Port[str](direction="in")


@task
class T:
    Ports = P


def add_port(cls):
    cls.Ports.Extra = Port[str](direction="in")
    return cls


@task
@add_port
class D:
    class Ports:
        Zed = Port[str]()  #@D.Zed
        Alpha = Port[str]()  #@D.Alpha
        Out = Port[str]()  #@D.Out
"""


def test_a_port_set_on_the_class_after_it_has_no_line_and_the_others_theirs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "after.py"
    path.write_text(SET_AFTER, encoding="utf-8")
    name = f"after_{abs(hash(str(path)))}"
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        spec.loader.exec_module(module)
    at = _marks(SET_AFTER)

    # In the order they were set: no source tells it.
    assert _lines(module.T, path) == [
        ("Zed", at["P.Zed"]),
        ("Alpha", at["P.Alpha"]),
        ("Out", at["P.Out"]),
        ("Yak", None),
        ("Bee", None),
    ]
    assert _lines(module.D, path) == [
        ("Zed", at["D.Zed"]),
        ("Alpha", at["D.Alpha"]),
        ("Out", at["D.Out"]),
        ("Extra", None),
    ]
    # The ports without a direction are warned of at their own lines.
    told = sorted(
        (w.filename, w.lineno, str(w.message).split(":")[0])
        for w in caught
        if issubclass(w.category, FutureWarning)
    )
    assert told == [
        (str(path), at["P.Alpha"], "P.Alpha"),
        (str(path), at["D.Zed"], "D.Ports.Zed"),
        (str(path), at["D.Alpha"], "D.Ports.Alpha"),
        (str(path), at["D.Out"], "D.Ports.Out"),
    ]


# A form feed sets the column back to 0: the class after one is indented by
# the white space that follows it, which the text of a class may start with.
FORM_FEED = """\
from wfpy import Port, task
\f

@task
class T:
    class Ports:
        Zed = Port[str](direction="in")  #@T.Zed
\f
        Alpha = Port[str](direction="in")  #@T.Alpha
        Out = Port[str](direction="out")  #@T.Out


@task
class U:
\f    class Ports:
        Zed = Port[str](direction="in")  #@U.Zed
        Alpha = Port[str](direction="in")  #@U.Alpha


\fclass Shared:
    Zed = Port[str](direction="in")  #@V.Zed
    Out = Port[str](direction="out")  #@V.Out


@task
class V:
    Ports = Shared
"""

TABS = """\
from wfpy import Port, task


@task
class T:
\tclass Ports:
\t\tZed = Port[str](direction="in")  #@T.Zed
\t\tAlpha = Port[str](  #@T.Alpha
\t\t\tdirection="in",
\t\t)
\t\tOut = Port[str](direction="out")  #@T.Out
"""

UNDER_EXCEPT = """\
from wfpy import Port, task

try:
    raise ImportError
except ImportError:

    @task
    class T:
        class Ports:
            Zed = Port[str](direction="in")  #@T.Zed
            Alpha = Port[str](direction="in")  #@T.Alpha
            Out = Port[str](direction="out")  #@T.Out
"""


@pytest.mark.parametrize(
    "text", [FORM_FEED, TABS, UNDER_EXCEPT], ids=["form feed", "tabs", "under an except"]
)
def test_a_class_however_indented_has_its_lines(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, text: str
) -> None:
    path = tmp_path / "indented.py"
    path.write_text(text, encoding="utf-8")
    module = _import(path, monkeypatch)
    at = _marks(text)
    for task_name in sorted({mark.split(".")[0] for mark in at}):
        expected = [(m.split(".")[1], line) for m, line in at.items() if m.startswith(task_name)]
        assert _lines(getattr(module, task_name), path) == expected, task_name


# ── What follows the order ──────────────────────────────────────────────

PAIR = """\
from wfpy import File, Port, agent, connect, task, workflow


@task
class Pair:
    class Ports:
        Zed = Port[str](
            direction="in",
        )
        Alpha = Port[str](direction="in")
        Out = Port[str](direction="out")

    def action(self, first: str, second: str) -> str:
        return f"first={first} second={second}"


@agent(transport="local", model="fake")
class Draw:
    class Ports:
        Zed = Port[str](direction="in")
        Alpha = Port[str](direction="in")
        Image = Port[File](direction="out", ext=".png")


@workflow(inputs={"Z": str, "A": str}, outputs={"Pair": str, "Image": File})
def flow() -> None:
    p = Pair()
    d = Draw()
    connect("Z", p.Zed)
    connect("A", p.Alpha)
    connect("Z", d.Zed)
    connect("A", d.Alpha)
    connect(p.Out, "Pair")
    connect(d.Image, "Image")
"""


def _prompt_of(image: str) -> str:
    """The prompt the fake engine wrote into the PNG it made."""
    data = Path(image).read_bytes()
    at = 8
    while at < len(data):
        (length,) = struct.unpack(">I", data[at : at + 4])
        body = data[at + 8 : at + 8 + length]
        if data[at + 4 : at + 8] == b"tEXt" and body.startswith(b"parameters\x00"):
            prompt: str = json.loads(body[len(b"parameters\x00") :].decode("latin-1"))["prompt"]
            return prompt
        at += 12 + length
    raise AssertionError("no parameters in the image")


def test_an_action_and_a_prompt_follow_the_declared_order_source_or_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "pair.py"
    path.write_text(PAIR, encoding="utf-8")
    flows = {"file": _import(path, monkeypatch).flow, "text": _exec(PAIR)["flow"]}
    for kind, flow in flows.items():
        outputs = run(
            flow,
            inputs={"Z": "a fox", "A": "a harbour"},
            out_dir=str(tmp_path / kind),
            run_id="r",
            source_path=str(path),
        )
        # The action's arguments are the input ports in their order, and a
        # generation agent with no template is given its text inputs in it.
        assert outputs["Pair"] == ["first=a fox second=a harbour"], kind
        assert _prompt_of(outputs["Image"][0]) == "a fox, a harbour", kind


def test_the_drawing_has_the_ports_in_their_order_source_or_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "pair.py"
    path.write_text(PAIR, encoding="utf-8")
    for flow in (_import(path, monkeypatch).flow, _exec(PAIR)["flow"]):
        graph = export_graph_json(_build_workflow_graph(flow._wfpy_workflow))["graph"]
        drawn = {node["label"]: [p["name"] for p in node["ports"]] for node in graph["nodes"]}
        assert drawn["p"] == ["Zed", "Alpha", "Out"]
        assert drawn["d"] == ["Zed", "Alpha", "Image"]


# ── A port a class inherits ─────────────────────────────────────────────

INHERITED = """\
from wfpy import Port, connect, task, workflow


class Common:
    In = Port[str]
    Alpha = Port[str](direction="in")


@task
class A:
    class Ports(Common):
        Zed = Port[str](direction="in")
        Out = Port[str](direction="out")

    def action(self, first: str, second: str, third: str) -> str:
        return f"{first} {second} {third}"


@task
class B(A):
    pass


class Shared(Common):
    Beta = Port[str](direction="in")
    Out = Port[str](direction="out")


@task
class S1:
    Ports = Shared


@task
class S2:
    Ports = Shared


@task
class C:
    class Ports(Common):
        Gamma = Port[str](direction="in")
        In = Port[str](direction="in")
        Out = Port[str](direction="out")


@workflow(inputs={"Z": str, "I": str, "L": str}, outputs={"OA": str, "OB": str})
def flow() -> None:
    a = A()
    b = B()
    for t in (a, b):
        connect("Z", t.Zed)
        connect("I", t.In)
        connect("L", t.Alpha)
    connect(a.Out, "OA")
    connect(b.Out, "OB")
"""


@pytest.mark.parametrize("source", ["file", "text"])
def test_an_inherited_port_keeps_its_place_at_every_reading_and_in_every_class(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, source: str
) -> None:
    # A bare `Port[T]` a `Ports` inherits is replaced where it is written:
    # in the base, not in the class read, which would then hold it as its own.
    if source == "file":
        path = tmp_path / "inherited.py"
        path.write_text(INHERITED, encoding="utf-8")
        module: Any = _import(path, monkeypatch)
    else:
        module = types.SimpleNamespace(**_exec(INHERITED))
    orders = {
        "A": ["Zed", "Out", "Alpha", "In"],
        "B": ["Zed", "Out", "Alpha", "In"],
        "S1": ["Beta", "Out", "Alpha", "In"],
        "S2": ["Beta", "Out", "Alpha", "In"],
        "C": ["Gamma", "In", "Out", "Alpha"],
    }
    for names in (list(orders), list(reversed(orders)), list(orders)):
        for name in names:
            ports = extract_ports(getattr(module, name))
            assert list(ports) == orders[name], name
            assert [(p.name, p.attr_name) for p in ports.values()] == [
                (n, n) for n in orders[name]
            ], name
    assert list(module.A._wfpy_meta.ports) == orders["A"]
    assert list(module.B._wfpy_meta.ports) == orders["A"]
    assert "In" not in vars(module.A.Ports) and "In" not in vars(module.Shared)
    shared = extract_ports(module.A)["In"]
    assert extract_ports(module.S1)["In"] is shared
    assert extract_ports(module.C)["In"] is not shared

    for attempt in range(2):
        outputs = run(
            module.flow,
            inputs={"Z": "zed", "I": "in", "L": "alpha"},
            out_dir=str(tmp_path / f"{source}{attempt}"),
            run_id="r",
        )
        assert (outputs["OA"], outputs["OB"]) == (["zed alpha in"], ["zed alpha in"])


# ── The warning of a port without a direction ───────────────────────────


@pytest.mark.parametrize(
    ("body", "line"),
    [
        ('        Zed = Port[str](\n            ext=".txt",\n        )\n', 7),
        (
            "        if True:\n"
            '            Zed = Port[str](\n                ext=".txt",\n            )\n',
            8,
        ),
        ('        Zed, Alpha = Port[str](), Port[str](direction="in")\n', 7),
    ],
    ids=["several lines", "under an if", "two names on one line"],
)
def test_a_port_without_a_direction_is_warned_of_at_its_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, body: str, line: int
) -> None:
    text = (
        "from wfpy import Port, task\n\n\n@task\nclass T:\n    class Ports:\n"
        + body
        + '        Out = Port[str](direction="out")\n'
    )
    path = tmp_path / "undirected.py"
    path.write_text(text, encoding="utf-8")
    name = f"undirected_{abs(hash(str(path)))}"
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        spec.loader.exec_module(module)
    told = [w for w in caught if issubclass(w.category, FutureWarning)]
    assert [(w.filename, w.lineno) for w in told] == [(str(path), line)]
    assert "T.Ports.Zed" in str(told[0].message)


# ── The warnings of wfpy's parse ────────────────────────────────────────

# An invalid escape in a string of a `Ports` body: Python warns of it when it
# compiles the file (a `SyntaxWarning` from 3.12, a `DeprecationWarning`
# before). wfpy's parse of the same text must not warn again, nor fail when
# warnings are errors. `Alpha` has no direction, which wfpy warns of itself.
ESCAPED = r"""
import re

from wfpy import Port, task


@task
class T:
    class Ports:
        Zed = Port[str](direction="in", validate=lambda s: bool(re.match("\d+", s)))
        Alpha = Port[str]()
        Out = Port[str](direction="out", validate=lambda s: s != "a \w")


@task
class U:
    class Ports:
        Out = Port[str](direction="out")
        Beta = Port[str](direction="in", validate=lambda s: s != "\d")
"""[1:]

ESCAPED_LINES = {
    "T": [["Zed", 9], ["Alpha", 10], ["Out", 11]],
    "U": [["Out", 17], ["Beta", 18]],
}

# What a program that imports the file sees: the filters in force before
# wfpy is imported and after it has read classes many times, and the lines.
READER = """
import json, sys, warnings
def filters():
    get = getattr(warnings, "_get_filters", None)
    return list(get() if get is not None else warnings.filters)
before = len(filters())
import escaped
from wfpy.types import extract_ports
for _ in range(30):
    lines = {
        name: [[n, p.source_line] for n, p in extract_ports(getattr(escaped, name)).items()]
        for name in ("T", "U")
    }
# A filter added since, in a `catch_warnings()` (which is the context's own
# from Python 3.14 when warnings follow the context, as free-threaded).
import linecache
from wfpy.types import _assigned_lines
inside = {}
for action in ("always", "error"):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter(action)
        linecache.clearcache()
        found = sorted(line for _, line in _assigned_lines(escaped.T.Ports).values())
    inside[action] = [found, [w.filename for w in caught]]
print(json.dumps({"lines": lines, "grew": len(filters()) - before, "inside": inside}))
"""


def _read_escaped(tmp_path: Path, *options: str) -> tuple[dict[str, Any], list[str]]:
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    env.pop("PYTHONDONTWRITEBYTECODE", None)
    env.pop("PYTHONWARNINGS", None)
    done = subprocess.run(
        [sys.executable, *options, "-c", READER],
        capture_output=True,
        text=True,
        cwd=str(tmp_path),
        env=env,
    )
    assert done.returncode == 0, done.stderr
    told = [line for line in done.stderr.splitlines() if "escape sequence" in line]
    result: dict[str, Any] = json.loads(done.stdout.splitlines()[-1])
    return result, told


def test_an_invalid_escape_is_warned_of_once_by_python_and_never_by_wfpy(
    tmp_path: Path,
) -> None:
    (tmp_path / "escaped.py").write_text(ESCAPED, encoding="utf-8")
    # The first import compiles the file: Python's own warning, of the file.
    result, told = _read_escaped(tmp_path, "-W", "always::SyntaxWarning")
    assert result["lines"] == ESCAPED_LINES
    assert all(str(tmp_path / "escaped.py") in line for line in told), told
    # Then the file is read from its bytecode: nothing of the escapes is
    # said, whatever the filters, and every port has its line.
    for options in ([], ["-W", "always"], ["-W", "error"], ["-W", "error", "-W", "always"]):
        # wfpy's own warning of `Alpha`, which `error` would raise.
        result, told = _read_escaped(tmp_path, *options, "-W", "ignore::FutureWarning")
        assert told == [], options
        assert result["lines"] == ESCAPED_LINES, options
        # One filter of wfpy's, however many classes were read.
        assert result["grew"] == 1, options
        # Put before the filters added since.
        assert result["inside"] == {"always": [[9, 10, 11], []], "error": [[9, 10, 11], []]}


QUIET_TEST = """
{top}
def test_read():
    import escaped
    from wfpy.types import extract_ports
    lines = {{
        name: [[n, p.source_line] for n, p in extract_ports(getattr(escaped, name)).items()]
        for name in ("T", "U")
    }}
    assert lines == {lines}
"""


@pytest.mark.parametrize("filters", ["", "error"], ids=["pytest's filters", "error"])
@pytest.mark.parametrize("top", ["", "import wfpy.types"], ids=["in the test", "at collection"])
def test_an_invalid_escape_says_nothing_under_pytest(
    tmp_path: Path, filters: str, top: str
) -> None:
    # pytest puts its filters in force around each test and takes back what
    # was added inside: a filter that wfpy put once, as it was imported at the
    # collection, is no longer there in the test.
    (tmp_path / "escaped.py").write_text(ESCAPED, encoding="utf-8")
    _read_escaped(tmp_path)  # the bytecode, so that Python does not warn
    (tmp_path / "pytest.ini").write_text(
        "[pytest]\nfilterwarnings =\n"
        + (f"    {filters}\n" if filters else "")
        + "    ignore:.*a port declared without direction:FutureWarning\n",
        encoding="utf-8",
    )
    (tmp_path / "test_quiet.py").write_text(
        QUIET_TEST.format(top=top, lines=ESCAPED_LINES), encoding="utf-8"
    )
    env = {**os.environ, "PYTHONPATH": f"{ROOT / 'src'}{os.pathsep}{tmp_path}"}
    env.pop("PYTHONWARNINGS", None)
    done = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-p", "no:asyncio"]
        + ["-c", str(tmp_path / "pytest.ini"), "--rootdir", str(tmp_path), "test_quiet.py"],
        capture_output=True,
        text=True,
        cwd=str(tmp_path),
        env=env,
    )
    assert done.returncode == 0, done.stdout + done.stderr
    assert "1 passed" in done.stdout and "warning" not in done.stdout, done.stdout


def test_a_warning_of_the_users_own_parse_is_still_shown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "escaped.py"
    path.write_text(ESCAPED, encoding="utf-8")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        module = _import(path, monkeypatch)
        assert [[n, p.source_line] for n, p in extract_ports(module.T).items()] == (
            ESCAPED_LINES["T"]
        )
        caught.clear()
        compile('note = "\\d"\n', "<the user's text>", "exec")
        import ast

        ast.parse('note = "\\d"\n')
    assert sorted({w.filename for w in caught}) == ["<the user's text>", "<unknown>"]
    assert all(issubclass(w.category, (SyntaxWarning, DeprecationWarning)) for w in caught)


def test_wfpys_filter_goes_before_a_filter_added_since(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import linecache

    from wfpy.types import _assigned_lines

    path = tmp_path / "escaped.py"
    path.write_text(ESCAPED, encoding="utf-8")
    with warnings.catch_warnings():
        # Python's own warnings of the escapes, as it compiles the file.
        warnings.simplefilter("ignore")
        module = _import(path, monkeypatch)
    expected = {name: (str(path), line) for name, line in ESCAPED_LINES["T"]}
    linecache.clearcache()  # parsed here, outside: wfpy's filter is in force
    assert _assigned_lines(module.T.Ports) == expected
    for action in ("always", "error"):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter(action)
            linecache.clearcache()  # the file is read and parsed again
            assert _assigned_lines(module.T.Ports) == expected, action
        assert [w for w in caught if w.filename != str(path)] == [], action


def _filters() -> list[Any]:
    """The filters in force: from Python 3.14, the context's when warnings
    follow the context (as free-threaded), not ``warnings.filters``."""
    get = getattr(warnings, "_get_filters", None)
    return list(get() if get is not None else warnings.filters)


def _set_no_filter() -> None:
    warnings.resetwarnings()


def _set_error_and_an_ignore_of_another_module() -> None:
    # A filter that is first and ignores every warning, but of another
    # module's name: it is not wfpy's.
    warnings.simplefilter("error")
    warnings.filterwarnings("ignore", module="somepkg")


@pytest.mark.parametrize(
    "set_filters",
    [_set_no_filter, _set_error_and_an_ignore_of_another_module],
    ids=["no filter at all", "error, then an ignore of another module"],
)
def test_the_lines_are_read_whatever_filters_the_user_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, set_filters: Any
) -> None:
    import linecache

    from wfpy.types import _assigned_lines

    path = tmp_path / "escaped.py"
    path.write_text(ESCAPED, encoding="utf-8")
    with warnings.catch_warnings():
        # Python's own warnings of the escapes, as it compiles the file.
        warnings.simplefilter("ignore")
        module = _import(path, monkeypatch)
    expected = {name: (str(path), line) for name, line in ESCAPED_LINES["T"]}
    with warnings.catch_warnings(record=True) as caught:
        set_filters()
        users = _filters()
        linecache.clearcache()  # the file is read and parsed again
        assert _assigned_lines(module.T.Ports) == expected
        # wfpy's filter went before the user's, which are all still there.
        assert _filters()[1:] == users
    assert [w for w in caught if w.filename != str(path)] == []


ZIPPED = """\
from wfpy import Port, task


@task
class T:
    class Ports:
        Zed = Port[str](  #@Zed
            direction="in",
        )
        Alpha = Port[str](direction="in")  #@Alpha
        Out = Port[str](direction="out")  #@Out
"""


@pytest.mark.skipif(
    sys.version_info >= (3, 13),
    reason="before Python 3.13 wfpy reads the file's lines from linecache itself; "
    "from 3.13 inspect reads them, and is given the module",
)
def test_a_module_imported_from_a_zip_has_its_lines(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import zipfile

    archive = tmp_path / "zipped.zip"
    with zipfile.ZipFile(archive, "w") as zipped:
        zipped.writestr("ports_in_a_zip.py", ZIPPED)
    monkeypatch.syspath_prepend(str(archive))
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            module = importlib.import_module("ports_in_a_zip")
        # A file no folder holds: its lines come from the zip's loader.
        assert not os.path.exists(module.__file__)
        found = extract_ports(module.T)
        marks = _expected_lines(ZIPPED)
        assert [(n, p.source_line) for n, p in found.items()] == [
            (name, marks[name]) for name in ("Zed", "Alpha", "Out")
        ]
        assert {p.source_file for p in found.values()} == {module.__file__}
    finally:
        sys.modules.pop("ports_in_a_zip", None)


def test_a_class_is_parsed_once_at_each_reading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import ast

    # Fifty ports without a direction, each with an invalid escape.
    body = "".join(f'        P{i} = Port[str](validate=lambda s: s != "\\d")\n' for i in range(50))
    text = "from wfpy import Port, task\n\n\n@task\nclass T:\n    class Ports:\n" + body
    path = tmp_path / "many.py"
    path.write_text(text, encoding="utf-8")
    parses: list[str] = []
    real = ast.parse

    def counted(source: Any, filename: Any = "<unknown>", *args: Any, **kwargs: Any) -> Any:
        parses.append(str(filename))
        return real(source, filename, *args, **kwargs)

    monkeypatch.setattr(ast, "parse", counted)
    with warnings.catch_warnings():
        # Python's own warnings of the escapes, as it compiles the file.
        warnings.simplefilter("ignore", SyntaxWarning)
        warnings.simplefilter("ignore", DeprecationWarning)
        module = _import(path, monkeypatch)
    # The decorator's reading, with its fifty warnings: one parse.
    assert len(parses) == 1
    extract_ports(module.T)
    # Another reading: one more parse from Python 3.13; before, none, as the
    # tree of the file is kept until another file is read.
    assert len(parses) == (2 if sys.version_info >= (3, 13) else 1)
    assert [p.source_line for p in extract_ports(module.T).values()] == list(range(7, 57))


# ── The sidecar's reading of the same files ─────────────────────────────

# The forms for which the sidecar's ports (read from the file by libcst) are
# the runtime's, in the same order.
SIDECAR_AGREES = [
    "one line",
    "several lines",
    "a comment and a blank line inside",
    "a string that goes on at column 0",
    "two statements on one line",
    "an annotated assignment",
    "a bare Port[T]",
    "names that are not ports",
    "Ports inherited whole",
]

# The forms the sidecar reads otherwise than the runtime does: each is a fault
# of the sidecar's, left to a change of its own.
SIDECAR_DIFFERS = {
    "two names on one line": "the sidecar draws no port bound by `A, B =` or `A = B =`",
    "a port assigned twice": "the sidecar places a port at its last assignment",
    "a port bound by :=": "the sidecar draws no port bound by `:=`",
    "a port put in the namespace by hand": "the sidecar draws no port no statement binds",
    "under an if, taken and not": "the sidecar draws no port under an `if`",
    "under a for and a while": "the sidecar draws no port under a `for` or a `while`",
    "under a try": "the sidecar draws no port under a `try`",
    "under a with": "the sidecar draws no port under a `with`",
    "under a match": "the sidecar draws no port under a `match`",
    "a namespace of ports": "the sidecar draws no port of a `Ports` that is not a class",
    "a class given as Ports": "the sidecar draws no port of a `Ports` that is not a class",
    "Ports that extends a base's": "the sidecar puts a base's ports before the class's own",
}


def _drawn_ports(document: dict[str, Any]) -> list[list[str]]:
    return [
        [port["name"] for port in node.get("ports") or []]
        for node in document["graph"]["nodes"]
        if not node["id"].startswith("wf:")
    ]


def _with_a_workflow(text: str, consumes: str = "{}") -> str:
    """The class as a node of a workflow, with the action a node needs."""
    does = (
        rf"\g<0>\1    @wf_action(consumes={consumes})\n\1    @wf_guard(lambda *read: True)\n"
        r"\1    def go(self, *read): pass" "\n"
    )
    text, made = re.subn(r"^( *)class T\b[^\n]*:\n", does, text, count=1, flags=re.M)
    assert made == 1
    takes = "from wfpy import action as wf_action, guard as wf_guard, workflow,"
    return text.replace("from wfpy import", takes, 1) + (
        "\n\n@workflow\ndef flow():\n    t = T()\n"
    )


def test_every_form_is_said_to_agree_or_not() -> None:
    assert sorted([*SIDECAR_AGREES, *SIDECAR_DIFFERS]) == sorted(FORMS)


@pytest.mark.parametrize(
    "form",
    [
        *SIDECAR_AGREES,
        *(
            pytest.param(form, marks=pytest.mark.xfail(strict=True, reason=reason))
            for form, reason in SIDECAR_DIFFERS.items()
        ),
    ],
)
def test_the_sidecar_draws_the_ports_of_a_form_as_the_runtime_does(
    tmp_path: Path, form: str
) -> None:
    path = tmp_path / "drawn.py"
    path.write_text(_with_a_workflow(FORMS[form][0]), encoding="utf-8")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        module = _load_module(str(path))
    runtime = export_graph_json(_build_workflow_graph(module.flow._wfpy_workflow))

    static = static_graph_document(str(path), "flow", RuntimeError("not imported"))

    assert static is not None
    assert _drawn_ports(static) == _drawn_ports(runtime)


@pytest.mark.parametrize("form", FORMS)
def test_a_port_a_drawing_does_not_see_is_no_fault_of_an_action(tmp_path: Path, form: str) -> None:
    """An action may read each port of the class, however the class binds it:
    a run takes the node, so no drawing says that the key names no port."""
    text, ports = FORMS[form]
    for port in ports:
        if port == "Out":
            continue
        path = tmp_path / f"reads_{port}.py"
        path.write_text(_with_a_workflow(text, f"{{{port!r}: 1}}"), encoding="utf-8")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            _build_workflow_graph(_load_module(str(path)).flow._wfpy_workflow)
        static = static_graph_document(str(path), "flow", RuntimeError("not imported"))
        assert static is not None
        for node in static["graph"]["nodes"]:
            said = (node.get("meta") or {}).get("diagnostics") or []
            assert [note for note in said if note["code"] in ("action_key", "node_rule")] == []
