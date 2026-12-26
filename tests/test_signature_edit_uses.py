"""An accepted `updateDefinitionParameter` never changes what a use of the
callable does.

The edit accounts for every use of the callable's name in the file, and of
each class that takes its `__init__` or its fields from it: a call it binds
(through aliases, subclasses and `super().__init__` too), or a use it cannot
read (passed as a value, `partial`, an attribute or a subscript of a value
that holds it, `cls(...)`), with which an edit that could change a caller is
refused with that use's line. A rename renames each binding of the old name
in the body, or is refused with the binding's line. An `__init__` is written
into a class only where nothing else makes its instances. Each case runs the
file before and after: an edit written gives the same values, an edit
refused leaves the file as it was.
"""

from __future__ import annotations

import re
import textwrap
from pathlib import Path
from typing import Any

import pytest

from wfpy.sidecar import _handle_request


def _edit(path: Path, entity: str, name: str, text: str) -> Any:
    return _handle_request(
        {
            "file": str(path),
            "op": "wfpy.updateDefinitionParameter",
            "args": {"entityType": entity, "parameterName": name, "parameterText": text},
        }
    )


def _value(text: str, expr: str) -> str:
    space: dict[str, Any] = {"__name__": "probe"}
    try:
        exec(compile(text, "probe.py", "exec"), space)
        return repr(eval(expr, space))
    except Exception as error:  # noqa: BLE001 - the error is the value
        return f"raises {type(error).__name__}"


def _check(
    tmp_path: Path,
    source: str,
    entity: str,
    name: str,
    text: str,
    expr: str,
    refused: tuple[str, int] | None,
) -> Any:
    """Edit `source`; if `refused` is `(code, line)`, the edit is refused so,
    the file untouched; otherwise it is written and `expr` gives the value
    it gave before (the parameter renamed in the expression where the edit
    renames it)."""
    source = textwrap.dedent(source)
    path = tmp_path / "defs.py"
    path.write_text(source, encoding="utf-8")
    reply = _edit(path, entity, name, text)
    after = path.read_text(encoding="utf-8")
    if refused is not None:
        code, line = refused
        assert reply.status == "error", after
        assert (reply.diagnostic or {}).get("code") == code, reply.message
        assert (reply.diagnostic or {}).get("line") == line, reply.message
        assert after == source
    else:
        assert reply.status == "ok", reply.message
        assert _value(after, expr) == _value(source, expr), after
    return reply


# ── S3: each binding of the old name in the body ──────────────────────────

BINDINGS: dict[str, tuple[str, str, tuple[str, int] | None]] = {
    "import-as": (
        """\
        def f(a, b=1):
            import os as a
            return a.__name__
        """,
        "f(9)",
        None,
    ),
    "from-import-as": (
        """\
        def f(a, b=1):
            from os import path as a
            return a.__name__
        """,
        "f(9)",
        None,
    ),
    "plain-import": (
        """\
        def f(json, b=1):
            if b:
                import json
            return json if not b else json.__name__
        """,
        "(f(9), f(9, 0))",
        None,
    ),
    "from-import-plain": (
        """\
        def f(sep, b=1):
            from os import sep
            return sep
        """,
        "f(9)",
        None,
    ),
    "import-a-package-path": (
        """\
        def f(os, b=1):
            import os.path
            return os.path.__name__
        """,
        "f(9)",
        ("parameter_name_taken", 2),
    ),
    "nested-def": (
        """\
        def f(a, b=1):
            def a():
                return 1
            return a.__name__
        """,
        "f(9)",
        ("parameter_name_taken", 2),
    ),
    "nested-class": (
        """\
        def f(a, b=1):
            class a:
                pass
            return a.__name__
        """,
        "f(9)",
        ("parameter_name_taken", 2),
    ),
    "for-with-except-walrus": (
        """\
        import contextlib


        def f(a, b=1):
            seen = [a]
            for a in range(2):
                seen.append(a)
            with contextlib.nullcontext(5) as a:
                seen.append(a)
            try:
                raise KeyError(a)
            except KeyError as a:
                seen.append(repr(a))
            (c := a)
            a = 7
            a += 1
            return seen, a, repr(c)
        """,
        "f(9)",
        None,
    ),
    "comprehension": (
        """\
        def f(a, b=1):
            return [a for a in range(3)], a
        """,
        "f(9)",
        None,
    ),
    "match-captures": (
        """\
        def f(a, b=1):
            match [a, b]:
                case [1, *a]:
                    return a
                case {"k": 1, **a}:
                    return a
                case [x, a]:
                    return x, a
        """,
        "(f(1, 2), f(9, 3))",
        None,
    ),
    "nonlocal": (
        """\
        def f(a, b=1):
            def inner():
                nonlocal a
                a = a + 10
            inner()
            return a
        """,
        "f(1)",
        None,
    ),
    "global": (
        """\
        a = 100


        def f(b=1):
            global a
            return a


        def g(a, b=1):
            def inner():
                global a
                return a
            return a, inner()
        """,
        "g(1)",
        None,
    ),
    "del": (
        """\
        def f(a, b=1):
            c = a
            del a
            return c
        """,
        "f(5)",
        None,
    ),
    "locals": (
        """\
        def f(a, b=1):
            return sorted(locals())
        """,
        "f(5)",
        ("parameter_name_taken", 1),
    ),
}


@pytest.mark.parametrize("form", sorted(BINDINGS))
def test_a_rename_renames_each_binding_of_the_old_name_or_is_refused(
    tmp_path: Path, form: str
) -> None:
    source, expr, refused = BINDINGS[form]
    first = textwrap.dedent(source).split("def ", 1)[1].split("(", 1)
    entity = first[0] if form != "global" else "g"
    old = first[1].split(",")[0].split(")")[0] if form != "global" else "a"
    _check(tmp_path, source, entity, old, "z", expr, refused)


# ── S4: a subclass's calls and its `super().__init__` ─────────────────────

BASE = """\
class Base:
    def __init__(self, a, b=1):
        self.got = (a, b)


class Sub(Base):
    pass


class Sub2(Base):
    def __init__(self, a):
        super().__init__(a, b=5)


class Sub3(Base):
    def __init__(self, a):
        Base.__init__(self, a, b=6)


def uses():
    return Sub(1, b=2).got, Sub2(1).got, Sub3(1).got
"""


@pytest.mark.parametrize(
    "name, text, refused",
    [
        ("b", "c=1", ("call_binding_changed", 12)),
        ("x", "x", ("call_binding_changed", 12)),
        ("x", "x=0", None),
        ("b", "b: int = 1", None),
    ],
    ids=["rename", "required", "with-a-default", "a-type"],
)
def test_the_calls_of_a_subclass_that_takes_the_init_are_read(
    tmp_path: Path, name: str, text: str, refused: tuple[str, int] | None
) -> None:
    _check(tmp_path, BASE, "Base", name, text, "uses()", refused)


def test_a_subclass_s_call_and_its_base_s_init_called_by_name_are_read(
    tmp_path: Path,
) -> None:
    # The first refused is the first in the file: without the two `__init__`
    # of Sub2 and Sub3, Sub's own call; without Sub2's, `Base.__init__(self, ...)`.
    only_sub = BASE.replace("        super().__init__(a, b=5)\n", "        pass\n").replace(
        "        Base.__init__(self, a, b=6)\n", "        pass\n"
    )
    _check(tmp_path, only_sub, "Base", "b", "c=1", "uses()", ("call_binding_changed", 21))
    by_name = BASE.replace("        super().__init__(a, b=5)\n", "        pass\n")
    _check(tmp_path, by_name, "Base", "b", "c=1", "uses()", ("call_binding_changed", 17))


# ── S5: a task's field and its subclasses' nodes ──────────────────────────

TASK = """\
from wfpy import Port, action, connect, task, workflow


@task
class T:
    a: int

    class Ports:
        In = Port[str](direction="in")
        Out = Port[str](direction="out")

    @action(consumes={"In": 1}, produces={"Out": 1})
    def go(self, x):
        return f"{self.a}"


@task
class T2(T):
    pass


@workflow(inputs={"data": str}, outputs={"Out": str})
def flow():
    t = T2(a=1)
    connect("data", t.In)
    connect(t.Out, "Out")
"""


def test_a_task_field_renamed_that_a_subclass_s_node_gives_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "defs.py"
    path.write_text(TASK, encoding="utf-8")
    reply = _edit(path, "T", "a", "n: int")
    assert reply.status == "error"
    assert (reply.diagnostic or {})["code"] == "call_binding_changed"
    assert (reply.diagnostic or {})["line"] == 24
    assert path.read_text(encoding="utf-8") == TASK


def test_a_task_field_renamed_where_the_task_is_kept_in_a_list_is_refused(
    tmp_path: Path,
) -> None:
    text = TASK.replace("@workflow(", "KINDS = [T]\n\n\n@workflow(").replace(
        "t = T2(a=1)", "t = KINDS[0](a=1)"
    )
    path = tmp_path / "defs.py"
    path.write_text(text, encoding="utf-8")
    reply = _edit(path, "T", "a", "n: int")
    assert reply.status == "error"
    assert (reply.diagnostic or {})["code"] == "call_unread"
    assert (reply.diagnostic or {})["line"] == 22
    assert path.read_text(encoding="utf-8") == text


# ── S6: uses the edit cannot read ─────────────────────────────────────────

UNREAD: dict[str, tuple[str, str, int]] = {
    "partial": (
        """\
        import functools


        def f(a, b=1):
            return a, b


        g = functools.partial(f, b=2)
        """,
        "g(1)",
        8,
    ),
    "attribute": (
        """\
        import types


        def f(a, b=1):
            return a, b


        ns = types.SimpleNamespace(f=f)
        """,
        "ns.f(1, b=2)",
        8,
    ),
    "subscript": (
        """\
        def f(a, b=1):
            return a, b


        fs = [f]
        """,
        "fs[0](1, b=2)",
        5,
    ),
    "passed-to-a-function": (
        """\
        def f(a, b=1):
            return a, b


        def apply(fn):
            return fn(1, b=2)


        x = apply(f)
        """,
        "x",
        9,
    ),
}


@pytest.mark.parametrize("use", sorted(UNREAD))
@pytest.mark.parametrize(
    "name, text, written",
    [
        ("b", "c=1", False),
        ("x", "x", False),
        ("x", "x=0", False),  # positional: an argument could land on it
        ("k", "k=0", True),  # after the `*` the test writes: keyword-only
        ("b", "b=3", True),
        ("a", "a: int", True),
    ],
    ids=["rename", "required", "positional-default", "kw-with-default", "a-default", "a-type"],
)
def test_a_use_the_edit_cannot_read_refuses_an_edit_that_could_change_a_caller(
    tmp_path: Path, use: str, name: str, text: str, written: bool
) -> None:
    source, expr, line = UNREAD[use]
    if name == "k":
        # A parameter after `*`: keyword-only, which no positional argument reaches.
        source = source.replace("def f(a, b=1):", "def f(a, b=1, *, c=2):")
    refused = None if written else ("call_unread", line)
    _check(tmp_path, source, "f", name, text, expr, refused)


def test_cls_in_a_classmethod_is_a_use_the_edit_cannot_read(tmp_path: Path) -> None:
    source = """\
    class C:
        def __init__(self, a, b=1):
            self.got = (a, b)

        @classmethod
        def make(cls):
            return cls(1, b=2)
    """
    _check(tmp_path, source, "C", "b", "c=1", "C.make().got", ("call_unread", 7))
    _check(tmp_path, source, "C", "b", "b=4", "C.make().got", None)


def test_a_chain_of_names_bound_to_the_callable_is_followed(tmp_path: Path) -> None:
    source = """\
    def f(a, b=1):
        return a, b


    h = g = f


    def use():
        k = h
        return k(1, b=2)
    """
    _check(tmp_path, source, "f", "b", "c=1", "use()", ("call_binding_changed", 10))


def test_a_name_another_scope_binds_otherwise_is_no_use(tmp_path: Path) -> None:
    source = """\
    def f(a, b=1):
        return a, b


    def apply(f):
        return f(1, b=2)
    """
    _check(tmp_path, source, "f", "b", "c=1", "apply(lambda a, b: (a, b))", None)


def test_a_read_of_an_attribute_or_an_isinstance_calls_nothing(tmp_path: Path) -> None:
    source = """\
    class C:
        def __init__(self, a, b=1):
            self.got = (a, b)


    name = C.__name__
    known = isinstance(C(1), C)
    hint: C | None = None
    """
    _check(tmp_path, source, "C", "b", "c=1", "(name, known)", None)


# ── S7, S8: a class with no `__init__` of its own ─────────────────────────

ELSEWHERE: dict[str, tuple[str, str]] = {
    "new": (
        """\
        class C:
            def __new__(cls, a):
                self = super().__new__(cls)
                self.a = a
                return self


        x = C(1)
        """,
        "__new__",
    ),
    "metaclass": (
        """\
        class Meta(type):
            def __call__(cls, *args):
                return super().__call__()


        class C(metaclass=Meta):
            pass


        x = C(1)
        """,
        "metaclass Meta",
    ),
    "namedtuple": (
        """\
        from typing import NamedTuple


        class C(NamedTuple):
            a: int


        x = C(1)
        """,
        "is a NamedTuple",
    ),
    "dataclass": (
        """\
        from dataclasses import dataclass


        @dataclass
        class C:
            a: int = 1


        x = C(1)
        """,
        "decorator @dataclass",
    ),
    "attrs": (
        """\
        import attr


        @attr.s
        class C:
            a = attr.ib(default=1)


        x = C(1)
        """,
        "decorator @attr.s",
    ),
    "a-workflow-class": (
        """\
        from wfpy import Port, workflow


        @workflow
        class W:
            class Ports:
                data = Port[str](direction="in")
        """,
        "a workflow written as a class",
    ),
}


@pytest.mark.parametrize("form", sorted(ELSEWHERE))
def test_an_init_made_elsewhere_is_refused_and_said(tmp_path: Path, form: str) -> None:
    source, said = ELSEWHERE[form]
    source = textwrap.dedent(source)
    path = tmp_path / "defs.py"
    path.write_text(source, encoding="utf-8")
    entity = "W" if form == "a-workflow-class" else "C"
    reply = _edit(path, entity, "x", "x=0")
    assert reply.status == "error"
    assert (reply.diagnostic or {})["code"] == "init_made_elsewhere"
    assert said in (reply.message or "")
    assert "workflow(outputs" not in (reply.message or "")
    assert path.read_text(encoding="utf-8") == source


def test_a_class_given_its_first_init_names_the_call_s_own_line(tmp_path: Path) -> None:
    source = """\
    class C:
        pass


    x = C()
    """
    reply = _check(tmp_path, source, "C", "x", "x: int", "x", ("call_binding_changed", 5))
    assert "line 5" in (reply.message or "")
    _check(tmp_path, source, "C", "x", "x: int = 0", "x.__class__.__name__", None)


# ── S9: the codes the docstring and the document promise ──────────────────


def test_a_call_that_spreads_too_many_arguments_is_call_unread(tmp_path: Path) -> None:
    params = ", ".join(f"p{i}=0" for i in range(10))
    source = f"""\
    def f({params}, **kw):
        return 1


    def uses(a, b, c, d):
        return f(*a, *b, *c, **d)
    """
    reply = _check(tmp_path, source, "f", "x", "x=0", "1", ("call_unread", 6))
    assert "spreads too many arguments" in (reply.message or "")


def test_each_code_the_document_lists_is_one_the_edit_gives() -> None:
    root = Path(__file__).resolve().parents[1]
    doc = (root / "docs" / "sidecar.md").read_text(encoding="utf-8")
    said = doc[doc.index("`updateDefinitionParameter` edits a signature") :]
    said = said[said.index("with one of these codes:") : said.index("Calls in other files")]
    codes = set(re.findall(r"`([a-z]+(?:_[a-z]+)+)`", said))
    assert {"call_unread", "init_made_elsewhere", "call_binding_changed"} <= codes
    source = "".join(
        (root / "src" / "wfpy" / name).read_text(encoding="utf-8")
        for name in ("rewrite.py", "_signature_edit.py")
    )
    given = set(re.findall(r'"code": "([a-z_]+)"', source))
    assert codes - given == set()
