"""`updateDefinitionParameter` edits a signature as Python reads one.

Every kind of parameter (positional-only, positional-or-keyword, ``*args``
or a bare ``*``, keyword-only, ``**kwargs``) is changed where it is; a new
one goes where no call of the file binds otherwise; anything else is
refused with a code, never written. The matrix applies each edit to each
signature and holds the result to Python itself: it compiles, and each call
the file writes binds every argument to the same parameter as before
(`inspect.signature(...).bind`, the parameter renamed by the edit), and its
body returns what it returned.
"""

from __future__ import annotations

import ast
import inspect
from pathlib import Path
from typing import Any

import pytest

from wfpy.sidecar import _handle_request

# name → (the parameters as written, the calls the file writes)
SIGNATURES: dict[str, tuple[str, list[str]]] = {
    "plain": ("a, b=1", ["f(10)", "f(10, 11)", "f(a=10, b=11)", "f(*[10, 11])", 'f(**{"a": 10})']),
    "posonly": ("a, /, b, c=2", ["f(10, 11)", "f(10, b=11, c=12)", "f(10, *[11, 12])"]),
    "star": (
        "a, *rest, k=3, **extra",
        ["f(10, 11, 12, z=13)", "f(10, k=14)", "f(*[10, 11])", 'f(10, **{"z": 15})'],
    ),
    "bare-star": ("*, k, items=None", ["f(k=10)", "f(k=10, items=11)", 'f(**{"k": 10})']),
    "default-then-kwonly": ("a=0, *, k", ["f(k=10)", "f(10, k=11)"]),
    "kwargs": ("a, b, **extra", ["f(10, 11)", "f(10, 11, z=12)", "f(a=10, b=11, c=12)"]),
    "empty": ("", ["f()"]),
    "no-calls": ("a, b=1", []),
    "multiline": ("\n    a: int,\n    b: str = 'x',\n", ["f(10)", "f(10, 'y')"]),
}

TEMPLATE = """\
def f({params}):
    return [{reads}]


def uses():
{calls}
"""

CLASS_TEMPLATE = """\
class C:
    def __init__(self, {params}):
        self.seen = [{reads}]


def uses():
{calls}
"""


def _parameter_names(params: str) -> list[tuple[str, str, str | None]]:
    """(name, kind, its default's text) of each parameter `params` writes."""
    fn = ast.parse(f"def f({params}): pass").body[0]
    assert isinstance(fn, ast.FunctionDef)
    a = fn.args
    found: list[tuple[str, str, bool]] = []
    positional = [*a.posonlyargs, *a.args]
    defaults = [None] * (len(positional) - len(a.defaults)) + list(a.defaults)
    for arg, default in zip(positional, defaults):
        kind = "posonly" if arg in a.posonlyargs else "named"
        found.append((arg.arg, kind, None if default is None else ast.unparse(default)))
    if a.vararg is not None:
        found.append((a.vararg.arg, "star", None))
    for arg, kw_default in zip(a.kwonlyargs, a.kw_defaults):
        found.append((arg.arg, "kwonly", None if kw_default is None else ast.unparse(kw_default)))
    if a.kwarg is not None:
        found.append((a.kwarg.arg, "dstar", None))
    return found


def _edits(params: str) -> list[tuple[str, str, str]]:
    """(id, parameterName, parameterText) of every edit tried on `params`."""
    found = [("add-default", "x", "x: int = 0"), ("add-required", "y", "y: int")]
    names = _parameter_names(params)
    for name, kind, default in names:
        has_default = default is not None
        if kind in ("star", "dstar"):
            found.append((f"{name}-typed", name, f"{name}: int"))
            found.append((f"{name}-default", name, f"{name}: int = 0"))
            found.append((f"{name}-renamed", name, f"{name}2"))
            continue
        # The type changed, the default kept: each call gives the body what it gave.
        found.append(
            (f"{name}-typed", name, f"{name}: int = {default}" if has_default else f"{name}: int")
        )
        found.append((f"{name}-default-toggled", name, f"{name}" if has_default else f"{name}=7"))
        found.append((f"{name}-renamed", name, f"{name}2" + (f"={default}" if has_default else "")))
    if len(names) >= 2:
        first, second = names[0][0], names[1][0]
        found.append(("renamed-onto-another", first, second))
    return found


CASES = [
    (form, sig, edit)
    for form in ("function", "class")
    for sig in SIGNATURES
    if form == "function" or sig in ("plain", "star", "bare-star")
    for edit in _edits(SIGNATURES[sig][0])
]

# What each edit does: "ok", or the code of its refusal. Read from the rule
# (`_signature_edit`'s docstring), each checked by hand.
EXPECTED: dict[str, str] = {
    # a, b=1 -- called positionally, by keyword, spread
    "plain/add-default": "ok",
    "plain/add-required": "call_binding_changed",
    "plain/a-typed": "ok",
    "plain/a-default-toggled": "ok",
    "plain/a-renamed": "call_binding_changed",  # f(a=10), f(**{"a": 10})
    "plain/b-typed": "ok",
    "plain/b-default-toggled": "call_binding_changed",  # f(10) no longer binds
    "plain/b-renamed": "call_binding_changed",  # f(a=10, b=11)
    "plain/renamed-onto-another": "duplicate_parameter",
    # a, /, b, c=2
    "posonly/add-default": "ok",
    "posonly/add-required": "call_binding_changed",
    "posonly/a-typed": "ok",
    "posonly/a-default-toggled": "parameter_order",
    "posonly/a-renamed": "ok",  # positional-only: no call names it
    "posonly/b-typed": "ok",
    "posonly/b-default-toggled": "ok",
    "posonly/b-renamed": "call_binding_changed",
    "posonly/c-typed": "ok",
    "posonly/c-default-toggled": "call_binding_changed",
    "posonly/c-renamed": "call_binding_changed",
    "posonly/renamed-onto-another": "duplicate_parameter",
    # a, *rest, k=3, **extra
    "star/add-default": "ok",  # keyword-only, after *rest
    "star/add-required": "call_binding_changed",
    "star/a-typed": "ok",
    "star/a-default-toggled": "ok",
    "star/a-renamed": "ok",  # no call names it; **{"z": 15} is read key by key
    "star/rest-typed": "ok",
    "star/rest-default": "variadic_default",
    "star/rest-renamed": "ok",
    "star/k-typed": "ok",
    "star/k-default-toggled": "call_binding_changed",
    "star/k-renamed": "call_binding_changed",
    "star/extra-typed": "ok",
    "star/extra-default": "variadic_default",
    "star/extra-renamed": "ok",
    "star/renamed-onto-another": "duplicate_parameter",
    # *, k, items=None
    "bare-star/add-default": "ok",
    "bare-star/add-required": "call_binding_changed",
    "bare-star/k-typed": "ok",
    "bare-star/k-default-toggled": "ok",
    "bare-star/k-renamed": "call_binding_changed",
    "bare-star/items-typed": "ok",
    "bare-star/items-default-toggled": "call_binding_changed",
    "bare-star/items-renamed": "call_binding_changed",
    "bare-star/renamed-onto-another": "duplicate_parameter",
    # a=0, *, k
    "default-then-kwonly/add-default": "ok",
    "default-then-kwonly/add-required": "call_binding_changed",
    "default-then-kwonly/a-typed": "ok",
    "default-then-kwonly/a-default-toggled": "call_binding_changed",
    "default-then-kwonly/a-renamed": "ok",
    "default-then-kwonly/k-typed": "ok",
    "default-then-kwonly/k-default-toggled": "ok",
    "default-then-kwonly/k-renamed": "call_binding_changed",
    "default-then-kwonly/renamed-onto-another": "duplicate_parameter",
    # a, b, **extra
    "kwargs/add-default": "ok",
    "kwargs/add-required": "call_binding_changed",
    "kwargs/a-typed": "ok",
    "kwargs/a-default-toggled": "parameter_order",
    "kwargs/a-renamed": "call_binding_changed",
    "kwargs/b-typed": "ok",
    "kwargs/b-default-toggled": "ok",
    "kwargs/b-renamed": "call_binding_changed",
    "kwargs/extra-typed": "ok",
    "kwargs/extra-default": "variadic_default",
    "kwargs/extra-renamed": "ok",
    "kwargs/renamed-onto-another": "duplicate_parameter",
    # () -- called once
    "empty/add-default": "ok",
    "empty/add-required": "call_binding_changed",
    # a, b=1 -- no call in the file
    "no-calls/add-default": "ok",
    "no-calls/add-required": "ok",  # keyword-only, after a bare *
    "no-calls/a-typed": "ok",
    "no-calls/a-default-toggled": "ok",
    "no-calls/a-renamed": "ok",
    "no-calls/b-typed": "ok",
    "no-calls/b-default-toggled": "ok",
    "no-calls/b-renamed": "ok",
    "no-calls/renamed-onto-another": "duplicate_parameter",
    # a: int, b: str = 'x' over lines
    "multiline/add-default": "ok",
    "multiline/add-required": "call_binding_changed",
    "multiline/a-typed": "ok",
    "multiline/a-default-toggled": "ok",
    "multiline/a-renamed": "ok",
    "multiline/b-typed": "ok",
    "multiline/b-default-toggled": "call_binding_changed",
    "multiline/b-renamed": "ok",
    "multiline/renamed-onto-another": "duplicate_parameter",
}


def _text(form: str, sig: str) -> str:
    params, calls = SIGNATURES[sig]
    reads = ", ".join(name for name, _kind, _default in _parameter_names(params))
    if form == "class":
        calls = [call.replace("f(", "C(", 1) for call in calls]
        template = CLASS_TEMPLATE
    else:
        template = TEMPLATE
    return template.format(
        params=params, reads=reads, calls="".join(f"    {c}\n" for c in calls) or "    pass\n"
    )


def _bindings(text: str, form: str) -> list[tuple[dict[Any, Any], Any] | None]:
    """For each call of `uses`, each argument value → the parameter it
    binds (`(name, index or key)`) and what the body gave; None where the
    call does not bind."""
    namespace: dict[str, Any] = {}
    exec(compile(text, "<edited>", "exec"), namespace)
    target = namespace["C"] if form == "class" else namespace["f"]
    signature = inspect.signature(target)
    uses = next(
        n for n in ast.parse(text).body if isinstance(n, ast.FunctionDef) and n.name == "uses"
    )
    found: list[tuple[dict[Any, Any], Any] | None] = []
    for statement in uses.body:
        if not isinstance(statement, ast.Expr):
            continue
        call = statement.value
        assert isinstance(call, ast.Call)
        args: list[Any] = []
        for arg in call.args:
            if isinstance(arg, ast.Starred):
                args.extend(ast.literal_eval(arg.value))
            else:
                args.append(ast.literal_eval(arg))
        kwargs: dict[str, Any] = {}
        for keyword in call.keywords:
            if keyword.arg is None:
                kwargs.update(ast.literal_eval(keyword.value))
            else:
                kwargs[keyword.arg] = ast.literal_eval(keyword.value)
        try:
            bound = signature.bind(*args, **kwargs)
        except TypeError:
            found.append(None)
            continue
        where: dict[Any, Any] = {}
        for name, value in bound.arguments.items():
            kind = signature.parameters[name].kind
            if kind is inspect.Parameter.VAR_POSITIONAL:
                where.update({v: (name, i) for i, v in enumerate(value)})
            elif kind is inspect.Parameter.VAR_KEYWORD:
                where.update({v: (name, k) for k, v in value.items()})
            else:
                where[value] = (name, None)
        made = target(*args, **kwargs)
        found.append((where, made.seen if form == "class" else made))
    return found


@pytest.mark.parametrize(
    ("form", "sig", "edit"), CASES, ids=[f"{f}-{s}-{e[0]}" for f, s, e in CASES]
)
def test_an_edit_of_a_signature_keeps_every_call_or_is_refused(
    tmp_path: Path, form: str, sig: str, edit: tuple[str, str, str]
) -> None:
    edit_id, name, text = edit
    before = _text(form, sig)
    path = tmp_path / "defs.py"
    path.write_text(before, encoding="utf-8")
    entity = "C" if form == "class" else "f"
    reply = _handle_request(
        {
            "file": str(path),
            "op": "wfpy.updateDefinitionParameter",
            "args": {"entityType": entity, "parameterName": name, "parameterText": text},
        }
    )
    after = path.read_text(encoding="utf-8")
    expected = EXPECTED[f"{sig}/{edit_id}"]
    if reply.status != "ok":
        assert (reply.diagnostic or {}).get("code") == expected, reply.message
        assert after == before
        assert reply.message and "internal" not in reply.message
        return
    assert expected == "ok", after
    compile(after, str(path), "exec")
    new_name = text.split(":")[0].split("=")[0].strip()
    renamed = {name: new_name} if new_name != name and name in after_names(before) else {}
    for old, new in zip(_bindings(before, form), _bindings(after, form)):
        if old is None:
            continue
        assert new is not None, after
        old_where, old_made = old
        new_where, new_made = new
        assert {v: (renamed.get(p, p), s) for v, (p, s) in old_where.items()} == new_where
        assert old_made == new_made


def after_names(text: str) -> set[str]:
    return {
        a.arg
        for node in ast.walk(ast.parse(text))
        if isinstance(node, ast.FunctionDef) and node.name in ("f", "__init__")
        for a in [
            *node.args.posonlyargs,
            *node.args.args,
            *node.args.kwonlyargs,
            *([node.args.vararg] if node.args.vararg else []),
            *([node.args.kwarg] if node.args.kwarg else []),
        ]
    }


def test_every_case_has_its_expected_answer() -> None:
    assert {f"{s}/{e[0]}" for _f, s, e in CASES} == set(EXPECTED)


# ── Where a new parameter goes, said ──────────────────────────────────


@pytest.mark.parametrize(
    ("params", "text", "written"),
    [
        ("a, b=1", "x: int = 0", "def f(a, b=1, x: int = 0):"),
        ("a, b", "y: int", "def f(a, b, y: int):"),
        ("a, b=1", "y: int", "def f(a, b=1, *, y: int):"),
        ("a, *rest, k=3, **extra", "x: int = 0", "def f(a, *rest, k=3, x: int = 0, **extra):"),
        ("a, *rest, **extra", "y: int", "def f(a, *rest, y: int, **extra):"),
        ("*, k, items=None", "x: int = 0", "def f(*, k, items=None, x: int = 0):"),
        ("a, /, b=1", "x: int = 0", "def f(a, /, b=1, x: int = 0):"),
        ("a, /", "y: int", "def f(a, /, y: int):"),
        ("a=1, /", "y: int", "def f(a=1, /, *, y: int):"),
    ],
)
def test_a_new_parameter_goes_where_no_call_binds_otherwise(
    tmp_path: Path, params: str, text: str, written: str
) -> None:
    path = tmp_path / "defs.py"
    path.write_text(f"def f({params}):\n    return None\n", encoding="utf-8")
    name = text.split(":")[0]
    reply = _handle_request(
        {
            "file": str(path),
            "op": "wfpy.updateDefinitionParameter",
            "args": {"entityType": "f", "parameterName": name, "parameterText": text},
        }
    )
    assert reply.status == "ok", reply.message
    assert path.read_text(encoding="utf-8").splitlines()[0] == written


# ── The four the review found, on a workflow of wfpy ──────────────────

WORKFLOWS = """\
from wfpy import Port, action, connect, guard, task, workflow


@task
class Emit:
    _done: bool = False
    k: int
    tag: str

    class Ports:
        Out = Port[str](direction="out")

    @action(consumes={}, produces={"Out": 1})
    @guard(lambda self: not self._done)
    def go(self):
        self._done = True
        return f"{self.tag}:{self.k}"


@workflow(outputs={"Out": str})
def child(k: int = 1, *rest, tag="d", **extra):
    e = Emit(k=k + len(rest) * 100 + len(extra) * 1000, tag=tag)
    connect(e.Out, "Out")


@workflow(outputs={"Out": str})
def kwonly(*, k: int, items=[1, 2]):
    e = Emit(k=len(items) + k, tag="kw")
    connect(e.Out, "Out")


@workflow(outputs={"A": str, "C": str, "F": str})
def parent():
    a = child(5)
    c = child(1, 2, 3, z=9)
    f = kwonly(k=4)
    connect(a.Out, "A")
    connect(c.Out, "C")
    connect(f.Out, "F")
"""


@pytest.mark.parametrize(
    ("entity", "name", "text", "code", "line"),
    [
        # Was written as `def child(k: int = 1, tag: str = 'q', *rest, tag="d",
        # **extra)`: a duplicate argument, a file that no longer imports.
        (
            "child",
            "tag",
            "tag: str = 'q'",
            None,
            "def child(k: int = 1, *rest, tag: str = 'q', **extra):",
        ),
        # Was written before `*rest`: `child(1, 2, 3, z=9)` gave 2 to `x`.
        (
            "child",
            "x",
            "x: int = 0",
            None,
            'def child(k: int = 1, *rest, tag="d", x: int = 0, **extra):',
        ),
        # Was `internal_error`, "Cannot have param without defaults ...".
        ("child", "y", "y: int", "call_binding_changed", None),
        # Was put before the bare `*`, where a call could give it by position.
        ("kwonly", "z", "z: int = 1", None, "def kwonly(*, k: int, items=[1, 2], z: int = 1):"),
        ("kwonly", "w", "w: int", "call_binding_changed", None),
    ],
    ids=[
        "keyword-only-changed",
        "added-after-star",
        "required-refused",
        "kwonly-added",
        "kwonly-required",
    ],
)
def test_the_four_the_review_found(
    tmp_path: Path, entity: str, name: str, text: str, code: str | None, line: str | None
) -> None:
    path = tmp_path / "flow.py"
    path.write_text(WORKFLOWS, encoding="utf-8")
    reply = _handle_request(
        {
            "file": str(path),
            "op": "wfpy.updateDefinitionParameter",
            "args": {"entityType": entity, "parameterName": name, "parameterText": text},
        }
    )
    if code is not None:
        assert reply.status == "error"
        assert (reply.diagnostic or {})["code"] == code
        assert f"Give '{name}' a default." in (reply.message or "")
        assert path.read_text(encoding="utf-8") == WORKFLOWS
        return
    assert reply.status == "ok", reply.message
    written = path.read_text(encoding="utf-8")
    assert line in written.splitlines()
    from wfpy import run
    from wfpy.cli import _find_workflows, _load_module

    module = _load_module(str(path))
    assert run(_find_workflows(module)["parent"], out_dir=tmp_path / "out", run_id="r") == {
        "A": ["q:5" if name == "tag" else "d:5"],
        "C": ["q:1201" if name == "tag" else "d:1201"],
        "F": ["kw:6"],
    }


def test_a_rename_renames_the_body_s_uses_and_refuses_a_name_it_uses(tmp_path: Path) -> None:
    path = tmp_path / "defs.py"
    path.write_text(
        "def f(a, b=1):\n"
        "    total = [a for _ in range(2)]\n"
        "    def inner():\n"
        "        return a + b\n"
        "    return total, inner(), g(a=a)\n",
        encoding="utf-8",
    )

    def edit(text: str) -> Any:
        return _handle_request(
            {
                "file": str(path),
                "op": "wfpy.updateDefinitionParameter",
                "args": {"entityType": "f", "parameterName": "a", "parameterText": text},
            }
        )

    refused = edit("total")
    assert refused.status == "error"
    assert (refused.diagnostic or {})["code"] == "parameter_name_taken"
    assert (refused.diagnostic or {})["line"] == 2
    assert edit("n").status == "ok"
    assert path.read_text(encoding="utf-8") == (
        "def f(n, b=1):\n"
        "    total = [n for _ in range(2)]\n"
        "    def inner():\n"
        "        return n + b\n"
        "    return total, inner(), g(a=n)\n"
    )


def test_a_class_whose_init_is_made_elsewhere_is_refused(tmp_path: Path) -> None:
    text = (
        "from dataclasses import dataclass\n\n\n"
        "@dataclass\nclass Cfg:\n    a: int = 1\n\n\n"
        "class Sub(Cfg):\n    pass\n"
    )
    path = tmp_path / "defs.py"
    path.write_text(text, encoding="utf-8")
    for entity, said in (
        ("Cfg", "Cfg is made by its decorator @dataclass, which writes its __init__"),
        ("Sub", "it takes Cfg's, which an __init__ written here would hide. Edit Cfg's"),
    ):
        reply = _handle_request(
            {
                "file": str(path),
                "op": "wfpy.updateDefinitionParameter",
                "args": {"entityType": entity, "parameterName": "b", "parameterText": "b: int = 2"},
            }
        )
        assert reply.status == "error"
        assert (reply.diagnostic or {})["code"] == "init_made_elsewhere"
        assert said in (reply.message or "")
        assert path.read_text(encoding="utf-8") == text


# ── A task's fields: made by keyword, in no order ─────────────────────

TASK = """\
from wfpy import Port, action, connect, guard, task, workflow


@task
class T:
    a: int
    s: int = 3
    b: str

    class Ports:
        Out = Port[str](direction="out")

    @action(consumes={}, produces={"Out": 1})
    @guard(lambda self: True)
    def go(self):
        return f"{self.a}{self.b}"


@workflow(outputs={"Out": str})
def flow():
    t = T(a=1, b="x")
    connect(t.Out, "Out")
"""


def test_a_task_field_renamed_that_a_node_gives_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "flow.py"
    path.write_text(TASK, encoding="utf-8")
    reply = _handle_request(
        {
            "file": str(path),
            "op": "wfpy.updateDefinitionParameter",
            "args": {"entityType": "T", "parameterName": "a", "parameterText": "n: int"},
        }
    )
    assert reply.status == "error"
    assert (reply.diagnostic or {})["code"] == "call_binding_changed"
    assert (reply.diagnostic or {})["line"] == 21
    assert path.read_text(encoding="utf-8") == TASK


def test_a_task_field_renamed_renames_its_reads_and_refuses_a_name_taken(tmp_path: Path) -> None:
    path = tmp_path / "flow.py"
    path.write_text(TASK.replace('T(a=1, b="x")', "T(1)"), encoding="utf-8")
    for name, code in (("s", "duplicate_parameter"),):
        reply = _handle_request(
            {
                "file": str(path),
                "op": "wfpy.updateDefinitionParameter",
                "args": {"entityType": "T", "parameterName": "a", "parameterText": f"{name}: int"},
            }
        )
        assert (reply.diagnostic or {}).get("code") == code
    reply = _handle_request(
        {
            "file": str(path),
            "op": "wfpy.updateDefinitionParameter",
            "args": {"entityType": "T", "parameterName": "a", "parameterText": "n: int"},
        }
    )
    assert reply.status == "ok", reply.message
    assert 'return f"{self.n}{self.b}"' in path.read_text(encoding="utf-8")


def test_a_task_field_added_is_said_for_each_node_that_does_not_give_it(tmp_path: Path) -> None:
    """A task's parameter has no default (one with a default is state), and
    its order does not matter: a node gives each by its name. A new one is
    written, and the reply names each node of the file that must give it."""
    path = tmp_path / "flow.py"
    path.write_text(TASK, encoding="utf-8")
    reply = _handle_request(
        {
            "file": str(path),
            "op": "wfpy.updateDefinitionParameter",
            "args": {"entityType": "T", "parameterName": "c", "parameterText": "c: int"},
        }
    )
    assert reply.status == "ok", reply.message
    [warning] = (reply.diagnostic or {})["warnings"]
    assert warning["code"] == "parameter_not_given"
    assert warning["line"] == 21
    assert warning["message"] == (
        "T(a=1, b=\"x\") at line 21 does not give 'c', a parameter of T now: "
        "the node is not made until it does."
    )


@pytest.mark.parametrize(
    ("params", "call", "name", "text", "code"),
    [
        # A key of `kw` may be "x", which went to **extra: it would go to x.
        ("a, *rest, k=3, **extra", "f(1, **kw)", "x", "x: int = 0", "call_binding_changed"),
        # A key of `kw` may be "k".
        ("a, *rest, k=3, **extra", "f(1, **kw)", "k", "k2=3", "call_binding_changed"),
        # Without **extra a key "x" did not bind before: nothing to keep.
        ("a, b=1", "f(1, **kw)", "x", "x: int = 0", None),
        # Whatever length `xs` has, what bound binds alike.
        ("a, b=1", "f(*xs)", "x", "x: int = 0", None),
        # With *rest, an element of `xs` past `a` went to rest.
        ("a, *rest", "f(*xs)", "x", "x: int = 0", None),
        # A positional parameter renamed: `xs` gives it by position still.
        ("a, b=1", "f(*xs)", "a", "a2", None),
    ],
)
def test_a_spread_is_read_for_every_length_and_key_it_could_have(
    tmp_path: Path, params: str, call: str, name: str, text: str, code: str | None
) -> None:
    path = tmp_path / "defs.py"
    before = f"def f({params}):\n    return None\n\n\ndef uses(xs, kw):\n    {call}\n"
    path.write_text(before, encoding="utf-8")
    reply = _handle_request(
        {
            "file": str(path),
            "op": "wfpy.updateDefinitionParameter",
            "args": {"entityType": "f", "parameterName": name, "parameterText": text},
        }
    )
    if code is None:
        assert reply.status == "ok", reply.message
        compile(path.read_text(encoding="utf-8"), str(path), "exec")
        return
    assert (reply.diagnostic or {}).get("code") == code
    assert "**kw with the key" in (reply.message or "")
    assert path.read_text(encoding="utf-8") == before
