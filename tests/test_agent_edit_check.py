"""The rewrite's check of an edit of an ``@agent`` class, against an import.

An edit through the sidecar (`RewriteEngine`, `_checks_agents`) is checked
as wfpy's decorator checks the class when the file is imported
(`_agent_source.check_agent_class`): an edit that turns a class the
decorator took into one it refuses is refused with the decorator's own
message (``invalid_agent``); an edit the check cannot read is written with a
warning that says why (``unchecked_agent``). These tests hold the check to
the decorator in both directions, on a table of class forms and edits: an
edit the rewrite takes with no warning imports, and an edit it refuses, once
written anyway (the check turned off), raises on import exactly what the
refusal said.
"""

from __future__ import annotations

import ast
import importlib.util
import itertools
import linecache
import sys
from pathlib import Path
from typing import Any

import pytest

from wfpy import File
from wfpy.sidecar import _handle_request

_IMAGE_PORTS = """    class Ports:
        Subject = Port[str](direction="in")
        Image = Port[File](direction="out", ext=".png")
"""

#: A file for each form of a class: the class edited is ``Gen``.
FORMS: dict[str, str] = {
    "plain": f"""from wfpy import File, Port, agent


@agent(prompt="{{in.Subject}}, ink", transport="local", model="fake", options={{"steps": 2}})
class Gen:
{_IMAGE_PORTS}""",
    "spaced-prompt": f"""from wfpy import File, Port, agent


@agent(prompt="  ", transport="local", model="fake")
class Gen:
{_IMAGE_PORTS}""",
    "no-text-input": """from wfpy import File, Port, agent


@agent(prompt="a harbour", transport="local", model="fake")
class Gen:
    class Ports:
        Image = Port[File](direction="out", ext=".png")
""",
    "video": """from wfpy import File, Port, agent


@agent(prompt="{in.Subject}", transport="local", model="fake", options={"frames": 4})
class Gen:
    class Ports:
        Subject = Port[str](direction="in")
        Clip = Port[File](direction="out", ext=".gif")
""",
    "reference": """from wfpy import File, Port, agent


@agent(
    prompt="{in.Subject}",
    transport="local",
    model="fake",
    options={"roles": {"Ref": "reference"}, "strength": 0.4},
)
class Gen:
    class Ports:
        Subject = Port[str](direction="in")
        Ref = Port[File](direction="in", ext=".png")
        Image = Port[File](direction="out", ext=".png")
""",
    "parameter": """from wfpy import File, Port, agent


@agent(prompt="{in.Subject}, {param.style}", transport="local", model="fake")
class Gen:
    style: str

    class Ports:
        Subject = Port[str](direction="in")
        Image = Port[File](direction="out", ext=".png")
""",
    "own-file-type": """from wfpy import File, Port, agent


class Png(File):
    pass


@agent(prompt="{in.Subject}", transport="local", model="fake")
class Gen:
    class Ports:
        Subject = Port[str](direction="in")
        Ref = Port[Png](direction="in", ext=".png")
        Image = Port[Png](direction="out", ext=".png")
""",
    "file-aliased": """from typing import Optional

from wfpy import File as F, Port, agent

Img = F


@agent(prompt="{in.Subject}", transport="local", model="fake")
class Gen:
    class Ports:
        Subject = Port[str](direction="in")
        Ref = Port[Optional[Img]](direction="in", ext=".png")
        Image = Port[F](direction="out", ext=".png")
""",
    "file-union-and-text": """from wfpy import File, Port, agent


@agent(prompt="{in.Subject}", transport="local", model="fake")
class Gen:
    class Ports:
        Subject = Port[str](direction="in")
        Ref = Port[File | None](direction="in", ext=".png")
        Mask = Port["File"](direction="in", ext=".png")
        Image = Port[File](direction="out", ext=".png")
""",
    "file-from-types": f"""from wfpy import Port, agent
from wfpy.types import File


@agent(prompt="{{in.Subject}}", transport="local", model="fake")
class Gen:
{_IMAGE_PORTS}""",
    "subclass-of-an-alias": """from wfpy import File, Port, agent

Img = File


class Png(Img):
    pass


@agent(prompt="{in.Subject}", transport="local", model="fake")
class Gen:
    class Ports:
        Subject = Port[str](direction="in")
        Ref = Port[Png](direction="in", ext=".png")
        Image = Port[Png](direction="out", ext=".png")
""",
    "file-instance": """from wfpy import File, Port, agent


@agent(prompt="{in.Subject}", transport="local", model="fake")
class Gen:
    class Ports:
        Subject = Port[str](direction="in")
        Ref = Port[File(ext=".png")](direction="in")
        Image = Port[File](direction="out", ext=".png")
""",
    # A star import of another module may bind any name the ports use.
    "star-import": """import wfpy as w
from wfpy import File
from os.path import *


@w.agent(prompt="{in.Subject}", transport="local", model="fake")
class Gen:
    class Ports:
        Subject = w.Port[str](direction="in")
        Image = w.Port[File](direction="out", ext=".png")
""",
    "constants": """from wfpy import File, Port, agent

MODEL = "fake"
EXT = ".png"


@agent(prompt="{in.Subject}", transport="local", model=MODEL)
class Gen:
    class Ports:
        Subject = Port[str](direction="in")
        Image = Port[File](direction="out", ext=EXT)
""",
    "module-alias": f"""import wfpy as w
from wfpy import File, Port


@w.agent(prompt="{{in.Subject}}", transport="local", model="fake")
class Gen:
{_IMAGE_PORTS}""",
    # The second has the first's port names: before Python 3.13 an import
    # reads the order of the second's ports from the first's text
    # (`types.extract_ports`), and fails on a name the first lacks.
    "defined-twice": f"""from wfpy import File, Port, agent


@agent(prompt="{{in.Subject}}", transport="local", model="fake")
class Gen:
{_IMAGE_PORTS}

@agent(prompt="{{in.Subject}}", transport="local", model="fake")
class Gen:
    class Ports:
        Subject = Port[str](direction="in")
        Image = Port[File](direction="out", ext=".gif")
""",
    "under-an-if": f"""import os

from wfpy import File, Port, agent

if os.environ.get("NEVER_SET_IN_THIS_TEST") is None:

    @agent(prompt="{{in.Subject}}", transport="local", model="fake")
    class Gen:
    {_IMAGE_PORTS.replace(chr(10) + "    ", chr(10) + "        ")}""",
    "action": """from wfpy import File, Port, action, agent


@agent(prompt="{in.Subject}", transport="local", model="fake")
class Gen:
    class Ports:
        Subject = Port[str](direction="in")
        Image = Port[File](direction="out", ext=".png")

    @action
    def go(self, Subject: str) -> None:
        pass
""",
    "in-a-function": """from wfpy import File, Port, agent


def make():
    @agent(prompt="{in.Subject}", transport="local", model="fake")
    class Gen:
        class Ports:
            Subject = Port[str](direction="in")
            Image = Port[File](direction="out", ext=".png")

    return Gen
""",
    "base-class": """from wfpy import File, Port, agent


class Base:
    class Ports:
        Subject = Port[str](direction="in")
        Image = Port[File](direction="out", ext=".png")


@agent(prompt="{in.Subject}", transport="local", model="fake")
class Gen(Base):
    pass
""",
    "decorator-below": """from wfpy import File, Port, agent


def keep(cls):
    return cls


@agent(prompt="{in.Subject}", transport="local", model="fake")
@keep
class Gen:
    class Ports:
        Subject = Port[str](direction="in")
        Image = Port[File](direction="out", ext=".png")
""",
    "guard": """from wfpy import File, Port, agent, guard


@agent(prompt="{in.Subject}", transport="local", model="fake")
class Gen:
    class Ports:
        Subject = Port[str](direction="in")
        Image = Port[File](direction="out", ext=".png")

    @guard(lambda self: True)
    def go(self, Subject: str) -> None:
        pass
""",
    "schedule": """from wfpy import File, Port, agent


@agent(prompt="{in.Subject}", transport="local", model="fake")
class Gen:
    class Ports:
        Subject = Port[str](direction="in")
        Image = Port[File](direction="out", ext=".png")

    class Schedule:
        initial = "a"
        transitions = []
""",
    "action-by-name": """from wfpy import File, Port, agent


@agent(prompt="{in.Subject}", transport="local", model="fake")
class Gen:
    class Ports:
        Subject = Port[str](direction="in")
        Image = Port[File](direction="out", ext=".png")

    def action(self, Subject: str) -> None:
        pass
""",
    "computed": """from wfpy import File, Port, agent


def pick() -> str:
    return "fake"


@agent(prompt="{in.Subject}", transport="local", model=pick())
class Gen:
    class Ports:
        Subject = Port[str](direction="in")
        Image = Port[File](direction="out", ext=".png")
""",
    "metaclass": f"""from wfpy import File, Port, agent


class Meta(type):
    pass


@agent(prompt="{{in.Subject}}, ink", transport="local", model="fake", options={{"steps": 2}})
class Gen(metaclass=Meta):
{_IMAGE_PORTS}""",
    "init-subclass-base": f"""from wfpy import File, Port, agent


class Base:
    def __init_subclass__(cls, **kw):
        super().__init_subclass__(**kw)


@agent(prompt="{{in.Subject}}, ink", transport="local", model="fake", options={{"steps": 2}})
class Gen(Base):
{_IMAGE_PORTS}""",
    "agent-base": f"""from wfpy import File, Port, agent


@agent(prompt="{{in.Subject}}, ink", transport="local", model="fake", options={{"steps": 2}})
class Base:
{_IMAGE_PORTS}

@agent(prompt="{{in.Subject}}, ink", transport="local", model="fake", options={{"steps": 2}})
class Gen(Base):
{_IMAGE_PORTS}""",
    # A base changed between its statement and the class's.
    "base-used-between": """from wfpy import File, Port, agent


class Base:
    class Ports:
        Subject = Port[str](direction="in")
        Image = Port[File](direction="out", ext=".png")


Base.Ports.Extra = Port[str](direction="in")


@agent(prompt="{in.Subject}", transport="local", model="fake")
class Gen(Base):
    pass
""",
    # A subclass with an @agent of its own, which names ports of Gen's: an
    # edit of Gen is checked for it too, as its import is.
    "heir-roles": """from wfpy import File, Port, agent


@agent(prompt="{in.Subject}", transport="local", model="fake")
class Gen:
    class Ports:
        Subject = Port[str](direction="in")
        Ref = Port[File](direction="in", ext=".png")
        Image = Port[File](direction="out", ext=".png")


@agent(
    prompt="{in.Subject}, again",
    transport="local",
    model="fake",
    options={"roles": {"Ref": "reference"}, "strength": 0.4},
)
class Gen2(Gen):
    pass
""",
    "heir-ports-base": """from wfpy import File, Port, agent


@agent(prompt="{in.Subject}", transport="local", model="fake")
class Gen:
    class Ports:
        Subject = Port[str](direction="in")
        Ref = Port[File](direction="in", ext=".png")
        Image = Port[File](direction="out", ext=".png")


@agent(
    prompt="{in.Subject} with {in.Extra}",
    transport="local",
    model="fake",
    options={"roles": {"Ref": "reference"}, "strength": 0.4},
)
class Gen2(Gen):
    class Ports(Gen.Ports):
        Extra = Port[str](direction="in")
""",
    "heir-of-a-plain-heir": """from wfpy import File, Port, agent


@agent(prompt="{in.Subject}", transport="local", model="fake")
class Gen:
    class Ports:
        Subject = Port[str](direction="in")
        Ref = Port[File](direction="in", ext=".png")
        Image = Port[File](direction="out", ext=".png")


class Mid(Gen):
    pass


@agent(
    prompt="{in.Subject}",
    transport="local",
    model="fake",
    options={"roles": {"Ref": "reference"}, "strength": 0.4},
)
class Gen3(Mid):
    pass
""",
    "plain-heir": """from wfpy import File, Port, agent


@agent(
    prompt="{in.Subject}",
    transport="local",
    model="fake",
    options={"roles": {"Ref": "reference"}, "strength": 0.4},
)
class Gen:
    class Ports:
        Subject = Port[str](direction="in")
        Ref = Port[File](direction="in", ext=".png")
        Image = Port[File](direction="out", ext=".png")


class Gen2(Gen):
    pass
""",
    "dataclass-below": f"""from dataclasses import dataclass

from wfpy import File, Port, agent


@agent(prompt="{{in.Subject}}, ink", transport="local", model="fake", options={{"steps": 2}})
@dataclass
class Gen:
{_IMAGE_PORTS}""",
    "parameter-with-default": f"""from wfpy import File, Port, agent


@agent(prompt="{{in.Subject}}, {{param.style}}", transport="local", model="fake")
class Gen:
    style: str = "ink"

{_IMAGE_PORTS}""",
    "parameter-annotated": f"""from __future__ import annotations

from wfpy import File, Port, agent


@agent(prompt="{{in.Subject}}, ink", transport="local", model="fake", options={{"steps": 2}})
class Gen:
    style: str
    count: int = 1

{_IMAGE_PORTS}""",
    "port-named-from": """from wfpy import File, Port, agent


@agent(prompt="{in.from}, ink", transport="local", model="fake")
class Gen:
    class Ports:
        Subject = Port[str](direction="in", name="from")
        Image = Port[File](direction="out", ext=".png")
""",
    "port-named-steps": """from wfpy import File, Port, agent


@agent(prompt="{in.steps}, ink", transport="local", model="fake", options={"steps": 2})
class Gen:
    class Ports:
        steps = Port[str](direction="in")
        Image = Port[File](direction="out", ext=".png")
""",
    "unicode-port": """from wfpy import File, Port, agent


@agent(prompt="{in.Sujet}, encre", transport="local", model="fake")
class Gen:
    class Ports:
        Sujet = Port[str](direction="in")
        Image = Port[File](direction="out", ext=".png")
""",
    "slots-and-docstring": f"""from wfpy import File, Port, agent


@agent(prompt="{{in.Subject}}, ink", transport="local", model="fake", options={{"steps": 2}})
class Gen:
    \"\"\"A docstring.\"\"\"

    __slots__ = ()
    LABEL = "x"

{_IMAGE_PORTS}""",
    "method": f"""from wfpy import File, Port, agent


@agent(prompt="{{in.Subject}}, ink", transport="local", model="fake", options={{"steps": 2}})
class Gen:
    def helper(self):
        return 1

{_IMAGE_PORTS}""",
    "init-method": f"""from wfpy import File, Port, agent


@agent(prompt="{{in.Subject}}, ink", transport="local", model="fake", options={{"steps": 2}})
class Gen:
    def __init__(self, **kw):
        pass

{_IMAGE_PORTS}""",
    "string-type": """from wfpy import File, Port, agent


@agent(
    prompt="{in.Subject}",
    transport="local",
    model="fake",
    options={"roles": {"Ref": "reference"}},
)
class Gen:
    class Ports:
        Subject = Port[str](direction="in")
        Ref = Port["File"](direction="in", ext=".png")
        Image = Port[File](direction="out", ext=".png")
""",
    # A conversing agent: its decorator is checked too. `mock` calls no model.
    "conversing": """from wfpy import Port, agent


@agent(prompt="hi {in.Subject}", transport="mock", fireable_without_input=0)
class Gen:
    class Ports:
        Subject = Port[str](direction="in")
        result = Port[str](direction="out")
""",
    # A base the check cannot make as the import makes it: bound below the
    # class (the import fails), bound again by a function, bound only for
    # type checkers, or with a hook, a metaclass or a decorator that gives
    # the class another Ports (whose Extra the prompt does not name). The
    # check makes no claim on the class.
    "base-below": """from wfpy import File, Port, agent


@agent(prompt="{in.Subject}", transport="local", model="fake")
class Gen(Base):
    pass


class Base:
    class Ports:
        Subject = Port[str](direction="in")
        Image = Port[File](direction="out", ext=".png")
""",
    "base-bound-again-by-a-function": """from wfpy import File, Port, agent


class Base:
    class Ports:
        Subject = Port[str](direction="in")
        Image = Port[File](direction="out", ext=".png")


class Wide:
    class Ports:
        Subject = Port[str](direction="in")
        Extra = Port[str](direction="in")
        Image = Port[File](direction="out", ext=".png")


def widen():
    global Base
    Base = Wide


widen()


@agent(prompt="{in.Subject}", transport="local", model="fake")
class Gen(Base):
    pass
""",
    "base-for-type-checkers": """from typing import TYPE_CHECKING

from wfpy import File, Port, agent


if TYPE_CHECKING:

    class Base:
        class Ports:
            Subject = Port[str](direction="in")
            Image = Port[File](direction="out", ext=".png")


@agent(prompt="{in.Subject}", transport="local", model="fake")
class Gen(Base):
    pass
""",
    "base-with-a-hook": """from wfpy import File, Port, agent


class Wide:
    class Ports:
        Subject = Port[str](direction="in")
        Extra = Port[str](direction="in")
        Image = Port[File](direction="out", ext=".png")


class Base:
    class Ports:
        Subject = Port[str](direction="in")
        Image = Port[File](direction="out", ext=".png")

    def __init_subclass__(cls, **kw):
        super().__init_subclass__(**kw)
        cls.Ports = Wide.Ports


@agent(prompt="{in.Subject}", transport="local", model="fake")
class Gen(Base):
    pass
""",
    "base-with-a-metaclass": """from wfpy import File, Port, agent


class Wide:
    class Ports:
        Subject = Port[str](direction="in")
        Extra = Port[str](direction="in")
        Image = Port[File](direction="out", ext=".png")


class Widening(type):
    def __new__(mcs, name, bases, namespace, **kw):
        cls = super().__new__(mcs, name, bases, namespace, **kw)
        if bases:
            cls.Ports = Wide.Ports
        return cls


class Base(metaclass=Widening):
    class Ports:
        Subject = Port[str](direction="in")
        Image = Port[File](direction="out", ext=".png")


@agent(prompt="{in.Subject}", transport="local", model="fake")
class Gen(Base):
    pass
""",
    "base-with-a-decorator": """from wfpy import File, Port, agent


class Wide:
    class Ports:
        Subject = Port[str](direction="in")
        Extra = Port[str](direction="in")
        Image = Port[File](direction="out", ext=".png")


def widened(cls):
    cls.Ports = Wide.Ports
    return cls


@widened
class Base:
    class Ports:
        Subject = Port[str](direction="in")
        Image = Port[File](direction="out", ext=".png")


@agent(prompt="{in.Subject}", transport="local", model="fake")
class Gen(Base):
    pass
""",
}

#: Each edit: the sidecar's op and its arguments (``Gen`` is the entity).
EDITS: dict[str, tuple[str, dict[str, Any]]] = {
    "steps": ("mergeDefinitionAnnotationArgs", {"argUpdates": {"options": '{"steps": 3}'}}),
    "steps-0": ("mergeDefinitionAnnotationArgs", {"argUpdates": {"options": '{"steps": 0}'}}),
    "frames": ("mergeDefinitionAnnotationArgs", {"argUpdates": {"options": '{"frames": 8}'}}),
    "strength": (
        "mergeDefinitionAnnotationArgs",
        {"argUpdates": {"options": '{"strength": 0.5}'}},
    ),
    "roles": (
        "mergeDefinitionAnnotationArgs",
        {"argUpdates": {"options": '{"roles": {"Ref": "reference", "Mask": "mask"}}'}},
    ),
    "empty-prompt": ("mergeDefinitionAnnotationArgs", {"argUpdates": {"prompt": '""'}}),
    "use-prompt-false": ("mergeDefinitionAnnotationArgs", {"argUpdates": {"usePrompt": "false"}}),
    "prompt-unknown-input": (
        "mergeDefinitionAnnotationArgs",
        {"argUpdates": {"prompt": '"{in.Nope}"'}},
    ),
    "no-model": ("mergeDefinitionAnnotationArgs", {"argUpdates": {}, "argRemovals": ["model"]}),
    "tools-native": (
        "mergeDefinitionAnnotationArgs",
        {"argUpdates": {"cliToolsMode": '"native"'}},
    ),
    "negative-prompt": (
        "mergeDefinitionAnnotationArgs",
        {"argUpdates": {"options": '{"negative_prompt": "not {in.Subject}"}'}},
    ),
    "skill": ("mergeDefinitionAnnotationArgs", {"argUpdates": {"skill": '"kernel"'}}),
    "whole-taken": (
        "updateDefinitionAnnotation",
        {"annotationText": 'agent(prompt="{in.Subject}, in ink", transport="local", model="fake")'},
    ),
    "whole-steps-0": (
        "updateDefinitionAnnotation",
        {
            "annotationText": (
                'agent(prompt="{in.Subject}", transport="local", model="fake", '
                'options={"steps": 0})'
            )
        },
    ),
    # A File input with no extension and no role: a text input, which the
    # prompt does not name. No op writes a port's extension.
    "file-input": (
        "createEntityPort",
        {"portDirection": "input", "portName": "Extra", "portType": "File"},
    ),
    "text-input-removed": ("deleteEntityPort", {"portDirection": "input", "portName": "Subject"}),
    "ref-removed": ("deleteEntityPort", {"portDirection": "input", "portName": "Ref"}),
    "subject-renamed": (
        "renamePort",
        {"portDirection": "input", "portName": "Subject", "newValue": "Topic"},
    ),
    "ref-renamed": ("renamePort", {"portDirection": "input", "portName": "Ref", "newValue": "Src"}),
    "subject-to-file": (
        "updatePortType",
        {"portDirection": "input", "portName": "Subject", "newValue": "File"},
    ),
    "ref-to-text": (
        "updatePortType",
        {"portDirection": "input", "portName": "Ref", "newValue": "str"},
    ),
    "parameter-added": (
        "updateDefinitionParameter",
        {"parameterName": "style", "parameterText": "style: str"},
    ),
    "keep-removed": ("removeDefinitionAnnotation", {"annotationName": "keep"}),
    "reordered": ("reorderEntityPorts", {"order": ["Image", "Subject"]}),
}

#: The ops that write the decorator's arguments, and are refused when they
#: turn a class the decorator took into one it refuses.
ARGUMENT_OPS = {"mergeDefinitionAnnotationArgs", "updateDefinitionAnnotation"}


def _apply(path: Path, edit: str) -> Any:
    op, args = EDITS[edit]
    key = "entity" if op in ("renamePort", "updatePortType") else "entityType"
    arguments = {key: "Gen", **args}
    if op in ARGUMENT_OPS:
        arguments["annotationName"] = "agent"
    return _handle_request({"file": str(path), "op": f"wfpy.{op}", "args": arguments})


def _import(path: Path) -> BaseException | None:
    """What a real import of ``path`` raises (None: it imports): as `wfpy
    run` imports a file, in a module of its own name, from the file.

    The text is compiled here rather than by the loader: a case imports its
    file, then the edit, which can be of the same size and written within
    the same second, and the loader would run the first text's cached
    bytecode (a ``.pyc`` is checked by the source's size and its mtime in
    whole seconds)."""
    name = f"wfpy_edit_check_{path.stem}"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # The test module's own `from __future__ import annotations` is not
    # passed on to the file.
    code = compile(path.read_bytes(), str(path), "exec", dont_inherit=True)
    # Before Python 3.13 the decorator reads the order of the ports from the
    # file's lines, which `linecache` keeps by name and checks by size and
    # mtime: the first text's are not read for the edit's.
    linecache.cache.pop(str(path), None)
    sys.modules[name] = module
    try:
        exec(code, module.__dict__)
    except Exception as exc:
        return exc
    finally:
        sys.modules.pop(name, None)
    return None


_CASES = list(itertools.product(FORMS, EDITS))


def _the_first_definition_read(form: str, raised: BaseException | None) -> bool:
    """Before Python 3.13 an import reads the order of the ports of the
    second class of a name from the first one's text (`types.extract_ports`,
    as on ``main``): an edit that names a port of one of them differently
    fails the import there, whatever the decorator says of the class."""
    return (
        sys.version_info < (3, 13)
        and form == "defined-twice"
        and isinstance(raised, AttributeError)
        and "'Ports' has no attribute" in str(raised)
    )


@pytest.mark.parametrize(("form", "edit"), _CASES, ids=[f"{f}-{e}" for f, e in _CASES])
def test_the_check_says_what_an_import_of_the_edit_says(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, form: str, edit: str
) -> None:
    import wfpy._agent_source as source

    # A file name of its own for each case: the import reads the ports'
    # order from the file's text, which `linecache` keeps by name.
    path = tmp_path / f"gen_{form.replace('-', '_')}_{edit.replace('-', '_')}.py"
    path.write_text(FORMS[form], encoding="utf-8")
    before = _import(path)
    answer = _apply(path, edit)
    written = path.read_text(encoding="utf-8")
    op = EDITS[edit][0]
    if answer.status == "error":
        code = answer.diagnostic.get("code")
        assert code != "internal_error", answer.message
        if code != "invalid_agent":
            # A refusal of the rewrite's own (an op the class does not fit):
            # the file is as it was, and no claim is made of the decorator.
            assert written == FORMS[form]
            return
        assert op in ARGUMENT_OPS, "only an op that writes the arguments is refused"
        assert before is None, "a class the decorator refused is not refused again"
        assert written == FORMS[form]
        # The edit written anyway: the import says what the refusal said.
        monkeypatch.setattr(source, "check_agent_class", lambda *args: None)
        unchecked = _apply(path, edit)
        assert unchecked.status == "ok", unchecked.message
        raised = _import(path)
        assert raised is not None, "refused, and the edit imports"
        assert type(raised).__name__ == answer.diagnostic["exception"]
        assert str(raised) == answer.message
        return
    assert answer.status == "ok", answer.message
    warnings = (answer.diagnostic or {}).get("warnings") or []
    raised = _import(path)
    if _the_first_definition_read(form, raised):
        return
    # An import stops at the first class the decorator refuses, in the order
    # the classes are written, which is the order of the check's warnings.
    said = next(
        (
            w
            for w in warnings
            if w["code"] in ("unchecked_agent", "agent_broken_by_edit", "agent_refused")
        ),
        None,
    )
    if said is None:
        assert raised is None, f"taken with no warning, and the import raises {raised!r}"
        return
    if said["code"] == "unchecked_agent":
        # No claim: the decorator decides at the import.
        assert said["message"].endswith("the decorator checks the class when the file is imported")
        return
    assert raised is not None
    # The message has no Python class's name: the warning's `exception` has
    # it. A rule of a node is said in its sentence alone.
    assert said["exception"] == type(raised).__name__
    if said["exception"] == "NodeRuleBroken":
        assert said["message"] == str(raised)
    else:
        assert said["message"].endswith(f": {raised}")
    if said["code"] == "agent_broken_by_edit":
        # Written: an op that does not write the arguments is never refused.
        assert op not in ARGUMENT_OPS
        assert before is None, "the decorator took the class before the edit"


#: The forms the check does not read, whatever the edit: an argument
#: computed at import, a class made in a function (whose decorator runs
#: only if it is called), a base class with a method
#: (``__init_subclass__``, which the check does not run), a metaclass or a
#: decorator, one bound below the class, again by a function, or under a
#: condition, or that the file uses between its statement and the class's,
#: a metaclass, a decorator applied before ``@agent``, a star import of
#: another module, ``__slots__`` (a stand-in class is not made with it). An
#: ``@action``, a ``@guard``, a method named ``action`` and a ``Schedule``
#: are read, and refused as the decorator refuses them. A base that is a
#: class of the file with no method is read
#: (``base-class``, ``agent-base`` and the ``heir-`` forms).
_NOT_READ = {
    "base-below",
    "base-bound-again-by-a-function",
    "base-for-type-checkers",
    "base-with-a-hook",
    "base-with-a-metaclass",
    "base-with-a-decorator",
    "computed",
    "in-a-function",
    "init-subclass-base",
    "base-used-between",
    "metaclass",
    "decorator-below",
    "dataclass-below",
    "star-import",
    "slots-and-docstring",
}
#: The other cases it does not read: the edit writes ``Port[File]`` in a
#: file that binds ``File`` under another name only; it writes ``@agent``
#: above a class whose decorator is ``@w.agent``, which the replacement of a
#: whole decorator finds by its name only (as on ``main``), and the class has
#: two decorators.
_NOT_READ_CASES = {
    ("file-aliased", "file-input"),
    ("file-aliased", "subject-to-file"),
    ("module-alias", "whole-taken"),
    ("module-alias", "whole-steps-0"),
    # A conversing agent's file that does not import File.
    ("conversing", "file-input"),
    ("conversing", "subject-to-file"),
}
#: An edit that removes what the check does not read: the class is read.
_READ_AFTER = {
    ("computed", "no-model"),
    ("computed", "whole-taken"),
    ("computed", "whole-steps-0"),
    ("decorator-below", "keep-removed"),
}


_ANSWERS = {"taken", "invalid_agent", "unchecked_agent", "agent_refused", "agent_broken_by_edit"}


def test_the_table_reaches_each_answer(tmp_path: Path) -> None:
    """The table is not all of one answer: each answer of the check is met
    by some case (the cases run above; this holds the table's reach), and
    the check reads every form it is written to read, so that a form it
    stopped reading is not passed over as a case it makes no claim on."""
    seen: dict[str, int] = {}
    unchecked: set[tuple[str, str]] = set()
    answered: set[tuple[str, str]] = set()
    for form, edit in _CASES:
        path = tmp_path / f"reach_{form.replace('-', '_')}_{edit.replace('-', '_')}.py"
        path.write_text(FORMS[form], encoding="utf-8")
        answer = _apply(path, edit)
        if answer.status == "error":
            key = str(answer.diagnostic.get("code"))
        else:
            codes = [w["code"] for w in (answer.diagnostic or {}).get("warnings") or []]
            key = ",".join(codes) or "taken"
        seen[key] = seen.get(key, 0) + 1
        if key in _ANSWERS:
            answered.add((form, edit))
        if key == "unchecked_agent":
            unchecked.add((form, edit))
    assert _ANSWERS <= set(seen), seen
    expected = {
        case for case in answered if case[0] in _NOT_READ and case not in _READ_AFTER
    } | _NOT_READ_CASES
    assert unchecked == expected


#: What each op of the sidecar that edits a file does with an ``@agent``
#: class it changes: ``arguments``, an op that writes the decorator's
#: arguments, which is refused when it turns a class the decorator took into
#: one it refuses; ``class``, an op that edits a class in another way, which
#: is written and says what the decorator says; None, an op that edits a
#: workflow's body, its signature or the imports, and never a class
#: statement but a workflow's own (`_classes_by_name` sees no change of
#: another), so the check never has anything to say of it.
CHECKED_BY_OP: dict[str, str | None] = {
    "mergeDefinitionAnnotationArgs": "arguments",
    "updateDefinitionAnnotation": "arguments",
    "removeDefinitionAnnotation": "class",
    "updateDefinitionParameter": "class",
    "createEntityPort": "class",
    "deleteEntityPort": "class",
    "reorderEntityPorts": "class",
    "renamePort": "class",
    "updatePortType": "class",
    "createTaskType": "class",
    "createNode": None,
    "createPort": None,
    "createWorkflowType": None,
    "connect": None,
    "deleteNode": None,
    "deleteEdge": None,
    "deletePort": None,
    "updateNodeParameter": None,
    "renameNode": None,
    "createIf": None,
    "createLoop": None,
    "wrapInIf": None,
    "wrapInLoop": None,
    "unwrapControl": None,
    "moveNode": None,
}


def test_each_op_that_edits_a_class_checks_it_as_its_kind_says() -> None:
    from wfpy.rewrite import RewriteEngine
    from wfpy.sidecar import _MUTATION_OPS

    assert set(CHECKED_BY_OP) == set(_MUTATION_OPS)
    for op, method in _MUTATION_OPS.items():
        assert (
            getattr(getattr(RewriteEngine, method), "_checks_agents", None) == CHECKED_BY_OP[op]
        ), op


def test_a_refused_edit_leaves_the_engine_as_it_was(tmp_path: Path) -> None:
    from wfpy.rewrite import RewriteEngine, RewriteError, load_module

    path = tmp_path / "gen_engine_state.py"
    path.write_text(FORMS["plain"], encoding="utf-8")
    module, text, _revision = load_module(str(path))
    engine = RewriteEngine(str(path), module, text)
    with pytest.raises(RewriteError) as err:
        engine.merge_definition_annotation_args(
            entityType="Gen", annotationName="agent", argUpdates={"options": '{"steps": 0}'}
        )
    assert err.value.diagnostic["code"] == "invalid_agent"
    assert engine.module is module and engine.module.code == FORMS["plain"]
    # The engine takes the next edit from the file as it was.
    engine.merge_definition_annotation_args(
        entityType="Gen", annotationName="agent", argUpdates={"options": '{"steps": 5}'}
    )
    assert 'options={"steps": 5}' in engine.module.code


def test_a_class_the_edit_does_not_change_is_not_checked(tmp_path: Path) -> None:
    """Only a class whose statement the edit changes is checked: another
    class of the file, which the check does not read, gives no warning."""
    path = tmp_path / "gen_two_classes.py"
    path.write_text(
        FORMS["plain"]
        + "\n\ndef pick() -> str:\n    return 'fake'\n\n\n"
        + '@agent(prompt="{in.Subject}", transport="local", model=pick())\n'
        + "class Other:\n"
        + _IMAGE_PORTS,
        encoding="utf-8",
    )
    answer = _apply(path, "steps")
    assert answer.status == "ok", answer.message
    assert not (answer.diagnostic or {}).get("warnings"), answer.diagnostic


# ── The rule, cell by cell ──────────────────────────────────────────────

_PLAIN = FORMS["plain"]
_REFUSED = _PLAIN.replace('{"steps": 2}', '{"steps": 0}')
_UNCHECKED = FORMS["computed"]
_NO_AGENT = _PLAIN.replace(
    '@agent(prompt="{in.Subject}, ink", transport="local", model="fake", options={"steps": 2})\n',
    "",
)
_BELOW_REFUSED = FORMS["decorator-below"].replace(
    'model="fake")\n@keep', 'model="fake", options={"steps": 0})\n@keep'
)
_UNREAD_TYPE = _PLAIN.replace(
    '        Subject = Port[str](direction="in")\n',
    '        Subject = Port[str](direction="in")\n        Extra = Port[kind()](direction="in")\n',
).replace("@agent(", "def kind():\n    return str\n\n\n@agent(", 1)
_EXTRA_TEXT = _PLAIN.replace(
    '        Subject = Port[str](direction="in")\n',
    '        Subject = Port[str](direction="in")\n        Extra = Port[str](direction="in")\n',
)


def _merge_args(**updates: str) -> tuple[str, dict[str, Any]]:
    return (
        "mergeDefinitionAnnotationArgs",
        {"entityType": "Gen", "annotationName": "agent", "argUpdates": updates},
    )


def _whole(text: str) -> tuple[str, dict[str, Any]]:
    return (
        "updateDefinitionAnnotation",
        {"entityType": "Gen", "annotationName": "agent", "annotationText": text},
    )


_EXTRA_PORT = (
    "createEntityPort",
    {"entityType": "Gen", "portDirection": "input", "portName": "More", "portType": "str"},
)
_SUBJECT_UNREAD = (
    "updatePortType",
    {"entity": "Gen", "portDirection": "input", "portName": "Subject", "newValue": "kind()"},
)
_GEN_TAKEN = 'agent(prompt="{in.Subject}, ink", transport="local", model="fake")'

#: Before (taken, refused, unchecked, no @agent of wfpy's) by after (taken,
#: refused, unchecked), for an op that writes the decorator's arguments and
#: for another: the file, the op, and the answer: ``ok`` (written, no
#: warning), an error code, or a warning's code and its first words.
RULE: dict[str, tuple[str, tuple[str, dict[str, Any]], tuple[str, str]]] = {
    "arguments/taken-taken": (_PLAIN, _merge_args(options='{"steps": 3}'), ("ok", "")),
    "arguments/taken-refused": (_PLAIN, _merge_args(options='{"steps": 0}'), ("invalid_agent", "")),
    "arguments/taken-unchecked": (
        _PLAIN,
        _merge_args(model="pick()"),
        ("unchecked_agent", "@agent on Gen: model is "),
    ),
    "arguments/refused-taken": (_REFUSED, _merge_args(options='{"steps": 3}'), ("ok", "")),
    "arguments/refused-refused": (
        _REFUSED,
        _merge_args(prompt='"{in.Subject}, oil"'),
        ("agent_refused", "the decorator refuses Gen as it was and as it is: "),
    ),
    "arguments/refused-unchecked": (
        _REFUSED,
        _merge_args(model="pick()"),
        ("unchecked_agent", "@agent on Gen: model is "),
    ),
    "arguments/unchecked-taken": (_UNCHECKED, _merge_args(model='"fake"'), ("ok", "")),
    "arguments/unchecked-refused": (
        _UNCHECKED,
        _merge_args(model='"fake"', options='{"steps": 0}'),
        (
            "agent_refused",
            "the decorator refuses Gen as the edit leaves it; as it was, the check did not read "
            "it (@agent on Gen: model is ",
        ),
    ),
    "arguments/unchecked-unchecked": (
        _UNCHECKED,
        _merge_args(options='{"steps": 3}'),
        ("unchecked_agent", "@agent on Gen: model is "),
    ),
    "arguments/no-agent-taken": (_NO_AGENT, _whole(_GEN_TAKEN), ("ok", "")),
    "arguments/no-agent-refused": (
        _NO_AGENT,
        _whole(_GEN_TAKEN[:-1] + ', options={"steps": 0})'),
        (
            "agent_refused",
            "the decorator refuses Gen as the edit leaves it; as it was, it had no @agent of "
            "wfpy's: ",
        ),
    ),
    "arguments/no-agent-unchecked": (
        _NO_AGENT,
        _whole(_GEN_TAKEN.replace('model="fake"', "model=pick()")),
        ("unchecked_agent", "@agent on Gen: model is "),
    ),
    "class/taken-taken": (
        _PLAIN,
        ("reorderEntityPorts", {"entityType": "Gen", "order": ["Image", "Subject"]}),
        ("ok", ""),
    ),
    "class/taken-refused": (
        _PLAIN,
        _EXTRA_PORT,
        (
            "agent_broken_by_edit",
            "the decorator took Gen before this edit and refuses it as the edit leaves it: ",
        ),
    ),
    "class/taken-unchecked": (
        _PLAIN,
        _SUBJECT_UNREAD,
        ("unchecked_agent", "@agent on Gen: the type of Gen.Ports.Subject, kind(), is not read"),
    ),
    "class/refused-taken": (
        _EXTRA_TEXT,
        ("deleteEntityPort", {"entityType": "Gen", "portDirection": "input", "portName": "Extra"}),
        ("ok", ""),
    ),
    "class/refused-refused": (
        _REFUSED,
        _EXTRA_PORT,
        ("agent_refused", "the decorator refuses Gen as it was and as it is: "),
    ),
    "class/refused-unchecked": (
        _REFUSED,
        _SUBJECT_UNREAD,
        ("unchecked_agent", "@agent on Gen: the type of Gen.Ports.Subject, kind(), is not read"),
    ),
    "class/unchecked-taken": (
        _UNREAD_TYPE,
        ("deleteEntityPort", {"entityType": "Gen", "portDirection": "input", "portName": "Extra"}),
        ("ok", ""),
    ),
    "class/unchecked-refused": (
        _BELOW_REFUSED,
        ("removeDefinitionAnnotation", {"entityType": "Gen", "annotationName": "keep"}),
        (
            "agent_refused",
            "the decorator refuses Gen as the edit leaves it; as it was, the check did not read "
            "it (@agent on Gen: @keep is applied to Gen before @agent): ",
        ),
    ),
    "class/unchecked-unchecked": (
        _UNCHECKED,
        _EXTRA_PORT,
        ("unchecked_agent", "@agent on Gen: model is "),
    ),
}


@pytest.mark.parametrize("cell", list(RULE))
def test_the_rule_of_the_check(tmp_path: Path, cell: str) -> None:
    """Each cell of the rule: what the reply says, what is written, and
    that what the reply says is what an import of the file says."""
    source, (op, args), (code, words) = RULE[cell]
    if "pick()" in str(args) and "def pick" not in source:
        source = source.replace("@agent(", "def pick() -> str:\n    return 'fake'\n\n\n@agent(", 1)
    path = tmp_path / f"gen_rule_{cell.replace('/', '_').replace('-', '_')}.py"
    path.write_text(source, encoding="utf-8")
    answer = _handle_request({"file": str(path), "op": f"wfpy.{op}", "args": args})
    written = path.read_text(encoding="utf-8")
    if code == "invalid_agent":
        assert answer.status == "error" and answer.diagnostic["code"] == code, answer.message
        assert cell.startswith("arguments/")
        assert written == source
        return
    assert answer.status == "ok", answer.message
    assert written != source
    warnings = (answer.diagnostic or {}).get("warnings") or []
    raised = _import(path)
    if code == "ok":
        assert warnings == []
        assert raised is None
        return
    assert [w["code"] for w in warnings] == [code]
    assert warnings[0]["message"].startswith(words), warnings[0]["message"]
    if code != "unchecked_agent":
        assert raised is not None
        assert warnings[0]["exception"] == type(raised).__name__
        assert warnings[0]["message"].endswith(f": {raised}")


_LATER_SYNTAX = _PLAIN.replace('options={"steps": 2}', 'options={"negative_prompt": f"{"a"}"}')


@pytest.mark.skipif(sys.version_info >= (3, 12), reason="this Python reads PEP 701 f-strings")
def test_a_file_this_python_did_not_read_is_said_so(tmp_path: Path) -> None:
    """Before the edit, this Python did not read the file (a PEP 701
    f-string on Python 3.11); the edit replaces it with a decorator the
    decorator refuses: written, and said refused with what the check knew
    of the class as it was. A merge into the options the file writes so
    is refused with a code of its own (the file's value, not the edit's)."""
    path = tmp_path / "gen_later_syntax.py"
    path.write_text(_LATER_SYNTAX, encoding="utf-8")
    op, args = _whole(_GEN_TAKEN[:-1] + ', options={"steps": 0})')
    answer = _handle_request({"file": str(path), "op": f"wfpy.{op}", "args": args})
    assert answer.status == "ok", answer.message
    (warning,) = answer.diagnostic["warnings"]
    assert warning["code"] == "agent_refused"
    assert warning["message"].startswith(
        "the decorator refuses Gen as the edit leaves it; as it was, this Python did not read "
        "the file ("
    ), warning["message"]
    raised = _import(path)
    assert raised is not None and warning["message"].endswith(f": {raised}")
    assert warning["exception"] == type(raised).__name__
    path.write_text(_LATER_SYNTAX, encoding="utf-8")
    op, args = _merge_args(options='{"steps": 3}')
    answer = _handle_request({"file": str(path), "op": f"wfpy.{op}", "args": args})
    assert answer.status == "error"
    assert answer.diagnostic["code"] == "unreadable_file_value", answer.diagnostic
    assert answer.message.startswith(
        '@agent on Gen: the file writes options as {"negative_prompt": f"{"a"}"}, which this '
        "Python (3."
    ), answer.message
    assert answer.message.endswith("; edit it in the file")
    assert path.read_text(encoding="utf-8") == _LATER_SYNTAX


def test_a_class_a_template_writes_is_said_refused_as_new(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``createTaskType`` writes a class the decorator never saw: one it
    refuses is written, and said refused as a class the edit writes."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    root = tmp_path / "proj"
    folder = root / ".wfpy" / "templates" / "agent"
    folder.mkdir(parents=True)
    (root / "pyproject.toml").write_text("[project]\nname = 'p'\n", encoding="utf-8")
    (folder / "slow.py").write_text(
        '"""A picture in no steps\nA template the decorator refuses.\n"""\n'
        "from wfpy import File, Port, agent\n\n\n"
        '@agent(prompt="{in.Subject}", transport="local", model="fake", options={"steps": 0})\n'
        "class Slow:\n" + _IMAGE_PORTS,
        encoding="utf-8",
    )
    flow = root / "gen_template.py"
    flow.write_text(_PLAIN, encoding="utf-8")
    answer = _handle_request(
        {
            "file": str(flow),
            "op": "wfpy.createTaskType",
            "args": {"kind": "agent", "name": "Fresh", "template": "slow"},
        }
    )
    assert answer.status == "ok", answer.message
    warnings = answer.diagnostic["warnings"]
    assert [w["code"] for w in warnings] == ["agent_refused"]
    assert warnings[0]["message"].startswith(
        "the decorator refuses Fresh, a class the edit writes: "
        "Fresh: transport='local': option 'steps' must be at least 1, not 0"
    )
    raised = _import(flow)
    assert raised is not None and warnings[0]["message"].endswith(f": {raised}")


def test_a_parameter_the_template_names_renamed_is_written_and_said(tmp_path: Path) -> None:
    """``updateDefinitionParameter`` that renames a parameter the prompt
    names: written, and the reply says the decorator refuses the class."""
    path = tmp_path / "gen_parameter_renamed.py"
    path.write_text(FORMS["parameter"], encoding="utf-8")
    answer = _handle_request(
        {
            "file": str(path),
            "op": "wfpy.updateDefinitionParameter",
            "args": {"entityType": "Gen", "parameterName": "style", "parameterText": "tone: str"},
        }
    )
    assert answer.status == "ok", answer.message
    assert "tone: str" in path.read_text(encoding="utf-8")
    [warning] = answer.diagnostic["warnings"]
    assert warning["code"] == "agent_broken_by_edit"
    raised = _import(path)
    assert raised is not None and warning["message"].endswith(f": {raised}")
    assert "{param.style}" in str(raised)


def test_a_port_renamed_that_a_name_the_rename_does_not_follow_names(tmp_path: Path) -> None:
    """A template the rename does not read (a name bound to a string, which
    the check reads) is left as written: the rename is written, and the
    reply says what the decorator says."""
    path = tmp_path / "gen_prompt_constant.py"
    path.write_text(
        FORMS["constants"]
        .replace('MODEL = "fake"', 'MODEL = "fake"\nPROMPT = "{in.Subject}"')
        .replace('prompt="{in.Subject}"', "prompt=PROMPT"),
        encoding="utf-8",
    )
    answer = _apply(path, "subject-renamed")
    assert answer.status == "ok", answer.message
    [warning] = answer.diagnostic["warnings"]
    assert warning["code"] == "agent_broken_by_edit"
    assert 'PROMPT = "{in.Subject}"' in path.read_text(encoding="utf-8")
    raised = _import(path)
    assert raised is not None and warning["message"].endswith(f": {raised}")


def test_a_port_whose_new_type_the_template_cannot_take_is_written_and_said(tmp_path: Path) -> None:
    path = tmp_path / "gen_retyped.py"
    path.write_text(FORMS["reference"], encoding="utf-8")
    answer = _apply(path, "ref-to-text")
    assert answer.status == "ok", answer.message
    assert 'Ref = Port[str](direction="in", ext=".png")' in path.read_text(encoding="utf-8")
    [warning] = answer.diagnostic["warnings"]
    assert warning["code"] == "agent_broken_by_edit"
    raised = _import(path)
    assert raised is not None and warning["message"].endswith(f": {raised}")


def test_a_reorder_of_a_refused_class_says_it_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "gen_reordered.py"
    path.write_text(_REFUSED, encoding="utf-8")
    answer = _apply(path, "reordered")
    assert answer.status == "ok", answer.message
    text = path.read_text(encoding="utf-8")
    assert text.index("Image = ") < text.index("Subject = ")
    [warning] = answer.diagnostic["warnings"]
    assert warning["code"] == "agent_refused"
    assert warning["message"].startswith("the decorator refuses Gen as it was and as it is: ")


def test_a_whole_decorator_the_decorator_refuses_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "gen_whole_refused.py"
    path.write_text(_PLAIN, encoding="utf-8")
    answer = _apply(path, "whole-steps-0")
    assert answer.status == "error"
    assert answer.diagnostic["code"] == "invalid_agent"
    assert answer.message == "Gen: transport='local': option 'steps' must be at least 1, not 0"
    assert path.read_text(encoding="utf-8") == _PLAIN


def test_a_check_after_a_refusal_still_refuses(tmp_path: Path) -> None:
    """An op refused leaves the engine able to refuse the next: the check
    is not left off (the wrapper's own state is put back)."""
    from wfpy.rewrite import RewriteEngine, RewriteError, load_module

    path = tmp_path / "gen_twice_refused.py"
    path.write_text(_PLAIN, encoding="utf-8")
    module, text, _revision = load_module(str(path))
    engine = RewriteEngine(str(path), module, text)
    for steps in ("0", "-1"):
        with pytest.raises(RewriteError) as err:
            engine.merge_definition_annotation_args(
                entityType="Gen",
                annotationName="agent",
                argUpdates={"options": f'{{"steps": {steps}}}'},
            )
        assert err.value.diagnostic["code"] == "invalid_agent"
    assert engine.module.code == _PLAIN


def test_a_body_the_stand_in_cannot_make_is_unchecked(tmp_path: Path) -> None:
    """A class whose body the check cannot make (a port given what
    ``Port`` does not take) is not said refused: the check's own making of
    it is not the decorator's verdict."""
    path = tmp_path / "gen_bad_port.py"
    path.write_text(
        _PLAIN.replace('Port[str](direction="in")', 'Port[str](direction="in", bogus=1)'),
        encoding="utf-8",
    )
    answer = _apply(path, "steps")
    assert answer.status == "ok", answer.message
    [warning] = answer.diagnostic["warnings"]
    assert warning["code"] == "unchecked_agent"
    assert "its body is not read" in warning["message"]


def test_a_type_bound_under_a_condition_is_not_read(tmp_path: Path) -> None:
    """A name bound once, under an ``if``, may be unbound at the import:
    the check does not read the type it names."""
    path = tmp_path / "gen_conditional_type.py"
    path.write_text(
        FORMS["reference"]
        .replace(
            "from wfpy import File, Port, agent\n",
            "import os\n\nfrom wfpy import File, Port, agent\n\n"
            "if os.environ.get('NEVER_SET_HERE'):\n"
            "    Img = File\n",
        )
        .replace('Ref = Port[File](direction="in"', 'Ref = Port[Img](direction="in"'),
        encoding="utf-8",
    )
    answer = _apply(path, "steps")
    assert answer.status == "ok", answer.message
    [warning] = answer.diagnostic["warnings"]
    assert warning["code"] == "unchecked_agent"
    assert "Img is bound under a condition, at line 6" in warning["message"]
    assert isinstance(_import(path), NameError)


def test_the_check_gives_no_warning_and_changes_no_filter(tmp_path: Path) -> None:
    """A port of no stated direction is warned of at the import: the check
    neither gives that warning nor changes the warning filters to hide it
    (a filter changed resets every module's record of the warnings shown).
    Under ``error`` a warning given would be a refusal."""
    import warnings

    from wfpy._agent_source import check_agent_class

    source = _PLAIN.replace('Subject = Port[str](direction="in")', "Subject = Port[str]()")
    tree = ast.parse(source)
    node = next(n for n in tree.body if isinstance(n, ast.ClassDef))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        filters = list(warnings.filters)
        verdict = check_agent_class(source, tree, node)
        assert list(warnings.filters) == filters
    assert verdict is not None and verdict.refusal is None and verdict.unchecked is None


def test_the_check_reads_a_file_without_its_warnings(tmp_path: Path) -> None:
    """A file with an escape Python warns of (``"x\\d"``) is read by the
    check without the warning, which is the file's import's to give
    (`rewrite._ast_parse`): under ``error`` a warning given would end the
    edit as an internal error."""
    import warnings

    from wfpy.rewrite import RewriteEngine, load_module

    path = tmp_path / "gen_escape.py"
    path.write_text(_PLAIN.replace("@agent(", 'PATTERN = "x\\d"\n\n\n@agent(', 1), encoding="utf-8")
    module, text, _revision = load_module(str(path))
    engine = RewriteEngine(str(path), module, text)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        engine.merge_definition_annotation_args(
            entityType="Gen", annotationName="agent", argUpdates={"options": '{"steps": 3}'}
        )
    assert 'options={"steps": 3}' in engine.module.code and engine.warnings == []


# ── Every everyday edit has a route ─────────────────────────────────────

_TWO_IMAGES = """from wfpy import File, Port, agent


@agent(
    prompt="{in.Subject}",
    transport="local",
    model="fake",
    options={"roles": {"Ref": "reference", "Mask": "mask"}, "strength": 0.5},
)
class Gen:
    class Ports:
        Subject = Port[str](direction="in")
        Ref = Port[File](direction="in", ext=".png")
        Mask = Port[File](direction="in", ext=".png")
        Image = Port[File](direction="out", ext=".png")
"""
_ONE_IMAGE = _TWO_IMAGES.replace(', "Mask": "mask"', "").replace(
    '        Mask = Port[File](direction="in", ext=".png")\n', ""
)
_TEMPLATED = """from wfpy import File, Port, agent


@agent(
    prompt="{in.Subject} on {in.Place}",
    transport="local",
    model="fake",
    options={"negative_prompt": "no {in.Place}", "steps": 2},
)
class Gen:
    class Ports:
        Subject = Port[str](direction="in")
        Place = Port[str](direction="in")
        Image = Port[File](direction="out", ext=".png")
"""


def _op(op: str, **args: Any) -> tuple[str, dict[str, Any]]:
    key = "entity" if op in ("renamePort", "updatePortType") else "entityType"
    if op == "mergeDefinitionAnnotationArgs":
        args["annotationName"] = "agent"
    return op, {key: "Gen", **args}


#: Each everyday edit of a generation agent: the file, the route (at most
#: two ops) and what the file says at the end. The same goals on ``main``
#: (the pull request's description has the runs) take as many ops or more.
GOALS: dict[str, tuple[str, list[tuple[str, dict[str, Any]]], list[str]]] = {
    "rename an image input that has a role": (
        _TWO_IMAGES,
        [_op("renamePort", portDirection="input", portName="Mask", newValue="Hole")],
        ['Hole = Port[File](direction="in", ext=".png")', '"Hole": "mask"', "!Mask"],
    ),
    "rename an image input that its class's and a subclass's roles name": (
        _TWO_IMAGES
        + '\n\n@agent(prompt="{in.Subject} again", transport="local", model="fake",'
        + ' options={"roles": {"Ref": "reference", "Mask": "mask"}, "strength": 0.5})\n'
        + "class Gen2(Gen):\n    pass\n",
        [_op("renamePort", portDirection="input", portName="Mask", newValue="Hole")],
        ['"Hole": "mask"}, "strength": 0.5})\nclass Gen2', "!Mask"],
    ),
    "delete an image input that has a role": (
        _TWO_IMAGES,
        [_op("deleteEntityPort", portDirection="input", portName="Mask")],
        ['options={"roles": {"Ref": "reference"}, "strength": 0.5}', "!Mask"],
    ),
    "add an image input and give it a role": (
        _ONE_IMAGE,
        [
            _op("createEntityPort", portDirection="input", portName="Mask", portType="File"),
            _op(
                "mergeDefinitionAnnotationArgs",
                argUpdates={
                    "options": '{"roles": {"Ref": "reference", "Mask": "mask"}, "strength": 0.5}'
                },
            ),
        ],
        ['Mask = Port[File](direction="in")', '"Mask": "mask"'],
    ),
    "rename a text input the templates name": (
        _TEMPLATED,
        [_op("renamePort", portDirection="input", portName="Place", newValue="Where")],
        ['prompt="{in.Subject} on {in.Where}"', '"negative_prompt": "no {in.Where}"', "!Place"],
    ),
    "change a text input's type": (
        _TEMPLATED,
        [_op("updatePortType", portDirection="input", portName="Place", newValue="File")],
        ['Place = Port[File](direction="in")'],
    ),
    "turn an image input into a text input": (
        _ONE_IMAGE,
        [
            _op("updatePortType", portDirection="input", portName="Ref", newValue="str"),
            _op(
                "mergeDefinitionAnnotationArgs",
                argUpdates={"prompt": '"{in.Subject}, {in.Ref}"'},
                argRemovals=["options"],
            ),
        ],
        ['Ref = Port[str](direction="in", ext=".png")', "{in.Ref}", "!options"],
    ),
    "remove the options": (
        _PLAIN,
        [_op("mergeDefinitionAnnotationArgs", argUpdates={}, argRemovals=["options"])],
        ["!options"],
    ),
    "remove the options of a one-image agent": (
        _ONE_IMAGE,
        [_op("mergeDefinitionAnnotationArgs", argUpdates={}, argRemovals=["options"])],
        ["!options"],
    ),
}


@pytest.mark.parametrize("goal", list(GOALS))
def test_each_everyday_edit_is_reached_in_at_most_two_ops(tmp_path: Path, goal: str) -> None:
    """Walked through the sidecar, each op written, and the file imports at
    the end: no goal needs the decorator removed and written again."""
    source, route, says = GOALS[goal]
    assert len(route) <= 2
    path = tmp_path / f"gen_goal_{abs(hash(goal)) % 10**8}.py"
    path.write_text(source, encoding="utf-8")
    for op, args in route:
        answer = _handle_request({"file": str(path), "op": f"wfpy.{op}", "args": args})
        assert answer.status == "ok", (op, answer.message)
    text = path.read_text(encoding="utf-8")
    for said in says:
        assert (said[1:] not in text) if said.startswith("!") else (said in text), (said, text)
    assert _import(path) is None


# ── What a rename and a deletion follow ─────────────────────────────────


def test_a_rename_follows_the_templates_written_side_by_side_and_leaves_others(
    tmp_path: Path,
) -> None:
    """Strings side by side are followed one by one; a placeholder of
    another port, one of the other side, ``{in}``, and a word that is the
    port's name are left as written."""
    path = tmp_path / "gen_rename_parts.py"
    path.write_text(
        _TEMPLATED.replace(
            'prompt="{in.Subject} on {in.Place}",',
            'prompt=("{in.Subject} " \'on {in.Place}\' " (Place: {in.Place})"),',
        ).replace('"no {in.Place}"', 'r"no {in.Place} {out.Place} {in.Placed}"'),
        encoding="utf-8",
    )
    answer = _apply_rename(path, "Place", "Where")
    assert answer.status == "ok", answer.message
    text = path.read_text(encoding="utf-8")
    assert 'prompt=("{in.Subject} " \'on {in.Where}\' " (Place: {in.Where})"),' in text
    assert 'r"no {in.Where} {out.Place} {in.Placed}"' in text


def _apply_rename(path: Path, old: str, new: str, side: str = "input") -> Any:
    return _handle_request(
        {
            "file": str(path),
            "op": "wfpy.renamePort",
            "args": {"entity": "Gen", "portDirection": side, "portName": old, "newValue": new},
        }
    )


def test_a_port_of_no_stated_direction_is_followed_as_either_side(tmp_path: Path) -> None:
    """A port written without a direction (deprecated, read as an input by
    its name) may be named by either kind of placeholder: the rename
    follows ``{in.Place}`` and would follow ``{out.Place}``."""
    path = tmp_path / "gen_rename_inout.py"
    source = _TEMPLATED.replace('Place = Port[str](direction="in")', "Place = Port[str]()")
    path.write_text(source, encoding="utf-8")
    answer = _apply_rename(path, "Place", "Where", side="")
    assert answer.status == "ok", answer.message
    assert (answer.diagnostic or {}).get("warnings") in (None, [])
    written = path.read_text(encoding="utf-8")
    assert 'prompt="{in.Subject} on {in.Where}"' in written
    assert '"negative_prompt": "no {in.Where}"' in written
    assert "Where = Port[str]()" in written
    assert _import(path) is None


def test_a_placeholder_written_with_an_escape_is_left_and_said(tmp_path: Path) -> None:
    """A template whose text does not write the placeholder as itself (an
    escape) is not rewritten: the rename is written, and the reply says
    what the decorator says of the class."""
    path = tmp_path / "gen_rename_escaped.py"
    path.write_text(_TEMPLATED.replace('"no {in.Place}"', '"no \\x7bin.Place}"'), encoding="utf-8")
    answer = _apply_rename(path, "Place", "Where")
    assert answer.status == "ok", answer.message
    assert '"no \\x7bin.Place}"' in path.read_text(encoding="utf-8")
    [warning] = answer.diagnostic["warnings"]
    assert warning["code"] == "agent_broken_by_edit"
    assert "{in.Place}" in warning["message"]
    # A string that writes it both ways is left whole, not half renamed.
    path.write_text(
        _TEMPLATED.replace('"no {in.Place}"', '"no {in.Place} or \\x7bin.Place}"'),
        encoding="utf-8",
    )
    answer = _apply_rename(path, "Place", "Where")
    assert answer.status == "ok", answer.message
    assert '"no {in.Place} or \\x7bin.Place}"' in path.read_text(encoding="utf-8")
    assert [w["code"] for w in answer.diagnostic["warnings"]] == ["agent_broken_by_edit"]


def test_an_f_string_template_is_not_followed(tmp_path: Path) -> None:
    path = tmp_path / "gen_rename_fstring.py"
    path.write_text(
        _TEMPLATED.replace(
            'prompt="{in.Subject} on {in.Place}"', 'prompt=f"{{in.Subject}} on {{in.Place}}"'
        ),
        encoding="utf-8",
    )
    answer = _apply_rename(path, "Place", "Where")
    assert answer.status == "ok", answer.message
    assert 'f"{{in.Subject}} on {{in.Place}}"' in path.read_text(encoding="utf-8")
    assert [w["code"] for w in answer.diagnostic["warnings"]] == ["unchecked_agent"]


def test_a_conversing_agents_prompt_is_text_and_not_followed(tmp_path: Path) -> None:
    """A conversing agent's prompt is given to the model as written (its
    placeholders are not filled): a rename does not change it."""
    path = tmp_path / "gen_rename_conversing.py"
    path.write_text(FORMS["conversing"], encoding="utf-8")
    answer = _apply_rename(path, "Subject", "Topic")
    assert answer.status == "ok", answer.message
    text = path.read_text(encoding="utf-8")
    assert 'prompt="hi {in.Subject}"' in text and "Topic = Port[str]" in text


@pytest.mark.parametrize(
    ("where", "written"),
    [
        ("a role's value", '"roles": {"Ref": "Ref"}'),
        ("a key of another option", '"roles": {"Ref": "reference"}, "lora": {"Ref": 1}'),
    ],
)
def test_a_string_the_rename_does_not_follow_keeps_it_refused(
    tmp_path: Path, where: str, written: str
) -> None:
    """A string of the class that is the port's name, anywhere the rename
    does not follow, refuses it as before (``port_used_by_name``)."""
    path = tmp_path / f"gen_rename_{where.split()[1].replace(chr(39), '')}.py"
    source = FORMS["reference"].replace('"roles": {"Ref": "reference"}', written)
    path.write_text(source, encoding="utf-8")
    answer = _apply_rename(path, "Ref", "Src")
    assert answer.status == "error"
    assert answer.diagnostic["code"] == "port_used_by_name"
    assert path.read_text(encoding="utf-8") == source


def test_an_output_renamed_leaves_the_roles_and_the_inputs_placeholders(tmp_path: Path) -> None:
    path = tmp_path / "gen_rename_output.py"
    source = _TEMPLATED.replace("Image = Port[File]", "Place2 = Port[File]")
    path.write_text(source, encoding="utf-8")
    answer = _apply_rename(path, "Place2", "Picture", side="output")
    assert answer.status == "ok", answer.message
    assert path.read_text(encoding="utf-8") == source.replace("Place2 = ", "Picture = ")


def test_a_deleted_input_takes_its_role_with_it_and_keeps_the_layout(tmp_path: Path) -> None:
    path = tmp_path / "gen_delete_role.py"
    path.write_text(
        _TWO_IMAGES.replace(
            'options={"roles": {"Ref": "reference", "Mask": "mask"}, "strength": 0.5},',
            'options={\n        "roles": {\n            "Ref": "reference",  # the picture\n'
            '            "Mask": "mask",\n        },\n        "strength": 0.5,\n    },',
        ),
        encoding="utf-8",
    )
    answer = _handle_request(
        {
            "file": str(path),
            "op": "wfpy.deleteEntityPort",
            "args": {"entityType": "Gen", "portDirection": "input", "portName": "Mask"},
        }
    )
    assert answer.status == "ok", answer.message
    assert not (answer.diagnostic or {}).get("warnings")
    text = path.read_text(encoding="utf-8")
    assert '"roles": {\n            "Ref": "reference",  # the picture\n        },' in text
    assert _import(path) is None


def test_the_last_role_deleted_leaves_an_empty_dict(tmp_path: Path) -> None:
    path = tmp_path / "gen_delete_last_role.py"
    path.write_text(FORMS["reference"], encoding="utf-8")
    answer = _apply(path, "ref-removed")
    assert answer.status == "ok", answer.message
    assert '"roles": {}, "strength": 0.4' in path.read_text(encoding="utf-8")
    # The strength is the user's to remove: an agent with no image input
    # takes none, and the reply says so.
    [warning] = answer.diagnostic["warnings"]
    assert warning["code"] == "agent_broken_by_edit" and "'strength'" in warning["message"]


# ── An input only the negative prompt names ─────────────────────────────

#: A text input that the negative prompt names and the prompt does not: it
#: is used by the negative prompt, and not added to a prompt that names no
#: input. The decorator takes such a class since negative prompts take
#: their text from ports; a placeholder left naming a port that is gone
#: makes it refuse the class.
_AVOIDING = """from wfpy import File, Port, agent


@agent(
    prompt=PROMPT,
    transport="local",
    model="fake",
    options={"negative_prompt": "no {in.Avoid}", "steps": 2},
)
class Gen:
    class Ports:
        Subject = Port[str](direction="in")
        Avoid = Port[str](direction="in")
        Image = Port[File](direction="out", ext=".png")
"""
_PROMPTS = {"prompt-names-another": '"{in.Subject}"', "prompt-names-none": '"watercolor"'}


@pytest.mark.parametrize("prompt", list(_PROMPTS))
def test_a_rename_follows_an_input_only_the_negative_prompt_names(
    tmp_path: Path, prompt: str
) -> None:
    """Followed as a placeholder of the prompt is: the file is the hand
    edit, with no warning, and imports."""
    path = tmp_path / f"gen_avoid_rename_{prompt.replace('-', '_')}.py"
    source = _AVOIDING.replace("PROMPT", _PROMPTS[prompt])
    path.write_text(source, encoding="utf-8")
    assert _import(path) is None
    answer = _apply_rename(path, "Avoid", "Shun")
    assert answer.status == "ok", answer.message
    assert not (answer.diagnostic or {}).get("warnings")
    assert path.read_text(encoding="utf-8") == source.replace("Avoid", "Shun")
    assert _import(path) is None


@pytest.mark.parametrize("prompt", list(_PROMPTS))
def test_a_rename_follows_an_input_a_subclass_s_negative_prompt_names(
    tmp_path: Path, prompt: str
) -> None:
    path = tmp_path / f"gen_avoid_rename_sub_{prompt.replace('-', '_')}.py"
    source = (
        _AVOIDING.replace("PROMPT", _PROMPTS[prompt])
        + '\n\n@agent(prompt="{in.Subject} again", transport="local", model="fake",'
        + ' options={"negative_prompt": "never {in.Avoid}"})\n'
        + "class Gen2(Gen):\n    pass\n"
    )
    path.write_text(source, encoding="utf-8")
    assert _import(path) is None
    answer = _apply_rename(path, "Avoid", "Shun")
    assert answer.status == "ok", answer.message
    assert not (answer.diagnostic or {}).get("warnings")
    assert path.read_text(encoding="utf-8") == source.replace("Avoid", "Shun")
    assert _import(path) is None


@pytest.mark.parametrize("where", ["prompt", "negative-prompt"])
def test_a_deleted_input_a_template_names_is_left_in_either_template_and_said(
    tmp_path: Path, where: str
) -> None:
    """A template that names a deleted input is the user's text: left as
    written in the prompt and in the negative prompt alike, and the reply
    says what the import says."""
    path = tmp_path / f"gen_avoid_delete_{where.replace('-', '_')}.py"
    if where == "prompt":
        source = _AVOIDING.replace("PROMPT", '"{in.Subject} and {in.Avoid}"').replace(
            '"no {in.Avoid}"', '"blurry"'
        )
        left = '"{in.Subject} and {in.Avoid}"'
    else:
        source = _AVOIDING.replace("PROMPT", '"{in.Subject}"')
        left = '"no {in.Avoid}"'
    path.write_text(source, encoding="utf-8")
    assert _import(path) is None
    answer = _handle_request(
        {
            "file": str(path),
            "op": "wfpy.deleteEntityPort",
            "args": {"entityType": "Gen", "portDirection": "input", "portName": "Avoid"},
        }
    )
    assert answer.status == "ok", answer.message
    text = path.read_text(encoding="utf-8")
    assert left in text and "Avoid = Port" not in text
    [warning] = answer.diagnostic["warnings"]
    assert warning["code"] == "agent_broken_by_edit"
    raised = _import(path)
    assert raised is not None and "no text input is called 'Avoid'" in str(raised)
    assert warning["message"].endswith(str(raised))


# ── A subclass that has the port as its own ─────────────────────────────

_BASE = """from wfpy import File, Port, agent, connect, workflow


@agent(prompt="{in.Subject}", transport="local", model="fake", options=OPTIONS)
class Gen:
    class Ports:
        Subject = Port[str](direction="in")
        Ref = Port[File](direction="in", ext=".png")
        Mask = Port[File](direction="in", ext=".png")
        Image = Port[File](direction="out", ext=".png")
"""
_BOTH_ROLES = '{"roles": {"Ref": "reference", "Mask": "mask"}, "strength": 0.4}'
_HEIR_DECORATOR = (
    '@agent(prompt="{in.Subject} again", transport="local", model="fake", options=OPTIONS)\n'
)
#: The review's cases: a subclass whose own @agent names a port of its base
#: (by a role, by a placeholder, through ``class Ports(Gen.Ports)``), the
#: port renamed or deleted in the base; a subclass of a subclass; a
#: subclass with no @agent. (file, op, port, new name, what the subclass
#: says after the edit).
_HEIR_CASES = {
    "role-base-renamed": (
        _BASE + "\n\n" + _HEIR_DECORATOR + "class Gen2(Gen):\n    pass\n",
        "renamePort",
        "Ref",
        "Photo",
        '"Photo": "reference"',
    ),
    "base-renamed": (
        _BASE + "\n\n" + _HEIR_DECORATOR + "class Gen2(Gen):\n    pass\n",
        "renamePort",
        "Subject",
        "Topic",
        '"{in.Topic} again"',
    ),
    "ports-base-renamed": (
        _BASE
        + "\n\n"
        + _HEIR_DECORATOR
        + "class Gen2:\n    class Ports(Gen.Ports):\n        pass\n",
        "renamePort",
        "Subject",
        "Topic",
        '"{in.Topic} again"',
    ),
    "roles-of-base-deleted": (
        _BASE + "\n\n" + _HEIR_DECORATOR + "class Gen2(Gen):\n    pass\n",
        "deleteEntityPort",
        "Mask",
        None,
        '{"roles": {"Ref": "reference"}, "strength": 0.4}',
    ),
    "heir-of-a-plain-subclass": (
        _BASE
        + "\n\nclass Mid(Gen):\n    pass\n\n\n"
        + _HEIR_DECORATOR
        + "class Gen3(Mid):\n    pass\n",
        "renamePort",
        "Ref",
        "Photo",
        '"Photo": "reference"',
    ),
    # The base by a top-level alias: the same class for the following and
    # for the check.
    "alias-of-the-base-renamed": (
        _BASE + "\n\nBase = Gen\n\n\n" + _HEIR_DECORATOR + "class Gen2(Base):\n    pass\n",
        "renamePort",
        "Ref",
        "Photo",
        '"Photo": "reference"',
    ),
    "plain-subclass": (
        _BASE + "\n\nclass Other(Gen):\n    pass\n",
        "renamePort",
        "Subject",
        "Topic",
        None,
    ),
}


def _heir_case(tmp_path: Path, case: str) -> tuple[Path, Any]:
    text, op, port, new, _said = _HEIR_CASES[case]
    path = tmp_path / f"gen_heir_{case.replace('-', '_')}.py"
    path.write_text(text.replace("OPTIONS", _BOTH_ROLES), encoding="utf-8")
    assert _import(path) is None
    args: dict[str, Any] = {"portDirection": "input", "portName": port}
    if op == "renamePort":
        args.update(entity="Gen", newValue=new)
    else:
        args["entityType"] = "Gen"
    return path, _handle_request({"file": str(path), "op": f"wfpy.{op}", "args": args})


@pytest.mark.parametrize("case", list(_HEIR_CASES))
def test_an_edit_of_a_base_s_port_follows_it_into_its_subclasses(tmp_path: Path, case: str) -> None:
    """A port renamed or deleted in a class is renamed or deleted where the
    @agent of a subclass in the file names it, the subclass having the port
    as its own: one op, and the file imports (on ``main`` the first case is
    refused for the base's own role, and the others are written and break
    the base or the subclass without a word)."""
    path, answer = _heir_case(tmp_path, case)
    assert answer.status == "ok", answer.message
    assert not (answer.diagnostic or {}).get("warnings")
    assert _import(path) is None
    said = _HEIR_CASES[case][4]
    if said is not None:
        text = path.read_text(encoding="utf-8")
        # The subclass's own decorator, the last of the file.
        assert said in text[text.rindex("@agent(") :]


@pytest.mark.parametrize("case", list(_HEIR_CASES))
def test_a_subclass_an_edit_breaks_is_checked_with_its_bases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    """The check covers the classes an edit can break, not only the one it
    edits: with the subclasses not followed (as on ``main``), the reply says
    what the decorator says of the subclass, made with its base as the edit
    leaves it, in the words of the import's error; of a subclass with no
    @agent it says nothing, and the file imports."""
    from wfpy.rewrite import RewriteEngine

    monkeypatch.setattr(RewriteEngine, "_port_holders", lambda self, cls, port: ([], []))
    path, answer = _heir_case(tmp_path, case)
    assert answer.status == "ok", answer.message
    warnings = (answer.diagnostic or {}).get("warnings") or []
    raised = _import(path)
    if case == "plain-subclass":
        assert warnings == [] and raised is None
        return
    assert raised is not None
    (warning,) = warnings
    assert warning["code"] == "agent_broken_by_edit"
    assert warning["entity"] == ("Gen3" if case == "heir-of-a-plain-subclass" else "Gen2")
    assert warning["message"].endswith(f": {raised}")
    assert warning["exception"] == type(raised).__name__


#: Spellings of the templates the rename follows or leaves, as the tests of
#: the class's own decorator write them.
_SPELLINGS = {
    "as written": ("", ""),
    "side by side": (
        'prompt="{in.Subject} on {in.Place}",',
        'prompt=("{in.Subject} " \'on {in.Place}\' " (Place: {in.Place})"),',
    ),
    "raw and other placeholders": (
        '"no {in.Place}"',
        'r"no {in.Place} {out.Place} {in.Placed}"',
    ),
    "an escape": ('"no {in.Place}"', '"no \\x7bin.Place}"'),
    "both ways": ('"no {in.Place}"', '"no {in.Place} or \\x7bin.Place}"'),
    "an f-string": (
        'prompt="{in.Subject} on {in.Place}"',
        'prompt=f"{{in.Subject}} on {{in.Place}}"',
    ),
}


@pytest.mark.parametrize("spelling", list(_SPELLINGS))
def test_a_subclass_s_decorator_is_followed_as_the_class_s_own(
    tmp_path: Path, spelling: str
) -> None:
    """The decorator of a subclass that has the port as its own is followed
    by the same reading as the class's own: written in any of the
    spellings, it comes out of a rename as the class's own does, and the
    reply says the same of it."""
    old, new = _SPELLINGS[spelling]
    own_source = _TEMPLATED.replace(old, new) if old else _TEMPLATED
    decorator = own_source[own_source.index("@agent(") : own_source.index("class Gen:")]
    heir_source = (
        own_source.replace(decorator, "") + "\n\n" + decorator + "class Gen2(Gen):\n    pass\n"
    )
    answers = []
    for name, source in (("own", own_source), ("heir", heir_source)):
        path = tmp_path / f"gen_spelling_{name}.py"
        path.write_text(source, encoding="utf-8")
        answer = _apply_rename(path, "Place", "Where")
        assert answer.status == "ok", answer.message
        text = path.read_text(encoding="utf-8")
        start = text.index("@agent(")
        written = text[start : text.index("class ", start)]
        said = [
            (w["code"], w["message"].split(":", 1)[1])
            for w in (answer.diagnostic or {}).get("warnings") or []
        ]
        answers.append((written, said, _import(path) is None))
    assert answers[0][0] == answers[1][0]
    assert [code for code, _ in answers[0][1]] == [code for code, _ in answers[1][1]]
    assert answers[0][2] == answers[1][2]


def test_a_subclass_of_a_class_the_edit_breaks_is_not_said(tmp_path: Path) -> None:
    """The import stops at the class the decorator refuses: a subclass of it
    is never made, and the reply says the class's verdict only."""
    path = tmp_path / "gen_heir_of_broken.py"
    path.write_text(
        _BASE.replace("OPTIONS", _BOTH_ROLES)
        + "\n\n"
        + _HEIR_DECORATOR.replace("OPTIONS", _BOTH_ROLES)
        + "class Gen2(Gen):\n    pass\n",
        encoding="utf-8",
    )
    answer = _handle_request(
        {
            "file": str(path),
            "op": "wfpy.updatePortType",
            "args": {
                "entity": "Gen",
                "portDirection": "input",
                "portName": "Ref",
                "newValue": "str",
            },
        }
    )
    assert answer.status == "ok", answer.message
    raised = _import(path)
    assert raised is not None and str(raised).startswith("Gen:")
    (warning,) = answer.diagnostic["warnings"]
    assert warning["code"] == "agent_broken_by_edit" and warning["entity"] == "Gen"
    assert warning["message"].endswith(f": {raised}")
    assert warning["exception"] == type(raised).__name__


def test_a_port_a_subclass_s_action_reads_is_not_deleted(tmp_path: Path) -> None:
    """A deletion is refused while an action reads the port, the action of a
    subclass that has the port as its own too."""
    path = tmp_path / "gen_heir_action.py"
    source = (
        "from wfpy import File, Port, action, task\n\n\n"
        "@task\n"
        "class Gen:\n"
        "    class Ports:\n"
        '        Ref = Port[File](direction="in")\n'
        '        out = Port[str](direction="out")\n\n\n'
        "@task\n"
        "class Gen2(Gen):\n"
        '    @action(consumes={"Ref": 1}, produces={"out": 1})\n'
        "    def go(self, Ref: File) -> dict:\n"
        '        return {"out": str(Ref)}\n'
    )
    path.write_text(source, encoding="utf-8")
    answer = _handle_request(
        {
            "file": str(path),
            "op": "wfpy.deleteEntityPort",
            "args": {"entityType": "Gen", "portDirection": "input", "portName": "Ref"},
        }
    )
    assert answer.status == "error" and answer.diagnostic["code"] == "port_in_use", answer.message
    assert "(the port of Gen2)" in answer.message and answer.diagnostic["action"] == "go"
    assert path.read_text(encoding="utf-8") == source


def test_a_subclass_instance_s_port_is_renamed_in_the_workflow(tmp_path: Path) -> None:
    """An instance of the subclass in a workflow of the file names the port
    as its own: it is renamed with it."""
    path = tmp_path / "gen_heir_instance.py"
    path.write_text(
        _BASE.replace("OPTIONS", _BOTH_ROLES)
        + "\n\n"
        + _HEIR_DECORATOR.replace("OPTIONS", _BOTH_ROLES)
        + "class Gen2(Gen):\n    pass\n\n\n"
        + "@workflow\n"
        + "def flow(text: str, photo: File, mask: File) -> File:\n"
        + "    g = Gen2()\n"
        + "    connect(text, g.Subject)\n"
        + "    connect(photo, g.Ref)\n"
        + "    connect(mask, g.Mask)\n"
        + "    return g.Image\n",
        encoding="utf-8",
    )
    answer = _apply_rename(path, "Ref", "Photo")
    assert answer.status == "ok", answer.message
    text = path.read_text(encoding="utf-8")
    assert "connect(photo, g.Photo)" in text and "g.Ref" not in text
    assert _import(path) is None


def test_a_string_of_a_subclass_the_rename_cannot_follow_refuses_it(tmp_path: Path) -> None:
    """A string of a subclass that is the port's name, which the rename does
    not rewrite (a field's value here), may name the port as its own: the
    rename is refused, as for a string of the class itself."""
    path = tmp_path / "gen_heir_string.py"
    source = (
        _BASE.replace("OPTIONS", _BOTH_ROLES) + '\n\nclass Gen2(Gen):\n    _which: str = "Ref"\n'
    )
    path.write_text(source, encoding="utf-8")
    answer = _apply_rename(path, "Ref", "Photo")
    assert answer.status == "error" and answer.diagnostic["code"] == "port_used_by_name"
    assert path.read_text(encoding="utf-8") == source


# ── Whose port a subclass has ───────────────────────────────────────────

_HOLDER_HEAD = "from wfpy import File, Port, agent, connect, workflow\n\n\n"
_HOLDER_PORTS = (
    '        Subject = Port[str](direction="in")\n'
    '        Ref = Port[File](direction="in", ext=".png")\n'
    '        Image = Port[File](direction="out", ext=".png")\n'
)
_HOLDER_MASK = '        Mask = Port[File](direction="in", ext=".png")\n'
_HOLDER_REF = '        Ref = Port[File](direction="in", ext=".png")\n'
_HOLDER_ROLE = 'options={"roles": {"Ref": "reference"}}'
_HOLDER_MASK_ROLES = 'options={"roles": {"Ref": "reference", "Mask": "mask"}}'
#: The hand edits: (text, its replacement, which occurrence in the text as it
#: is then, or "all").
_ROLE_RENAMED = ('"Ref": "reference"', '"Photo": "reference"')
_PORT_RENAMED = ("        Ref = Port", "        Photo = Port")
_ROLE_DELETED = (_HOLDER_ROLE, 'options={"roles": {}}')


def _holder_class(
    name: str = "Gen",
    bases: str = "",
    body: str = "",
    role: str = _HOLDER_ROLE,
    prompt: str = "{in.Subject}",
) -> str:
    options = f", {role}" if role else ""
    return (
        f'@agent(prompt="{prompt}", transport="local", model="fake"{options})\n'
        f"class {name}{f'({bases})' if bases else ''}:\n"
        f"{body or '    class Ports:' + chr(10) + _HOLDER_PORTS}\n\n"
    )


def _holder_sub(name: str = "Gen2", bases: str = "Gen", **kwargs: Any) -> str:
    kwargs.setdefault("body", "    pass\n")
    kwargs.setdefault("prompt", "{in.Subject} 2")
    return _holder_class(name, bases, **kwargs)


def _holder_flow(instance: str = "g2", cls: str = "Gen2", port: str | None = "Ref") -> str:
    inputs = '{"S": str, "P": File}' if port else '{"S": str}'
    return (
        f'@workflow(inputs={inputs}, outputs={{"Image": File}})\n'
        "def flow() -> None:\n"
        f"    {instance} = {cls}()\n"
        f'    connect("S", {instance}.Subject)\n'
        + (f'    connect("P", {instance}.{port})\n' if port else "")
        + f'    connect({instance}.Image, "Image")\n\n\n'
    )


def _rename(entity: str = "Gen", old: str = "Ref", new: str = "Photo") -> tuple[str, Any]:
    return "renamePort", {
        "entity": entity,
        "portDirection": "input",
        "portName": old,
        "newValue": new,
    }


def _delete(entity: str = "Gen", port: str = "Ref") -> tuple[str, Any]:
    return "deleteEntityPort", {"entityType": entity, "portDirection": "input", "portName": port}


_A_AND_B = _holder_class("A") + _holder_class("B")
_A_AND_B_MASKS = _holder_class(
    "A", body="    class Ports:\n" + _HOLDER_PORTS + _HOLDER_MASK, role=_HOLDER_MASK_ROLES
) + _holder_class(
    "B", body="    class Ports:\n" + _HOLDER_PORTS + _HOLDER_MASK, role=_HOLDER_MASK_ROLES
)
_FROM_GEN = "from @GEN@ import Gen\n"
#: Each case: (the file, other files of the folder by the end of their
#: module's name, the op, then what is written: the hand edit's swaps of the
#: file, or ("refused", the code, the class the refusal names)).
_HOLDER_CASES: dict[str, tuple[str, dict[str, str], tuple[str, Any], Any]] = {
    # C has the Ports of A, its first base: renamed or deleted with A's, left
    # with B's.
    "mi-rename-A": (
        _A_AND_B + _holder_sub("C", "A, B") + _holder_flow("c", "C"),
        {},
        _rename("A"),
        [(*_ROLE_RENAMED, 0), (*_ROLE_RENAMED, 1), (*_PORT_RENAMED, 0), ("c.Ref", "c.Photo", 0)],
    ),
    "mi-rename-B": (
        _A_AND_B + _holder_sub("C", "A, B") + _holder_flow("c", "C"),
        {},
        _rename("B"),
        [(*_ROLE_RENAMED, 1), (*_PORT_RENAMED, 1)],
    ),
    "mi-delete-A": (
        _A_AND_B + _holder_sub("C", "A, B") + _holder_flow("c", "C", None),
        {},
        _delete("A"),
        [(*_ROLE_DELETED, 0), (*_ROLE_DELETED, 1), (_HOLDER_REF, "", 0)],
    ),
    "mi-delete-B": (
        _A_AND_B + _holder_sub("C", "A, B") + _holder_flow("c", "C", None),
        {},
        _delete("B"),
        [(*_ROLE_DELETED, 1), (_HOLDER_REF, "", 1)],
    ),
    "mi-delete-B-mask": (
        _A_AND_B_MASKS + _holder_sub("C", "A, B", role=_HOLDER_MASK_ROLES),
        {},
        _delete("B", "Mask"),
        [('"Ref": "reference", "Mask": "mask"', '"Ref": "reference"', 1), (_HOLDER_MASK, "", 1)],
    ),
    # A Ports bound otherwise than by `class Ports(Gen.Ports)`: another
    # class's is left alone; Gen's own, or an import, is not followed.
    "ports-of-another-renamed": (
        _holder_class()
        + _holder_class("Other", prompt="{in.Subject} other")
        + _holder_sub(body="    Ports = Other.Ports\n")
        + _holder_flow(),
        {},
        _rename(),
        [(*_ROLE_RENAMED, 0), (*_PORT_RENAMED, 0)],
    ),
    "ports-of-another-deleted": (
        _holder_class()
        + _holder_class("Other", prompt="{in.Subject} other")
        + _holder_sub(body="    Ports = Other.Ports\n")
        + _holder_flow(),
        {},
        _delete(),
        [(*_ROLE_DELETED, 0), (_HOLDER_REF, "", 0)],
    ),
    "ports-imported-renamed": (
        _holder_class() + _holder_sub(body="    from @LIB@ import Ports\n") + _holder_flow(),
        {"lib": "from wfpy import File, Port\n\n\nclass Ports:\n" + _HOLDER_PORTS},
        _rename(),
        [(*_ROLE_RENAMED, 0), (*_PORT_RENAMED, 0)],
    ),
    "ports-of-gen-renamed": (
        _holder_class() + _holder_sub(body="    Ports = Gen.Ports\n"),
        {},
        _rename(),
        ("refused", "port_used_by_name", "Gen2"),
    ),
    "ports-of-gen-deleted": (
        _holder_class() + _holder_sub(body="    Ports = Gen.Ports\n"),
        {},
        _delete(),
        ("refused", "port_used_by_name", "Gen2"),
    ),
    # A top-level alias is the class; one bound otherwise is not read.
    "alias-renamed": (
        _holder_class() + "Base = Gen\n\n\n" + _holder_sub(bases="Base") + _holder_flow(),
        {},
        _rename(),
        [(*_ROLE_RENAMED, "all"), (*_PORT_RENAMED, 0), ("g2.Ref", "g2.Photo", 0)],
    ),
    "alias-of-an-alias-renamed": (
        _holder_class()
        + "Base = Gen\nBase2 = Base\n\n\n"
        + _holder_sub(bases="Base2")
        + _holder_flow(),
        {},
        _rename(),
        [(*_ROLE_RENAMED, "all"), (*_PORT_RENAMED, 0), ("g2.Ref", "g2.Photo", 0)],
    ),
    "alias-deleted": (
        _holder_class() + "Base = Gen\n\n\n" + _holder_sub(bases="Base"),
        {},
        _delete(),
        [(*_ROLE_DELETED, "all"), (_HOLDER_REF, "", 0)],
    ),
    "alias-under-if-renamed": (
        _holder_class() + "if True:\n    Base = Gen\n\n\n" + _holder_sub(bases="Base"),
        {},
        _rename(),
        ("refused", "port_used_by_name", "Gen2"),
    ),
    "alias-under-if-deleted": (
        _holder_class() + "if True:\n    Base = Gen\n\n\n" + _holder_sub(bases="Base"),
        {},
        _delete(),
        ("refused", "port_used_by_name", "Gen2"),
    ),
    "alias-bound-twice-renamed": (
        _holder_class() + "Base = Gen\nBase = Gen\n\n\n" + _holder_sub(bases="Base"),
        {},
        _rename(),
        ("refused", "port_used_by_name", "Gen2"),
    ),
    "base-by-attribute-renamed": (
        "import sys\n\n" + _holder_class() + _holder_sub(bases="sys.modules[__name__].Gen"),
        {},
        _rename(),
        ("refused", "port_used_by_name", "Gen2"),
    ),
    "instance-of-an-unread-alias-renamed": (
        _holder_class(role="")
        + "if True:\n    Base = Gen\n\n\n"
        + _holder_sub(bases="Base", role="")
        + _holder_flow(),
        {},
        _rename(),
        ("refused", "port_used_by_name", "Gen2"),
    ),
    "instance-of-an-unread-alias-deleted": (
        _holder_class(role="")
        + "if True:\n    Base = Gen\n\n\n"
        + _holder_sub(bases="Base", role="")
        + _holder_flow(),
        {},
        _delete(),
        ("refused", "port_used_by_name", "Gen2"),
    ),
    "base-defined-twice-renamed": (
        _holder_class()
        + _holder_sub()
        + _holder_class(prompt="{in.Subject} new")
        + _holder_sub("Gen3"),
        {},
        _rename(),
        ("refused", "port_used_by_name", "Gen2"),
    ),
    "base-defined-twice-deleted": (
        _holder_class()
        + _holder_sub()
        + _holder_class(prompt="{in.Subject} new")
        + _holder_sub("Gen3"),
        {},
        _delete(),
        ("refused", "port_used_by_name", "Gen2"),
    ),
    # A base the file does not define may have a Ports: before Gen it may
    # be the subclass's; after Gen it is not.
    "imported-base-before-renamed": (
        "from @LIB@ import Mixin\n\n" + _holder_class() + _holder_sub(bases="Mixin, Gen"),
        {"lib": "class Mixin:\n    pass\n"},
        _rename(),
        ("refused", "port_used_by_name", "Gen2"),
    ),
    "imported-base-after-renamed": (
        "from @LIB@ import Mixin\n\n"
        + _holder_class()
        + _holder_sub(bases="Gen, Mixin")
        + _holder_flow(),
        {"lib": "class Mixin:\n    pass\n"},
        _rename(),
        [(*_ROLE_RENAMED, "all"), (*_PORT_RENAMED, 0), ("g2.Ref", "g2.Photo", 0)],
    ),
    # A Ports derived from Gen's under a condition, or from an alias of Gen
    # the rewrite does not read.
    "ports-under-if-renamed": (
        _holder_class()
        + _holder_sub(body="    if True:\n\n        class Ports(Gen.Ports):\n            pass\n"),
        {},
        _rename(),
        ("refused", "port_used_by_name", "Gen2"),
    ),
    "ports-of-an-unread-alias-renamed": (
        _holder_class()
        + "if True:\n    Base = Gen\n\n\n"
        + _holder_sub(body="    class Ports(Base.Ports):\n        pass\n"),
        {},
        _rename(),
        ("refused", "port_used_by_name", "Gen2"),
    ),
    # Subclasses written in a function above their base, a subclass of a
    # subclass: the base is not bound above them, and they may have the port.
    "subclasses-above-their-base-renamed": (
        _holder_class()
        + "def make():\n"
        + "    class Late(Mid):\n        pass\n\n"
        + '    @agent(prompt="{in.Subject} late", transport="local", model="fake", '
        + _HOLDER_ROLE
        + ")\n"
        + "    class Late2(Late):\n        pass\n\n    return Late2\n\n\n"
        + "class Mid(Gen):\n    pass\n",
        {},
        _rename(),
        ("refused", "port_used_by_name", "Late2"),
    ),
    # A class made in a function from a parameter of the class's name: any
    # class may be its base.
    "subclass-of-a-parameter-renamed": (
        _holder_class()
        + "def make(Gen):\n"
        + '    @agent(prompt="{in.Subject} made", transport="local", model="fake", '
        + _HOLDER_ROLE
        + ")\n"
        + "    class Made(Gen):\n        pass\n\n    return Made\n",
        {},
        _rename(),
        ("refused", "port_used_by_name", "Made"),
    ),
    # A subclass that has the new name as a port of its own.
    "new-name-in-a-subclass": (
        _holder_class()
        + _holder_sub(
            body="    class Ports(Gen.Ports):\n"
            + '        Photo = Port[File](direction="in", ext=".png")\n',
            role='options={"roles": {"Ref": "reference", "Photo": "mask"}}',
        ),
        {},
        _rename(),
        ("refused", "port_exists", "Gen2"),
    ),
    "new-name-a-text-port-of-a-subclass": (
        _holder_class()
        + _holder_sub(
            body="    class Ports(Gen.Ports):\n" + '        Photo = Port[str](direction="in")\n',
            prompt="{in.Subject} {in.Photo}",
        ),
        {},
        _rename(),
        ("refused", "port_exists", "Gen2"),
    ),
    # A subclass that declares the port again has its own: left alone, its
    # own text input and its template with it.
    "port-declared-again-renamed": (
        _holder_class()
        + _holder_sub(
            body="    class Ports(Gen.Ports):\n" + '        Ref = Port[str](direction="in")\n',
            role="",
            prompt="{in.Subject} {in.Ref}",
        ),
        {},
        _rename(),
        [(*_ROLE_RENAMED, 0), (*_PORT_RENAMED, 0)],
    ),
    # A subclass in a file the IDE names, by the name it imports the class.
    "subclass-in-a-named-file-renamed": (
        _holder_class(),
        {
            "other": _HOLDER_HEAD
            + _FROM_GEN
            + "\n\n"
            + _holder_sub("Gen3")
            + _holder_flow("g", "Gen")
        },
        (
            "renamePort",
            {
                **_rename()[1],
                "usedIn": [{"file": "@OTHER@", "workflow": "flow", "instances": ["g"]}],
            },
        ),
        ("refused", "port_used_by_name", "Gen3"),
    ),
    "subclass-in-a-named-file-by-its-module-renamed": (
        _holder_class(),
        {
            "other": _HOLDER_HEAD
            + "import @GEN@\n\n\n"
            + _holder_sub("Gen3", bases="@GEN@.Gen")
            + _holder_flow("g", "@GEN@.Gen")
        },
        (
            "renamePort",
            {
                **_rename()[1],
                "usedIn": [{"file": "@OTHER@", "workflow": "flow", "instances": ["g"]}],
            },
        ),
        ("refused", "port_used_by_name", "Gen3"),
    ),
    "subclass-of-a-subclass-in-a-named-file-renamed": (
        _holder_class(),
        {
            "other": _HOLDER_HEAD
            + _FROM_GEN
            + "\n\nclass Mid(Gen):\n    pass\n\n\n"
            + _holder_sub("Gen3", bases="Mid")
            + _holder_flow("g", "Gen")
        },
        (
            "renamePort",
            {
                **_rename()[1],
                "usedIn": [{"file": "@OTHER@", "workflow": "flow", "instances": ["g"]}],
            },
        ),
        ("refused", "port_used_by_name", "Gen3"),
    ),
    "subclass-in-a-named-file-deleted": (
        _holder_class(),
        {
            "other": _HOLDER_HEAD
            + _FROM_GEN
            + "\n\n"
            + _holder_sub("Gen3")
            + _holder_flow("g", "Gen", None)
        },
        (
            "deleteEntityPort",
            {
                **_delete()[1],
                "usedIn": [{"file": "@OTHER@", "workflow": "flow", "instances": ["g"]}],
            },
        ),
        ("refused", "port_used_by_name", "Gen3"),
    ),
}


def _swapped(text: str, swaps: list[tuple[str, str, Any]]) -> str:
    for old, new, which in swaps:
        if which == "all":
            assert old in text, old
            text = text.replace(old, new)
            continue
        start = -1
        for _ in range(which + 1):
            start = text.index(old, start + 1)
        text = text[:start] + new + text[start + len(old) :]
    return text


def _imports_and_builds(folder: Path, names: list[str]) -> BaseException | None:
    """What importing the modules ``names`` of ``folder`` and building each
    workflow they define raises (None: nothing). No bytecode is written: a
    file and its edit can be of one size and one second."""
    from wfpy.runner import _build_workflow_graph

    sys.path.insert(0, str(folder))
    writes = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    importlib.invalidate_caches()
    try:
        for name in names:
            linecache.cache.pop(str(folder / f"{name}.py"), None)
            module = importlib.import_module(name)
            for value in list(vars(module).values()):
                flow = getattr(value, "_wfpy_workflow", None)
                if flow is not None:
                    _build_workflow_graph(flow)
    except Exception as exc:
        return exc
    finally:
        sys.dont_write_bytecode = writes
        sys.path.remove(str(folder))
        for name in names:
            sys.modules.pop(name, None)
    return None


@pytest.mark.parametrize("case", list(_HOLDER_CASES))
def test_a_subclass_is_followed_where_the_file_shows_whose_port_it_has(
    tmp_path: Path, case: str
) -> None:
    """A rename or a deletion of a port follows it into a subclass whose
    port it is by the method resolution order the file shows (a base
    written by its name or by a top-level alias, a ``Ports`` it inherits or
    derives by ``class Ports(Gen.Ports)``), leaves alone one whose port is
    another class's, and is refused (``port_used_by_name``, naming the
    class) where a subclass that may have it names it: an alias the rewrite
    does not read, a ``Ports`` bound otherwise, a class defined twice, a
    subclass in a file the IDE names. A new name a subclass has is refused
    (``port_exists``). What is written is the hand edit, and the files
    import and build their workflows."""
    text, others, (op, args), expected = _HOLDER_CASES[case]
    stem = f"holder_{case.replace('-', '_')}"
    names = {"@GEN@": stem, **{f"@{key.upper()}@": f"{stem}_{key}" for key in others}}

    def named(source: str) -> str:
        for placeholder, module in names.items():
            source = source.replace(placeholder, module)
        return source

    path = tmp_path / f"{stem}.py"
    files = {path: named(_HOLDER_HEAD + text)}
    for key, source in others.items():
        files[tmp_path / f"{stem}_{key}.py"] = named(source)
    for file, source in files.items():
        file.write_text(source, encoding="utf-8")
    modules = [file.stem for file in files]
    assert _imports_and_builds(tmp_path, modules) is None
    if "usedIn" in args:
        args = {
            **args,
            "usedIn": [
                {**use, "file": str(tmp_path / f"{names[use['file']]}.py")}
                for use in args["usedIn"]
            ],
        }
    answer = _handle_request({"file": str(path), "op": f"wfpy.{op}", "args": args})
    if expected[0] == "refused":
        _refused, code, owner = expected
        assert answer.status == "error" and answer.diagnostic["code"] == code, answer.message
        assert (answer.diagnostic.get("class") or answer.diagnostic["entityType"]) == owner
        assert f"'{owner}'" in answer.message
        for file, source in files.items():
            assert file.read_text(encoding="utf-8") == source
        return
    assert answer.status == "ok", answer.message
    assert path.read_text(encoding="utf-8") == _swapped(files[path], expected)
    for file, source in files.items():
        if file != path:
            assert file.read_text(encoding="utf-8") == source
    assert _imports_and_builds(tmp_path, modules) is None


@pytest.mark.parametrize("owner", ["Gen", "Gen2"])
def test_a_rename_to_a_name_a_role_has_already_is_refused(tmp_path: Path, owner: str) -> None:
    """A role of the new name, in the class's @agent or in that of a class
    that has the port as its own, would leave a dict with the key twice
    (``{"Photo": "reference", "Photo": "mask"}``): the rename is refused
    (``port_exists``), though such a file does not import already."""
    roles = 'options={"roles": {"Ref": "reference", "Photo": "mask"}}'
    text = _HOLDER_HEAD + (
        _holder_class(role=roles) + _holder_sub()
        if owner == "Gen"
        else _holder_class() + _holder_sub(role=roles)
    )
    path = tmp_path / f"holder_role_{owner}.py"
    path.write_text(text, encoding="utf-8")
    answer = _apply_rename(path, "Ref", "Photo")
    assert answer.status == "error" and answer.diagnostic["code"] == "port_exists"
    assert answer.message == f"the @agent of '{owner}' gives 'Photo' a role already"
    assert path.read_text(encoding="utf-8") == text


def test_a_port_created_in_a_base_leaves_a_subclass_s_own_port_of_the_name(
    tmp_path: Path,
) -> None:
    """A port created in a class with a name a subclass declares as its own
    is written, as on ``main``: the subclass's own declaration comes after
    the one it inherits, and it keeps its port and type."""
    path = tmp_path / "holder_created.py"
    path.write_text(
        "from wfpy import Port\n\n\n"
        "class Base:\n    class Ports:\n"
        '        In = Port[str](direction="in")\n\n\n'
        "class Sub(Base):\n    class Ports(Base.Ports):\n"
        '        Photo = Port[int](direction="in")\n',
        encoding="utf-8",
    )
    answer = _handle_request(
        {
            "file": str(path),
            "op": "wfpy.createEntityPort",
            "args": {
                "entityType": "Base",
                "portDirection": "input",
                "portName": "Photo",
                "portType": "str",
            },
        }
    )
    assert answer.status == "ok", answer.message
    namespace: dict[str, Any] = {"__name__": "holder_created"}
    exec(compile(path.read_bytes(), str(path), "exec", dont_inherit=True), namespace)
    assert namespace["Base"].Ports.Photo.port_type is str
    assert namespace["Sub"].Ports.Photo.port_type is int


# ── A port named as what its class's Ports reads ────────────────────────


#: A class whose ports read names of the module: ``Port``, ``File``, ``str``
#: and ``EXT`` (by ``EXT.lower()``, whose ``lower`` is an attribute's name).
_READS = """from wfpy import File, Port

EXT = ".png"


class Box:
    class Ports:
        Subject = Port[str](direction="in")
        Ref = Port[File](direction="in", ext=EXT.lower())
        Image = Port[File](direction="out", ext=".png")
"""


def _port_types(path: Path) -> dict[str, Any]:
    """The type of each port of ``Box.Ports``, as an import of ``path``
    makes it (compiled from the text, as `_import` does)."""
    namespace: dict[str, Any] = {"__name__": f"wfpy_edit_check_{path.stem}"}
    exec(compile(path.read_bytes(), str(path), "exec", dont_inherit=True), namespace)
    ports = namespace["Box"].Ports
    return {
        name: value.port_type
        for name, value in vars(ports).items()
        if not name.startswith("_") and hasattr(value, "port_type")
    }


def _edit_box(path: Path, op: str, port: str, name: str, port_type: str = "str") -> Any:
    side = "output" if port == "Image" else "input"
    if op == "renamePort":
        args: dict[str, Any] = {"entity": "Box", "portName": port, "newValue": name}
    elif op == "updatePortType":
        args = {"entity": "Box", "portName": port, "newValue": port_type}
    else:
        args = {"entityType": "Box", "portName": name, "portType": port_type}
    args["portDirection"] = side
    return _handle_request({"file": str(path), "op": f"wfpy.{op}", "args": args})


@pytest.mark.parametrize(
    ("port", "name", "line"),
    [("Subject", "Port", 9), ("Subject", "File", 9), ("Subject", "EXT", 9), ("Ref", "File", 10)],
)
def test_a_port_named_as_a_name_the_ports_below_it_read_is_refused(
    tmp_path: Path, port: str, name: str, line: int
) -> None:
    """``Port = Port[str](...)`` binds the name the ports below it read: the
    import fails, or reads the port for the module's name. A rename to a
    name a statement below the port reads is refused, as ``renameNode``
    refuses a node's (``name_shadows``)."""
    path = tmp_path / f"box_hides_{port}_{name}.py"
    path.write_text(_READS, encoding="utf-8")
    answer = _edit_box(path, "renamePort", port, name)
    assert answer.status == "error" and answer.diagnostic["code"] == "name_shadows", answer.message
    assert answer.message == (
        f"a port named '{name}' would hide the '{name}' that Box.Ports reads below it "
        f"(line {line}): choose another name"
    )
    assert path.read_text(encoding="utf-8") == _READS


@pytest.mark.parametrize(
    ("op", "port", "name", "port_type"),
    [
        # Read by a statement above the port, or only as an attribute's or a
        # keyword's name: the ports read what they read before.
        ("renamePort", "Image", "File", ""),
        ("renamePort", "Subject", "lower", ""),
        ("renamePort", "Subject", "ext", ""),
        ("renamePort", "Subject", "direction", ""),
        # Appended last: no statement below reads it.
        ("createEntityPort", "", "File", "File"),
        ("createEntityPort", "", "str", "str"),
        ("createEntityPort", "", "Port", "str"),
        ("createEntityPort", "", "EXT", "str"),
    ],
)
def test_a_port_named_as_a_name_read_only_above_it_is_written(
    tmp_path: Path, op: str, port: str, name: str, port_type: str
) -> None:
    """A port named as a name that only statements above it read hides
    nothing: the edit is written, and the import gives every port the type
    it had."""
    path = tmp_path / f"box_{op}_{name}.py"
    path.write_text(_READS, encoding="utf-8")
    before = _port_types(path)
    answer = _edit_box(path, op, port, name, port_type)
    assert answer.status == "ok", answer.message
    after = _port_types(path)
    expected = {(name if key == port else key): value for key, value in before.items()}
    if op == "createEntityPort":
        expected[name] = {"File": File, "str": str}[port_type]
    assert after == expected


def test_the_last_port_of_an_agent_renamed_as_a_name_read_above_it_is_written(
    tmp_path: Path,
) -> None:
    """The review's case: the last port of a generation agent renamed to
    ``File``, which only the ports above it read, is written, and the file
    imports (round 4 refused it)."""
    path = tmp_path / "gen_last_file.py"
    path.write_text(_BASE.replace("OPTIONS", _BOTH_ROLES), encoding="utf-8")
    answer = _apply_rename(path, "Image", "File", side="output")
    assert answer.status == "ok", answer.message
    assert '        File = Port[File](direction="out", ext=".png")\n' in path.read_text(
        encoding="utf-8"
    )
    assert _import(path) is None


_ABOVE = """from wfpy import File, Port


class Box:
    class Ports:
        Top = Port[str](direction="in")
        File = Port[str](direction="in")
        Low = Port[str](direction="in")
        out = Port[int](direction="out")
"""


@pytest.mark.parametrize(
    ("op", "port", "port_type", "hidden"),
    [
        ("createEntityPort", "", "File", "File"),
        ("createEntityPort", "", "list[File]", "File"),
        ("updatePortType", "Low", "File", "File"),
        ("createEntityPort", "", "str", "Port"),
    ],
)
def test_a_port_whose_type_reads_a_port_above_it_is_refused(
    tmp_path: Path, op: str, port: str, port_type: str, hidden: str
) -> None:
    """A new port's statement, appended last, or a port's new type, reads
    the names of the module where no statement of the body above it binds
    them: below a port named ``File``, ``Port[File]`` reads the port. On
    ``main`` the edit is written and the port's type is the port above
    (``PortDescriptor('File', ...)``), without a word; it is refused here
    (``name_shadows``). A port named ``Port`` above makes every new port
    statement read it."""
    source = _ABOVE
    if hidden == "Port":
        source = source.replace(
            '        Top = Port[str](direction="in")\n',
            '        Top = Port[str](direction="in")\n        Port = Port[str](direction="in")\n',
        )
    path = tmp_path / f"box_above_{op}_{hidden}.py"
    path.write_text(source, encoding="utf-8")
    answer = _edit_box(path, op, port, "X", port_type)
    assert answer.status == "error" and answer.diagnostic["code"] == "name_shadows", answer.message
    assert answer.message == (
        f"the port would read the '{hidden}' that Box.Ports binds above it, "
        f"not the module's '{hidden}': rename that one first"
    )
    assert path.read_text(encoding="utf-8") == source


@pytest.mark.parametrize("port", ["Top", "File"])
def test_a_port_whose_type_reads_a_port_below_it_is_retyped(tmp_path: Path, port: str) -> None:
    """A port above the one named ``File``, or that one itself (its value is
    read before its name is bound), reads the module's ``File``: the new
    type is written, and the import gives the port ``wfpy.File``."""
    path = tmp_path / f"box_retyped_{port}.py"
    path.write_text(_ABOVE, encoding="utf-8")
    answer = _edit_box(path, "updatePortType", port, "", "File")
    assert answer.status == "ok", answer.message
    assert _port_types(path)[port] is File


def test_a_port_that_hides_what_the_ports_below_read_is_not_checked(tmp_path: Path) -> None:
    """The check reads ``Port`` and ``File`` as the module's names: a body
    that binds one above a port that reads it is said not read, not taken
    (the import fails)."""
    path = tmp_path / "gen_shadowed.py"
    subject = '        Subject = Port[str](direction="in")\n'
    hiding = '        Port = Port[str](direction="in")\n'
    path.write_text(
        _BASE.replace("OPTIONS", _BOTH_ROLES).replace(subject, hiding + subject),
        encoding="utf-8",
    )
    assert _import(path) is not None
    answer = _apply(path, "steps")
    assert answer.status == "ok", answer.message
    (warning,) = answer.diagnostic["warnings"]
    assert warning["code"] == "unchecked_agent"
    assert "Gen.Ports.Subject reads Port, a port of Gen.Ports above it" in warning["message"]


# ── What the review's mutants of the second round left untested ─────────


def test_an_op_that_raises_leaves_the_other_files_it_edited_as_they_were(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A rename that follows its port into other files and fails in the
    second leaves the first as it was in the engine too, not only on disk
    (`_checks_agents` puts the companions back)."""
    from wfpy.rewrite import RewriteEngine, RewriteError, load_module

    (tmp_path / "gen_lib.py").write_text(_PLAIN, encoding="utf-8")
    flows = []
    for name in ("flow_one", "flow_two"):
        flow = tmp_path / f"{name}.py"
        flow.write_text(
            "from wfpy import connect, workflow\n\nfrom gen_lib import Gen\n\n\n"
            '@workflow(inputs={"Subject": str})\n'
            f"def {name}() -> None:\n"
            "    g = Gen()\n"
            '    connect("Subject", g.Subject)\n',
            encoding="utf-8",
        )
        flows.append({"file": str(flow), "workflow": name, "instances": ["g"]})
    path = tmp_path / "gen_lib.py"
    module, text, _revision = load_module(str(path))
    engine = RewriteEngine(str(path), module, text)
    real = RewriteEngine._set_module
    calls: list[str] = []

    def second_fails(self: RewriteEngine, *args: Any, **kwargs: Any) -> Any:
        # The class's own file first, then the others, one by one.
        if self is not engine:
            calls.append(self.file_path)
            if len(calls) == 2:
                raise RewriteError(message="the second file fails", diagnostic={"code": "test"})
        return real(self, *args, **kwargs)

    monkeypatch.setattr(RewriteEngine, "_set_module", second_fails)
    with pytest.raises(RewriteError):
        engine.rename_port(
            entity="Gen", portDirection="input", portName="Subject", newValue="Topic", usedIn=flows
        )
    assert len(calls) == 2
    assert engine.module.code == _PLAIN and not engine._updated
    assert engine.changed_companions() == []
    # Every other file the engine holds is as the file is.
    for companion in engine.__dict__.get("_companions", {}).values():
        assert companion.module.code == Path(companion.file_path).read_text(encoding="utf-8")
    # The next op reads them again, and renames.
    monkeypatch.setattr(RewriteEngine, "_set_module", real)
    engine.rename_port(
        entity="Gen", portDirection="input", portName="Subject", newValue="Topic", usedIn=flows
    )
    assert sorted(Path(e.file_path).name for e in engine.changed_companions()) == [
        "flow_one.py",
        "flow_two.py",
    ]
    assert all("g.Topic" in e.module.code for e in engine.changed_companions())


# ── What the review's mutants of the third round left untested ──────────


def test_an_op_that_raises_puts_back_the_files_an_earlier_op_edited(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An engine that lives across ops (the sidecar's session): a rename
    into two other files that succeeds, then one that fails in the second
    file after it renamed in the first. The other files are put back to
    what the first op left in them, not dropped and not left half renamed,
    and saving writes the first op's rename only."""
    from wfpy.rewrite import RewriteEngine, RewriteError, load_module

    path = tmp_path / "gen_kept.py"
    path.write_text(_PLAIN, encoding="utf-8")
    flows = []
    for name in ("flow_one", "flow_two"):
        flow = tmp_path / f"{name}.py"
        flow.write_text(
            "from wfpy import connect, workflow\n\nfrom gen_kept import Gen\n\n\n"
            '@workflow(inputs={"Subject": str})\n'
            f"def {name}() -> None:\n"
            "    g = Gen()\n"
            '    connect("Subject", g.Subject)\n',
            encoding="utf-8",
        )
        flows.append({"file": str(flow), "workflow": name, "instances": ["g"]})
    module, text, _revision = load_module(str(path))
    engine = RewriteEngine(str(path), module, text)
    engine.rename_port(
        entity="Gen", portDirection="input", portName="Subject", newValue="Topic", usedIn=flows
    )
    first = {Path(e.file_path).name: e.module.code for e in engine.changed_companions()}
    assert sorted(first) == ["flow_one.py", "flow_two.py"]
    assert all("g.Topic" in code for code in first.values())
    real = RewriteEngine._set_module
    calls: list[str] = []

    def second_fails(self: RewriteEngine, *args: Any, **kwargs: Any) -> Any:
        if self is not engine:
            calls.append(self.file_path)
            if len(calls) == 2:
                raise RewriteError(message="the second file fails", diagnostic={"code": "test"})
        return real(self, *args, **kwargs)

    monkeypatch.setattr(RewriteEngine, "_set_module", second_fails)
    with pytest.raises(RewriteError):
        engine.rename_port(
            entity="Gen", portDirection="input", portName="Topic", newValue="Theme", usedIn=flows
        )
    monkeypatch.setattr(RewriteEngine, "_set_module", real)
    assert len(calls) == 2
    assert "Topic = Port[str]" in engine.module.code and "Theme" not in engine.module.code
    # Each other file as the first op left it, in the engine and as saved.
    kept = {Path(e.file_path).name: e.module.code for e in engine.changed_companions()}
    assert kept == first
    engine.save()
    for name, code in first.items():
        assert (tmp_path / name).read_text(encoding="utf-8") == code
    assert "Topic = Port[str]" in path.read_text(encoding="utf-8")


def test_the_runtime_reads_a_file_again_when_it_changes(tmp_path: Path) -> None:
    """The text a class's source is read from (`_source_text.parsed`) is
    read again once the file changes."""
    from wfpy._source_text import parsed

    path = tmp_path / "gen_changes.py"
    path.write_text("A = 1\n", encoding="utf-8")
    first = parsed(str(path))
    assert first is not None and first[0] == "A = 1\n"
    path.write_text("A = 22\n", encoding="utf-8")
    again = parsed(str(path))
    assert again is not None and again[0] == "A = 22\n"


_IMAGE_IN = _PLAIN.replace(
    'Subject = Port[str](direction="in")',
    'Subject = Port[str](direction="in")\n        Photo = Port[File](direction="in", ext=".png")',
)
#: An edit that is refused, and the field it is of: ``argument``, and the
#: ``option`` of ``options``. The last text is what of the refusal names it.
_PLACES: dict[str, tuple[str, dict[str, str], tuple[str, str | None], str]] = {
    "steps": (_PLAIN, {"options": '{"steps": 0}'}, ("options", "steps"), "option 'steps'"),
    "no-such-option": (_PLAIN, {"options": '{"stepz": 3}'}, ("options", "stepz"), "'stepz'"),
    "for-a-video": (_PLAIN, {"options": '{"fps": 8}'}, ("options", "fps"), "option 'fps'"),
    "extra": (_PLAIN, {"options": '{"extra": {"a b": 1}}'}, ("options", "extra"), "['extra']"),
    "loras": (_PLAIN, {"options": '{"loras": {"ink": 99}}'}, ("options", "loras"), "['loras']"),
    "strength": (_PLAIN, {"options": '{"strength": 0.5}'}, ("options", "strength"), "'strength'"),
    "roles": (
        _PLAIN, {"options": '{"roles": {"Nope": "mask"}}'}, ("options", "roles"), "['roles']"),
    "a-mask-alone": (
        _IMAGE_IN, {"options": '{"roles": {"Photo": "mask"}}'}, ("options", "roles"),
        "role 'mask'"),
    "negative": (
        _PLAIN, {"options": '{"negative_prompt": "{in.Nope}"}'}, ("options", "negative_prompt"),
        "the negative_prompt names"),
    "not-a-dict": (_PLAIN, {"options": "[1]"}, ("options", None), "options= must be a dict"),
    "prompt": (_PLAIN, {"prompt": '"{in.Nope}, ink"'}, ("prompt", None), "the prompt names"),
    "prompt-typo": (_PLAIN, {"prompt": '"{in Subject}"'}, ("prompt", None), "the prompt has"),
    "skill": (_PLAIN, {"skill": '"ink"'}, ("skill", None), "remove skill="),
    "an-editor-s-spelling": (_PLAIN, {"claudeAgent": '"a"'}, ("claudeAgent", None), "claudeAgent="),
    "model": (_PLAIN, {"model": '""'}, ("model", None), "needs model="),
    "no-prompt": (
        _PLAIN, {"prompt": '""', "options": '{"negative_prompt": "{in.Subject}"}'},
        ("prompt", None), "the prompt is blank"),
    "a-prompt-dropped": (
        _PLAIN, {"usePrompt": "False", "options": '{"negative_prompt": "{in.Subject}"}'},
        ("usePrompt", None), "usePrompt=False drops the prompt"),
    "transport": (
        _PLAIN.replace(".png", ".mp4"), {"transport": '"http-media"'}, ("transport", None),
        "runs on transport='local'"),
    "another-transport": (_PLAIN, {"transport": '"acp"'}, ("options", None), "options= is for"),
    "no-such-transport": (
        _PLAIN, {"transport": '"nope"'}, ("transport", None), "wfpy has no transport 'nope'. The "),
    "context": (
        _PLAIN, {"contextBudget": '"abc"'}, ("contextBudget", None),
        "contextBudget= must be a whole number, not 'abc'"),
    "time": (_PLAIN, {"timeoutMs": "[1]"}, ("timeoutMs", None), "must be a whole number, not [1]"),
    "firings": (
        _PLAIN, {"fireableWithoutInput": '"x"'}, ("fireableWithoutInput", None), "whole number"),
    "repairs": (
        _PLAIN, {"lspMaxRepairAttempts": '"x"'}, ("lspMaxRepairAttempts", None), "whole number"),
    "validators": (
        _PLAIN, {"outputValidators": '[{"kind": "lsp", "server": "x"}]'},
        ("outputValidators", None), "an entry of outputValidators= has no 'cmd'"),
    "validators-in-python-s-spelling": (
        _PLAIN, {"output_validators": '[{"kind": "lsp"}]'}, ("output_validators", None),
        "an entry of output_validators= has no 'cmd'"),
    "lsp": (_PLAIN, {"lspServers": '["clangd"]'}, ("lspServers", None), "string ind"),
    "http-endpoint": (
        _PLAIN, {"transport": '"http-media"', "endpoint": '"ftp://x"', "options": "{}"},
        ("endpoint", None), "endpoint="),
    "http-api": (
        _PLAIN, {"transport": '"http-media"', "options": '{"api": "nope"}'}, ("options", "api"),
        "option 'api'"),
    "http-option": (
        _PLAIN, {"transport": '"http-media"', "options": '{"api": "openai", "steps": 3}'},
        ("options", "steps"), "option 'steps' is not taken by"),
}  # fmt: skip


@pytest.mark.parametrize("case", list(_PLACES))
def test_a_refused_edit_says_the_field_it_is_of(tmp_path: Path, case: str) -> None:
    """An editor shows the refusal beside that field: `diagnostic` says the
    ``argument`` as the edit spelled it, and the ``option`` where it is of
    one, and no other where the refusal is of the whole argument."""
    source, updates, (argument, option), names = _PLACES[case]
    path = tmp_path / f"gen_place_{case.replace('-', '_')}.py"
    path.write_text(source, encoding="utf-8")
    op, args = _merge_args(**updates)
    answer = _handle_request({"file": str(path), "op": f"wfpy.{op}", "args": args})
    assert (answer.status, answer.diagnostic["code"]) == ("error", "invalid_agent"), answer.message
    assert names in answer.message, answer.message
    said = answer.diagnostic
    assert (said["argument"], said.get("option")) == (argument, option), answer.message
    assert ("option" in said) is (option is not None)


@pytest.mark.parametrize(
    ("updates", "argument"),
    [({"prompt": '"ink'}, "prompt"), ({"claudeAgent": "a b"}, "claudeAgent"),
     ({"options": '{"steps": '}, "options")],
)  # fmt: skip
def test_a_value_that_is_not_python_says_its_argument(
    tmp_path: Path, updates: dict[str, str], argument: str
) -> None:
    path = tmp_path / "gen_not_python.py"
    path.write_text(_PLAIN, encoding="utf-8")
    op, args = _merge_args(**updates)
    answer = _handle_request({"file": str(path), "op": f"wfpy.{op}", "args": args})
    assert answer.diagnostic["code"] == "invalid_expression"
    assert answer.diagnostic["argument"] == argument
    assert f"the value of {argument} on @agent" in answer.message
    # The refusal of a whole decorator that is no Python is of no argument.
    op, args = _whole("@agent(prompt=")
    answer = _handle_request({"file": str(path), "op": f"wfpy.{op}", "args": args})
    assert answer.diagnostic["code"] == "invalid_expression"
    assert "argument" not in answer.diagnostic


@pytest.mark.parametrize(
    "argument",
    ["mcp_servers", "mcpServers", "mcp_server_configs", "mcpServerConfigs", "lsp_servers",
     "lspServers", "output_validators", "outputValidators"],
)  # fmt: skip
def test_an_entry_that_lacks_what_it_needs_is_of_its_argument(argument: str) -> None:
    """An edit writes some of these in another way, or not at all: the file
    may have any of them."""
    from wfpy import Port, agent

    class Asks:
        class Ports:
            Out = Port[str](direction="out")

    with pytest.raises(ValueError, match=f"^an entry of {argument}= has no '") as refused:
        agent(prompt="x", **{argument: [{"kind": "lsp"}]})(Asks)
    assert (refused.value.refused_argument, refused.value.refused_option) == (argument, None)  # type: ignore[attr-defined]


def test_a_refusal_of_the_ports_is_of_no_argument(tmp_path: Path) -> None:
    """What no field of the decorator mends names none: an editor says it at
    the top of the card."""
    source = _PLAIN.replace('transport="local", model="fake", options={"steps": 2}', "")
    source = source.replace(", )", ")").replace('ext=".png"', 'ext=".md"')
    path = tmp_path / "gen_ports.py"
    path.write_text(source, encoding="utf-8")
    op, args = _merge_args(transport='"local"', model='"fake"')
    answer = _handle_request({"file": str(path), "op": f"wfpy.{op}", "args": args})
    assert answer.diagnostic["code"] == "invalid_agent", answer.message
    assert "every output port must be" in answer.message
    assert not {"argument", "option"} & set(answer.diagnostic)
