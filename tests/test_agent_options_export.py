"""A generation agent's options and fields, in the graph and back into the file.

Three documents describe a workflow's graph: the runtime's export (`wfpy
plan --format graph`), the sidecar's static export
(`RewriteEngine.export_workflow_graph`) and the document of a file that does
not import (`_static_plan`, which `--best-effort` gives, as does the partial
builder for such a file). Of an `@agent(transport="local", ...)` each says,
in `meta.agent`, its transport, model, options, kind and limit, and where a
static reading cannot know a value it says so (`expressions`, `unread`)
rather than guessing. The runtime's export also gives `options` as an
argument of the `agent` annotation, as JSON, which an editor edits and the
sidecar writes back (`mergeDefinitionAnnotationArgs`). These tests hold the
three documents to each other on the forms no example writes, and the round
trip from the source to an edit in JSON and back.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Iterator

import pytest

from wfpy._graph_export import export_graph_json
from wfpy._static_plan import static_graph_document
from wfpy.cli import _find_workflows, _load_module
from wfpy.partial import build_partial_graph
from wfpy.rewrite import RewriteEngine, RewriteError, load_drawable_module, load_module
from wfpy.runner import _build_workflow_graph
from wfpy.sidecar import _handle_request

AGENTS = '''"""An agent class another file imports."""

from wfpy import File, Port, agent


@agent(prompt="{in.Subject}, ink", transport="local", model="fake", options={"steps": 3})
class Imported:
    class Ports:
        Subject = Port[str](direction="in")
        Image = Port[File](direction="out", ext=".webp")
'''

PORTS = """    class Ports:
        Subject = Port[str](direction="in")
        Image = Port[File](direction="out", ext=".png")
"""

FORMS = (
    '''"""Every form of a generation agent that an example does not write."""

from wfpy import File, Port, agent, connect, if_, loop, workflow

from gen_forms_agents import Imported

MODEL = "fake"
TRANSPORT = "local"
EXT = ".png"
OPTS = {"size": "64x64", "steps": 4}
BASE = {"steps": 2}
COMMON = {"transport": "local", "model": "fake"}
SIDE = 32


@agent(prompt="{in.Subject}", transport="local", model=MODEL, options=OPTS)
class ByName:
'''
    + PORTS
    + """

@agent(prompt="{in.Subject}", transport="local", model="fake", options=dict(size="64x64", steps=4))
class ByCall:
"""
    + PORTS
    + """

@agent(prompt="{in.Subject}", transport="local", model="fake", options={**BASE, "seed": 1})
class SpreadInside:
"""
    + PORTS
    + """

@agent(prompt="{in.Subject}", **COMMON)
class SpreadDecorator:
"""
    + PORTS
    + """

@agent(
    prompt="{in.Subject}",
    transport="local",
    model="fake",
    options={"size": f"{SIDE}x{SIDE}", "seed": 2},
)
class Computed:
"""
    + PORTS
    + """

@agent(
    prompt="{in.Subject}",
    transport="local",
    model="fake",
    timeoutMs=90000,
    timeout_ms=1000,
    use_prompt=True,
    usePrompt=True,
    options={"steps": 5},
)
class Spellings:
"""
    + PORTS
    + """

@agent(prompt="{in.Subject}", transport=TRANSPORT, model="fake")
class TransportByName:
"""
    + PORTS
    + """

@agent(prompt="{in.Subject}", transport="local", model="fake")
class ExtByName:
    class Ports:
        Subject = Port[str](direction="in")
        Image = Port[File](direction="out", ext=EXT)


@agent(prompt="{in.Subject}, clip", transport="local", model=MODEL)
class Clip:
    class Ports:
        Subject = Port[str](direction="in")
        Clip = Port[File](direction="out", ext=".gif")


@agent(prompt="{in.Subject}")
class Talk:
    class Ports:
        Subject = Port[str](direction="in")
        Out = Port[str](direction="out")


@workflow(inputs={"Subject": str}, outputs={"Image": File})
def child() -> None:
    inner = ByName()
    connect("Subject", inner.Subject)
    connect(inner.Image, "Image")


@workflow(inputs={"Subject": str})
def forms() -> None:
    by_name, by_call, spread_inside = ByName(), ByCall(), SpreadInside()
    spread_decorator, computed, spellings = SpreadDecorator(), Computed(), Spellings()
    transport_by_name, ext_by_name = TransportByName(), ExtByName()
    imported, clip, talk, nested = Imported(), Clip(), Talk(), child()
    for node in (by_name, by_call, spread_inside, spread_decorator, computed, spellings):
        connect("Subject", node.Subject)
    for node in (transport_by_name, ext_by_name, imported, clip, talk, nested):
        connect("Subject", node.Subject)
    stream = loop(["a", "b"])
    with stream:
        in_loop = ByName()
        connect(stream.item, in_loop.Subject)
    cond = if_(True)
    with cond.then:
        in_if = Clip()
        connect("Subject", in_if.Subject)
"""
)

CUT = (
    """from wfpy import File, Port, agent, connect, workflow


@agent(
    prompt="{in.Subject}",
    transport="local",
    model="fake",
    options={"size": "64x64", "steps": 4
)
class Cut:
"""
    + PORTS
    + """

@agent(prompt="{in.Subject}", transport="local", model="fake", options={"steps": 4})
class Whole:
"""
    + PORTS
    + """

@workflow(inputs={"Subject": str})
def cut() -> None:
    a, b = Cut(), Whole()
    connect("Subject", a.Subject)
    connect("Subject", b.Subject)
"""
)

_IMAGE = {"transport": "local", "kind": "image"}
_BY_KIND = {"timeoutMs": 600_000, "timeoutFrom": "kind"}
_OPTS = {"size": "64x64", "steps": 4}

#: What each document says of each node of `forms` (and of `child`'s
#: `inner`): the runtime's, then the static reading's, which the sidecar's
#: export and the document of a file that does not import both give.
EXPECTED: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {
    "by_name": (
        {
            "prompt": "{in.Subject}",
            "model": "fake",
            **_IMAGE,
            "options": _OPTS,
            **_BY_KIND,
            "expressions": {"model": "MODEL", "options": "OPTS"},
        },
        {
            "prompt": "{in.Subject}",
            **_IMAGE,
            **_BY_KIND,
            "expressions": {"model": "MODEL", "options": "OPTS"},
        },
    ),
    "by_call": (
        {
            "prompt": "{in.Subject}",
            "model": "fake",
            **_IMAGE,
            "options": _OPTS,
            **_BY_KIND,
            "expressions": {"options": 'dict(size="64x64", steps=4)'},
        },
        {
            "prompt": "{in.Subject}",
            "model": "fake",
            **_IMAGE,
            **_BY_KIND,
            "expressions": {"options": 'dict(size="64x64", steps=4)'},
        },
    ),
    "spread_inside": (
        {
            "prompt": "{in.Subject}",
            "model": "fake",
            **_IMAGE,
            "options": {"steps": 2, "seed": 1},
            **_BY_KIND,
            "expressions": {"options": '{**BASE, "seed": 1}'},
        },
        {
            "prompt": "{in.Subject}",
            "model": "fake",
            **_IMAGE,
            **_BY_KIND,
            "expressions": {"options": '{**BASE, "seed": 1}'},
        },
    ),
    "spread_decorator": (
        # The decorator records that the spread gave no limit; the source
        # does not say it.
        {
            "prompt": "{in.Subject}",
            "model": "fake",
            **_IMAGE,
            "options": None,
            **_BY_KIND,
            "expressions": {
                "model": "**COMMON",
                "transport": "**COMMON",
                "options": "**COMMON",
                "timeoutMs": "**COMMON",
            },
        },
        # Not known to be a generation agent: its prompt, and what is not read.
        {"prompt": "{in.Subject}", "expressions": {"model": "**COMMON", "transport": "**COMMON"}},
    ),
    "computed": (
        {
            "prompt": "{in.Subject}",
            "model": "fake",
            **_IMAGE,
            "options": {"size": "32x32", "seed": 2},
            **_BY_KIND,
            "expressions": {"options": '{"size": f"{SIDE}x{SIDE}", "seed": 2}'},
        },
        {
            "prompt": "{in.Subject}",
            "model": "fake",
            **_IMAGE,
            **_BY_KIND,
            "expressions": {"options": '{"size": f"{SIDE}x{SIDE}", "seed": 2}'},
        },
    ),
    "spellings": (
        # `timeoutMs` beside `timeout_ms`: the camelCase one, as the decorator reads them.
        {
            "prompt": "{in.Subject}",
            "model": "fake",
            **_IMAGE,
            "options": {"steps": 5},
            "timeoutMs": 90_000,
            "timeoutFrom": "decorator",
        },
    )
    * 2,
    "transport_by_name": (
        {
            "prompt": "{in.Subject}",
            "model": "fake",
            **_IMAGE,
            "options": None,
            **_BY_KIND,
            "expressions": {"transport": "TRANSPORT"},
        },
        {"prompt": "{in.Subject}", "model": "fake", "expressions": {"transport": "TRANSPORT"}},
    ),
    "ext_by_name": (
        {"prompt": "{in.Subject}", "model": "fake", **_IMAGE, "options": None, **_BY_KIND},
        # The limit is the kind's, and the kind is not read: no limit is said.
        {
            "prompt": "{in.Subject}",
            "model": "fake",
            "transport": "local",
            "options": None,
            "timeoutFrom": "kind",
            "expressions": {"kind": "Image: ext=EXT"},
        },
    ),
    "imported": (
        {
            "prompt": "{in.Subject}, ink",
            "model": "fake",
            **_IMAGE,
            "options": {"steps": 3},
            **_BY_KIND,
        },
    )
    * 2,
    "clip": (
        {
            "prompt": "{in.Subject}, clip",
            "model": "fake",
            "transport": "local",
            "kind": "video",
            "options": None,
            "timeoutMs": 3_600_000,
            "timeoutFrom": "kind",
            "expressions": {"model": "MODEL"},
        },
        {
            "prompt": "{in.Subject}, clip",
            "transport": "local",
            "kind": "video",
            "options": None,
            "timeoutMs": 3_600_000,
            "timeoutFrom": "kind",
            "expressions": {"model": "MODEL"},
        },
    ),
    # A conversing agent: its prompt and model, as before.
    "talk": ({"prompt": "{in.Subject}", "model": None},) * 2,
}
EXPECTED["in_loop"] = EXPECTED["inner"] = EXPECTED["by_name"]
EXPECTED["in_if"] = EXPECTED["clip"]


@pytest.fixture
def project(tmp_path: Path) -> Iterator[Path]:
    (tmp_path / "gen_forms_agents.py").write_text(AGENTS, encoding="utf-8")
    (tmp_path / "gen_forms.py").write_text(FORMS, encoding="utf-8")
    (tmp_path / "gen_cut.py").write_text(CUT, encoding="utf-8")
    yield tmp_path
    for name in ("gen_forms_agents", "gen_forms"):
        sys.modules.pop(name, None)


def _by_label(document: dict[str, Any]) -> dict[str, Any]:
    return {
        node["label"]: (node.get("meta") or {}).get("agent") for node in document["graph"]["nodes"]
    }


def _runtime(path: Path, workflow: str) -> dict[str, Any]:
    module = _load_module(str(path))
    return export_graph_json(
        _build_workflow_graph(_find_workflows(module)[workflow]._wfpy_workflow)
    )


def _sidecar(path: Path, workflow: str) -> dict[str, Any]:
    response = _handle_request(
        {"file": str(path), "op": "wfpy.exportGraph", "args": {"workflow": workflow}}
    )
    assert response.status == "ok", response.message
    graph: dict[str, Any] = response.diagnostic["graph"]
    return graph


def _sidecar_by_id(graph: dict[str, Any]) -> dict[str, Any]:
    return {node["id"]: (node.get("metadata") or {}).get("agent") for node in graph["nodes"]}


@pytest.mark.parametrize("workflow", ["forms", "child"])
def test_the_three_documents_say_what_each_can_know_of_each_form(
    project: Path, workflow: str
) -> None:
    path = project / "gen_forms.py"
    runtime = _by_label(_runtime(path, workflow))
    static = _by_label(
        static_graph_document(str(path), workflow, RuntimeError("not imported")) or {}
    )
    sidecar = _sidecar_by_id(_sidecar(path, workflow))
    agents = {label for label, said in runtime.items() if said is not None}
    assert agents == {label for label, said in static.items() if said is not None}
    assert agents == {node for node, said in sidecar.items() if said is not None}
    assert agents == ({"inner"} if workflow == "child" else set(EXPECTED) - {"inner"})
    for label in agents:
        said_at_run, said_from_source = EXPECTED[label]
        assert runtime[label] == said_at_run, label
        assert static[label] == said_from_source, label
        assert sidecar[label] == said_from_source, label
        # Where the static reading says a value, it is the runtime's.
        for key, value in said_from_source.items():
            if key != "expressions":
                assert said_at_run[key] == value, (label, key)
    # The annotation an editor draws the card from: the runtime's, argument
    # by argument, or not given (`_agent_source.static_annotation`).
    real = _arguments_by_label(_runtime(path, workflow))
    drawn = _arguments_by_label(
        static_graph_document(str(path), workflow, RuntimeError("not imported")) or {}
    )
    graph = _sidecar(path, workflow)
    by_id = {
        node["id"]: next(
            (
                a.get("arguments")
                for a in node["metadata"]["definitionAnnotations"]
                if a["name"] == "agent"
            ),
            None,
        )
        for node in graph["nodes"]
        if (node.get("metadata") or {}).get("definitionAnnotations")
    }
    whole = set()
    for label in agents:
        assert by_id[label] == drawn[label], label
        if drawn[label] is None:
            continue
        said = {a["name"]: a["value"] for a in drawn[label]}
        at_run = {a["name"]: a["value"] for a in real[label]}
        if "usePrompt" in said:
            assert drawn[label] == real[label], label
            whole.add(label)
        for name, value in said.items():
            assert at_run[name] == value, (label, name)
    assert whole == (MADE & agents), whole


#: The instances of the forms whose class the check makes: the static
#: annotation of each is the runtime's whole. The others' classes have an
#: argument it does not read (options from a name bound to a dict, a call,
#: a spread, an f-string), or are defined in the workflow function.
MADE = {"clip", "ext_by_name", "imported", "in_if", "spellings", "talk", "transport_by_name"}


def _arguments_by_label(document: dict[str, Any]) -> dict[str, Any]:
    return {
        node["label"]: next(
            (
                a.get("arguments")
                for a in node["meta"].get("definitionAnnotations", [])
                if a["name"] == "agent"
            ),
            None,
        )
        for node in document["graph"]["nodes"]
        if node["kind"] == "agent"
    }


def test_the_sidecar_s_nested_graph_says_the_same_of_a_nested_agent(project: Path) -> None:
    graph = _sidecar(project / "gen_forms.py", "forms")
    nested = next(child for child in graph["children"] if child["instance"] == "nested")
    assert _sidecar_by_id(nested["graph"])["inner"] == EXPECTED["inner"][1]


#: The class of each instance of `forms`.
_CLASS_OF = {
    "by_name": "ByName",
    "by_call": "ByCall",
    "spread_inside": "SpreadInside",
    "spread_decorator": "SpreadDecorator",
    "computed": "Computed",
    "spellings": "Spellings",
    "transport_by_name": "TransportByName",
    "ext_by_name": "ExtByName",
    "imported": "Imported",
    "clip": "Clip",
    "talk": "Talk",
    "in_loop": "ByName",
    "in_if": "Clip",
}


def test_the_partial_builder_of_a_file_that_imports_says_what_the_decorator_made(
    project: Path,
) -> None:
    """The partial builder of a file that imports draws its agents from the
    classes the import made: what it says of each is what the decorator
    holds (`AgentSpec`, `TaskMeta.agent_timeout_from`, the output ports)."""
    broken = project / "gen_forms_broken.py"
    broken.write_text(FORMS + "    connect(by_name.Nowhere, talk.Subject)\n", encoding="utf-8")
    try:
        drawn = build_partial_graph(str(broken), "forms", AttributeError("Nowhere"))
        # The classes an import of the file makes: the decorator's, as the
        # builder's own import made them.
        module = _load_module(str(broken))
        classes = {label: getattr(module, name) for label, name in _CLASS_OF.items()}
    finally:
        sys.modules.pop("gen_forms_broken", None)
    assert drawn.get("partial") is True
    said = _by_label(drawn)
    assert {label for label, agent in said.items() if agent is not None} == set(_CLASS_OF)
    for label, cls in classes.items():
        meta, spec = cls._wfpy_meta, cls._wfpy_meta.agent_spec
        agent = said[label]
        assert (agent["prompt"], agent["model"]) == (spec.prompt, spec.model), label
        if spec.transport != "local":
            assert set(agent) <= {"prompt", "model", "expressions"}, label
            continue
        exts = {str(port.ext).lower() for port in meta.output_ports.values()}
        kind = "video" if exts <= {".gif", ".mp4"} else "image"
        assert agent["transport"] == spec.transport, label
        assert agent["kind"] == kind, label
        assert agent["options"] == spec.options, label
        assert agent["timeoutMs"] == spec.timeout_ms, label
        assert agent["timeoutFrom"] == meta.agent_timeout_from, label
        # What the source writes as an expression, it says as the source does.
        assert agent.get("expressions") == EXPECTED[label][0].get("expressions"), label


def test_a_decorator_a_syntax_fault_cuts_is_said_unread(project: Path) -> None:
    path = project / "gen_cut.py"
    with pytest.raises(SyntaxError) as err:
        compile(path.read_text(encoding="utf-8"), str(path), "exec")
    drawn = build_partial_graph(str(path), "cut", err.value)
    sidecar = _sidecar_by_id(_sidecar(path, "cut"))
    static = static_graph_document(str(path), "cut", err.value)
    assert static is not None
    for document in (_by_label(drawn), _by_label(static), sidecar):
        assert set(document["a"]) == {"unread"}
        assert document["a"]["unread"].startswith("line 4: SyntaxError: ")
        assert document["b"] == {
            "prompt": "{in.Subject}",
            "model": "fake",
            **_IMAGE,
            "options": {"steps": 4},
            **_BY_KIND,
        }


def test_options_are_an_argument_of_the_agent_annotation_as_json(project: Path) -> None:
    document = _runtime(project / "gen_forms.py", "forms")
    arguments = {
        node["label"]: {
            a["name"]: a["value"] for a in node["meta"]["definitionAnnotations"][0]["arguments"]
        }
        for node in document["graph"]["nodes"]
        if node["kind"] == "agent"
    }
    assert json.loads(arguments["by_name"]["options"]) == _OPTS
    assert json.loads(arguments["spread_inside"]["options"]) == {"steps": 2, "seed": 1}
    # No options given: none exported; and a conversing agent has none.
    assert "options" not in arguments["clip"]
    assert "options" not in arguments["talk"]
    assert set(document["graph"]["nodes"][0]) >= {"id", "kind"}


# ── The round trip: source, export, an edit in JSON, the source again ──

ROUND_TRIP = """from wfpy import File, Port, agent, connect, workflow


@agent(
    prompt="{in.Subject}, watercolor",
    transport="local",
    model="fake",
    options={
        "size": "64x64",  # small, for a test
        "steps": 4,
        "guidance": 7.0,
        "negative_prompt": "blurry, \\"low\\" quality, \\u00e9",
        # the reference picture
        "roles": {"Ref": "reference"},
    },
)
class Illustrate:
    class Ports:
        Subject = Port[str](direction="in")
        Ref = Port[File](direction="in", ext=".png")
        Image = Port[File](direction="out", ext=".png")


@workflow(inputs={"Subject": str, "Ref": File})
def flow() -> None:
    i = Illustrate()
    connect("Subject", i.Subject)
    connect("Ref", i.Ref)
"""


def _same(a: Any, b: Any) -> bool:
    """Equal JSON values, types included: 7 is not 7.0."""
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    return bool(a == b)


def _said(path: Path, name: str) -> tuple[Any, Any, Any, Any]:
    """The options as each document says them, and as the decorator read them:
    the annotation's JSON, the runtime's `meta.agent`, the sidecar's and the
    static document's."""
    copy = path.with_name(f"{name}.py")
    copy.write_text(path.read_text(encoding="utf-8"), encoding="utf-8")
    try:
        module = _load_module(str(copy))
        flow = _find_workflows(module)["flow"]
        document = export_graph_json(_build_workflow_graph(flow._wfpy_workflow))
        spec = module.Illustrate._wfpy_meta.agent_spec
    finally:
        sys.modules.pop(name, None)
    node = next(n for n in document["graph"]["nodes"] if n["kind"] == "agent")
    argument = next(
        a for a in node["meta"]["definitionAnnotations"][0]["arguments"] if a["name"] == "options"
    )
    sidecar = _sidecar_by_id(_sidecar(copy, "flow"))["i"]
    static = _by_label(static_graph_document(str(copy), "flow", RuntimeError("x")) or {})["i"]
    assert node["meta"]["agent"]["options"] == spec.options
    # JSON an editor reads: a character beyond ASCII as itself, not escaped.
    assert argument["value"] == json.dumps(spec.options, ensure_ascii=False)
    return spec.options, json.loads(argument["value"]), sidecar["options"], static["options"]


# Spaced with characters beyond ASCII as themselves (as the export writes
# it), and compact with them escaped.
@pytest.mark.parametrize("compact", [False, True], ids=["spaced", "compact-escaped"])
def test_options_round_trip_from_the_source_through_json_and_back(
    tmp_path: Path, compact: bool
) -> None:
    path = tmp_path / "gen_round_trip.py"
    path.write_text(ROUND_TRIP, encoding="utf-8")
    written = {
        "size": "64x64",
        "steps": 4,
        "guidance": 7.0,
        "negative_prompt": 'blurry, "low" quality, \u00e9',
        "roles": {"Ref": "reference"},
    }
    for said in _said(path, "gen_round_trip_0"):
        assert _same(said, written)

    exported = _said(path, "gen_round_trip_1")[1]
    edited = dict(exported)
    del edited["size"]
    edited["steps"] = 30
    edited["guidance"] = 7.5
    edited["seed"] = 12_345_678_901_234
    edited["strength"] = 0.25
    edited["negative_prompt"] = 'no "text", \\ back, \u00fcml\u00e4ut, \u65e5\u672c, tab\there'
    text = json.dumps(edited, separators=(",", ":") if compact else None, ensure_ascii=compact)
    answer = _handle_request(
        {
            "file": str(path),
            "op": "wfpy.mergeDefinitionAnnotationArgs",
            "args": {
                "entityType": "Illustrate",
                "annotationName": "agent",
                "argUpdates": {"options": text},
            },
        }
    )
    assert answer.status == "ok", answer.message
    source = path.read_text(encoding="utf-8")
    # What the edit did not touch is as written, its comment too; the rest
    # of the file is unchanged.
    assert '        # the reference picture\n        "roles": {"Ref": "reference"},\n' in source
    assert '"size"' not in source and "# small, for a test" not in source
    assert source.split("class Illustrate:")[1] == ROUND_TRIP.split("class Illustrate:")[1]
    for said in _said(path, "gen_round_trip_2"):
        assert _same(said, edited)


def test_a_sampler_and_extra_round_trip_as_the_runtime_says_them(tmp_path: Path) -> None:
    """``sampler`` and ``extra`` on ``local``, as the runtime's ``OPTIONS``
    gives them: merged from JSON, and said alike by the annotation, the
    runtime's ``meta.agent``, the sidecar's and the static document."""
    path = tmp_path / "gen_sampler_extra.py"
    path.write_text(ROUND_TRIP, encoding="utf-8")
    edited = dict(_said(path, "gen_sampler_extra_0")[1])
    edited["sampler"] = "dpm++-2m-karras"
    edited["extra"] = {"clip_skip": 2, "guidance_rescale": 0.7, "eta": None, "x": [True, "y"]}
    answer = _handle_request(
        {
            "file": str(path),
            "op": "wfpy.mergeDefinitionAnnotationArgs",
            "args": {
                "entityType": "Illustrate",
                "annotationName": "agent",
                "argUpdates": {"options": json.dumps(edited)},
            },
        }
    )
    assert answer.status == "ok", answer.message
    assert not (answer.diagnostic or {}).get("warnings")
    source = path.read_text(encoding="utf-8")
    assert '"eta": None' in source and '"x": [True, "y"]' in source
    for said in _said(path, "gen_sampler_extra_1"):
        assert _same(said, edited)


def test_loras_round_trip_as_the_runtime_says_them(tmp_path: Path) -> None:
    """``loras`` on ``local``: a table of names to weights, merged from JSON
    and said alike by the annotation and the three documents."""
    path = tmp_path / "gen_loras.py"
    path.write_text(ROUND_TRIP, encoding="utf-8")
    edited = dict(_said(path, "gen_loras_0")[1])
    edited["loras"] = {"vegart": 1, "org/style-lora": -0.5, "/models/loras/detail": 0.25}
    answer = _handle_request(
        {
            "file": str(path),
            "op": "wfpy.mergeDefinitionAnnotationArgs",
            "args": {
                "entityType": "Illustrate",
                "annotationName": "agent",
                "argUpdates": {"options": json.dumps(edited)},
            },
        }
    )
    assert answer.status == "ok", answer.message
    assert not (answer.diagnostic or {}).get("warnings")
    for said in _said(path, "gen_loras_1"):
        assert _same(said, edited)


@pytest.mark.parametrize(
    ("argument", "edit", "read"),
    [
        # A boolean and a null inside a nested dict and a list, which the
        # rewrite once wrote as `false` and `null` (NameError on import).
        (
            "mockOutputs",
            '{"Out": {"ok": false, "why": null, "seen": [true, null, {"deep": false}]}}',
            lambda spec: spec.mock_outputs,
        ),
        # A camelCase key inside a value is the value's own: not renamed.
        (
            "lspServers",
            '[{"command": "clangd", '
            '"initializationOptions": {"clangdFileStatus": true, "fallback": null}}]',
            lambda spec: [
                {"command": s.command, "initializationOptions": s.initialization_options}
                for s in spec.lsp_servers
            ],
        ),
    ],
)
def test_nested_booleans_and_null_are_written_as_python_at_any_depth(
    tmp_path: Path, argument: str, edit: str, read: Any
) -> None:
    path = tmp_path / "gen_nested.py"
    path.write_text(
        "from wfpy import Port, agent\n\n\n"
        '@agent(prompt="{in.In}", transport="mock")\n'
        "class Talk:\n"
        "    class Ports:\n"
        '        In = Port[str](direction="in")\n'
        '        Out = Port[str](direction="out")\n',
        encoding="utf-8",
    )
    answer = _handle_request(
        {
            "file": str(path),
            "op": "wfpy.mergeDefinitionAnnotationArgs",
            "args": {
                "entityType": "Talk",
                "annotationName": "agent",
                "argUpdates": {argument: edit},
            },
        }
    )
    assert answer.status == "ok", answer.message
    source = path.read_text(encoding="utf-8")
    assert "true" not in source and "false" not in source and "null" not in source
    assert "initializationOptions" in source or argument != "lspServers"
    try:
        module = _load_module(str(path))
        assert _same(read(module.Talk._wfpy_meta.agent_spec), json.loads(edit))
    finally:
        sys.modules.pop("gen_nested", None)


# ── What the rewrite refuses ───────────────────────────────────────────


def _merge(
    path: Path, entity: str, updates: dict[str, str], removals: list[str] | None = None
) -> str:
    module, text, _revision = load_module(str(path))
    engine = RewriteEngine(str(path), module, text)
    engine.merge_definition_annotation_args(
        entityType=entity, annotationName="agent", argUpdates=updates, argRemovals=removals
    )
    return engine.module.code


def _decorator_says(source: str) -> str:
    """What the decorator says of a file when it is imported."""
    with pytest.raises(TypeError) as err:
        exec(compile(source, "<edited>", "exec"), {})
    return str(err.value)


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ('{"steps": 2.5}', "option 'steps' must be an integer, not 2.5"),
        ('{"steps": 0}', "option 'steps' must be at least 1"),
        ('{"frames": 8}', "option 'frames' is for video agents, and this one makes images"),
        ('{"quality": "high"}', "no option 'quality'"),
        ('{"size": "64 by 64"}', "option 'size' must be 'WIDTHxHEIGHT'"),
        ('{"roles": {"Subject": "reference"}}', "names 'Subject', which is not a File input"),
        ('{"strength": 1.5}', "option 'strength' must be at most 1"),
        ('{"negative_prompt": "{out.Image}"}', "the negative_prompt names {out.Image}"),
        ('{"sampler": 2}', "option 'sampler' must be a string, not 2"),
        ('{"extra": {"clip skip": 2}}', "options['extra']['clip skip'] is not the name"),
        ('{"extra": []}', "option 'extra' must be a dict"),
        ('{"loras": {"vegart": 40}}', "options['loras']['vegart'] must be a number from -4 to 4"),
        ('{"loras": ["vegart"]}', "option 'loras' must be a dict of LoRA names to weights"),
        ('{"loras": {" vegart": 1}}', "options['loras'][' vegart'] is not the name of a LoRA"),
        ('["steps"]', "options= must be a dict, not list"),
    ],
)
def test_an_option_the_decorator_refuses_is_refused_with_its_message(
    tmp_path: Path, options: str, message: str
) -> None:
    path = tmp_path / "gen_refused.py"
    path.write_text(ROUND_TRIP, encoding="utf-8")
    before = path.read_text(encoding="utf-8")
    with pytest.raises(RewriteError) as err:
        _merge(path, "Illustrate", {"options": options})
    assert message in str(err.value)
    # The decorator's own words: what importing the edit would have said.
    written = ROUND_TRIP.replace(
        ROUND_TRIP[ROUND_TRIP.index("    options={") : ROUND_TRIP.index("\n)\nclass")],
        f"    options={json.loads(options)!r},",
    )
    assert str(err.value) == _decorator_says(written)
    assert path.read_text(encoding="utf-8") == before


@pytest.mark.parametrize("options", ['{"sampler": "euler-ancestral"}', '{"extra": {"width": 512}}'])
def test_what_only_the_engine_knows_is_written_and_said_before_a_run(
    tmp_path: Path, options: str
) -> None:
    """An edit knows no engine: `wfpy models needed` refuses these
    (tests/test_agent_and_its_engine.py)."""
    path = tmp_path / "gen_written.py"
    path.write_text(ROUND_TRIP, encoding="utf-8")
    written = _merge(path, "Illustrate", {"options": options})
    exec(compile(written, "<edited>", "exec"), {})
    ((key, value),) = json.loads(options).items()
    assert repr(key)[1:-1] in written and str(value if key == "sampler" else 512) in written


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ('{"guidance": NaN}', "options['guidance'] is NaN, which JSON cannot carry"),
        ('{"guidance": Infinity}', "options['guidance'] is Infinity, which JSON cannot carry"),
        ('{"a": [1, -Infinity]}', "options['a'][1] is -Infinity, which JSON cannot carry"),
        ('{"guidance": 1e400}', "options['guidance'] is inf, which JSON cannot carry"),
        ("{'guidance': float('nan')}", "options['guidance'] is a call"),
        ('{"guidance": GUIDANCE}', "options['guidance'] is a name"),
        ('{"size": ("64", "64")}', "options['size'] is a tuple"),
        ('{1: "x"}', "options has a key that is not a string"),
    ],
)
def test_an_edit_that_is_not_json_is_refused_naming_the_place(
    tmp_path: Path, options: str, message: str
) -> None:
    path = tmp_path / "gen_not_json.py"
    path.write_text(ROUND_TRIP, encoding="utf-8")
    with pytest.raises(RewriteError) as err:
        _merge(path, "Illustrate", {"options": options})
    assert message in str(err.value)
    assert err.value.diagnostic["code"] == "invalid_options"


def test_a_python_literal_of_json_values_is_taken(tmp_path: Path) -> None:
    path = tmp_path / "gen_python.py"
    path.write_text(ROUND_TRIP, encoding="utf-8")
    code = _merge(path, "Illustrate", {"options": "{'steps': 9, 'roles': {'Ref': 'reference'}}"})
    assert 'options={"steps": 9,' not in code  # merged into the file's layout
    assert '        "steps": 9,\n' in code
    assert '"guidance"' not in code


@pytest.mark.parametrize(
    ("written", "why"),
    [
        ("options=OPTS", "options is a name"),
        ("options=dict(steps=4)", "options is a call"),
        ('options={**OPTS, "seed": 1}', "options has a ** spread"),
        ('options={"steps": STEPS}', "options['steps'] is a name"),
    ],
)
def test_options_the_file_computes_are_not_overwritten(
    tmp_path: Path, written: str, why: str
) -> None:
    path = tmp_path / "gen_computed.py"
    source = ROUND_TRIP.replace(
        ROUND_TRIP[ROUND_TRIP.index("    options={") : ROUND_TRIP.index("\n)\nclass")],
        f"    {written},",
    ).replace("from wfpy import", 'OPTS = {"steps": 4}\nSTEPS = 4\nfrom wfpy import')
    path.write_text(source, encoding="utf-8")
    with pytest.raises(RewriteError) as err:
        _merge(path, "Illustrate", {"options": '{"steps": 5}'})
    assert f"the file writes options as {written.split('=', 1)[1]}: {why}" in str(err.value)
    assert "edit them in the file" in str(err.value)
    assert err.value.diagnostic["code"] == "computed_options"
    # Taking them out is no overwrite: it is allowed.
    assert "options=" not in _merge(path, "Illustrate", {}, ["options"])


def test_new_options_beside_a_spread_are_refused(tmp_path: Path) -> None:
    path = tmp_path / "gen_spread.py"
    path.write_text(
        'COMMON = {"transport": "local", "model": "fake"}\n'
        + ROUND_TRIP.replace(
            ROUND_TRIP[ROUND_TRIP.index('    transport="local",') : ROUND_TRIP.index("\n)\nclass")],
            "    **COMMON,",
        ),
        encoding="utf-8",
    )
    with pytest.raises(
        RewriteError, match=r"the decorator takes \*\*COMMON, which may give options"
    ):
        _merge(path, "Illustrate", {"options": '{"steps": 5}'})


def test_a_transport_the_options_do_not_fit_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "gen_transport.py"
    path.write_text(ROUND_TRIP, encoding="utf-8")
    with pytest.raises(
        RewriteError,
        match=r"options= is for a generation agent \(transport='local'\); "
        r"transport='http' takes none",
    ):
        _merge(path, "Illustrate", {"transport": '"http"'})
    # On http-media, a dialect named in the options refuses what its edits
    # do not take, as the decorator does (`invalid_agent`).
    with pytest.raises(RewriteError, match="option 'steps' is not taken by api='openai'"):
        _merge(
            path,
            "Illustrate",
            {"transport": '"http-media"', "options": '{"steps": 4, "api": "openai"}'},
        )
    with pytest.raises(RewriteError, match=r"edits have no such field \(its generations do\)"):
        _merge(
            path,
            "Illustrate",
            {"transport": '"http-media"', "options": '{"seed": 3, "api": "localai"}'},
        )
    code = _merge(
        path,
        "Illustrate",
        {"transport": '"http-media"', "options": '{"seed": 3, "api": "vllm-omni"}'},
    )
    assert 'transport="http-media"' in code
    with pytest.raises(RewriteError, match="transport='http'"):
        _merge(path, "Illustrate", {}, ["transport"])
    # Without its options, the agent may change transport.
    code = _merge(path, "Illustrate", {"transport": '"mock"'}, ["options", "model"])
    assert 'transport="mock"' in code and "options" not in code


@pytest.mark.parametrize(
    ("change", "what"),
    [
        (('transport="local"', "transport=pick()"), "transport is written as pick()"),
        (
            ('ext=".png")\n\n\n@workflow', "ext=EXT)\n\n\n@workflow"),
            "Illustrate.Ports.Image's ext is written as EXT",
        ),
        (('model="fake"', "model=MODEL"), "model is written as MODEL"),
        # Bound below the class: the class statement runs before it.
        (('model="fake"', "model=LATE"), "model is written as LATE"),
        # A list may be changed before the class is made.
        (
            ('model="fake"', 'model="fake", output_validators=CHECKS'),
            "output_validators is written as CHECKS",
        ),
    ],
    ids=["call", "computed-constant", "constant-bound-twice", "constant-below", "list-constant"],
)
def test_an_edit_the_check_cannot_read_is_written_with_a_warning_saying_why(
    tmp_path: Path, change: tuple[str, str], what: str
) -> None:
    """The check does not refuse what it cannot know the decorator refuses:
    the edit is written, and the reply says why it was not checked. The
    decorator checks the class when the file is imported."""
    path = tmp_path / "gen_unchecked.py"
    source = (
        ROUND_TRIP.replace(*change).replace(
            "from wfpy import",
            'def pick():\n    return "local"\n\n\nEXT = "." + "png"\n'
            'MODEL = "fake"\nMODEL = "fake"\nCHECKS = [{"cmd": "true"}]\nfrom wfpy import',
        )
        + 'LATE = "fake"\n'
    )
    assert source != ROUND_TRIP
    path.write_text(source, encoding="utf-8")
    answer = _handle_request(
        {
            "file": str(path),
            "op": "wfpy.mergeDefinitionAnnotationArgs",
            "args": {
                "entityType": "Illustrate",
                "annotationName": "agent",
                "argUpdates": {"options": '{"steps": 5, "roles": {"Ref": "reference"}}'},
            },
        }
    )
    assert answer.status == "ok", answer.message
    (warning,) = answer.diagnostic["warnings"]
    assert warning["code"] == "unchecked_agent"
    assert warning["entity"] == "Illustrate"
    assert warning["message"] == (
        f"@agent on Illustrate: {what}, which is not read without running the "
        "file; the decorator checks the class when the file is imported"
    )
    assert '"steps": 5,' in path.read_text(encoding="utf-8")


@pytest.mark.parametrize(
    ("change", "constants"),
    [
        (('transport="local"', "transport=TRANSPORT"), 'TRANSPORT = "local"\n'),
        (('ext=".png")\n\n\n@workflow', "ext=EXT)\n\n\n@workflow"), 'EXT = ".png"\n'),
        (('model="fake"', "model=MODEL"), 'MODEL = "fake"\n'),
    ],
    ids=["transport", "ext", "model"],
)
def test_a_name_bound_once_to_a_constant_above_the_class_is_read_by_the_check(
    tmp_path: Path, change: tuple[str, str], constants: str
) -> None:
    path = tmp_path / "gen_constant.py"
    source = ROUND_TRIP.replace(*change).replace("from wfpy import", constants + "from wfpy import")
    path.write_text(source, encoding="utf-8")
    with pytest.raises(RewriteError) as err:
        _merge(path, "Illustrate", {"options": '{"steps": 0, "roles": {"Ref": "reference"}}'})
    assert (
        str(err.value) == "Illustrate: transport='local': option 'steps' must be at least 1, not 0"
    )
    assert err.value.diagnostic["code"] == "invalid_agent"
    # The same constant bound by other means is not followed.
    for other in ("globals()['X'] = 1\n", "from os.path import *\n"):
        path.write_text(other + source, encoding="utf-8")
        _merge(path, "Illustrate", {"options": '{"steps": 0, "roles": {"Ref": "reference"}}'})


def test_options_on_a_decorator_that_is_not_wfpy_s_are_not_read(tmp_path: Path) -> None:
    path = tmp_path / "gen_own.py"
    path.write_text(
        "def agent(**kwargs):\n    return lambda cls: cls\n\n\n"
        "@agent(options=OPTS)\nclass Mine:\n    pass\n",
        encoding="utf-8",
    )
    code = _merge(path, "Mine", {"options": '{"anything": true}'})
    assert '@agent(options={"anything": True})' in code


def test_a_whole_decorator_is_normalized_at_any_depth_and_its_options_checked(
    tmp_path: Path,
) -> None:
    path = tmp_path / "gen_whole.py"
    path.write_text(ROUND_TRIP, encoding="utf-8")
    module, text, _revision = load_module(str(path))

    def update(decorator: str) -> str:
        engine = RewriteEngine(str(path), module, text)
        engine.update_definition_annotation(
            entityType="Illustrate", annotationName="agent", annotationText=decorator
        )
        return engine.module.code

    head = '@agent(prompt="x", transport="local", model="fake", '
    assert 'options={"steps": 3, "roles": {"Ref": "reference"}})' in update(
        head + 'options={"steps": 3, "roles": {"Ref": "reference"}})'
    )
    with pytest.raises(RewriteError, match="option 'steps' must be an integer"):
        update(head + 'options={"steps": true})')
    with pytest.raises(
        RewriteError, match="options\\['guidance'\\] is NaN, which JSON cannot carry"
    ):
        update(head + 'options={"guidance": NaN})')
    # Python reads 1e400 as an infinity, which JSON cannot carry either.
    with pytest.raises(
        RewriteError, match="options\\['guidance'\\] is inf, which JSON cannot carry"
    ):
        update(head + 'options={"guidance": 1e400})')
    # Options the caller writes as an expression are the caller's.
    assert "options=OPTS)" in update(head + "options=OPTS)")
    mock = '@agent(prompt="x", transport="mock", mockOutputs={"Image": {"ok": false, "n": [null]}})'
    assert 'mockOutputs={"Image": {"ok": False, "n": [None]}}' in update(mock)


def test_a_name_inside_a_call_is_the_file_s_own(tmp_path: Path) -> None:
    path = tmp_path / "gen_call.py"
    path.write_text(
        "from wfpy import Port, agent\n\n\n"
        '@agent(prompt="x", transport="mock")\n'
        "class Talk:\n"
        "    class Ports:\n"
        '        In = Port[str](direction="in")\n',
        encoding="utf-8",
    )
    code = _merge(path, "Talk", {"mockOutputs": '{"Out": make(null), "n": [null]}'})
    assert 'mockOutputs={"Out": make(null), "n": [None]}' in code


def test_the_drawable_text_of_a_file_is_what_the_engine_is_given(project: Path) -> None:
    """The static export reads a cut decorator as unread only when the
    engine is given the faults of the repaired text."""
    path = project / "gen_cut.py"
    module, text, faults = load_drawable_module(str(path))
    assert faults
    unread = RewriteEngine(str(path), module, text, faults).export_workflow_graph(workflow="cut")
    blind = RewriteEngine(str(path), module, text).export_workflow_graph(workflow="cut")
    assert set(_sidecar_by_id(unread)["a"]) == {"unread"}
    assert _sidecar_by_id(blind)["a"] == {"prompt": "", "model": None}


@pytest.mark.parametrize(
    ("written", "expected"),
    [
        # A comment on the last entry's line stays on that entry's line, and
        # the comment above an entry is not copied above the new ones.
        (
            '"roles": {"Ref": "reference"},  # its role\n',
            "        # the reference picture\n"
            '        "roles": {"Ref": "reference"},  # its role\n'
            '        "seed": 1,\n'
            '        "strength": 0.25,\n'
            "    },\n",
        ),
        # No trailing comma, and none after the new entries.
        (
            '"roles": {"Ref": "reference"}  # its role\n',
            '        "roles": {"Ref": "reference"},  # its role\n'
            '        "seed": 1,\n'
            '        "strength": 0.25\n'
            "    },\n",
        ),
    ],
)
def test_a_comment_stays_with_its_entry_when_entries_are_added(
    tmp_path: Path, written: str, expected: str
) -> None:
    path = tmp_path / "gen_comments.py"
    path.write_text(
        ROUND_TRIP.replace('"roles": {"Ref": "reference"},\n', written), encoding="utf-8"
    )
    edit = {"steps": 4, "roles": {"Ref": "reference"}, "seed": 1, "strength": 0.25}
    code = _merge(path, "Illustrate", {"options": json.dumps(edit)})
    assert expected in code
    assert code.count("# the reference picture") == 1
    assert code.count("# its role") == 1


@pytest.mark.parametrize("removed", ["size", "steps", "negative_prompt", "roles"])
def test_the_comments_of_the_other_entries_stay_when_one_is_removed(
    tmp_path: Path, removed: str
) -> None:
    path = tmp_path / "gen_removed.py"
    path.write_text(
        ROUND_TRIP.replace(
            '"roles": {"Ref": "reference"},\n', '"roles": {"Ref": "reference"},  # its role\n'
        ),
        encoding="utf-8",
    )
    kept = {
        "size": "64x64",
        "steps": 4,
        "guidance": 7.0,
        "negative_prompt": 'blurry, "low" quality, \u00e9',
        "roles": {"Ref": "reference"},
    }
    del kept[removed]
    code = _merge(path, "Illustrate", {"options": json.dumps(kept)})
    assert (code.count("# small, for a test") == 1) is (removed != "size")
    assert (code.count("# the reference picture") == 1) is (removed != "roles")
    assert (code.count("# its role") == 1) is (removed != "roles")
    if removed == "negative_prompt":
        assert '        "guidance": 7.0,\n        # the reference picture\n        "roles"' in code


def test_a_number_an_editor_reads_as_the_same_keeps_the_file_spelling(tmp_path: Path) -> None:
    # JavaScript reads 7.0 as 7 and writes it back so: the file's 7.0 stays.
    # A boolean is not a number: True for 1 is a change.
    path = tmp_path / "gen_numbers.py"
    path.write_text(ROUND_TRIP, encoding="utf-8")
    sent = {
        "size": "64x64",
        "steps": 4,
        "guidance": 7,
        "negative_prompt": 'blurry, "low" quality, \u00e9',
        "roles": {"Ref": "reference"},
    }
    assert _merge(path, "Illustrate", {"options": json.dumps(sent)}) == ROUND_TRIP
    sent["guidance"] = 7.5
    assert '"guidance": 7.5,' in _merge(path, "Illustrate", {"options": json.dumps(sent)})


MCP = """from wfpy import Port, agent


@agent(
    prompt="{in.Question}",
    mcpServers=[
        {
            "name": "fs",
            # the command
            "command": "npx",  # pinned
        },
    ],
)
class Ask:
    class Ports:
        Question = Port[str](direction="in")
        summary = Port[str](direction="out")
"""


def test_an_mcp_server_merge_keeps_its_comments_in_place(tmp_path: Path) -> None:
    # The same merge of a dict display (`_with_entries`) lays out an MCP
    # server the file configures: a comment was copied above each new entry,
    # and the one on the last entry's line moved to the new last.
    path = tmp_path / "gen_mcp.py"
    path.write_text(MCP, encoding="utf-8")
    edit = [{"name": "fs", "command": "npx", "args": ["-y"], "env": {"A": "1"}}]
    code = _merge(path, "Ask", {"mcpServers": json.dumps(edit)})
    assert code.count("# the command") == 1
    assert '"command": "npx",  # pinned\n' in code
    assert '"env": {"A": "1"},\n' in code


def test_options_the_file_writes_as_an_infinity_are_not_merged(tmp_path: Path) -> None:
    path = tmp_path / "gen_inf.py"
    path.write_text(ROUND_TRIP.replace('"guidance": 7.0', '"guidance": 1e400'), encoding="utf-8")
    with pytest.raises(
        RewriteError,
        match="@agent on Illustrate: in the file, options\\['guidance'\\] is inf, "
        "which JSON cannot carry; edit them in the file",
    ):
        _merge(path, "Illustrate", {"options": '{"steps": 5}'})


# ── Which class a static document reads ────────────────────────────────

_GEN = """@agent(prompt="{in.Subject}", transport="local", model="fake", options={"steps": 2})
class Gen:
    class Ports:
        Subject = Port[str](direction="in")
        Image = Port[File](direction="out", ext=".png")
"""
_FLOW = """

@workflow(inputs={"Subject": str})
def flow() -> None:
    g = Gen()
    connect("Subject", g.Subject)
"""
_HEAD = (
    "import functools\nimport os\n\nimport wfpy\n"
    "from wfpy import File, Port, agent, connect, workflow\n\n\n"
)

#: What a run says of ``Gen`` as `_GEN` writes it.
_GEN_AT_RUN = {
    "prompt": "{in.Subject}",
    "model": "fake",
    "transport": "local",
    "kind": "image",
    "options": {"steps": 2},
    "timeoutMs": 600_000,
    "timeoutFrom": "kind",
}
#: A ``make()`` that returns another agent class, which ``Gen = make()``
#: binds over the class `_GEN` writes.
_MAKE = (
    "def make():\n"
    '    @agent(prompt="{in.Subject}", transport="local", model="fake", options={"steps": 9})\n'
    "    class Made:\n"
    "        class Ports:\n"
    '            Subject = Port[str](direction="in")\n'
    '            Image = Port[File](direction="out", ext=".png")\n\n'
    "    return Made\n\n\n"
)

#: A file whose ``Gen`` a static reading cannot know to be the class a run
#: has, and the start of the reason it gives. Where the class a run has is
#: another, the run's values differ from those of `_GEN`
#: (`NOT_IN_FORCE_DIFFERS`); elsewhere they are the same, and are withheld
#: all the same, for the file does not say it.
NOT_IN_FORCE: dict[str, tuple[str, str]] = {
    "own-agent": (
        _HEAD.replace("from wfpy import File, Port, agent,", "from wfpy import File, Port,")
        + "def agent(**kw):\n    return wfpy.agent(**{**kw, 'timeoutMs': 4321})\n\n\n"
        + _GEN
        + _FLOW,
        "@agent is not read as wfpy's agent: agent is bound at line",
    ),
    "agent-bound-twice": (
        _HEAD
        + "def agent(**kw):\n    return wfpy.agent(**{**kw, 'timeoutMs': 4321})\n\n\n"
        + _GEN
        + _FLOW,
        "@agent is not read as wfpy's agent: agent is bound at line 8 by def agent",
    ),
    "rebound-after": (
        _HEAD + _MAKE + _GEN + "\n\nGen = make()\n" + _FLOW,
        "Gen is bound again at line",
    ),
    "partial": (
        _HEAD.replace("from wfpy import File, Port, agent,", "from wfpy import File, Port,")
        + "agent = functools.partial(wfpy.agent, timeoutMs=4321)\n\n\n"
        + _GEN
        + _FLOW,
        "@agent is not read as wfpy's agent: agent is bound at line",
    ),
    "if-else": (
        _HEAD
        + "if os.environ.get('NEVER_SET_IN_THIS_TEST'):\n"
        + "".join("    " + line + "\n" for line in _GEN.splitlines())
        + "else:\n"
        + "".join("    " + line + "\n" for line in _GEN.replace('".png"', '".gif"').splitlines())
        + _FLOW,
        "Gen is defined under an if, a try, a loop or a with",
    ),
    "in-the-workflow": (
        _HEAD
        + _GEN
        + _FLOW.replace(
            "    g = Gen()\n",
            "".join("    " + line + "\n" for line in _GEN.replace("2}", "9}").splitlines())
            + "    g = Gen()\n",
        ),
        "Gen is bound inside the workflow function flow",
    ),
    "changed-after": (
        _HEAD + _GEN + "\n\nGen._wfpy_meta.agent_spec.options['steps'] = 9\n" + _FLOW,
        "Gen is used at line",
    ),
    "star-import": (
        _HEAD + "from os.path import *\n\n\n" + _GEN + _FLOW,
        "@agent is not read as wfpy's agent: agent may be bound by from os.path import *",
    ),
    "globals": (
        _HEAD + _GEN + "\n\nglobals()['Gen'] = Gen\n" + _FLOW,
        "Gen may be bound by globals",
    ),
    "metaclass": (
        _HEAD
        + "class Meta(type):\n"
        + "    def __new__(mcs, name, bases, namespace):\n"
        + '        namespace["Ports"].Image = Port[File](direction="out", ext=".gif")\n'
        + "        return super().__new__(mcs, name, bases, namespace)\n\n\n"
        + _GEN.replace("class Gen:", "class Gen(metaclass=Meta):")
        + _FLOW,
        "Gen is made with metaclass=Meta",
    ),
    "global": (
        _HEAD + _GEN + "\n\ndef swap():\n    global Gen\n    Gen = None\n" + _FLOW,
        "Gen may be bound by global Gen",
    ),
    "except-as": (
        _HEAD + _GEN + "\n\ntry:\n    pass\nexcept Exception as Gen:\n    pass\n" + _FLOW,
        "Gen is bound again at line",
    ),
    "other-decorator": (
        _HEAD + "def keep(cls):\n    return cls\n\n\n@keep\n" + _GEN + _FLOW,
        "Gen has the decorator @keep",
    ),
}


NOT_IN_FORCE_DIFFERS = (
    "own-agent",
    "agent-bound-twice",
    "rebound-after",
    "partial",
    "if-else",
    "in-the-workflow",
    "changed-after",
    "metaclass",
)


@pytest.mark.parametrize("form", list(NOT_IN_FORCE))
def test_a_class_not_known_to_be_the_one_a_run_has_is_said_unread(
    tmp_path: Path, form: str
) -> None:
    source, reason = NOT_IN_FORCE[form]
    path = tmp_path / f"gen_force_{form.replace('-', '_')}.py"
    path.write_text(source, encoding="utf-8")
    static = static_graph_document(str(path), "flow", RuntimeError("not imported"))
    assert static is not None
    node = next(n for n in static["graph"]["nodes"] if n["label"] == "g")
    assert set(node["meta"]["agent"]) == {"unread"}
    assert node["meta"]["agent"]["unread"].startswith(reason), node["meta"]["agent"]
    # An editor draws the agent's card from an annotation of no arguments.
    assert node["meta"]["definitionAnnotations"] == [{"name": "agent"}]
    sidecar = _sidecar(path, "flow")
    said = next(n for n in sidecar["nodes"] if n["id"] == "g")["metadata"]
    assert said["agent"] == node["meta"]["agent"]
    # The file runs; where the class a run has is another, the run says
    # what a reading of the class written would have said wrongly.
    try:
        runtime = _by_label(_runtime(path, "flow"))["g"]
    finally:
        sys.modules.pop(path.stem, None)
    assert (runtime != _GEN_AT_RUN) == (form in NOT_IN_FORCE_DIFFERS), runtime


def test_a_class_used_as_a_base_and_in_annotations_is_read(tmp_path: Path) -> None:
    """A base and an annotation do not change the class: its values are
    said, and are the run's."""
    runtime, static, sidecar = _three(
        tmp_path,
        "gen_used",
        _HEAD
        + _GEN
        + "\n\nclass Sub(Gen):\n    pass\n\n\n"
        + "def helper(g: Gen) -> Gen:\n    kept: Gen = g\n    return kept\n"
        + _FLOW,
    )
    assert runtime == static == sidecar == _GEN_AT_RUN


@pytest.mark.parametrize(
    "decorator",
    ["@ag(", "@w.agent("],
    ids=["imported-as", "module-as"],
)
def test_wfpy_s_agent_under_another_name_is_read(tmp_path: Path, decorator: str) -> None:
    source = (
        "import wfpy as w\nfrom wfpy import File, Port, agent as ag, connect, workflow\n\n\n"
        + _GEN.replace("@agent(", decorator)
        + _FLOW
    )
    path = tmp_path / f"gen_alias_{'w' if 'w.' in decorator else 'ag'}.py"
    path.write_text(source, encoding="utf-8")
    static = _by_label(static_graph_document(str(path), "flow", RuntimeError("x")) or {})
    sidecar = _sidecar_by_id(_sidecar(path, "flow"))
    try:
        runtime = _by_label(_runtime(path, "flow"))
    finally:
        sys.modules.pop(path.stem, None)
    expected = {"prompt": "{in.Subject}", "model": "fake", **_IMAGE, "options": {"steps": 2}}
    assert runtime["g"] == {**expected, **_BY_KIND}
    assert static["g"] == sidecar["g"] == {**expected, **_BY_KIND}


def _annotations(document: dict[str, Any], label: str) -> dict[str, Any]:
    node = next(n for n in document["graph"]["nodes"] if n["label"] == label)
    (annotation,) = [a for a in node["meta"]["definitionAnnotations"] if a["name"] == "agent"]
    return dict(annotation)


def test_the_static_annotation_of_a_class_the_check_makes_is_the_runtime_s(
    tmp_path: Path,
) -> None:
    """An editor draws an agent's card from its ``agent`` annotation. For a
    class the check makes, the static documents give the runtime's
    annotation of it, every argument as the runtime derives it: both
    spellings written (camelCase wins), literals in any form (``1_000``,
    strings side by side), the servers as names with their configs beside
    them (``lspServers``, ``mcpServers``), the arguments the runtime always
    gives (``usePrompt``, ``stateful``)."""
    path = tmp_path / "gen_annotation_made.py"
    path.write_text(
        "from wfpy import Port, agent, connect, workflow\n\n\n"
        "@agent(\n"
        '    prompt="Say " "it",\n'
        '    transport="mock",\n'
        "    timeout_ms=1000, timeoutMs=90_000, usePrompt=True, use_prompt=False,\n"
        "    claude_agent=None,\n"
        '    lspServers=[{"command": "clangd", "args": ["--log=error"], "languageId": "cpp"}],\n'
        '    mcp_servers=["files", {"name": "web", "url": "http://localhost:1"}],\n'
        '    reasoningEffort="None",\n'
        "    context_budget=4_000,\n"
        ")\n"
        "class Talk:\n"
        "    class Ports:\n"
        '        Subject = Port[str](direction="in")\n'
        '        Out = Port[str](direction="out")\n\n\n'
        '@workflow(inputs={"Subject": str})\n'
        "def flow() -> None:\n"
        "    g = Talk()\n"
        '    connect("Subject", g.Subject)\n',
        encoding="utf-8",
    )
    static = static_graph_document(str(path), "flow", RuntimeError("x"))
    assert static is not None
    said = _annotations(static, "g")
    sidecar = next(n for n in _sidecar(path, "flow")["nodes"] if n["id"] == "g")["metadata"]
    try:
        at_run = _annotations(_runtime(path, "flow"), "g")
    finally:
        sys.modules.pop(path.stem, None)
    assert said == at_run
    assert sidecar["definitionAnnotations"] == [at_run]
    by_name = {a["name"]: a["value"] for a in said["arguments"]}
    assert by_name["prompt"] == '"Say it"' and by_name["timeoutMs"] == "90000"
    assert by_name["lspServers"] == '["clangd"]' and "lspServerConfigs" in by_name
    assert by_name["usePrompt"] == "true" and "reasoningEffort" not in by_name


def test_the_static_annotation_of_a_subclass_is_made_with_its_base(tmp_path: Path) -> None:
    """A subclass with an @agent of its own, whose base is a class of the
    file: the check makes it with its base, and the static documents give
    the runtime's annotation and ``meta.agent`` of it (its role names a
    port of the base)."""
    path = tmp_path / "gen_annotation_heir.py"
    path.write_text(
        _HEAD
        + '@agent(prompt="{in.Subject}", transport="local", model="fake")\n'
        + "class Base:\n"
        + "    class Ports:\n"
        + '        Subject = Port[str](direction="in")\n'
        + '        Ref = Port[File](direction="in", ext=".png")\n'
        + '        Image = Port[File](direction="out", ext=".png")\n\n\n'
        + "@agent(\n"
        + '    prompt="{in.Subject}, again",\n'
        + '    transport="local",\n'
        + '    model="fake",\n'
        + '    options={"roles": {"Ref": "reference"}, "strength": 0.4},\n'
        + ")\n"
        + "class Gen(Base):\n"
        + "    pass\n"
        + _FLOW,
        encoding="utf-8",
    )
    static = static_graph_document(str(path), "flow", RuntimeError("x"))
    assert static is not None
    said = _annotations(static, "g")
    sidecar = next(n for n in _sidecar(path, "flow")["nodes"] if n["id"] == "g")["metadata"]
    try:
        runtime = _runtime(path, "flow")
    finally:
        sys.modules.pop(path.stem, None)
    at_run = _annotations(runtime, "g")
    assert said == at_run and sidecar["definitionAnnotations"] == [at_run]
    assert _by_label(static)["g"] == sidecar["agent"] == _by_label(runtime)["g"]
    assert {a["name"] for a in said["arguments"]} >= {"prompt", "options", "usePrompt"}


def test_the_static_annotation_of_a_class_the_check_does_not_make_gives_less(
    tmp_path: Path,
) -> None:
    """A class the check does not make (an argument it does not read, here
    options from a name bound to a dict): the static documents give only
    the arguments the runtime copies from one keyword, each as the runtime
    gives it, and withhold every other (``timeoutMs`` is the decorator's
    reading of two keywords, ``usePrompt`` its default)."""
    path = tmp_path / "gen_annotation.py"
    path.write_text(
        _HEAD
        + "OPTS = {'steps': 3}\n\n\n"
        + _GEN.replace('prompt="{in.Subject}"', 'prompt="{in.Subject}, \\"ink\\"\\n"').replace(
            'options={"steps": 2})',
            "timeout_ms=1000, timeoutMs=90000, usePrompt=True, use_prompt=False, "
            "claude_agent=None, options=OPTS)",
        )
        + _FLOW,
        encoding="utf-8",
    )
    static = static_graph_document(str(path), "flow", RuntimeError("x"))
    assert static is not None
    annotation = _annotations(static, "g")
    assert annotation == {
        "name": "agent",
        "arguments": [
            {"name": "prompt", "value": '"{in.Subject}, \\"ink\\"\\n"'},
            {"name": "model", "value": '"fake"'},
            {"name": "transport", "value": '"local"'},
        ],
    }
    sidecar = _sidecar(path, "flow")
    said = next(n for n in sidecar["nodes"] if n["id"] == "g")["metadata"]
    assert said["definitionAnnotations"] == [annotation]
    try:
        at_run = _annotations(_runtime(path, "flow"), "g")
    finally:
        sys.modules.pop(path.stem, None)
    by_name = {a["name"]: a["value"] for a in at_run["arguments"]}
    for argument in annotation["arguments"]:
        assert by_name[argument["name"]] == argument["value"], argument
    assert {"timeoutMs", "usePrompt", "options"} <= set(by_name)


def test_the_static_annotation_of_a_refused_class_gives_what_it_copies(tmp_path: Path) -> None:
    """A class the decorator refuses has no runtime annotation; the static
    documents give the arguments the runtime would copy, so that an editor
    draws the card of the class being repaired."""
    path = tmp_path / "gen_annotation_refused.py"
    path.write_text(_HEAD + _GEN.replace('{"steps": 2}', '{"steps": 0}') + _FLOW, encoding="utf-8")
    static = static_graph_document(str(path), "flow", RuntimeError("x"))
    assert static is not None
    assert _annotations(static, "g")["arguments"] == [
        {"name": "prompt", "value": '"{in.Subject}"'},
        {"name": "model", "value": '"fake"'},
        {"name": "transport", "value": '"local"'},
        {"name": "options", "value": '{"steps": 0}'},
    ]


#: Decorators whose copied arguments (`_agent_source.copied_arguments`) are
#: held to the runtime's annotation: both spellings in both orders, a
#: `None` beside a value, empty strings, literals side by side, `1_000`.
_COPIED_CASES = [
    'agent(prompt="a" "b", skill="s", model="", provider="p", endpoint="")',
    'agent(prompt="", transport="http", connector="c", mode="")',
    'agent(claudeAgent=None, claude_agent="y", transport="acp")',
    'agent(claude_agent="y", claudeAgent="x")',
    'agent(claudeAgent="", claude_agent="y", prompt="p")',
    'agent(truncation_strategy="summarize", truncationStrategy=None)',
    'agent(truncationStrategy="summarize", truncation_strategy="sliding", transport="mock")',
    'agent(transport="local", model="fake", options={"steps": 1_000, "size": "64" "x64"})',
    'agent(transport="local", model="fake", options={})',
]


@pytest.mark.parametrize("decorator", _COPIED_CASES)
def test_a_copied_argument_is_the_runtime_s(tmp_path: Path, decorator: str) -> None:
    """Each argument the static annotation copies from one keyword, for a
    class the check does not make, is the runtime's argument of that name,
    character for character."""
    import ast
    from types import SimpleNamespace

    from wfpy._agent_source import _COPIED, copied_arguments
    from wfpy._graph_export import _build_agent_meta

    generation = "local" in decorator
    path = tmp_path / "gen_copied.py"
    path.write_text(
        "from wfpy import File, Port, agent\n\n\n"
        f"@{decorator}\n"
        "class C:\n"
        "    class Ports:\n"
        '        Subject = Port[str](direction="in")\n'
        + (
            '        Image = Port[File](direction="out", ext=".png")\n'
            if generation
            else '        Out = Port[str](direction="out")\n'
        ),
        encoding="utf-8",
    )
    namespace: dict[str, Any] = {"__name__": "gen_copied"}
    exec(compile(path.read_bytes(), str(path), "exec"), namespace)
    meta = namespace["C"]._wfpy_meta
    exported: dict[str, Any] = {}
    _build_agent_meta(
        exported, SimpleNamespace(meta=SimpleNamespace(**{**vars(meta), "agent_site": None}))
    )
    at_run = {a["name"]: a["value"] for a in exported["definitionAnnotations"][0]["arguments"]}
    said = copied_arguments(ast.parse(decorator, mode="eval").body)
    assert said, decorator
    for argument in said:
        assert argument["name"] in _COPIED
        assert at_run.get(argument["name"]) == argument["value"], (decorator, argument)


def test_a_spread_in_the_decorator_leaves_every_copied_argument_out() -> None:
    """A ``**`` spread may give the other spelling of a keyword the source
    writes, which then wins (``claudeAgent`` over ``claude_agent``): with
    one, no argument is copied."""
    import ast

    from wfpy._agent_source import copied_arguments

    decorator = 'agent(claude_agent="x", prompt="p", transport="mock", **{"claudeAgent": "y"})'
    assert copied_arguments(ast.parse(decorator, mode="eval").body) == []


# ── What the review's mutants of the first round left untested ──────────


def _three(tmp_path: Path, name: str, source: str) -> tuple[Any, Any, Any]:
    """``meta.agent`` of node ``g`` of workflow ``flow`` in the runtime's
    document (None when the file does not import), the static plan's and
    the sidecar's."""
    path = tmp_path / f"{name}.py"
    path.write_text(source, encoding="utf-8")
    static = _by_label(static_graph_document(str(path), "flow", RuntimeError("x")) or {})["g"]
    sidecar = _sidecar_by_id(_sidecar(path, "flow"))["g"]
    try:
        runtime = _by_label(_runtime(path, "flow"))["g"]
    except Exception:
        runtime = None
    finally:
        sys.modules.pop(name, None)
    return runtime, static, sidecar


def test_an_extension_in_capitals_is_the_kind_it_names(tmp_path: Path) -> None:
    runtime, static, sidecar = _three(
        tmp_path, "gen_caps", _HEAD + _GEN.replace('".png"', '".PNG"') + _FLOW
    )
    assert runtime["kind"] == static["kind"] == sidecar["kind"] == "image"


@pytest.mark.parametrize(
    ("written", "limit"),
    [
        # The decorator reads timeoutMs as int(timeoutMs): 1500.0 is 1500.
        ("timeoutMs=1500.0", 1500),
        # timeoutMs=None beside timeout_ms is the second's.
        ("timeoutMs=None, timeout_ms=5000", 5000),
    ],
    ids=["float", "none-beside-snake"],
)
def test_a_limit_is_said_as_the_decorator_reads_it(
    tmp_path: Path, written: str, limit: int
) -> None:
    runtime, static, sidecar = _three(
        tmp_path,
        "gen_limit",
        _HEAD
        + _GEN.replace('options={"steps": 2})', f'options={{"steps": 2}}, {written})')
        + _FLOW,
    )
    for said in (runtime, static, sidecar):
        assert said["timeoutFrom"] == "decorator"
        # JSON's 1500 is Python's 1500.0 too: the type is held.
        assert json.dumps(said["timeoutMs"]) == json.dumps(limit)


def test_a_limit_a_spread_may_give_is_not_said(tmp_path: Path) -> None:
    runtime, static, sidecar = _three(
        tmp_path,
        "gen_spread_limit",
        _HEAD
        + "EXTRA = {'timeoutMs': 5000}\n\n\n"
        + _GEN.replace('options={"steps": 2})', 'options={"steps": 2}, **EXTRA)')
        + _FLOW,
    )
    assert (runtime["timeoutMs"], runtime["timeoutFrom"]) == (5000, "decorator")
    for said in (static, sidecar):
        assert "timeoutMs" not in said and "timeoutFrom" not in said
        assert said["expressions"]["timeoutMs"] == "**EXTRA"


def test_a_negative_number_is_said_with_its_sign(tmp_path: Path) -> None:
    source = (
        _HEAD
        + '@agent(prompt="{in.Subject}", contextBudget=-5)\nclass Gen:\n    class Ports:\n'
        + '        Subject = Port[str](direction="in")\n        Out = Port[str](direction="out")\n'
        + _FLOW
    )
    path = tmp_path / "gen_sign.py"
    path.write_text(source, encoding="utf-8")
    static = static_graph_document(str(path), "flow", RuntimeError("x"))
    assert static is not None
    node = next(n for n in static["graph"]["nodes"] if n["label"] == "g")
    arguments = {
        a["name"]: a["value"] for a in node["meta"]["definitionAnnotations"][0]["arguments"]
    }
    assert arguments["contextBudget"] == "-5"
    try:
        document = _runtime(path, "flow")
    finally:
        sys.modules.pop("gen_sign", None)
    at_run = next(n for n in document["graph"]["nodes"] if n["label"] == "g")
    said = {a["name"]: a["value"] for a in at_run["meta"]["definitionAnnotations"][0]["arguments"]}
    assert said["contextBudget"] == "-5"
    # A negative option, which the decorator refuses: the static documents
    # say the file's value, with its sign, to the editor that repairs it.
    path = tmp_path / "gen_sign_option.py"
    path.write_text(
        _HEAD + _GEN.replace('{"steps": 2}', '{"seed": -1, "guidance": -2.5}') + _FLOW,
        encoding="utf-8",
    )
    static = static_graph_document(str(path), "flow", RuntimeError("x"))
    assert static is not None
    node = next(n for n in static["graph"]["nodes"] if n["label"] == "g")
    assert node["meta"]["agent"]["options"] == {"seed": -1, "guidance": -2.5}
    arguments = {
        a["name"]: a["value"] for a in node["meta"]["definitionAnnotations"][0]["arguments"]
    }
    assert arguments["options"] == '{"seed": -1, "guidance": -2.5}'


def test_a_fault_on_the_class_line_leaves_its_decorator_unread(tmp_path: Path) -> None:
    path = tmp_path / "gen_class_fault.py"
    path.write_text(_HEAD + _GEN.replace("class Gen:", "class Gen(:") + _FLOW, encoding="utf-8")
    static = _by_label(static_graph_document(str(path), "flow", SyntaxError("x")) or {})
    assert set(static["g"]) == {"unread"}
    assert static["g"]["unread"].startswith(f"line {_HEAD.count(chr(10)) + 2}: SyntaxError")


def test_options_written_over_lines_without_brackets_are_read(tmp_path: Path) -> None:
    """libcst holds a value written over lines inside the call's brackets,
    without brackets of its own, as text that Python reads only in
    brackets: the rewrite reads it so, and finds options the file
    computes, not a value it cannot read."""
    path = tmp_path / "gen_lines.py"
    path.write_text(
        _HEAD
        + 'BASE = {"steps": 2}\n\n\n'
        + _GEN.replace('options={"steps": 2})', 'options=BASE\n    | {"seed": 1})')
        + _FLOW,
        encoding="utf-8",
    )
    with pytest.raises(RewriteError) as err:
        _merge(path, "Gen", {"options": '{"steps": 3}'})
    assert err.value.diagnostic["code"] == "computed_options"
    assert "edit them in the file" in str(err.value)


#: `ROUND_TRIP` with a second image input, ``Mask``, and the roles of both
#: laid out over lines, a comment on each.
_ROLES = ROUND_TRIP.replace(
    '        "roles": {"Ref": "reference"},\n',
    '        "roles": {\n'
    '            "Ref": "reference",  # the photo\n'
    '            "Mask": "mask",  # the hole\n'
    "        },\n",
).replace(
    '        Ref = Port[File](direction="in", ext=".png")\n',
    '        Ref = Port[File](direction="in", ext=".png")\n'
    '        Mask = Port[File](direction="in", ext=".png")\n',
)
_KEPT = {
    "size": "64x64",
    "steps": 4,
    "guidance": 7.0,
    "negative_prompt": 'blurry, "low" quality, \u00e9',
}


def test_a_key_added_inside_a_nested_dict_is_written(tmp_path: Path) -> None:
    path = tmp_path / "gen_nested_key.py"
    path.write_text(
        _ROLES.replace('            "Mask": "mask",  # the hole\n', ""), encoding="utf-8"
    )
    edit = {**_KEPT, "roles": {"Ref": "reference", "Mask": "mask"}}
    code = _merge(path, "Illustrate", {"options": json.dumps(edit)})
    assert '"Mask": "mask"' in code


def test_a_nested_dict_is_merged_keeping_its_comments(tmp_path: Path) -> None:
    path = tmp_path / "gen_nested_merge.py"
    path.write_text(_ROLES, encoding="utf-8")
    edit = {**_KEPT, "roles": {"Ref": "mask", "Mask": "reference"}}
    code = _merge(path, "Illustrate", {"options": json.dumps(edit)})
    assert '            "Ref": "mask",  # the photo\n' in code
    assert '            "Mask": "reference",  # the hole\n' in code


def test_options_json_cannot_carry_are_exported_as_python(tmp_path: Path) -> None:
    """The decorator refuses a number JSON cannot carry, but a file may
    change the options after it: the export writes them as Python then."""
    source = (
        _HEAD + _GEN + "\n\nGen._wfpy_meta.agent_spec.options['guidance'] = float('inf')\n" + _FLOW
    )
    path = tmp_path / "gen_changed_inf.py"
    path.write_text(source, encoding="utf-8")
    try:
        document = _runtime(path, "flow")
    finally:
        sys.modules.pop("gen_changed_inf", None)
    node = next(n for n in document["graph"]["nodes"] if n["label"] == "g")
    said = {a["name"]: a["value"] for a in node["meta"]["definitionAnnotations"][0]["arguments"]}
    assert said["options"] == '{"steps": 2, "guidance": float("inf")}'


def test_a_json_name_as_a_key_of_an_edit_is_python_s(tmp_path: Path) -> None:
    path = tmp_path / "gen_name_key.py"
    path.write_text(
        "from wfpy import Port, agent\n\n\n"
        '@agent(prompt="{in.In}", transport="mock")\n'
        "class Talk:\n"
        "    class Ports:\n"
        '        In = Port[str](direction="in")\n'
        '        Out = Port[str](direction="out")\n',
        encoding="utf-8",
    )
    # Not JSON (a key is not a string), so read as Python with JSON's names.
    code = _merge(path, "Talk", {"mockOutputs": '{"Out": {null: [true], false: 1}}'})
    assert 'mockOutputs={"Out": {None: [True], False: 1}}' in code


def test_only_an_agent_class_is_read_for_meta_agent(tmp_path: Path) -> None:
    """A task whose decorators include one named agent that is not wfpy's
    is no agent: its node says no agent at all."""
    source = (
        _HEAD.replace("from wfpy import File, Port, agent,", "from wfpy import File, Port, task,")
        + "def agent(**kw):\n    return lambda cls: cls\n\n\n"
        + "@task\n@agent(prompt='x')\nclass Gen:\n    class Ports:\n"
        + '        Subject = Port[str](direction="in")\n'
        + '        Out = Port[str](direction="out")\n\n'
        + "    def action(self, Subject: str) -> str:\n        return Subject\n"
        + _FLOW
    )
    runtime, static, sidecar = _three(tmp_path, "gen_task_named_agent", source)
    assert runtime is None and static is None and sidecar is None


# ── The class the runtime's document reads its source from ──────────────


def test_the_runtime_reads_the_source_of_the_class_in_force(tmp_path: Path) -> None:
    """Before Python 3.13 `inspect` finds the first class of a name in a
    file. The runtime's document takes where a limit comes from from the
    decorator, and the expressions from the class the decorator was
    applied to (the line `core.agent` records)."""
    first = _GEN.replace('model="fake"', "model=MODEL").replace(
        'options={"steps": 2})', 'options={"steps": 2}, timeoutMs=5000)'
    )
    source = _HEAD + 'MODEL = "fake"\n\n\n' + first + "\n\n" + _GEN + _FLOW
    path = tmp_path / "gen_twice.py"
    path.write_text(source, encoding="utf-8")
    try:
        runtime = _by_label(_runtime(path, "flow"))["g"]
    finally:
        sys.modules.pop("gen_twice", None)
    assert runtime == {
        "prompt": "{in.Subject}",
        "model": "fake",
        **_IMAGE,
        "options": {"steps": 2},
        **_BY_KIND,
    }


def test_the_runtime_reads_the_source_of_a_class_made_in_a_function(tmp_path: Path) -> None:
    inner = "".join(
        "    " + line + "\n"
        for line in _GEN.replace('model="fake"', "model=MODEL")
        .replace('options={"steps": 2})', "options=OPTS)")
        .splitlines()
    )
    source = (
        _HEAD
        + 'MODEL = "fake"\nOPTS = {"steps": 7}\n\n\n'
        + _GEN
        + _FLOW.replace("    g = Gen()\n", inner + "    g = Gen()\n")
    )
    path = tmp_path / "gen_inner.py"
    path.write_text(source, encoding="utf-8")
    try:
        runtime = _by_label(_runtime(path, "flow"))["g"]
    finally:
        sys.modules.pop("gen_inner", None)
    assert runtime["options"] == {"steps": 7}
    assert runtime["expressions"] == {"model": "MODEL", "options": "OPTS"}


# ── What an edit writes that the rest of the engine does not read ────────


def test_an_integer_this_python_does_not_read_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "gen_digits.py"
    path.write_text(ROUND_TRIP, encoding="utf-8")
    digits = "9" * 5000
    with pytest.raises(RewriteError) as err:
        _merge(path, "Illustrate", {"options": '{"seed": ' + digits + "}"})
    assert err.value.diagnostic["code"] == "unreadable_value"
    assert "is not read by this Python" in str(err.value)
    with pytest.raises(RewriteError) as err:
        _merge(path, "Illustrate", {"timeoutMs": digits})
    assert err.value.diagnostic["code"] == "unreadable_edit"
    assert path.read_text(encoding="utf-8") == ROUND_TRIP


@pytest.mark.skipif(sys.version_info >= (3, 12), reason="this Python reads PEP 701 f-strings")
def test_a_later_python_s_syntax_is_refused_by_a_python_that_does_not_read_it(
    tmp_path: Path,
) -> None:
    path = tmp_path / "gen_pep701.py"
    path.write_text(ROUND_TRIP, encoding="utf-8")
    module, text, _revision = load_module(str(path))
    engine = RewriteEngine(str(path), module, text)
    with pytest.raises(RewriteError) as err:
        engine.update_definition_annotation(
            entityType="Illustrate",
            annotationName="agent",
            annotationText='@agent(prompt=f"{"a"}", transport="local", model="fake")',
        )
    assert err.value.diagnostic["code"] == "unreadable_value"
    with pytest.raises(RewriteError) as err:
        _merge(path, "Illustrate", {"prompt": 'f"{"a"}"'})
    assert err.value.diagnostic["code"] == "unreadable_edit"


@pytest.mark.skipif(sys.version_info < (3, 12), reason="this Python does not read it")
def test_a_python_that_reads_the_syntax_writes_it_unchecked(tmp_path: Path) -> None:
    path = tmp_path / "gen_pep701_ok.py"
    path.write_text(ROUND_TRIP, encoding="utf-8")
    answer = _handle_request(
        {
            "file": str(path),
            "op": "wfpy.mergeDefinitionAnnotationArgs",
            "args": {
                "entityType": "Illustrate",
                "annotationName": "agent",
                "argUpdates": {"prompt": 'f"{"a"}"'},
            },
        }
    )
    assert answer.status == "ok", answer.message
    (warning,) = answer.diagnostic["warnings"]
    assert warning["code"] == "unchecked_agent"


#: `ROUND_TRIP` with no image input: its options may be removed.
_NO_REF = (
    ROUND_TRIP.replace('        Ref = Port[File](direction="in", ext=".png")\n', "")
    .replace('    connect("Ref", i.Ref)\n', "")
    .replace(', "Ref": File}', "}")
)


def test_removing_every_option_leaves_no_comment_of_theirs(tmp_path: Path) -> None:
    path = tmp_path / "gen_all_gone.py"
    path.write_text(_NO_REF.replace('"roles": {"Ref": "reference"},', '"seed": 1,  # its seed'))
    code = _merge(path, "Illustrate", {"options": "{}"})
    assert "    options={},\n" in code
    for comment in ("# small, for a test", "# the reference picture", "# its seed"):
        assert comment not in code


@pytest.mark.parametrize(
    ("file_options", "edit", "read"),
    [
        # An edit that says a key twice: JSON's reading, the last.
        ('"steps": 4,', '{"steps": 4, "steps": 5}', {"steps": 5}),
        # A file that says it twice: each entry takes the edit's value.
        ('"steps": 4,\n        "steps": 5,', '{"steps": 6}', {"steps": 6}),
        ('"steps": 4,\n        "steps": 5,', "{}", {}),
    ],
    ids=["in-the-edit", "in-the-file", "removed-from-the-file"],
)
def test_a_key_said_twice_is_merged_as_python_reads_it(
    tmp_path: Path, file_options: str, edit: str, read: dict[str, Any]
) -> None:
    source = _NO_REF.replace(
        _NO_REF[_NO_REF.index("    options={") : _NO_REF.index("\n)\nclass")],
        "    options={\n        " + file_options + "\n    },",
    )
    path = tmp_path / f"gen_twice_{len(file_options)}_{len(edit)}.py"
    path.write_text(source, encoding="utf-8")
    path.write_text(_merge(path, "Illustrate", {"options": edit}), encoding="utf-8")
    try:
        module = _load_module(str(path))
        assert module.Illustrate._wfpy_meta.agent_spec.options == read
    finally:
        sys.modules.pop(path.stem, None)


def test_an_integer_past_two_to_the_53_is_written_exactly(tmp_path: Path) -> None:
    path = tmp_path / "gen_big_seed.py"
    path.write_text(ROUND_TRIP, encoding="utf-8")
    code = _merge(
        path, "Illustrate", {"options": '{"seed": 9007199254740993, "roles": {"Ref": "reference"}}'}
    )
    assert '"seed": 9007199254740993' in code


def test_a_nul_in_an_edit_is_refused_on_every_python(tmp_path: Path) -> None:
    """Python 3.10 raises ValueError, a later Python SyntaxError, for a NUL
    in source text: either way no Python reads the file the edit would
    write."""
    path = tmp_path / "gen_nul.py"
    path.write_text(ROUND_TRIP, encoding="utf-8")
    with pytest.raises(RewriteError) as err:
        _merge(path, "Illustrate", {"options": '{"negative_prompt": "x' + chr(0) + '"}'})
    assert err.value.diagnostic["code"] == "unreadable_value"
    assert path.read_text(encoding="utf-8") == ROUND_TRIP


@pytest.mark.parametrize(
    ("types", "output"),
    [
        ("class Png(File):\n    pass\n\n\n", "Png"),
        ("Img = File\n\n\n", "Img"),
    ],
    ids=["subclass", "alias"],
)
def test_the_kind_is_read_from_an_output_type_the_decorator_reads_as_a_file(
    tmp_path: Path, types: str, output: str
) -> None:
    source = _HEAD + types + _GEN.replace("Image = Port[File]", f"Image = Port[{output}]") + _FLOW
    runtime, static, sidecar = _three(tmp_path, f"gen_type_{output.lower()}", source)
    assert runtime == static == sidecar == _GEN_AT_RUN


def test_the_runtime_reads_its_class_not_a_later_one_of_the_name(tmp_path: Path) -> None:
    """A class of the same name defined later, in a function never called,
    is not the class the decorator was applied to."""
    source = (
        _HEAD
        + 'MODEL = "fake"\nOPTS = {"steps": 7}\n\n\n'
        + _GEN.replace('model="fake"', "model=MODEL")
        + "\n\ndef unused():\n"
        + "".join(
            "    " + line + "\n"
            for line in _GEN.replace('options={"steps": 2})', "options=OPTS)").splitlines()
        )
        + "    return Gen\n"
        + _FLOW
    )
    path = tmp_path / "gen_later.py"
    path.write_text(source, encoding="utf-8")
    try:
        runtime = _by_label(_runtime(path, "flow"))["g"]
    finally:
        sys.modules.pop(path.stem, None)
    assert runtime == {**_GEN_AT_RUN, "expressions": {"model": "MODEL"}}


def test_the_runtime_reads_the_innermost_class_that_holds_the_decorator(tmp_path: Path) -> None:
    """An agent class inside a class of the same name: the decorator was
    applied to the inner one."""
    source = (
        _HEAD
        + 'MODEL = "fake"\n\n\n'
        + "class Gen:\n"
        + "".join(
            "    " + line + "\n"
            for line in _GEN.replace('model="fake"', "model=MODEL").splitlines()
        )
        + _FLOW.replace("g = Gen()", "g = Gen.Gen()")
    )
    path = tmp_path / "gen_inner_same.py"
    path.write_text(source, encoding="utf-8")
    try:
        runtime = _by_label(_runtime(path, "flow"))["g"]
    finally:
        sys.modules.pop(path.stem, None)
    assert runtime == {**_GEN_AT_RUN, "expressions": {"model": "MODEL"}}


_REDRAWN_LIB = """from wfpy import File, Port, agent


@agent(prompt="{in.Subject}", transport="local", model="fake", options={"steps": 2})
class Gen:
    class Ports:
        Subject = Port[str](direction="in")
        Image = Port[File](direction="out", ext=".png")
"""
_REDRAWN = """from wfpy import File, Port, agent, connect, workflow
from gen_redrawn_lib import Gen


@agent(prompt="{in.Subject}", transport="local", model="fake", options={"steps": 2})
class Own:
    class Ports:
        Subject = Port[str](direction="in")
        Image = Port[File](direction="out", ext=".png")


@workflow
def flow(text: str) -> File:
    g = Gen()
    o = Own()
    connect(text, g.Subject)
    connect(text, o.Subject)
    return g.Image
"""


def test_a_file_edited_between_two_drawings_is_drawn_as_it_is_now(tmp_path: Path) -> None:
    """A drawing reads what it needs of a whole module once
    (`_agent_source._Facts`: the module's bindings, the other uses of each
    name, what may bind one, each class made) and keeps it on the module's
    parsed tree, which lasts as long as the drawing: a file edited after a
    drawing is read again by the next, the file drawn and the file a class
    is imported from alike, and so is the workflow function's own body."""
    lib = tmp_path / "gen_redrawn_lib.py"
    path = tmp_path / "gen_redrawn.py"
    lib.write_text(_REDRAWN_LIB, encoding="utf-8")
    path.write_text(_REDRAWN, encoding="utf-8")

    def drawn() -> tuple[dict[str, Any], dict[str, Any]]:
        static = _by_label(static_graph_document(str(path), "flow", RuntimeError("x")) or {})
        sidecar = _sidecar_by_id(_sidecar(path, "flow"))
        return static, sidecar

    static, sidecar = drawn()
    assert static["g"]["options"] == sidecar["g"]["options"] == {"steps": 2}
    assert static["o"]["options"] == sidecar["o"]["options"] == {"steps": 2}
    lib.write_text(_REDRAWN_LIB.replace('{"steps": 2}', '{"steps": 3}'), encoding="utf-8")
    path.write_text(_REDRAWN.replace('{"steps": 2}', '{"steps": 4}'), encoding="utf-8")
    static, sidecar = drawn()
    assert static["g"]["options"] == sidecar["g"]["options"] == {"steps": 3}
    assert static["o"]["options"] == sidecar["o"]["options"] == {"steps": 4}
    # A use of the class that may change it, written after the first two
    # drawings: the class is not known to be the one a run has.
    path.write_text(_REDRAWN + "\n\nOwn.extra = 1\n", encoding="utf-8")
    static, sidecar = drawn()
    assert set(static["o"]) == set(sidecar["o"]) == {"unread"}
    assert static["g"]["options"] == {"steps": 3}
    # The workflow function binds the name itself: to the other class, whose
    # node a run makes, or to what only a run says.
    path.write_text(
        _REDRAWN.replace("    g = Gen()\n", "    Own = Gen\n    g = Gen()\n"), encoding="utf-8"
    )
    static, sidecar = drawn()
    assert static["o"]["options"] == sidecar["o"]["options"] == {"steps": 3}
    path.write_text(
        _REDRAWN.replace("    g = Gen()\n", "    Own = [Gen][0]\n    g = Gen()\n"), encoding="utf-8"
    )
    static, sidecar = drawn()
    assert static["o"] == sidecar["o"]
    assert "bound inside the workflow function flow" in sidecar["o"]["unread"], sidecar["o"]
    path.write_text(_REDRAWN, encoding="utf-8")
    static, sidecar = drawn()
    assert static["o"]["options"] == sidecar["o"]["options"] == {"steps": 2}


def test_the_names_a_workflow_binds_are_read_from_the_function_drawn(tmp_path: Path) -> None:
    """The workflow function's own names are read from the module's tree,
    from the function of the same names in the same place among those
    names: a function of the name under an ``if`` above it binds ``Gen``,
    and the one drawn does not."""
    path = tmp_path / "gen_two_flows.py"
    path.write_text(
        _REDRAWN.replace(
            "@workflow\ndef flow(",
            "if False:\n\n    def flow() -> None:\n        Gen = None\n\n\n@workflow\ndef flow(",
        ).replace("from gen_redrawn_lib import Gen\n", "")
        + "\n\n"
        + _REDRAWN_LIB.split("\n\n\n", 1)[1],
        encoding="utf-8",
    )
    static = _by_label(static_graph_document(str(path), "flow", RuntimeError("x")) or {})
    sidecar = _sidecar_by_id(_sidecar(path, "flow"))
    assert static["g"] == sidecar["g"]
    assert "unread" not in sidecar["g"] and sidecar["g"]["options"] == {"steps": 2}, sidecar["g"]


def test_a_class_a_workflow_binds_is_said_where_this_python_does_not_parse_the_file(
    tmp_path: Path,
) -> None:
    """A workflow that binds a class's name itself makes its instance of
    that class: the node says the module's class is not the one read. A
    Python before 3.12 does not parse a PEP 701 f-string of the function,
    which libcst does: the names are read from the repaired text, not left
    out, and the node says the same as on 3.12 (round 4 claimed ``Gen``'s
    metadata for an instance of ``Other`` there)."""
    path = tmp_path / "gen_bound_in_flow.py"
    path.write_text(
        "from wfpy import File, Port, agent, connect, workflow\n\n\n"
        '@agent(prompt="{in.Subject}", transport="local", model="fake")\n'
        "class Gen:\n    class Ports:\n"
        '        Subject = Port[str](direction="in")\n'
        '        Image = Port[File](direction="out", ext=".png")\n\n\n'
        '@agent(prompt="{in.Subject} other", transport="local", model="fake")\n'
        "class Other:\n    class Ports:\n"
        '        Subject = Port[str](direction="in")\n'
        '        Image = Port[File](direction="out", ext=".png")\n\n\n'
        '@workflow(inputs={"S": str}, outputs={"Image": File})\n'
        "def flow() -> None:\n"
        "    Gen = [Other][0]\n"
        '    label = f"{"a"}"\n'
        "    g = Gen()\n"
        '    connect("S", g.Subject)\n'
        '    connect(g.Image, "Image")\n',
        encoding="utf-8",
    )
    said = _sidecar_by_id(_sidecar(path, "flow"))["g"]
    assert said == {
        "unread": "Gen is bound inside the workflow function flow, "
        "where the instance is made of that class"
    }


def test_each_node_of_one_class_has_its_own_agent_metadata(tmp_path: Path) -> None:
    """The class of several nodes is read once, and each node is given its
    own copy of the reading: a caller that changes one node's agent
    metadata leaves the others' as they were."""
    path = tmp_path / "gen_twice.py"
    path.write_text(
        _REDRAWN.replace("from gen_redrawn_lib import Gen\n", "").replace(
            "    o = Own()\n", "    o = Own()\n    p = Own()\n"
        ),
        encoding="utf-8",
    )
    for graph in (
        _sidecar(path, "flow"),
        (static_graph_document(str(path), "flow", RuntimeError("x")) or {})["graph"],
    ):
        own = [node for node in graph["nodes"] if node.get("label", node["id"]) in ("o", "p")]
        metas = [node.get("metadata") or node.get("meta") or {} for node in own]
        assert len(metas) == 2 and metas[0]["agent"] == metas[1]["agent"], metas
        other = json.loads(json.dumps(metas[1]))
        metas[0]["agent"]["options"]["steps"] = 9
        metas[0]["definitionAnnotations"][0]["arguments"].clear()
        assert metas[1] == other and metas[1]["agent"]["options"] == {"steps": 2}


def test_an_http_media_agent_is_said_alike_by_the_three_documents(tmp_path: Path) -> None:
    """``meta.agent`` of an ``http-media`` agent, with its provider and
    endpoint as arguments of the annotation: the runtime's, the static
    plan's and the sidecar's say it alike, and the runtime's annotation
    gives what the file writes."""
    gen_class = (
        '@agent(prompt="{in.Subject}", transport="http-media", model="m1",\n'
        '       endpoint="http://127.0.0.1:9/v1", provider="openai",\n'
        '       options={"api": "vllm-omni", "steps": 4, "extra": {"user": "x"}})\n'
        "class Gen:\n"
        "    class Ports:\n"
        '        Subject = Port[str](direction="in")\n'
        '        Image = Port[File](direction="out", ext=".webp")\n'
    )
    runtime, static, sidecar = _three(tmp_path, "gen_http", _HEAD + gen_class + _FLOW)
    assert runtime == {
        "prompt": "{in.Subject}",
        "model": "m1",
        "transport": "http-media",
        "kind": "image",
        "options": {"api": "vllm-omni", "steps": 4, "extra": {"user": "x"}},
        "timeoutMs": 600_000,
        "timeoutFrom": "kind",
    }
    assert static == runtime
    assert sidecar == runtime
    path = tmp_path / "gen_http_doc.py"
    path.write_text(_HEAD + gen_class + _FLOW, encoding="utf-8")
    static_document = static_graph_document(str(path), "flow", RuntimeError("x"))
    assert static_document is not None
    try:
        at_run = _annotations(_runtime(path, "flow"), "g")
    finally:
        sys.modules.pop(path.stem, None)
    assert _annotations(static_document, "g") == at_run
    by_name = {a["name"]: a["value"] for a in at_run["arguments"]}
    assert by_name["endpoint"] == '"http://127.0.0.1:9/v1"' and by_name["provider"] == '"openai"'
