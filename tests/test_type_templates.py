"""The templates a new class is made from (`wfpy.type_templates`).

Every template wfpy ships is a class that loads, plans and runs: each is
imported here and run in a one-node workflow on the mock transport, as the
examples are run. Then the lookup (the workspace's, the user's, wfpy's own,
the nearest of an id winning), the rules a template file keeps and the
problem each broken rule gives, the copy into a workflow file and its
imports, and the sidecar and the CLI that offer them.

Nothing here depends on whether an agent is stateful by default: a template
that leaves `stateful` out is checked for leaving it out.
"""

from __future__ import annotations

import importlib.util
import json
import os
import struct
import subprocess
import sys
import zlib
from pathlib import Path
from typing import Any

import libcst as cst
import pytest

import wfpy
from wfpy import connect, run, workflow
from wfpy._project_index import type_parameters
from wfpy.rewrite import RewriteEngine, RewriteError
from wfpy.sidecar import FEATURES, SUPPORTED_OPS, _handle_request
from wfpy.type_templates import (
    TEMPLATES_DIR,
    TemplateError,
    find_template,
    list_templates,
    lookup,
)

REPO = Path(__file__).resolve().parents[1]
SHIPPED = sorted(path.stem for path in (TEMPLATES_DIR / "agent").glob("*.py"))

# What each shipped template sets beyond `transport="acp"`. `stateful`:
# False where it is written, None where it is left to the default.
SETTINGS: dict[str, dict[str, Any]] = {
    "blank": {"stateful": None, "tools": "wfpy-none", "ask_user": False, "validators": 0},
    "summarizer": {"stateful": False, "tools": "wfpy-none", "ask_user": False, "validators": 0},
    "classifier": {"stateful": False, "tools": "wfpy-none", "ask_user": False, "validators": 0},
    "extractor": {"stateful": False, "tools": "wfpy-none", "ask_user": False, "validators": 0},
    "writer": {"stateful": None, "tools": "wfpy-none", "ask_user": False, "validators": 0},
    "critic": {"stateful": None, "tools": "wfpy-none", "ask_user": False, "validators": 0},
    "code_reviewer": {"stateful": False, "tools": "native", "ask_user": False, "validators": 0},
    "researcher": {"stateful": False, "tools": "native", "ask_user": False, "validators": 0},
    "checked_generator": {"stateful": None, "tools": "native", "ask_user": False, "validators": 1},
    "clarifier": {"stateful": False, "tools": "wfpy-none", "ask_user": True, "validators": 0},
    "plotter": {"stateful": False, "tools": "native", "ask_user": False, "validators": 1},
}

# The generation agents among them: a model that draws, not a conversation.
# Each names a model a person replaces, one that names no table of the run
# and nothing on disk or on the hub, so that nothing is loaded, downloaded
# or sent when the class is made, planned or exported.
GENERATION: dict[str, dict[str, Any]] = {
    "image_generator": {"transport": "local", "model": "image-model", "ext": ".png"},
    "image_editor": {"transport": "http-media", "model": "image-server", "ext": ".png"},
    "video_generator": {"transport": "local", "model": "video-model", "ext": ".mp4"},
}


@pytest.fixture(autouse=True)
def _no_user_templates(tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The templates of the user who runs the suite stay out of it."""
    config = tmp_path_factory.mktemp("config")
    monkeypatch.setenv("XDG_CONFIG_HOME", str(config))
    return config


def _load(stem: str) -> type:
    path = TEMPLATES_DIR / "agent" / f"{stem}.py"
    spec = importlib.util.spec_from_file_location(f"wfpy_template_{stem}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    classes = [v for v in vars(module).values() if isinstance(v, type) and hasattr(v, "_wfpy_meta")]
    assert len(classes) == 1, classes
    return classes[0]


def test_wfpy_ships_the_set() -> None:
    assert SHIPPED == sorted({**SETTINGS, **GENERATION})


@pytest.mark.parametrize("stem", sorted(GENERATION))
def test_each_generation_template_is_taken_as_written_and_starts_nothing(
    stem: str, tmp_path: Path
) -> None:
    from wfpy._generation_runtime import output_medium
    from wfpy._model_host_client import REGISTRY
    from wfpy.graph import export_graph_json
    from wfpy.runner import _build_workflow_graph, build_plan

    started: list[Any] = []
    REGISTRY.on_start.append(started.append)
    try:
        cls = _load(stem)  # the decorator takes the class as the file writes it
        meta = cls._wfpy_meta  # type: ignore[attr-defined]
        spec, expected = meta.agent_spec, GENERATION[stem]
        assert (spec.transport, spec.model) == (expected["transport"], expected["model"])
        assert spec.stateful is False and spec.mock_outputs is None
        (out,) = meta.output_ports.values()
        assert out.port_type is wfpy.File and out.ext == expected["ext"]
        medium = "video" if stem.startswith("video") else "image"
        assert output_medium(meta.output_ports) == medium
        assert "{in." in spec.prompt

        @workflow(outputs={"Y": wfpy.File})
        def one_node() -> None:
            node = cls()
            for port in meta.input_ports:
                connect(port.lower(), getattr(node, port))
            connect(getattr(node, next(iter(meta.output_ports))), "Y")

        wf = one_node._wfpy_workflow
        graph = _build_workflow_graph(wf)
        assert export_graph_json(graph) and build_plan(graph, wf)
    finally:
        REGISTRY.on_start.remove(started.append)
    assert started == []  # no model host for a class made, planned or exported


@pytest.mark.parametrize("stem", ["image_generator", "image_editor"])
def test_an_image_template_draws_on_the_fake_engine(stem: str, tmp_path: Path) -> None:
    """The template's own class, its model the fake engine's and on the
    local transport: the prompt it fills and the picture it gives. (The
    video template's .mp4 is not one the fake engine writes.)"""
    text = (TEMPLATES_DIR / "agent" / f"{stem}.py").read_text(encoding="utf-8")
    text = text.replace('transport="http-media"', 'transport="local"')
    text = text.replace(f'model="{GENERATION[stem]["model"]}"', 'model="fake"')
    text = text.replace('"size": "1024x1024"', '"size": "64x64"')
    path = tmp_path / f"{stem}.py"
    path.write_text(text, encoding="utf-8")
    spec = importlib.util.spec_from_file_location(f"fake_{stem}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    (cls,) = [v for v in vars(module).values() if isinstance(v, type) and hasattr(v, "_wfpy_meta")]
    inputs = list(cls._wfpy_meta.input_ports)
    photo = tmp_path / "photo.png"
    photo.write_bytes(_png())

    @workflow(inputs={name: (wfpy.File if name == "Photo" else str) for name in inputs},
              outputs={"Y": wfpy.File})
    def one_node() -> None:
        node = cls()
        for name in inputs:
            connect(name, getattr(node, name))
        connect(node.Image, "Y")

    values = {name: (str(photo) if name == "Photo" else "a lighthouse") for name in inputs}
    (picture,) = run(one_node, values, out_dir=tmp_path / "out", run_id=stem)["Y"]
    assert Path(picture).read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    data, at, facts = Path(picture).read_bytes(), 8, {}
    while at < len(data):  # the fake engine's request, in its text chunk
        (size,) = struct.unpack(">I", data[at : at + 4])
        body = data[at + 8 : at + 8 + size]
        if data[at + 4 : at + 8] == b"tEXt" and body.startswith(b"parameters\x00"):
            facts = json.loads(body[len(b"parameters\x00") :].decode("latin-1"))
        at += 12 + size
    prompt = facts["prompt"]
    assert prompt == ("a lighthouse, soft light, fine detail" if stem == "image_generator"
                      else "a lighthouse")


@pytest.mark.parametrize("stem", sorted(SETTINGS))
def test_each_shipped_template_is_an_acp_agent_with_its_settings(stem: str) -> None:
    cls = _load(stem)
    meta = cls._wfpy_meta  # type: ignore[attr-defined]
    spec = meta.agent_spec
    expected = SETTINGS[stem]
    assert meta.kind == "agent"
    # The connector and the model the IDE has chosen.
    assert spec.transport == "acp"
    assert not spec.connector and not spec.model
    # No mock outputs: the panel would mark them "not read" on every run.
    assert spec.mock_outputs is None
    assert spec.cli_tools_mode == expected["tools"]
    assert bool(spec.ask_user) is expected["ask_user"]
    assert len(spec.output_validators or []) == expected["validators"]
    text = (TEMPLATES_DIR / "agent" / f"{stem}.py").read_text(encoding="utf-8")
    if expected["stateful"] is None:
        assert "stateful" not in text, "left to the default"
    else:
        assert spec.stateful is expected["stateful"]
    # A port of every agent says its direction, and the prompt is one.
    assert meta.input_ports and meta.output_ports
    assert len(spec.prompt) > 30


@pytest.mark.parametrize("stem", sorted(SETTINGS))
def test_each_shipped_template_runs_in_a_workflow_on_the_mock_transport(
    stem: str, tmp_path: Path
) -> None:
    cls = _load(stem)
    meta = cls._wfpy_meta  # type: ignore[attr-defined]
    meta.agent_spec.transport = "mock"
    in_port, out_port = next(iter(meta.input_ports)), next(iter(meta.output_ports))
    in_type = meta.input_ports[in_port].port_type
    kwargs = {"labels": ["bug", "feature", "other"]} if stem == "classifier" else {}

    @workflow(inputs={"X": in_type}, outputs={"Y": meta.output_ports[out_port].port_type})
    def one_node() -> None:
        node = cls(**kwargs)
        connect("X", getattr(node, in_port))
        connect(getattr(node, out_port), "Y")

    value: object = "a request"
    if in_type is wfpy.File:
        source = tmp_path / "sample.py"
        source.write_text("def f(x):\n    return x + 1\n", encoding="utf-8")
        value = str(source)
    result = run(one_node, {"X": value}, out_dir=tmp_path / "out", run_id=stem)
    assert "Y" in result


def test_only_the_classifier_asks_for_a_parameter() -> None:
    for stem in SHIPPED:
        path = TEMPLATES_DIR / "agent" / f"{stem}.py"
        cls = _load(stem)
        params = type_parameters(str(path), cls.__name__)["parameters"]
        required = [p["name"] for p in params if "defaultValue" not in p]
        assert required == (["labels"] if stem == "classifier" else []), stem


# ── The plot check ─────────────────────────────────────────────────────


def _png(width: int = 3, height: int = 2) -> bytes:
    def chunk(kind: bytes, body: bytes) -> bytes:
        return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))

    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    rows = b"".join(b"\x00" + b"\xff\x00\x00" * width for _ in range(height))
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(rows))
        + chunk(b"IEND", b"")
    )


def _check_plot(path: Path) -> subprocess.CompletedProcess[str]:
    validator = _load("plotter")._wfpy_meta.agent_spec.output_validators[0]  # type: ignore[attr-defined]
    args = [arg.replace("{file}", str(path)) for arg in validator.args]
    return subprocess.run([validator.cmd, *args], capture_output=True, text=True, check=False)


def test_the_plot_check_passes_a_png(tmp_path: Path) -> None:
    image = tmp_path / "plot.png"
    image.write_bytes(_png())
    done = _check_plot(image)
    assert done.returncode == 0, done.stderr
    assert "3 x 2 pixels" in done.stdout


@pytest.mark.parametrize(
    "content, says",
    [
        (b"", "is empty"),
        (b"matplotlib is not installed", "it holds the text 'matplotlib is not installed'"),
        (_png()[:40], "cut short or damaged"),
        (_png()[:8], "no image data"),
        (_png().replace(b"IHDR", b"IHDX", 1), "damaged"),
    ],
)
def test_the_plot_check_refuses_what_is_no_png(tmp_path: Path, content: bytes, says: str) -> None:
    image = tmp_path / "plot.png"
    image.write_bytes(content)
    done = _check_plot(image)
    assert done.returncode != 0
    assert says in done.stderr


# ── Lookup ─────────────────────────────────────────────────────────────

TEMPLATE = '''"""{label}
{description}
"""
from wfpy import Port, agent


@agent(prompt="Answer.", transport="acp")
class {name}:
    class Ports:
        In = Port[str](direction="in")
        Out = Port[str](direction="out")
'''


def _project(tmp_path: Path) -> Path:
    root = tmp_path / "proj"
    root.mkdir()
    (root / "pyproject.toml").write_text("[project]\nname = 'p'\n", encoding="utf-8")
    flow = root / "flow.py"
    flow.write_text(
        '"""A flow."""\nfrom wfpy import connect, workflow\n\n\n@workflow\ndef flow():\n    pass\n',
        encoding="utf-8",
    )
    return flow


def _write(folder: Path, stem: str, text: str) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{stem}.py"
    path.write_text(text, encoding="utf-8")
    return path


def test_the_nearest_template_of_an_id_wins(tmp_path: Path, _no_user_templates: Path) -> None:
    flow = _project(tmp_path)
    workspace = flow.parent / ".wfpy" / "templates" / "agent"
    user = _no_user_templates / "wfpy" / "templates" / "agent"
    _write(user, "critic", TEMPLATE.format(label="Our critic", description="The user's.", name="Critic"))
    _write(user, "reviewer", TEMPLATE.format(label="Reviewer", description="Ours.", name="Reviewer"))
    _write(workspace, "reviewer", TEMPLATE.format(label="Team reviewer", description="The team's.", name="Reviewer"))

    found = {t.id: t for t in list_templates("agent", flow)}
    assert found["critic"].folder == "user" and found["critic"].label == "Our critic"
    assert found["critic"].shadows == ("wfpy",)
    assert found["reviewer"].folder == "workspace" and found["reviewer"].shadows == ("user",)
    assert found["summarizer"].folder == "wfpy" and found["summarizer"].shadows == ()
    # The blank first, then by label.
    labels = [t.label for t in list_templates("agent", flow)]
    assert labels[0] == "Blank agent"
    assert labels[1:] == sorted(labels[1:], key=str.lower)

    roots = lookup("agent", flow)["roots"]
    assert [r["folder"] for r in roots] == ["workspace", "user", "wfpy"]
    assert roots[0]["path"] == str(workspace)


def test_a_file_outside_any_project_has_no_workspace_folder(tmp_path: Path) -> None:
    lonely = tmp_path / "lonely" / "flow.py"
    lonely.parent.mkdir()
    lonely.write_text("", encoding="utf-8")
    assert [r["folder"] for r in lookup("agent", lonely)["roots"]] == ["user", "wfpy"]


@pytest.mark.parametrize(
    "text, problem",
    [
        ("from wfpy import agent\n", "no docstring"),
        ('"""Two\n"""\nfrom wfpy import Port, agent\nX = 1\n', "top-level code"),
        ('"""Odd\n"""\nfrom wfpy import Port as P, agent\n', "with `as`"),
        ('"""Odd\n"""\nfrom .sibling import thing\n', "relative or star"),
        ('"""Odd\n"""\nfrom wfpy import *\n', "relative or star"),
        ('"""None\n"""\nfrom wfpy import agent\n', "0 classes"),
        ('"""Plain\n"""\nclass A:\n    pass\n', "not decorated @agent"),
        ('"""Broken\n"""\ndef (:\n', "does not parse"),
    ],
)
def test_a_template_that_breaks_a_rule_is_listed_with_its_problem(
    tmp_path: Path, text: str, problem: str
) -> None:
    flow = _project(tmp_path)
    _write(flow.parent / ".wfpy" / "templates" / "agent", "odd", text)
    odd = next(t for t in list_templates("agent", flow) if t.id == "odd")
    assert odd.problem is not None and problem in odd.problem
    with pytest.raises(TemplateError) as raised:
        find_template("agent", "odd", flow)
    assert raised.value.code == "template_problem"


def test_an_unknown_template_names_the_ones_there_are(tmp_path: Path) -> None:
    flow = _project(tmp_path)
    with pytest.raises(TemplateError) as raised:
        find_template("agent", "nope", flow)
    assert raised.value.code == "template_not_found"
    assert "summarizer" in str(raised.value)


# ── The copy ───────────────────────────────────────────────────────────


def _engine(flow: Path) -> RewriteEngine:
    source = flow.read_text(encoding="utf-8")
    return RewriteEngine(str(flow), cst.parse_module(source), source)


def _plans(flow: Path) -> dict:
    command = [sys.executable, "-m", "wfpy.cli", "plan", flow.name, "--format", "graph"]
    env = {**os.environ, "PYTHONPATH": str(REPO / "src")}
    done = subprocess.run(command, cwd=flow.parent, capture_output=True, text=True, env=env, check=False)
    assert done.returncode == 0, done.stderr[-2000:]
    return json.loads(done.stdout)


def test_a_template_is_copied_renamed_with_its_imports_folded(tmp_path: Path) -> None:
    flow = _project(tmp_path)
    engine = _engine(flow)
    engine.create_task_type(kind="agent", name="Check", template="checked_generator")
    engine.save()
    after = flow.read_text(encoding="utf-8")
    assert '"""A flow."""\nimport sys\n\nfrom wfpy import File, Port, agent, connect, workflow\n' in after
    assert "\n\n\n@agent(\n" in after and "class Check:\n" in after
    assert "class Generator" not in after
    assert '"""Checked generator' not in after  # the docstring of the module stays behind
    assert after.count("from wfpy import") == 1
    namespace: dict[str, Any] = {}
    exec(compile(after, str(flow), "exec"), namespace)
    assert namespace["Check"]._wfpy_meta.agent_spec.output_validators[0].cmd == sys.executable
    _plans(flow)


def test_every_shipped_template_copies_into_one_file_that_plans(tmp_path: Path) -> None:
    flow = _project(tmp_path)
    engine = _engine(flow)
    for stem in SHIPPED:
        engine.create_task_type(kind="agent", name=f"T_{stem}", template=stem)
    engine.save()
    after = flow.read_text(encoding="utf-8")
    compile(after, str(flow), "exec")
    assert after.count("from wfpy import") == 1 and after.count("import sys\n") == 1
    _plans(flow)


def test_a_new_agent_without_a_template_is_the_nearest_blank(tmp_path: Path) -> None:
    flow = _project(tmp_path)
    engine = _engine(flow)
    engine.create_task_type(kind="agent", name="Helper")
    assert 'prompt="Do what the request you are given asks."' in engine.module.code

    # A workspace blank is the house default.
    _write(
        flow.parent / ".wfpy" / "templates" / "agent",
        "blank",
        TEMPLATE.format(label="Blank agent", description="Ours.", name="Agent").replace(
            'transport="acp"', 'transport="acp", model="house/model"'
        ),
    )
    engine = _engine(flow)
    engine.create_task_type(kind="agent", name="Helper")
    assert 'model="house/model"' in engine.module.code


def test_without_any_blank_the_agent_is_written_as_before(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("wfpy.type_templates.TEMPLATES_DIR", tmp_path / "none")
    flow = _project(tmp_path)
    engine = _engine(flow)
    engine.create_task_type(kind="agent", name="Helper")
    assert 'transport="acp"' in engine.module.code and "Port[str]" in engine.module.code


def test_other_kinds_are_written_as_before(tmp_path: Path) -> None:
    flow = _project(tmp_path)
    engine = _engine(flow)
    engine.create_task_type(kind="task", name="Step")
    assert 'In = Port[Any](direction="in")' in engine.module.code


@pytest.mark.parametrize(
    "source, code",
    [
        ('"""A flow."""\nclass Critic:\n    pass\n', "name_taken"),
        ('"""A flow."""\nfrom mylib import File\n', "template_import_conflict"),
        ('"""A flow."""\nsys = None\n', "template_import_conflict"),
    ],
)
def test_a_copy_that_would_clash_is_refused(tmp_path: Path, source: str, code: str) -> None:
    flow = _project(tmp_path)
    flow.write_text(source, encoding="utf-8")
    template = "checked_generator" if code == "template_import_conflict" else "critic"
    name = "Critic" if code == "name_taken" else "Check"
    with pytest.raises(RewriteError) as raised:
        _engine(flow).create_task_type(kind="agent", name=name, template=template)
    assert raised.value.diagnostic and raised.value.diagnostic["code"] == code


def test_a_name_the_template_imports_is_not_free_for_the_class(tmp_path: Path) -> None:
    # `class File` after `from wfpy import File` shadows the import the copied
    # class is written with, so the name is refused as any taken one is.
    flow = _project(tmp_path)
    with pytest.raises(RewriteError) as raised:
        _engine(flow).create_task_type(kind="agent", name="File", template="plotter")
    assert raised.value.diagnostic and raised.value.diagnostic["code"] == "name_taken"


def test_a_name_imported_under_an_alias_is_added_plainly(tmp_path: Path) -> None:
    # The copied class says `Port`, and `Port as P` does not bind it.
    flow = _project(tmp_path)
    flow.write_text(
        '"""A flow."""\nfrom wfpy import Port as P, agent, workflow\n',
        encoding="utf-8",
    )
    engine = _engine(flow)
    engine.create_task_type(kind="agent", name="Sum", template="summarizer")
    code = engine.module.code
    assert "from wfpy import Port as P, Port, agent, workflow" in code
    namespace: dict[str, Any] = {}
    exec(compile(code, str(flow), "exec"), namespace)
    assert namespace["Sum"]._wfpy_meta.input_ports["In"].port_type is str


def test_an_unknown_or_broken_template_is_refused(tmp_path: Path) -> None:
    flow = _project(tmp_path)
    with pytest.raises(RewriteError) as raised:
        _engine(flow).create_task_type(kind="agent", name="X", template="nope")
    assert raised.value.diagnostic and raised.value.diagnostic["code"] == "template_not_found"
    _write(flow.parent / ".wfpy" / "templates" / "agent", "nope2", "from wfpy import agent\n")
    with pytest.raises(RewriteError) as raised:
        _engine(flow).create_task_type(kind="agent", name="X", template="nope2")
    assert raised.value.diagnostic and raised.value.diagnostic["code"] == "template_problem"


def test_a_blank_that_breaks_a_rule_does_not_stop_a_new_agent(tmp_path: Path) -> None:
    # Every new agent of a kind is made from its blank, so a broken one in a
    # workspace would stop them all. The next folder's blank is used instead,
    # and the broken file is listed with its problem as any other is.
    flow = _project(tmp_path)
    _write(flow.parent / ".wfpy" / "templates" / "agent", "blank", "from wfpy import agent\n")
    engine = _engine(flow)
    engine.create_task_type(kind="agent", name="Helper")
    assert 'prompt="Do what the request you are given asks."' in engine.module.code
    blank = next(t for t in list_templates("agent", flow) if t.id == "blank")
    assert blank.folder == "workspace" and blank.problem


# ── The sidecar and the CLI ────────────────────────────────────────────


def _send(file: Path, op: str, **args: object) -> Any:
    return _handle_request({"file": str(file), "op": f"wfpy.{op}", "args": args})


def test_the_sidecar_offers_the_templates_as_choices(tmp_path: Path) -> None:
    flow = _project(tmp_path)
    _write(flow.parent / ".wfpy" / "templates" / "agent", "odd", "from wfpy import agent\n")
    answer = _send(flow, "listTypeTemplates", kind="agent")
    assert answer.status == "ok", answer.message
    choices = answer.diagnostic["choices"]
    assert choices[0] == {
        "label": "Blank agent",
        "description": "One text input, one text output, and a prompt to write.",
        "typeName": "Agent",
        "args": {},
    }
    plot = next(c for c in choices if c["label"] == "Plotter")
    assert plot["args"] == {"template": "plotter"} and plot["typeName"] == "Plotter"
    # The generation agents are offered as the conversing ones are.
    offered = {c["args"].get("template"): c["typeName"] for c in choices}
    assert {stem: offered.get(stem) for stem in GENERATION} == {
        "image_generator": "ImageGenerator",
        "image_editor": "ImageEditor",
        "video_generator": "VideoGenerator",
    }
    # A template with a problem is listed, and not offered.
    assert any(t["id"] == "odd" and t["problem"] for t in answer.diagnostic["templates"])
    assert all(c["label"] != "odd" for c in choices)
    assert FEATURES["typeTemplates"] is True
    assert "listTypeTemplates" in SUPPORTED_OPS


def test_a_workspace_template_says_where_it_comes_from(tmp_path: Path) -> None:
    flow = _project(tmp_path)
    _write(
        flow.parent / ".wfpy" / "templates" / "agent",
        "reviewer",
        TEMPLATE.format(label="Reviewer", description="Our checklist.", name="Reviewer"),
    )
    choices = _send(flow, "listTypeTemplates", kind="agent").diagnostic["choices"]
    reviewer = next(c for c in choices if c["label"] == "Reviewer")
    assert reviewer["description"] == "workspace · Our checklist."


def test_a_template_with_no_description_says_only_where_it_comes_from(tmp_path: Path) -> None:
    flow = _project(tmp_path)
    _write(
        flow.parent / ".wfpy" / "templates" / "agent",
        "terse",
        '"""Terse"""\nfrom wfpy import Port, agent\n\n\n@agent(prompt="Do it.", transport="acp")\nclass Terse:\n    class Ports:\n        In = Port[str](direction="in")\n        Out = Port[str](direction="out")\n',
    )
    choices = _send(flow, "listTypeTemplates", kind="agent").diagnostic["choices"]
    terse = next(c for c in choices if c["label"] == "Terse")
    assert terse["description"] == "workspace"


def test_the_templates_are_listed_for_a_file_that_does_not_parse(tmp_path: Path) -> None:
    flow = _project(tmp_path)
    flow.write_text("def broken(:\n", encoding="utf-8")
    answer = _send(flow, "listTypeTemplates", kind="agent")
    assert answer.status == "ok" and answer.diagnostic["choices"]


def test_create_task_type_takes_a_template(tmp_path: Path) -> None:
    flow = _project(tmp_path)
    answer = _send(flow, "createTaskType", kind="agent", name="Plotter2", template="plotter")
    assert answer.status == "ok", answer.message
    after = flow.read_text(encoding="utf-8")
    assert "class Plotter2:" in after and 'ext=".png"' in after
    refused = _send(flow, "createTaskType", kind="agent", name="X", template="nope")
    assert refused.status == "error" and refused.diagnostic["code"] == "template_not_found"


def test_wfpy_templates_lists_them(tmp_path: Path) -> None:
    flow = _project(tmp_path)
    env = {**os.environ, "PYTHONPATH": str(REPO / "src")}
    done = subprocess.run(
        [sys.executable, "-m", "wfpy.cli", "templates", str(flow), "--kind", "agent", "--json"],
        capture_output=True, text=True, env=env, check=False,
    )
    assert done.returncode == 0, done.stderr
    listed = json.loads(done.stdout)
    assert listed["kind"] == "agent"
    assert [t["id"] for t in listed["templates"]][0] == "blank"
    assert {t["id"] for t in listed["templates"]} == set(SHIPPED)
    table = subprocess.run(
        [sys.executable, "-m", "wfpy.cli", "templates", str(flow)],
        capture_output=True, text=True, env=env, check=False,
    )
    assert table.returncode == 0 and "plotter" in table.stdout and "Plotter" in table.stdout
