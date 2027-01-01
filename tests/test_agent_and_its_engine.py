"""What a ``local`` agent may ask of its engine (docs/proposals/engines.md,
"Options and inputs: what is checked when"): the file inputs its class takes,
the check against the engine's data file before a run, with no host and none
of the engine's code, and a sound made from a video in a whole run."""

from __future__ import annotations

import functools
import json
import re
import shutil
import sys
import wave
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

import diffusers_engine
import engine_package
from wfpy import File, Port, _engines, agent, cli, connect, connectors, run, workflow
from wfpy import _generation_runtime as gen
from wfpy._model_host_client import REGISTRY, HostSpec, ModelHostError
from wfpy.runner import _build_workflow_graph, build_plan

#: The one engine of these tests: a sound from a video, a text or both, whose
#: length is the video's bytes, so that a test sees the file was read.
DATA = """contract = 1
version = "1"

[makes.audio]
extensions = [".wav"]
inputs = ["text", "video"]

[options]
steps = { min = 2, max = 50 }
[options.seconds]
min = 0.5
max = 30

[extra]
mode = { type = "str", values = ["soft", "loud"] }
seed_noise = { refused = "options['seed']" }
"""
CODE = """
import json, os

def load(request, job):
    return {}

def generate(model, request, job):
    with open(os.path.join(os.path.dirname(__file__), "log.jsonl"), "a") as fp:
        fp.write(json.dumps(request) + "\\n")
    clip = request["inputs"].get("video")
    size = os.path.getsize(clip) if clip else 8000
    for output in request["outputs"]:
        job.write_sound(output, [0.25] * size, 8000)
"""


@pytest.fixture(autouse=True)
def _no_connectors_of_this_machine(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    for name in ("WFPY_MODEL_PYTHON", "HF_TOKEN"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    folder = tmp_path / "project"
    (folder / "engines" / "foley").mkdir(parents=True)
    (folder / "engines" / "foley" / "engine.toml").write_text(DATA)
    (folder / "engines" / "foley" / "engine.py").write_text(CODE)
    (folder / "pyproject.toml").write_text("")
    (folder / ".wfpy").mkdir()
    (folder / ".wfpy" / "connectors.toml").write_text(
        '[engines.foley]\npath = "engines/foley"\n\n[models.steps]\nengine = "foley"\n'
    )
    monkeypatch.chdir(folder)
    return folder


def _agent(inputs: dict[str, Any], out: str = ".wav", transport: str = "local", **more: Any) -> Any:
    ports = {name: Port[File](direction="in", ext=ext) for name, ext in inputs.items() if ext}
    ports.update({name: Port[str](direction="in") for name, ext in inputs.items() if not ext})
    body = {"Ports": type("Ports", (), {**ports, "Out": Port[File](direction="out", ext=out)})}
    return agent(transport=transport, model="m", **more)(type("Bark", (), body))


# ── The class ─────────────────────────────────────────────────────────────


@pytest.mark.parametrize("out", [".wav", ".mp4", ".png"])
@pytest.mark.parametrize(
    ("inputs", "roles", "given"),
    [
        ({"Clip": ".mp4"}, {}, {"Clip": "video"}),
        ({"Clip": ".gif"}, {}, {"Clip": "video"}),
        ({"Noise": ".flac"}, {}, {"Noise": "sound"}),
        ({"Photo": ".png"}, {}, {"Photo": "reference"}),
        ({"Clip": ".mov"}, {"Clip": "video"}, {"Clip": "video"}),
        ({"Clip": ".gif"}, {"Clip": "reference"}, {"Clip": "reference"}),
        (
            {"Text": "", "Clip": ".mp4", "Photo": ".png", "Noise": ".wav"},
            {},
            {"Clip": "video", "Photo": "reference", "Noise": "sound"},
        ),
    ],
)
def test_an_agent_of_any_kind_may_give_its_model_a_file(
    out: str, inputs: dict[str, str], roles: dict[str, str], given: dict[str, str]
) -> None:
    """Whatever it makes, and with no text: which of them its engine takes is
    the engine's to say, before the run."""
    options = {"roles": roles}
    ports = _agent(inputs, out, options=options if roles else {})._wfpy_meta.input_ports
    assert gen.given_roles(ports, options) == given
    assert set(gen.text_ports(ports, options)) == set(inputs) - set(given)


@pytest.mark.parametrize(
    ("inputs", "more", "said"),
    [
        ({"A": ".mp4", "B": ".gif"}, {}, "two inputs have the role 'video'"),
        ({"A": ".wav", "B": ".mp3"}, {}, "two inputs have the role 'sound'"),
        ({"A": ".png"}, {"options": {"roles": {"A": "pose"}}}, "reference, mask, control, video"),
        ({"Clip": ".mp4"}, {"prompt": "as {in.Clip}"}, "a video input, which is not text"),
        ({"Hiss": ".wav"}, {"prompt": "as {in.Hiss}"}, "a sound input, which is not text"),
        ({}, {}, "prompt"),
    ],
)
def test_what_the_class_can_know_is_still_refused_there(
    inputs: dict[str, str], more: dict[str, Any], said: str
) -> None:
    with pytest.raises(TypeError) as err:
        _agent(inputs, **more)
    assert said in str(err.value)


# ── The engine, before a run ──────────────────────────────────────────────


def _engine(tmp_path: Path, data: str = DATA) -> _engines.Engine:
    folder = tmp_path / "foley"
    folder.mkdir(exist_ok=True)
    (folder / "engine.toml").write_text(data)
    (folder / "engine.py").write_text(CODE)
    return _engines.read("foley", folder)


def _ask(kind: str = "audio", inputs: Any = ("text",), ext: str = ".wav", **options: Any) -> Any:
    ports = {role: "" if role == "text" else role.title() for role in inputs}
    return _engines.Ask("bark", kind, ports, {"Out": ext}, options)


@pytest.mark.parametrize(
    ("inputs", "out", "roles", "task"),
    [
        ({"Text": ""}, ".png", {}, "text-to-image"),
        ({"Text": "", "Photo": ".png"}, ".png", {}, "image-to-image"),
        (
            {"Text": "", "Photo": ".png", "Hole": ".png"},
            ".png",
            {"Photo": "reference", "Hole": "mask"},
            "inpainting",
        ),
        ({"Text": ""}, ".mp4", {}, "text-to-video"),
        ({"Text": "", "Photo": ".png"}, ".mp4", {}, "image-to-video"),
        ({"Text": ""}, ".wav", {}, "text-to-audio"),
        # Its engine refuses the picture; its model is still one that makes sound.
        ({"Text": "", "Photo": ".png"}, ".wav", {}, "text-to-audio"),
    ],
)
def test_an_agents_ask_names_its_task(
    inputs: dict[str, str], out: str, roles: dict[str, str], task: str
) -> None:
    """By which the driver holds a model's class (`driver._check_class`)."""
    meta = _agent(inputs, out, options={"roles": roles} if roles else {})._wfpy_meta
    engine = _engines.driver()
    ask = gen.ask_of("bark", meta.agent_spec, meta.input_ports, meta.output_ports, engine)
    assert ask.task == task and task in diffusers_engine.code.HUB_TASKS


_ANOTHER = "choose another model for 'bark'"


@pytest.mark.parametrize(
    ("ask", "kind", "reason", "fix"),
    [
        (
            _ask("image", ext=".png"),
            "engine",
            "Agent 'bark' makes pictures, and its model 'steps' makes sound only.",
            "Choose a model that makes pictures for 'bark'.",
        ),
        (
            _ask(ext=".mp3"),
            "engine",
            "Agent 'bark' writes a .mp3 file, and its model 'steps' writes .wav only.",
            f"Give its output Out the extension .wav, or {_ANOTHER}.",
        ),
        (
            _ask(inputs=("text", "reference")),
            "inputs",
            "Agent 'bark' gives its model a picture, and 'steps' makes sound from text or a video.",
            "Choose a model that makes sound from a picture for 'bark', or remove its input "
            "Reference.",
        ),
        (
            _ask(guidance=3),
            "options",
            "Agent 'bark' sets options['guidance'], which its model 'steps' does not take.",
            f"Remove it, or {_ANOTHER}.",
        ),
        (
            _ask(steps=80),
            "options",
            "Agent 'bark' sets options['steps'] to 80, which its model 'steps' does not take.",
            "It must be 50 or less.",
        ),
        (
            _ask(extra={"moood": "soft"}),
            "options",
            "Agent 'bark' sets options['extra']['moood'], which its model 'steps' does not have.",
            "Remove it. It has mode.",
        ),
        (
            _ask(extra={"seed_noise": 1}),
            "options",
            "Agent 'bark' sets options['extra']['seed_noise'], which its model 'steps' sets "
            "itself.",
            "Remove it, and use options['seed'] instead.",
        ),
    ],
)
def test_what_an_engine_does_not_do_is_said_with_what_to_do(
    tmp_path: Path, ask: Any, kind: str, reason: str, fix: str
) -> None:
    (said,) = _engines.misfits(_engine(tmp_path), ask, "steps")
    assert (said["kind"], said["agent"], said["model"]) == (kind, "bark", "steps")
    assert (said["reason"], said["fix"]) == (reason, fix)


def test_a_sampler_another_engine_has_is_said_not_taken(tmp_path: Path) -> None:
    """It exists, so the words are of the model and not of the name."""
    folder = tmp_path / "engines" / "slow"
    folder.mkdir(parents=True)
    data = DATA.replace("[options]\n", '[options]\nsampler = { values = ["ddim"] }\n')
    data = data.replace("makes.audio", "makes.image").replace(".wav", ".png")
    (folder / "engine.toml").write_text(data)
    (folder / "engine.py").write_text(CODE)
    engine = _engines.read("slow", folder)
    (said,) = _engines.misfits(engine, _ask("image", ext=".png", sampler="euler"), "m")
    assert (
        said["reason"]
        == "Agent 'bark' uses the sampler 'euler', which its model 'm' does not take."
    )
    assert said["fix"] == "Use one of ddim."


@pytest.mark.parametrize(
    "ask",
    [
        _ask(inputs=("video",)),
        _ask(inputs=("text", "video"), steps=2, seconds=0.5, extra={"mode": "loud"}),
        _ask(seed=3, roles={"Clip": "video"}),
    ],
)
def test_what_an_engine_does_is_not_refused(tmp_path: Path, ask: Any) -> None:
    assert _engines.misfits(_engine(tmp_path), ask, "steps") == []


@pytest.mark.parametrize(
    ("ask", "said"),
    [
        (
            _ask(inputs=("text", "video")),
            "Agent 'bark' gives its model a video, and 'm' makes sound from text only.",
        ),
        (
            _ask(inputs=("text", "reference")),
            "Agent 'bark' gives its model a picture, and 'm' makes sound from text only.",
        ),
        (
            _ask("image", ("reference",), ".png"),
            "Agent 'bark' gives its model no text, and 'm' needs one to make pictures.",
        ),
        (
            _ask("image", ext=".png", sampler="dpmpp_2m"),
            "Agent 'bark' uses the sampler 'dpmpp_2m', which does not exist.",
        ),
        (
            _ask("image", ext=".png", extra={"num_inference_steps": 3}),
            "Agent 'bark' sets options['extra']['num_inference_steps'], which its model 'm' sets "
            "itself.",
        ),
    ],
)
def test_the_four_refusals_of_the_driver_are_made_before_the_run(ask: Any, said: str) -> None:
    assert [no["reason"] for no in _engines.misfits(_engines.driver(), ask, "m")] == [said]


def test_the_drivers_data_file_says_what_its_code_and_wfpy_hold() -> None:
    """The data file's lists are those of the driver's code, and its options
    have the types and the bounds of wfpy's closed list."""
    data, driver = _engines.driver().data, diffusers_engine.code
    options = gen._option_schema("local")
    for name, rule in data["options"].items():
        theirs = {k: v for k, v in rule.items() if k in options[name]}
        ours = {k: v for k, v in options[name].items() if k in rule}
        assert (name, theirs) == (name, ours)
    assert set(options) - set(data["options"]) == {"seed", "roles", "extra"}
    assert options["sampler"]["values"] == list(driver.SAMPLERS)
    makes = _engines.driver().data["makes"]
    assert {kind: tuple(made["extensions"]) for kind, made in makes.items()} == driver.KIND_EXTS
    assert options["extra"]["refusedKeys"] == list(driver._OWNED_ARGUMENTS)
    kinds = {k: rule["kinds"] for k, rule in data["extra"].items() if "kinds" in rule}
    assert {k for k, of in kinds.items() if of == ["video"]} == {
        "num_frames", "frames", "frame_rate", "num_videos_per_prompt",
    }  # fmt: skip
    assert {k for k, of in kinds.items() if of == ["image"]} == {
        "num_images_per_prompt", "mask_image",
    }  # fmt: skip
    assert {k for k, of in kinds.items() if of == ["audio"]} == {
        "num_waveforms_per_prompt", "audio_end_in_s", "audio_length_in_s", "audio_duration_s",
        "audio_duration", "duration",
    }  # fmt: skip
    assert len(kinds) == 12
    for kind, makes in data["makes"].items():
        assert makes["extensions"] == list(gen.KINDS[kind].exts)
    # Of wfpy's words for a table, the driver takes each.
    for key, words in _engines.SHARED_WORDS.items():
        assert set(data["table"][key]["values"]) == set(words)
    assert tuple(data["table"]["offload"]["values"]) == driver._OFFLOADS


def _another_driver(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The default engine with another data file: a sampler more and one less,
    another name for the frames of a call, one that ``extra`` may give, tiling
    off, steps where an agent says none, and fewer words for a table."""
    text = (engine_package.FOLDER / _engines.DATA_FILE).read_text()
    for before, after in (
        ('"heun", ', '"huen", '),
        ("num_frames = { refused = \"options['frames']\"",
         "clip_length = { refused = \"options['frames']\""),
        ("generator = { refused = \"options['seed']\" }\n", ""),
        ("vae_tiling = { default = true }", "vae_tiling = { default = false }"),
        ("steps = {}", "steps = { default = 7 }"),
        (', "float16", "bfloat16"], default', ', "float16"], default'),
        ('"sequential", "group"]', '"sequential"]'),
    ):  # fmt: skip
        assert text.count(before) == 1, before
        text = text.replace(before, after)
    data = _engines._data(text.encode(), "diffusers")
    engine = _engines.Engine("diffusers", str(tmp_path), data, "wfpy", "wfpy's own")
    monkeypatch.setattr(_engines, "driver", lambda: engine)


def test_what_the_default_engine_takes_is_read_from_its_data_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Its samplers, the arguments of a call it sets itself, the value of an
    option in force without one, and what a model's table may say: wfpy has no
    list of its own, so another data file is another answer everywhere."""
    from wfpy import _hub_models

    def reasons(engine: _engines.Engine, **options: Any) -> list[str]:
        ask = _ask("image", ext=".png", **options)
        return [f"{no['reason']} {no['fix']}" for no in _engines.misfits(engine, ask, "m")]

    said = gen.agent_transports()["transports"]
    before = said["local"]["options"]
    _another_driver(tmp_path, monkeypatch)
    driver = _engines.driver()
    now = gen.agent_transports()["transports"]
    options = now["local"]["options"]
    # What the engine takes is nothing of a server's.
    assert now["http-media"] == said["http-media"]
    assert options["steps"] == {**before["steps"], "default": 7}
    assert [n for n in before["sampler"]["values"] if n not in options["sampler"]["values"]] == [
        "heun"
    ]
    assert options["sampler"]["values"][2] == "huen"
    assert options["vae_tiling"] == {"type": "bool", "kinds": ["video"], "default": False}
    assert set(before["extra"]["refusedKeys"]) ^ set(options["extra"]["refusedKeys"]) == {
        "num_frames", "clip_length", "generator",
    }  # fmt: skip
    same = set(before) - {"sampler", "vae_tiling", "extra", "steps"}
    assert {k: before[k] for k in same} == {k: options[k] for k in same}

    assert reasons(driver, sampler="huen", extra={"generator": 1, "num_frames": 2}) == []
    [said] = reasons(driver, sampler="heun")
    assert "uses the sampler 'heun', which does not exist. Use one of euler, euler-a, huen," in said
    # To an engine that takes others, a sampler of the default one exists.
    fake = _engines.fake()
    rule = {**fake.data["options"]["sampler"], "values": ["plain"]}
    data = {**fake.data, "options": {**fake.data["options"], "sampler": rule}}
    other = _engines.Engine("other", str(tmp_path), data, "project", "")
    assert reasons(other, sampler="huen") == [
        "Agent 'bark' uses the sampler 'huen', which its model 'm' does not take. Use one of plain."
    ]
    assert reasons(other, sampler="heun") == [
        "Agent 'bark' uses the sampler 'heun', which does not exist. Use one of plain."
    ]
    asks = ["prompt", "clip_length", "width", "height"]
    assert "frames" in _hub_models.options_taken(asks, "video")["taken"]
    assert "frames" in _hub_models.options_taken(["prompt", "num_frames"], "video")["notTaken"]

    file = tmp_path / "connectors.toml"
    for key, must in (
        ('dtype = "bfloat16"', "dtype must be one of auto, float32, float16, not 'bfloat16'"),
        ('dtype = { vae = "bfloat16" }', "dtype.vae must be one of auto, float32, float16, not"),
        ('offload = "group"', "offload must be one of none, model, sequential, not 'group'"),
    ):
        file.write_text(f'[models.a]\nmodel = "o/a"\n{key}\n')
        with pytest.raises(connectors.SettingRefused, match=re.escape(must)):
            connectors.load_models(user=tmp_path / "none.toml", workspace=file)
        # A table that only limits a model says no engine: wfpy's words.
        file.write_text(f"[models.a]\n{key}\n")
        assert connectors.load_models(user=tmp_path / "none.toml", workspace=file) == {}
    file.write_text('[models.a]\nmodel = "o/a"\ndtype = "float16"\noffload = "model"\n')
    [table] = connectors.load_models(user=tmp_path / "none.toml", workspace=file).values()
    assert (table.dtype, table.offload) == ("float16", "model")


@pytest.mark.parametrize(
    ("kind", "argument", "instead"),
    [
        ("image", "prompt", "the agent's prompt="),
        ("image", "image", "an image input with the role 'reference'"),
        ("video", "image", "an image input with the role 'reference'"),
        ("image", "mask_image", "an image input with the role 'mask'"),
        ("image", "num_images_per_prompt", "one output port for each image"),
        ("video", "num_videos_per_prompt", "one output port for each video"),
        ("audio", "num_waveforms_per_prompt", "one output port for each sound"),
        ("image", "output_type", "the output port's extension"),
        ("audio", "duration", "options['seconds']"),
        ("audio", "audio_end_in_s", "options['seconds']"),
        ("video", "frame_rate", "options['fps']"),
        ("image", "width", "options['size']"),
        ("image", "generator", "options['seed']"),
        ("image", "return_dict", ""),
    ],
)
def test_an_argument_the_engine_sets_itself_is_said_with_what_to_use(
    kind: str, argument: str, instead: str
) -> None:
    """The words are the data file's alone, so each kind of them is held here."""
    ext = {"image": ".png", "video": ".mp4", "audio": ".wav"}[kind]
    ask = _ask(kind, ext=ext, extra={argument: 1})
    (said,) = _engines.misfits(_engines.driver(), ask, "m")
    assert said["reason"] == (
        f"Agent 'bark' sets options['extra']['{argument}'], which its model 'm' sets itself."
    )
    assert said["fix"] == (f"Remove it, and use {instead} instead." if instead else "Remove it.")


def test_what_to_use_instead_of_an_argument_is_something_an_agent_has() -> None:
    """An option, or a role of a file, that wfpy has: a name written wrong in
    the data file would send a person to nothing."""
    for argument, instead in _engines.driver().refused_extra().items():
        for option in re.findall(r"options\['(\w+)'\]", instead):
            assert option in gen.OPTIONS, argument
        for role in re.findall(r"the role '(\w+)'", instead):
            assert role in gen._BUILT_ROLES, argument


def test_the_tasks_of_the_default_engine_are_one_list() -> None:
    """What ``--task`` takes, what the driver knows and what its data file
    says, in one order: the command reads no data file to say its help."""
    from wfpy import _hub_models

    said = _engines.driver().data["tasks"]
    assert (said, said) == (list(_hub_models.TASKS), list(diffusers_engine.code.HUB_TASKS))


# ── The default engine's data file is not right ───────────────────────────


def test_a_model_is_asked_for_in_one_form_whatever_its_engine(tmp_path: Path) -> None:
    """A load of the default engine's has nothing of its own: the values of
    its table, and what the agent asks, as any engine reads them."""
    clip = connectors.ModelTable(
        "clip", model="org/clip", runs_on=_engines.driver(),
        values='{"dtype": {"default": "bfloat16", "vae": "float32"}, "vae_tiling": true}',
    )  # fmt: skip
    hum = connectors.ModelTable("hum", engine="foley", values='{"voice": "low"}',
                                runs_on=_engine(tmp_path))  # fmt: skip
    host = HostSpec("default", sys.executable)
    ask = _ask("video", ("text", "reference"), ".mp4", fps=8)
    ours, theirs = (
        gen.load_request(gen.Resolved(table, host), "video", "r1", None, False, [ask])
        for table in (clip, hum)
    )
    assert ours.keys() == theirs.keys()
    assert [said["engine"]["name"] for said in (ours, theirs)] == ["diffusers", "foley"]
    assert ours["asks"] == theirs["asks"] == [
        {"agent": "bark", "inputs": ["text", "reference"], "options": {"fps": 8}}
    ]  # fmt: skip
    assert ours["table"] == {
        "dtype": {"default": "bfloat16", "vae": "float32"}, "offload": "none",
        "vae_tiling": True, "revision": "r1",
    }  # fmt: skip
    assert theirs["table"] == {"voice": "low", "revision": "r1"}


def test_a_run_asks_its_model_what_each_of_its_agents_asks(tmp_path: Path) -> None:
    """Two agents of one model, one load: the run's estimate says what a load
    of either agent would refuse."""

    @agent(transport="local", model="org/clip", prompt="a cabin")
    class Animate:
        class Ports:
            Reference = Port[File](direction="in", ext=".png")
            Video = Port[File](direction="out", ext=".mp4")

    @agent(transport="local", model="org/clip")
    class Draw:
        class Ports:
            Text = Port[str](direction="in")
            Video = Port[File](direction="out", ext=".mp4")

    @workflow(inputs={"Picture": File, "Text": str}, outputs={"A": File, "B": File})
    def flow() -> None:
        by_picture, by_text = Animate(), Draw()
        connect("Picture", by_picture.Reference)
        connect("Text", by_text.Text)
        connect(by_picture.Video, "A")
        connect(by_text.Video, "B")

    source = {"source_path": str(tmp_path / "flow.py")}
    made = flow._wfpy_workflow  # type: ignore[attr-defined]
    local = gen.LocalModels.of_plan(build_plan(_build_workflow_graph(made), made), source)
    ((load, _),) = [found for models in local.by_host.values() for found in models.values()]
    assert {ask["agent"]: ask["inputs"] for ask in load["asks"]} == {
        "by_picture": ["text", "reference"], "by_text": ["text"],
    }  # fmt: skip


def _broken_file(file: Path, how: str) -> str:
    """Breaks the data file ``file``; what is said of it then, with no first
    letter, which is small after ``Error:``."""
    text = file.read_text()
    file.unlink()
    if how == "not-there":
        return f"he engine 'diffusers' has no file {_engines.DATA_FILE}."
    if how == "not-readable":
        file.mkdir()  # whoever runs the test, root too
        return f"he engine 'diffusers' has no file {_engines.DATA_FILE}."
    if how == "newer":
        file.write_text(text.replace("contract = 1", "contract = 99"))
        return "contract"
    file.write_text(f"{text}\n[nobody]\n" if how == "a-mistake" else "contract = \n")
    return f"he engine 'diffusers' has a mistake in its {_engines.DATA_FILE}."


def _another_installation(
    project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: Callable[[Path], str]
) -> str:
    """A project with a model of each engine, in an installation whose
    default engine has the data file that ``change`` makes; what that gives."""
    own = tmp_path / "wfpy_diffusers"
    shutil.copytree(engine_package.FOLDER, own)
    said = change(own / _engines.DATA_FILE)
    package = _engines._Shipped("wfpy-diffusers", "1", str(own), "wfpy-diffusers")
    monkeypatch.setattr(_engines, "_shipped", lambda: {"diffusers": [package]})
    anew = functools.lru_cache(maxsize=1)(_engines.driver.__wrapped__)
    monkeypatch.setattr(_engines, "driver", anew)
    settings = project / ".wfpy" / "connectors.toml"
    settings.write_text(
        settings.read_text()
        + '\n[models.plain]\nengine = "fake"\n\n[models.paint]\nmodel = "org/m"\n'
        + 'dtype = "float16"\noffload = "model"\n'
    )
    return said


@pytest.fixture(params=["not-there", "not-readable", "a-mistake", "not-toml", "newer"])
def broken(
    request: pytest.FixtureRequest, project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> str:
    """The project where the default engine's data file is not right; the
    words of it."""

    def change(file: Path) -> str:
        return _broken_file(file, request.param)

    return _another_installation(project, tmp_path, monkeypatch, change)


def _painting(model: str, **options: Any) -> Any:
    painter = agent(transport="local", model=model, prompt="a boat", options=options)(
        type("Painter", (), {"Ports": type("Ports", (), {
            "In": Port[str](direction="in"), "Out": Port[File](direction="out", ext=".png"),
        })})
    )  # fmt: skip

    @workflow(inputs={"In": str}, outputs={"Out": File(ext=".png")})
    def flow() -> None:
        paint = painter()
        connect("In", paint.In)
        connect(paint.Out, "Out")

    return flow


def test_a_broken_default_engine_refuses_its_own_models_alone(
    broken: str, project: Path, tmp_path: Path
) -> None:
    """The models of every other engine of the file run, as they do beside a
    broken engine of a project; those of the default one, a hub's id with no
    table too, are refused before the run, with what to do."""

    def made(model: str) -> dict[str, Any]:
        source = str(project / "flow.py")
        return run(_painting(model), {"In": "x"}, out_dir=str(tmp_path / "runs"),
                   source_path=source)  # fmt: skip

    tables = connectors.load_models(project)
    assert tables["steps"].engine_fault is None and tables["plain"].engine_fault is None
    fault = tables["paint"].engine_fault
    assert isinstance(fault, _engines.EngineRefused) and broken in fault.reason
    if broken == "contract":
        # What to do is one command, right after the words that name it.
        assert fault.fix == "Update wfpy:" and fault.command.endswith("pip install -U wfpy")
    else:
        assert fault.fix.endswith("\nTo install wfpy-diffusers again:")
        # The version that is here, as its metadata say.
        assert fault.command.endswith("pip install --force-reinstall --no-deps wfpy-diffusers==1")
    assert (tables["paint"].dtype, tables["paint"].offload) == ("float16", "model")
    assert Path(made("plain")["Out"][0]).is_file()
    before = list((tmp_path / "runs").iterdir())
    for model in ("paint", "org/other"):
        with pytest.raises(connectors.Refusal, match=re.escape(broken)):
            made(model)
    assert list((tmp_path / "runs").iterdir()) == before


def test_the_commands_of_the_other_engines_need_no_default_engine(
    broken: str, project: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`models list` and `engines list` say it of the one engine and go on,
    and `engines check` of another engine is as it was."""

    def wfpy(*argv: str) -> tuple[int, str]:
        monkeypatch.setattr(sys, "argv", ["wfpy", *argv])
        try:
            cli.main()
            status = 0
        except SystemExit as end:
            status = int(end.code or 0)
        said = capsys.readouterr()
        assert "Traceback" not in said.err
        return status, said.out + said.err

    status, text = wfpy("models", "list")
    assert status == 0 and "steps" in text and broken in text
    status, text = wfpy("models", "list", "--json")
    rows = {row["name"]: row for row in json.loads(text)["models"]}
    assert status == 0 and {name for name in rows if rows[name].get("engineMissing")} == {"paint"}
    status, text = wfpy("engines", "list", "--json")
    said = json.loads(text)["engines"]
    assert status == 0 and {name for name in said if "fault" in said[name]} == {"diffusers"}
    assert broken in said["diffusers"]["fault"]
    status, text = wfpy("engines", "check", "foley")
    assert status == 0 and "diffusers" not in text


def _needed_with_a_sampler(
    project: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> tuple[Any, dict[str, Any]]:
    """`wfpy models needed` of an agent whose model, of another engine, does
    not take its sampler: the exit status and the answer."""
    data = DATA.replace("makes.audio", "makes.image").replace('".wav"', '".png"')
    data = data.replace("[options]\n", '[options]\nsampler = { values = ["plain"] }\n')
    (project / "engines" / "foley" / "engine.toml").write_text(data)
    (project / "flow.py").write_text(
        "from wfpy import File, Port, agent, connect, workflow\n"
        "@agent(transport='local', model='steps', prompt='a boat', options={'sampler': 'euler'})\n"
        "class Painter:\n"
        "    class Ports:\n"
        "        In = Port[str](direction='in')\n"
        "        Out = Port[File](direction='out', ext='.png')\n"
        "@workflow(inputs={'In': str}, outputs={'Out': File(ext='.png')})\n"
        "def flow():\n"
        "    paint = Painter()\n"
        "    connect('In', paint.In)\n"
        "    connect(paint.Out, 'Out')\n"
    )
    argv = ["wfpy", "models", "needed", str(project / "flow.py"), "--json"]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit) as end:
        cli.main()
    return end.value.code, json.loads(capsys.readouterr().out)


def _refuses_the_sampler(code: Any, said: dict[str, Any]) -> None:
    assert (code, said["startsRun"], said["refused"]) == (1, False, ["steps"])
    (refusal,) = said["needed"][0]["refusals"]
    assert refusal["reason"] == (
        "Agent 'paint' uses the sampler 'euler', which its model 'steps' does not take."
    )
    assert refusal["fix"] == "Use one of plain."


def test_another_engines_sampler_is_refused_where_the_default_one_is_broken(
    broken: str, project: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The words of it ask the default engine whether the name is a sampler:
    where nobody knows, the refusal stands, said of the model alone."""
    _refuses_the_sampler(*_needed_with_a_sampler(project, monkeypatch, capsys))


@pytest.mark.parametrize("left_out", ["dtype", "offload", "sampler"])
def test_a_default_engine_that_lists_less_is_read_as_any_other(
    left_out: str,
    project: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A data file that is right and has no ``dtype``, no ``offload`` or no
    ``sampler``: a table that sets what its engine does not read is refused,
    never read without a word, and nothing ends in an error of Python."""

    def change(file: Path) -> str:
        text = file.read_text()
        if left_out == "sampler":
            text = re.sub(r"(?ms)^\[options\.sampler\]$.*?(?=^\[)", "", text)
        else:
            text = re.sub(rf"(?m)^{left_out} = .*\n", "", text)
        assert _engines.faults(text.encode(), "diffusers") == []
        file.unlink()
        file.write_text(text)
        return left_out

    _another_installation(project, tmp_path, monkeypatch, change)
    keys = _engines.driver().data
    assert left_out not in keys["options" if left_out == "sampler" else "table"]
    if left_out != "sampler":
        with pytest.raises(connectors.SettingRefused, match=f"has no key '{left_out}'"):
            connectors.load_models(project)
        settings = project / ".wfpy" / "connectors.toml"
        settings.write_text(re.sub(rf"(?m)^{left_out} = .*\n", "", settings.read_text()))
    tables = connectors.load_models(project)
    assert (tables["paint"].dtype, tables["paint"].offload) == (
        "auto" if left_out == "dtype" else "float16", "none" if left_out == "offload" else "model"
    )  # fmt: skip
    assert tables["paint"].engine_fault is None
    made = run(_painting("plain"), {"In": "x"}, out_dir=str(tmp_path / "runs"),
               source_path=str(project / "flow.py"))  # fmt: skip
    assert Path(made["Out"][0]).is_file()
    capsys.readouterr()
    _refuses_the_sampler(*_needed_with_a_sampler(project, monkeypatch, capsys))


def test_a_table_of_another_engine_is_held_to_its_own_words(tmp_path: Path) -> None:
    """An engine that lists fewer words than wfpy has, and one that lists no
    ``offload``: a table that gives none is taken, whatever the engine's list
    leaves out; and where the engine cannot be used, wfpy's words hold."""
    folder = tmp_path / "hum"
    folder.mkdir()
    (folder / "engine.py").write_text(CODE)
    file = tmp_path / "connectors.toml"
    engine = f"[engines.hum]\npath = {json.dumps(str(folder))}\n"

    def read(line: str) -> Any:
        file.write_text(f'{engine}[models.a]\nengine = "hum"\n{line}\n')
        return connectors.load_models(user=tmp_path / "none.toml", workspace=file)["a"]

    (folder / "engine.toml").write_text(
        f'{DATA}\n[table]\noffload = {{ values = ["model", "group"] }}\n'
    )
    assert (read("").offload, read('offload = "group"').offload) == ("none", "group")
    with pytest.raises(connectors.SettingRefused, match="offload must be one of model, group"):
        read('offload = "none"')
    (folder / "engine.toml").write_text("contract = 1\n")
    assert read('offload = "group"').engine_fault is not None
    with pytest.raises(connectors.SettingRefused, match="one of none, model, sequential, group"):
        read('offload = "disk"')


def test_an_editor_is_told_what_each_engine_takes() -> None:
    feature = gen.agent_transports()
    engines = feature["engines"]
    assert {"diffusers", "fake"} <= set(engines)
    said = engines["diffusers"]
    keys = {"kinds", "options", "extra", "refusedExtra", "otherExtra", "table", "downloads"}
    assert set(said) == keys
    assert (said["downloads"], engines["fake"]["downloads"]) == (True, False)
    assert said["kinds"]["audio"]["inputs"] == ["text"]
    assert said["options"]["steps"] == feature["transports"]["local"]["options"]["steps"]
    assert said["refusedExtra"]["generator"] == "options['seed']" and said["otherExtra"] is True
    assert json.loads(json.dumps(engines)) == engines


# ── A whole run ───────────────────────────────────────────────────────────


@agent(transport="local", model="steps", options={"seed": 7})
class Foley:
    class Ports:
        Clip = Port[File](direction="in", ext=".mp4")
        Sound = Port[File](direction="out", ext=".wav")


@workflow(inputs={"Clip": File(ext=".mp4")}, outputs={"Sound": File(ext=".wav")})
def foley_workflow() -> None:
    foley = Foley()
    connect("Clip", foley.Clip)
    connect(foley.Sound, "Sound")


#: The same as a file that `wfpy` reads.
FLOW = """
from wfpy import File, Port, agent, connect, workflow


@agent(transport="local", model="steps", options={"seed": 7})
class Foley:
    class Ports:
        Clip = Port[File](direction="in", ext=".mp4")
        Sound = Port[File](direction="out", ext=".wav")


@workflow(inputs={"Clip": File(ext=".mp4")}, outputs={"Sound": File(ext=".wav")})
def flow():
    foley = Foley()
    connect("Clip", foley.Clip)
    connect(foley.Sound, "Sound")
"""

#: The first bytes of an MP4 file, and some more: enough to be taken for one.
CLIP = b"\x00\x00\x00\x18ftypisom\x00\x00\x02\x00isomiso2" + bytes(range(256)) * 20


@pytest.mark.parametrize(
    ("role", "ext", "head", "kinds"),
    [
        ("video", ".mp4", CLIP, None),
        ("video", ".mp4", b"\x1a\x45\xdf\xa3webm", None),
        ("video", ".gif", b"GIF89a", None),
        ("video", ".mp4", b"\x89PNG\r\n\x1a\n", "an MP4, WebM or GIF"),
        ("sound", ".wav", b"RIFF\x00\x00\x00\x00WAVEfmt ", None),
        ("sound", ".flac", b"fLaC\x00", None),
        ("sound", ".mp3", b"ID3\x04", None),
        ("sound", ".mp3", b"\xff\xfb\x90\x00", None),
        ("sound", ".ogg", b"OggS\x00", None),
        ("sound", ".wav", CLIP, "a WAV, FLAC, MP3 or Ogg"),
    ],
)
def test_the_fake_engine_makes_a_sound_of_each_kind_of_file_of_a_role(
    project: Path, tmp_path: Path, role: str, ext: str, head: bytes, kinds: str | None
) -> None:
    """Through `run()`, with no text: what an offline run of a recipe does."""
    given = project / f"given{ext}"
    given.write_bytes(head)

    @agent(transport="local", model="fake", options={"seconds": 0.5})
    class Made:
        class Ports:
            Given = Port[File](direction="in", ext=ext)
            Sound = Port[File](direction="out", ext=".wav")

    @workflow(inputs={"Given": File}, outputs={"Sound": File})
    def flow() -> None:
        made = Made()
        connect("Given", made.Given)
        connect(made.Sound, "Sound")

    def made() -> dict[str, Any]:
        source = str(project / "flow.py")
        return run(flow, {"Given": str(given)}, out_dir=str(tmp_path / "runs"), source_path=source)

    if kinds is None:
        assert Path(made()["Sound"][0]).stat().st_size > 1000
    else:
        with pytest.raises(ModelHostError) as err:
            made()
        assert err.value.code == "bad-input"
        assert f"the {role} is not {kinds}: {given}" in str(err.value)


def test_a_time_is_said_in_seconds_whatever_its_length() -> None:
    said = {0: "0 s", 5: "0.005 s", 420: "0.42 s", 1000: "1.0 s", 9210: "9.2 s", 75400: "75.4 s"}
    assert {ms: gen._seconds(ms) for ms in said} == said


def _run(project: Path, runs: Path, flow: Any = foley_workflow) -> dict[str, Any]:
    (project / "walk.mp4").write_bytes(CLIP)
    (project / "flow.py").write_text(FLOW)
    return run(
        flow,
        inputs={"Clip": str(project / "walk.mp4")},
        out_dir=str(runs),
        source_path=str(project / "flow.py"),
    )


def test_a_sound_is_made_from_a_video_with_no_text(
    project: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = _run(project, tmp_path / "runs")
    with wave.open(str(out["Sound"][0])) as sound:
        assert sound.getnframes() == len(CLIP)
    # What the engine wrote: in the line, two decimals of its length, and in
    # the run's record.
    seconds = len(CLIP) / 8000
    printed = capsys.readouterr().out
    assert f"foley generated Sound: {seconds:.2f} s, 8000 Hz, mono, " in printed
    # Each time in one unit, the seconds a person reads.
    assert not re.search(r"\d ms\b", printed), printed
    (record,) = (tmp_path / "runs").glob("*/run.wf-run.json")
    (made,) = json.loads(record.read_text())["generated"]
    assert (made["instance"], made["fire"]) == ("foley", 0)
    said = made["outputs"][0]
    assert (said["port"], said["sampleRate"], said["channels"]) == ("Sound", 8000, 1)
    assert said["seconds"] == pytest.approx(seconds, abs=0.001)
    log = project / "engines" / "foley" / "log.jsonl"
    request = json.loads(log.read_text().splitlines()[0])
    assert list(request["inputs"]) == ["video"] and not request["prompt"]
    assert Path(request["inputs"]["video"]).read_bytes() == CLIP


@pytest.mark.parametrize(
    ("ext", "facts", "seconds", "line"),
    [
        (".mp4", "width=64, height=48, frames=81, fps=16", 5.062, "64x48, 81 frames at 16 fps"),
        (".mp4", "width=64, height=48, seconds=2.5", 2.5, "64x48, 2.5 s"),
        (".mp4", "seconds=2.5", 2.5, "2.5 s"),
        (".mp4", "frames=8, fps=4", 2.0, "8 frames at 4 fps"),
        (".mp4", "width=64", None, "1 KB"),
        (".wav", "seconds=2.5, sampleRate=8000, channels=2", 2.5, "2.5 s, 8000 Hz, stereo"),
        (".wav", "seconds=2.5, sampleRate=8000", 2.5, "2.5 s, 8000 Hz"),
        (".wav", "seconds=2.5", 2.5, "2.5 s"),
        (".wav", "channels=6", None, "6 channels"),
        (".wav", "ms=3", None, "1 KB"),
        (".png", "width=64, height=48", None, "64x48"),
        (".png", "height=48", None, "1 KB"),
    ],
)
def test_what_a_project_s_engine_made_is_said_by_what_it_said_of_it(
    project: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    ext: str,
    facts: str,
    seconds: float | None,
    line: str,
) -> None:
    """A video's length is in the run's record and the firing's end as the
    engine said it, or of the frames and the rate it said. The line says what
    is known, and the file's size where nothing is."""
    folder = project / "engines" / "foley"
    medium = {".mp4": "makes.video", ".wav": "makes.audio", ".png": "makes.image"}[ext]
    data = DATA.replace("makes.audio", medium).replace('".wav"', f'"{ext}"')
    (folder / "engine.toml").write_text(data)
    (folder / "engine.py").write_text(
        CODE.replace(
            "job.write_sound(output, [0.25] * size, 8000)",
            f"open(output['path'], 'wb').write(b'made'); job.wrote(output, {facts})",
        )
    )
    maker = _agent({"Clip": ".mp4"}, ext)

    @workflow(inputs={"Clip": File(ext=".mp4")}, outputs={"Out": File(ext=ext)})
    def flow() -> None:
        bark = maker()
        connect("Clip", bark.Clip)
        connect(bark.Out, "Out")

    connectors_file = project / ".wfpy" / "connectors.toml"
    connectors_file.write_text(connectors_file.read_text().replace("models.steps", "models.m"))
    _run(project, tmp_path / "runs", flow)
    (record,) = (tmp_path / "runs").glob("*/run.wf-run.json")
    (made,) = json.loads(record.read_text())["generated"]
    assert made["outputs"][0].get("seconds") == seconds
    assert f"bark generated Out: {line}, seed" in capsys.readouterr().out


def test_a_run_whose_engine_takes_no_video_is_refused_before_it_starts(
    project: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """By the run, and by `wfpy models needed` as an object an editor shows;
    no host is started and no folder made."""
    started: list[Any] = []
    monkeypatch.setattr(REGISTRY, "on_start", [*REGISTRY.on_start, started.append])
    data = project / "engines" / "foley" / "engine.toml"
    data.write_text(DATA.replace('"text", "video"', '"text"'))
    reason = "Agent 'foley' gives its model a video, and 'steps' makes sound from text only."
    fix = "Choose a model that makes sound from a video for 'foley', or remove its input Clip."
    with pytest.raises(connectors.Refusal) as err:
        _run(project, tmp_path / "runs")
    assert str(err.value).splitlines() == [
        "this run cannot start. Nothing was downloaded or loaded.",
        f"  {reason}",
        f"    {fix}",
    ]
    assert not (tmp_path / "runs").exists() and not started

    def needed(*more: str) -> tuple[int, str]:
        argv = ["wfpy", "models", "needed", str(project / "flow.py"), *more]
        monkeypatch.setattr(sys, "argv", argv)
        with pytest.raises(SystemExit) as end:
            cli.main()
        return int(end.value.code or 0), capsys.readouterr().out

    status, text = needed("--json")
    said = json.loads(text)
    assert status == 1 and said["startsRun"] is False
    assert (said["refused"], said["missing"]) == (["steps"], [])
    # By kind too: an IDE reads `refusals` where this field says there are any.
    assert said["needed"][0]["refusedAtLoad"] == {"inputs": reason}
    assert said["needed"][0]["refusals"] == [
        {
            "kind": "inputs",
            "agent": "foley",
            "agents": ["foley"],
            "model": "steps",
            "reason": reason,
            "fix": fix,
            "command": None,
            "check": None,
            "detail": None,
        }
    ]
    status, text = needed()
    assert status == 1 and reason in text and "None" not in text

    (project / "engines" / "foley" / "engine.py").unlink()
    status, text = needed("--json")
    (unread,) = json.loads(text)["unread"]
    assert status == 1 and unread["refusesRun"] is True
    assert unread["refusal"]["kind"] == "engine" and unread["refusal"]["agent"] == "foley"
    assert unread["refusal"]["reason"] == "The engine 'foley' has no file engine.py."
