"""Generation agents on the local transport (docs/proposals/generation-agents.md).

Every test runs the real process path, a model host started by its path on
the interpreter that runs the tests, with the fake engine: no model, no
network, no extra. What a test waits for is the protocol's own events, or a
state polled under a deadline, never a sleep being long enough: a sleep
stands only for a slow host (an interpreter that starts late, a host stopped
for a while), and a bound on wall time is an upper bound seconds wider than
the time expected. No model host may outlive the tests
(``_no_model_host_left``).
"""

from __future__ import annotations

import base64
import contextlib
import io
import json
import os
import re
import select
import shutil
import signal
import struct
import subprocess
import sys
import threading
import time
import zlib
from pathlib import Path
from typing import Any, Callable, Iterator

import pytest

import diffusers_engine
import fake_engine
import wfpy
from wfpy import File, Port, action, agent, connect, guard, if_, loop, run, task, workflow
from wfpy import _generation_runtime as gen
from wfpy import _model_host as host_program
from wfpy import _model_host_client as client
from wfpy import connectors as connectors_files
from wfpy._failure_fields import FailedGeneration
from wfpy._model_host_client import (
    REGISTRY,
    HostSpec,
    ModelHost,
    ModelHostDied,
    ModelHostError,
    ModelHostStartError,
    ModelHostTimeout,
    generate,
    host_python,
)

driver = diffusers_engine.code

# ── No host outlives the tests ──────────────────────────────────────────


#: Every host the tests start, ended or not: the registry keeps the running
#: ones only, and the tests keep the rest with its listener.
_STARTED: list[Any] = []


@pytest.fixture(scope="module", autouse=True)
def _no_model_host_left() -> Iterator[None]:
    """A model host is a child process that outlives firings: every one these
    tests start must have ended by their end. One still running is killed,
    and the module fails."""
    REGISTRY.on_start.append(_STARTED.append)
    try:
        yield
    finally:
        REGISTRY.on_start.remove(_STARTED.append)
    left = [h for h in _STARTED if h.running()]
    for h in left:
        h.kill()
    assert not left, f"model hosts still running after the tests: {[h.pid for h in left]}"
    # A host's models each run in a process of its own, which ends with it.
    hosts = {h.pid for h in _STARTED if h.pid}
    deadline = time.monotonic() + 10
    while (workers := _model_processes(hosts)) and time.monotonic() < deadline:
        time.sleep(0.1)
    for pid in workers:
        with contextlib.suppress(ProcessLookupError):
            os.kill(pid, signal.SIGKILL)
    assert not workers, f"model processes still running after the tests: {workers}"


def _model_processes(hosts: set[int]) -> list[int]:
    """The model processes (``_model_host.py --worker``) of these hosts that
    run, found by their command line, which names their host."""
    if os.name != "posix" or not hosts:
        return []
    listed = subprocess.run(
        ["ps", "-A", "-ww", "-o", "pid=,args="], capture_output=True, text=True, check=False
    ).stdout
    found = []
    for line in listed.splitlines():
        pid, _, args = line.strip().partition(" ")
        words = args.split()
        if "--worker" in words and words.index("--worker") + 2 < len(words):
            host = words[words.index("--worker") + 2]
            if host.isdigit() and int(host) in hosts:
                found.append(int(pid))
    return found


@pytest.fixture(autouse=True)
def _no_host_interpreter_from_the_tester(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("WFPY_MODEL_PYTHON", raising=False)


def _project(tmp_path: Path, toml: str = "") -> str:
    """A workspace with its connectors file: the run's source is in it."""
    root = tmp_path / "project"
    (root / ".wfpy").mkdir(parents=True, exist_ok=True)
    (root / "pyproject.toml").write_text("[project]\nname = 'p'\n")
    (root / ".wfpy" / "connectors.toml").write_text(toml)
    source = root / "flow.py"
    source.write_text("# the run's source: its workspace holds the model tables\n")
    return str(source)


def _started_since(count: int) -> list[Any]:
    return _STARTED[count:]


#: Whether the platform can wait for an exit without reaping it: asked of the
#: platform, not of the client, whose flag a test would then follow.
_WAITID = os.name == "posix" and hasattr(os, "waitid") and hasattr(os, "WNOWAIT")


# ── Reading what the fake engine wrote ──────────────────────────────────


def _png_facts(path: str | Path) -> dict[str, Any]:
    """The ``parameters`` text chunk of a PNG, and its size."""
    data = Path(path).read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n", path
    facts: dict[str, Any] = {}
    at = 8
    while at < len(data):
        (length,) = struct.unpack(">I", data[at : at + 4])
        kind = data[at + 4 : at + 8]
        body = data[at + 8 : at + 8 + length]
        (crc,) = struct.unpack(">I", data[at + 8 + length : at + 12 + length])
        assert crc == zlib.crc32(kind + body) & 0xFFFFFFFF
        if kind == b"IHDR":
            facts["size"] = struct.unpack(">II", body[:8])
        if kind == b"tEXt" and body.startswith(b"parameters\x00"):
            facts.update(json.loads(body[len(b"parameters\x00") :].decode("latin-1")))
        at += 12 + length
    return facts


def _gif_frames(path: str | Path) -> int:
    data = Path(path).read_bytes()
    assert data[:6] == b"GIF89a"
    # Each frame: a graphic control extension, then an image descriptor.
    return data.count(b"\x21\xf9\x04")


# ── Building blocks ─────────────────────────────────────────────────────


def _subjects(*values: str) -> Any:
    @task
    class Subjects:
        _i: int = 0

        class Ports:
            Out = Port[str](direction="out")

        @action(consumes={}, produces={"Out": 1})
        @guard(lambda self: self._i < len(values))
        def emit(self) -> str:
            self._i += 1
            return values[self._i - 1]

    return Subjects


def _illustrator(
    model: str = "fake:test", prompt: str = "{in.Subject}, watercolor", **kwargs: Any
) -> Any:
    @agent(prompt=prompt, transport="local", model=model, **kwargs)
    class Illustrate:
        class Ports:
            Subject = Port[str](direction="in")
            Image = Port[File](direction="out", ext=".png")

    return Illustrate


def _flow(
    illustrator: Any, subjects: tuple[str, ...] = ("a fox",), of: type[Any] = File
) -> Any:
    Subjects = _subjects(*subjects)

    @workflow(outputs={"Image": of})
    def flow() -> None:
        s = Subjects()
        i = illustrator()
        connect(s.Out, i.Subject)
        connect(i.Image, "Image")

    return flow


def _run(flow: Any, tmp_path: Path, source: str, run_id: str = "r", **kwargs: Any) -> Any:
    return run(flow, out_dir=str(tmp_path / "out"), run_id=run_id, source_path=source, **kwargs)


# ── The class: what is refused when it is made ──────────────────────────


def test_refused_fields_are_named_in_one_error() -> None:
    with pytest.raises(TypeError) as err:
        _illustrator(skill="kernel", mcp_servers=["files"])
    message = str(err.value)
    assert "skill=" in message and "mcp_servers=" in message
    assert "no conversation and no tools" in message


@pytest.mark.parametrize(
    ("written", "named"),
    [
        ({"askUser": True}, "askUser="),
        ({"ask_user": True}, "ask_user="),
        ({"mcpServers": ["files"]}, "mcpServers="),
        ({"reasoningEffort": "high"}, "reasoningEffort="),
        ({"cliToolsMode": "native"}, "cliToolsMode="),
    ],
)
def test_a_refusal_names_the_spelling_the_file_wrote(written: dict[str, Any], named: str) -> None:
    with pytest.raises(TypeError) as err:
        _illustrator(**written)
    assert f"remove {named}" in str(err.value)


def test_provider_and_endpoint_are_refused_on_local() -> None:
    with pytest.raises(TypeError, match="provider= and endpoint="):
        _illustrator(provider="openai", endpoint="http://localhost:1")


def test_fields_without_meaning_for_a_model_are_ignored() -> None:
    cls = _illustrator(
        context_budget=10,
        truncation_strategy="summarize",
        use_skill=False,
        cliToolsMode="wfpy-none",
        askUser=False,
    )
    assert cls._wfpy_meta.agent_spec.context_budget == 10


def test_a_model_keeps_no_conversation() -> None:
    assert _illustrator(stateful=True)._wfpy_meta.agent_spec.stateful is False


def test_model_is_required() -> None:
    with pytest.raises(TypeError, match="needs model="):
        _illustrator(model="")


def test_outputs_are_files_of_one_medium() -> None:
    with pytest.raises(TypeError, match="every output port"):

        @agent(prompt="x", transport="local", model="fake")
        class Mixed:
            class Ports:
                Image = Port[File](direction="out", ext=".png")
                Video = Port[File](direction="out", ext=".mp4")

    with pytest.raises(TypeError, match="every output port"):

        @agent(prompt="x", transport="local", model="fake")
        class Text:
            class Ports:
                Out = Port[str](direction="out")


def test_an_unknown_option_is_refused_with_the_ones_it_takes() -> None:
    with pytest.raises(TypeError) as err:
        _illustrator(options={"stpes": 3})
    assert "'stpes'" in str(err.value) and "steps" in str(err.value)


@pytest.mark.parametrize(
    "options",
    [
        {"steps": True},
        {"steps": 0},
        {"strength": 2},
        {"size": "64"},
        {"guidance": "high"},
        {"guidance": float("nan")},
        {"guidance": float("inf")},
        {"size": "8193x64"},
        {"roles": {"Subject": "reference"}},
        {"quality": "high"},
    ],
)
def test_an_option_of_the_wrong_type_or_range_is_refused(options: dict[str, Any]) -> None:
    with pytest.raises(TypeError):
        _illustrator(options=options)


def _unfit(made: Any, engine: Any = None) -> list[str]:
    """What the engine of a model does not do for an agent of class ``made``,
    said before a run: the diffusers driver's, by its data file."""
    from wfpy import _engines

    meta, engine = made._wfpy_meta, engine or _engines.driver()
    ask = gen.ask_of("i", meta.agent_spec, meta.input_ports, meta.output_ports, engine)
    return _engines.lines(_engines.misfits(engine, ask, "m"))


def test_a_sampler_is_a_name_of_the_engines_data_file() -> None:
    """The names are the engine's to know: another is refused before the run,
    not where the class is made."""
    from wfpy import _engines

    names = _engines.driver().data["options"]["sampler"]["values"]
    for name in names:
        assert _unfit(_illustrator(options={"sampler": name})) == []
    assert _unfit(_illustrator(options={"sampler": "dpmpp_2m"})) == [
        "Agent 'i' uses the sampler 'dpmpp_2m', which does not exist.",
        f"  Use one of {', '.join(names)}.",
    ]
    with pytest.raises(TypeError, match="option 'sampler' must be a string, not 2"):
        _illustrator(options={"sampler": 2})
    # The driver has a scheduler for each, and only the local transport takes
    # the option.
    assert list(driver.SAMPLERS) == names
    assert gen.OPTIONS["sampler"].transports == ("local",)


def test_extra_arguments_are_json_and_not_the_transports_own() -> None:
    from wfpy import _engines

    _illustrator(
        options={"extra": {"guidance_rescale": 0.7, "clip_skip": None, "timesteps": [999, 500]}}
    )
    refused = {
        "guidance_scale": "Remove it, and use options['guidance'] instead.",
        "width": "Remove it, and use options['size'] instead.",
        "generator": "Remove it, and use options['seed'] instead.",
        "callback_on_step_end": "Remove it.",
        "return_dict": "Remove it.",
    }
    for key, use in refused.items():
        # The engine's to say, before the run.
        assert _unfit(_illustrator(options={"extra": {key: 1}})) == [
            f"Agent 'i' sets options['extra'][{key!r}], which its model 'm' sets itself.",
            f"  {use}",
        ]
    for value, bad in [(float("nan"), "nan"), ({1, 2}, "a set"), ((1, 2), "a tuple")]:
        with pytest.raises(TypeError, match=re.escape(f"holds {bad}, which is not a JSON value")):
            _illustrator(options={"extra": {"eta": value}})
    with pytest.raises(TypeError, match="is not the name of an argument"):
        _illustrator(options={"extra": {"not a name": 1}})
    # The driver's code refuses those its data file says.
    assert set(driver._OWNED_ARGUMENTS) == set(_engines.driver().refused_extra())


def test_a_size_takes_up_to_its_bound_on_a_side() -> None:
    _illustrator(options={"size": f"{gen.MAX_SIDE}x8"})


def test_a_video_option_on_an_image_agent_is_refused() -> None:
    with pytest.raises(TypeError, match="video agent"):
        _illustrator(options={"frames": 8})


def test_an_mp4_size_is_a_multiple_of_16() -> None:
    with pytest.raises(TypeError, match="multiple of 16"):

        @agent(prompt="x", transport="local", model="fake", options={"size": "100x64"})
        class Clip:
            class Ports:
                Video = Port[File](direction="out", ext=".mp4")


def test_strength_needs_a_reference_image() -> None:
    with pytest.raises(TypeError, match="no image input"):
        _illustrator(options={"strength": 0.5})


def test_options_on_a_conversing_agent_are_refused() -> None:
    with pytest.raises(TypeError, match="options= is for a generation agent"):

        @agent(prompt="x", transport="mock", options={"steps": 3})
        class Talker:
            class Ports:
                Out = Port[str](direction="out")


def test_http_media_is_made_without_its_server() -> None:
    """A class on http-media is made, as one on local is, without its
    server or httpx: both are the firing's (tests/test_http_media.py)."""

    @agent(prompt="x", transport="http-media", model="openai/gpt-image-2.6-flare")
    class Remote:
        class Ports:
            Image = Port[File](direction="out", ext=".png")

    assert Remote._wfpy_meta.agent_spec.transport == "http-media"


def _two_images(**options: Any) -> Any:
    @agent(prompt="x", transport="local", model="fake", options=options or None)
    class Compose:
        class Ports:
            Base = Port[File](direction="in", ext=".png")
            Mask = Port[File](direction="in", ext=".png")
            Image = Port[File](direction="out", ext=".png")

    return Compose


def test_two_image_inputs_need_a_role_each() -> None:
    with pytest.raises(TypeError, match="need a role each"):
        _two_images()
    _two_images(roles={"Base": "reference", "Mask": "mask"})


def test_a_mask_needs_a_reference_and_control_is_not_in_this_version() -> None:
    with pytest.raises(TypeError, match="needs one with 'reference'"):

        @agent(prompt="x", transport="local", model="fake", options={"roles": {"Mask": "mask"}})
        class Inpaint:
            class Ports:
                Mask = Port[File](direction="in", ext=".png")
                Image = Port[File](direction="out", ext=".png")

    with pytest.raises(TypeError, match="two image inputs have the role 'mask'"):
        _two_images(roles={"Base": "mask", "Mask": "mask"})
    with pytest.raises(TypeError, match="ControlNet"):
        _two_images(roles={"Base": "reference", "Mask": "control"})


# ── The prompt is a template ────────────────────────────────────────────


def _two_texts(prompt: str) -> Any:
    @agent(prompt=prompt, transport="local", model="fake")
    class Scene:
        style: str

        class Ports:
            Subject = Port[str](direction="in")
            Place = Port[str](direction="in")
            Image = Port[File](direction="out", ext=".png")

    return Scene


@pytest.mark.parametrize(
    ("prompt", "says"),
    [
        ("{in.Subjet} at {in.Place}", "no text input is called 'Subjet'"),
        ("{in}", "exactly one text input"),
        ("{in.Subject} at {in.Place} into {out.Image}", "does not read their paths"),
        ("{in.Subject} at {in.Place} in {param.colour}", "no parameter 'colour'"),
        ("{in.Subject} at {in.Place} in {param}", "a parameter needs a name: {param.<name>}"),
        ("{in.} at {in.Place}", "{in.}, which is not a placeholder: write {in.<port>}"),
        ("{ in.Subject } at {in.Place}", "{ in.Subject }, which is not a placeholder"),
        ("{IN.Subject} at {in.Place}", "{IN.Subject}, which is not a placeholder"),
        ("{in.Subject.x} at {in.Place}", "{in.Subject.x}, which is not a placeholder"),
        ("{in.Subject} at {in.Place} in {Param.style}", "write {param.<name>}"),
        ("{in.Subject} at {in.Place} {Out.Image}", "a model does not read its outputs"),
        ("{in.Subject} at {in.Place} {out}", "names {out}; a model writes its outputs"),
        ("{in.Subject} at {in.Place} { param }", "{ param }, which is not a placeholder"),
    ],
)
def test_a_placeholder_must_name_what_exists(prompt: str, says: str) -> None:
    with pytest.raises(TypeError, match=re.escape(says)):
        _two_texts(prompt)


@pytest.mark.parametrize(
    "prose",
    [
        "{inside} {output} {param_x} {{in.Subject}}",
        # A dynamic prompt's choice, and emphasis, as image tools write them.
        "{in a forest|on a beach}",
        "{outdoors|indoors}",
        "{{in the rain}}",
        "{in focus}",
        "{input} {parameter}",
        '{"in": "the frame", "out": 1}',
        "{0} {}",
    ],
)
def test_other_brace_groups_are_prose(prose: str) -> None:
    _two_texts("{in.Subject} at {in.Place}, " + prose)


def test_a_negative_prompt_with_braces_of_prose_is_accepted() -> None:
    @agent(
        prompt="{in.Subject}",
        transport="local",
        model="fake",
        options={"negative_prompt": "{out of focus}, {blurry}"},
    )
    class Sharp:
        class Ports:
            Subject = Port[str](direction="in")
            Image = Port[File](direction="out", ext=".png")


@pytest.mark.parametrize(
    ("prompt", "says"),
    [
        (
            "{in Subject} at {in.Place}",
            "{in Subject}, which is not a placeholder: write {in.Subject}",
        ),
        (
            "{in:Subject} at {in.Place}",
            "{in:Subject}, which is not a placeholder: write {in.Subject}",
        ),
        (
            "{in_Subject} at {in.Place}",
            "{in_Subject}, which is not a placeholder: write {in.Subject}",
        ),
        (
            "{inSubject} at {in.Place}",
            "{inSubject}, which is not a placeholder: write {in.Subject}",
        ),
        ("{in.Subject} at {in.Place}, {param style}", "{param style}, which is not a placeholder"),
        ("{in.Subject at {in.Place}", "{in.Subject with no closing brace: write {in.Subject}"),
        ("{in.Subject} at {in.Place}, {param.style", "{param.style with no closing brace"),
    ],
)
def test_a_placeholder_mistyped_is_refused_with_its_form(prompt: str, says: str) -> None:
    with pytest.raises(TypeError, match=re.escape(says)):
        _two_texts(prompt)


def test_prose_that_reads_like_a_mistyped_placeholder_passes_unless_it_names_a_port() -> None:
    _two_texts("{in.Subject} at {in.Place}, {in a forest|on a beach}, {in focus}, {out of focus}")

    with pytest.raises(TypeError, match=re.escape("{in focus}, which is not a placeholder")):

        @agent(prompt="{in.Subject}, {in focus}", transport="local", model="fake")
        class Named:
            class Ports:
                Subject = Port[str](direction="in")
                focus = Port[str](direction="in")
                Image = Port[File](direction="out", ext=".png")


def test_braces_around_a_placeholder_stay() -> None:
    # As in a tool's command.
    assert gen.render("{{in.Subject}}", {"Subject": "a fox"}, {}, append=False) == "{a fox}"


def test_a_text_input_the_template_leaves_out_is_refused() -> None:
    with pytest.raises(TypeError, match="not Place"):
        _two_texts("{in.Subject}, watercolor")
    _two_texts("{in.Subject} at {in.Place}, {param.style}")


def test_an_image_input_is_not_text() -> None:
    with pytest.raises(TypeError, match="an image input"):

        @agent(prompt="{in.Reference}", transport="local", model="fake")
        class Restyle:
            class Ports:
                Reference = Port[File](direction="in", ext=".png")
                Image = Port[File](direction="out", ext=".png")


def test_render_fills_appends_and_leaves_prose_braces() -> None:
    texts = {"Subject": "a fox", "Place": "a hill"}
    assert gen.render("watercolor", texts, {}, append=True) == "watercolor, a fox, a hill"
    assert gen.render("{in.Subject} on {in.Place}", texts, {}, append=True) == "a fox on a hill"
    assert gen.render("a {red} ball, {in.Subject}", texts, {}, append=True) == "a {red} ball, a fox"
    assert gen.render("{param.style} art", texts, {"style": "ink"}, append=False) == "ink art"
    assert gen.render("", texts, {}, append=True) == "a fox, a hill"


def test_the_firing_renders_the_template_and_the_negative_prompt(tmp_path: Path) -> None:
    source = _project(tmp_path)
    flow = _flow(
        _illustrator(prompt="a {red} kite", options={"negative_prompt": "no {in.Subject}"}),
        ("rain",),
    )
    out = _run(flow, tmp_path, source)
    facts = _png_facts(out["Image"][0])
    # Subject is the negative prompt's: it does not follow a prompt that
    # names no input.
    assert facts["prompt"] == "a {red} kite"
    assert facts["negativePrompt"] == "no rain"


@pytest.mark.parametrize("words", [("Topic", "Rain"), ("Subject", "Avoid"), ("Subject", "Rain")])
def test_a_port_with_a_name_is_read_by_either_word(tmp_path: Path, words: tuple[str, str]) -> None:
    """A placeholder says a port's name or its attribute, and the agent
    takes its tokens from the queues of the name, and gives its image."""

    @agent(
        prompt=f"{{in.{words[0]}}}, watercolor",
        transport="local",
        model="fake",
        options={"negative_prompt": f"no {{in.{words[1]}}}"},
    )
    class Named:
        class Ports:
            Subject = Port[str](direction="in", name="Topic")
            Avoid = Port[str](direction="in", name="Rain")
            Image = Port[File](direction="out", ext=".png", name="../../A/Picture")

    @workflow(inputs={"A": str, "B": str}, outputs={"Image": File})
    def flow() -> None:
        n = Named()
        connect("A", n.Subject)
        connect("B", n.Avoid)
        connect(n.Image, "Image")

    out = _run(flow, tmp_path, _project(tmp_path), inputs={"A": "a fox", "B": "fog"})
    facts = _png_facts(out["Image"][0])
    assert (facts["prompt"], facts["negativePrompt"]) == ("a fox, watercolor", "no fog")
    # A name is no path: the picture is where every agent's is.
    assert [made.parent.name for made in tmp_path.rglob("*__0__a0.png")] == ["generated"]


@pytest.mark.parametrize("word", ["Rain", "Avoid"])
def test_an_input_the_negative_prompt_names_is_no_prompt(word: str) -> None:
    """An agent of a picture and of what to avoid gives its engine no text,
    by either word of the port."""

    @agent(
        prompt="",
        transport="local",
        model="fake",
        options={"negative_prompt": f"no {{in.{word}}}"},
    )
    class Drawn:
        class Ports:
            Base = Port[File](direction="in", ext=".png")
            Avoid = Port[str](direction="in", name="Rain")
            Image = Port[File](direction="out", ext=".png")

    from wfpy import _engines

    meta = Drawn._wfpy_meta
    engine = _engines.shipped()["fake"]
    ask = gen.ask_of("d", meta.agent_spec, meta.input_ports, meta.output_ports, engine)
    assert ask.inputs == {"reference": "Base"}


def test_a_placeholder_of_a_port_whose_name_is_no_word_is_refused() -> None:
    with pytest.raises(TypeError, match="whose port is named 'the topic': a placeholder needs"):

        @agent(prompt="{in.Subject}, ink", transport="local", model="fake")
        class Drawn:
            class Ports:
                Subject = Port[str](direction="in", name="the topic")
                Image = Port[File](direction="out", ext=".png")


def test_a_role_names_a_port_by_either_word() -> None:
    for word in ("Mask", "Cut"):

        @agent(
            prompt="x",
            transport="local",
            model="fake",
            options={"roles": {word: "mask", "Base": "reference"}},
        )
        class Compose:
            class Ports:
                Base = Port[File](direction="in", ext=".png", name="Photo")
                Mask = Port[File](direction="in", ext=".png", name="Cut")
                Image = Port[File](direction="out", ext=".png")

        meta = Compose._wfpy_meta
        given = gen.given_roles(meta.input_ports, meta.agent_spec.options)
        assert given == {"Photo": "reference", "Cut": "mask"}


# ── A negative prompt fed by an input ───────────────────────────────────


def _avoiding(prompt: str, negative: str, **fields: Any) -> Any:
    @agent(
        prompt=prompt,
        transport="local",
        model="fake",
        options={"negative_prompt": negative},
        **fields,
    )
    class Avoiding:
        class Ports:
            Subject = Port[str](direction="in")
            Avoid = Port[str](direction="in")
            Image = Port[File](direction="out", ext=".png")

    return Avoiding


def _three_texts(prompt: str, negative: str) -> Any:
    @agent(prompt=prompt, transport="local", model="fake", options={"negative_prompt": negative})
    class Three:
        class Ports:
            Subject = Port[str](direction="in")
            Place = Port[str](direction="in")
            Avoid = Port[str](direction="in")
            Image = Port[File](direction="out", ext=".png")

    return Three


def test_an_input_the_negative_prompt_names_is_used() -> None:
    _avoiding("{in.Subject}", "{in.Avoid}")
    _avoiding("{in.Subject}", "blurry, {in.Avoid}")
    # Named by both, it is used by both.
    _avoiding("{in.Subject} and {in.Avoid}", "{in.Avoid}")
    _avoiding("watercolor", "{in.Avoid}")
    _avoiding("", "{in.Avoid}")


@pytest.mark.parametrize(
    ("make", "says"),
    [
        (
            lambda: _avoiding("{in.Subject}", "fog"),
            "the prompt names some text inputs and not Avoid: an input that is never used",
        ),
        (
            lambda: _three_texts("{in.Subject}", "{in.Avoid}"),
            "the prompt names some text inputs and not Place, and neither does the negative "
            "prompt: an input that is never used",
        ),
        (
            lambda: _avoiding("{in.Subject}", "{in}"),
            "the negative_prompt names {in}, which needs exactly one text input; there are 2",
        ),
        (
            lambda: _avoiding("{in.Subject}", "{in.Avoid"),
            "the negative_prompt has {in.Avoid with no closing brace",
        ),
    ],
)
def test_an_input_neither_template_names_is_refused(make: Callable[[], Any], says: str) -> None:
    with pytest.raises(TypeError, match=re.escape(says)):
        make()


def test_a_negative_prompt_that_takes_every_text_input_leaves_no_prompt() -> None:
    with pytest.raises(TypeError, match="every text input of the agent is in the negative"):

        @agent(transport="local", model="fake", options={"negative_prompt": "{in}"})
        class OnlyAvoid:
            class Ports:
                Avoid = Port[str](direction="in")
                Image = Port[File](direction="out", ext=".png")

    with pytest.raises(TypeError) as err:
        _avoiding("", "{in.Avoid}, {in.Subject}")
    assert str(err.value) == (
        "Avoiding: transport='local': the prompt is blank and every text input of the agent is "
        "in the negative prompt, so the model would be given no prompt: write a prompt, or give "
        "the agent a text input the negative prompt does not name, whose text is then the prompt"
    )
    with pytest.raises(TypeError, match="usePrompt=False drops the prompt and every text input"):
        _avoiding("{in.Subject}", "{in.Avoid}, {in.Subject}", usePrompt=False)


def test_render_leaves_out_the_inputs_of_the_negative_prompt() -> None:
    texts = {"Subject": "a fox", "Avoid": "fog", "Place": "a hill"}
    left = {"Avoid"}
    assert gen.render("", texts, {}, append=True, leave_out=left) == "a fox, a hill"
    assert gen.render("ink", texts, {}, append=True, leave_out=left) == "ink, a fox, a hill"
    # A template that names an input appends nothing, as before.
    assert gen.render("{in.Avoid}", texts, {}, append=True, leave_out=left) == "fog"
    assert gen.negative_inputs({"negative_prompt": "{in.Avoid}"}, list(texts)) == {"Avoid"}
    assert gen.negative_inputs({"negative_prompt": "{in}"}, ["Avoid"]) == {"Avoid"}
    assert gen.negative_inputs({}, list(texts)) == set()


def _avoid_flow(avoiding: Any) -> Any:
    Subjects, Avoids = _subjects("a fox"), _subjects("fog")

    @workflow(outputs={"Image": File})
    def flow() -> None:
        s, a, g = Subjects(), Avoids(), avoiding()
        connect(s.Out, g.Subject)
        connect(a.Out, g.Avoid)
        connect(g.Image, "Image")

    return flow


@pytest.mark.parametrize(
    ("prompt", "negative", "said", "avoided"),
    [
        ("{in.Subject}", "{in.Avoid}", "a fox", "fog"),
        ("watercolor", "no {in.Avoid}", "watercolor, a fox", "no fog"),
        ("", "{in.Avoid}", "a fox", "fog"),
        ("{in.Subject} in {in.Avoid}", "{in.Avoid}", "a fox in fog", "fog"),
    ],
)
def test_a_negative_prompt_fed_by_an_input_reaches_the_model(
    tmp_path: Path, prompt: str, negative: str, said: str, avoided: str
) -> None:
    out = _run(_avoid_flow(_avoiding(prompt, negative)), tmp_path, _project(tmp_path))
    facts = _png_facts(out["Image"][0])
    assert (facts["prompt"], facts["negativePrompt"]) == (said, avoided)


# ── Seeds ───────────────────────────────────────────────────────────────


def test_seeds_differ_by_firing_and_port_and_hold_across_runs(tmp_path: Path) -> None:
    source = _project(tmp_path)

    @agent(prompt="{in.Subject}", transport="local", model="fake", options={"seed": 5})
    class Pair:
        class Ports:
            Subject = Port[str](direction="in")
            Left = Port[File](direction="out", ext=".png")
            Right = Port[File](direction="out", ext=".png")

    Subjects = _subjects("one", "two")

    @workflow(outputs={"Left": File, "Right": File})
    def flow() -> None:
        s = Subjects()
        p = Pair()
        connect(s.Out, p.Subject)
        connect(p.Left, "Left")
        connect(p.Right, "Right")

    first = _run(flow, tmp_path, source, "first")
    second = _run(flow, tmp_path, source, "second")
    seeds = {
        (port, n): _png_facts(first[port][n])["seed"] for port in ("Left", "Right") for n in (0, 1)
    }
    assert seeds == {
        (port, n): gen.firing_seed(5, "p", n, 0, port) for port in ("Left", "Right") for n in (0, 1)
    }
    assert len(set(seeds.values())) == 4
    assert {
        (port, n): _png_facts(second[port][n])["seed"] for port in ("Left", "Right") for n in (0, 1)
    } == seeds


def test_two_instances_of_one_nested_workflow_draw_different_seeds(tmp_path: Path) -> None:
    source = _project(tmp_path)
    Gen = _illustrator()

    @workflow(inputs={"Subject": str}, outputs={"Image": File})
    def child() -> None:
        g = Gen()
        connect("Subject", g.Subject)
        connect(g.Image, "Image")

    Subjects = _subjects("a fox")

    @workflow(outputs={"A": File, "B": File})
    def parent() -> None:
        s = Subjects()
        left = child()
        right = child()
        connect(s.Out, left.Subject)
        connect(s.Out, right.Subject)
        connect(left.Image, "A")
        connect(right.Image, "B")

    out = _run(parent, tmp_path, source)
    a, b = _png_facts(out["A"][0]), _png_facts(out["B"][0])
    assert a["instance"] == "left/g" and b["instance"] == "right/g"
    assert a["seed"] == gen.firing_seed(0, "left/g", 0, 0, "Image")
    assert b["seed"] == gen.firing_seed(0, "right/g", 0, 0, "Image")
    assert a["seed"] != b["seed"]


class _Breaker:
    """Makes the task after the illustrator fail once, on the second image."""

    def __init__(self) -> None:
        self.broken = True


def _flow_with_a_breaker(breaker: _Breaker) -> Any:
    Subjects = _subjects("one", "two", "three")
    Illustrate = _illustrator()

    @task
    class Keep:
        _n: int = 0

        class Ports:
            In = Port[File](direction="in")
            Out = Port[File](direction="out", ext=".png")

        @action(consumes={"In": 1}, produces={"Out": 1})
        def go(self, image: Any) -> Any:
            self._n += 1
            if breaker.broken and self._n == 2:
                raise RuntimeError("broken on the second image")
            return image

    @workflow(outputs={"Image": File})
    def flow() -> None:
        s = Subjects()
        i = Illustrate()
        k = Keep()
        connect(s.Out, i.Subject)
        connect(i.Image, k.In)
        connect(k.Out, "Image")

    return flow


def test_a_resume_and_a_replay_at_a_step_give_the_first_runs_seeds(tmp_path: Path) -> None:
    source = _project(tmp_path)
    expected = [gen.firing_seed(0, "i", n, 0, "Image") for n in range(3)]
    breaker = _Breaker()
    flow = _flow_with_a_breaker(breaker)
    out_dir = tmp_path / "out"
    with pytest.raises(RuntimeError, match="broken on the second image"):
        _run(flow, tmp_path, source, "failed", max_workers=1)
    breaker.broken = False
    resumed = _run(
        flow, tmp_path, source, "resumed", resume_from=str(out_dir / "failed"), max_workers=1
    )
    assert [_png_facts(p)["seed"] for p in resumed["Image"]] == expected

    clean = _run(flow, tmp_path, source, "clean", max_workers=1)
    assert [_png_facts(p)["seed"] for p in clean["Image"]] == expected
    steps = json.loads((out_dir / "clean" / "run.wf-queues.json").read_text())["steps"]
    for step in (len(steps) // 2, len(steps)):
        replayed = _run(
            flow,
            tmp_path,
            source,
            f"at{step}",
            resume_from=str(out_dir / "clean"),
            at_step=step,
            max_workers=1,
        )
        assert [_png_facts(p)["seed"] for p in replayed["Image"]] == expected


# ── One model, loaded once ──────────────────────────────────────────────


def test_two_agents_on_one_model_share_one_load(tmp_path: Path, capfd: Any) -> None:
    source = _project(tmp_path, '[models.shared]\nengine = "fake"\nload_ms = 20\n')
    First = _illustrator(model="shared")
    Second = _illustrator(model="shared", prompt="{in.Subject}, ink", options={"steps": 2})
    Subjects = _subjects("a fox")

    @workflow(outputs={"A": File, "B": File})
    def flow() -> None:
        s = Subjects()
        a = First()
        b = Second()
        connect(s.Out, a.Subject)
        connect(s.Out, b.Subject)
        connect(a.Image, "A")
        connect(b.Image, "B")

    count = len(_STARTED)
    _run(flow, tmp_path, source)
    printed = capfd.readouterr().out
    assert "start: transport=local, model=shared, engine=fake, host=default (auto)" in printed
    assert printed.count("loaded shared in") == 1
    assert len(_started_since(count)) == 1


def test_one_call_at_a_time_on_a_loaded_model(tmp_path: Path) -> None:
    """Two generations on one model: the second waits until the first ends,
    seen through the host's own events."""
    spec = HostSpec(name="lock-test", python=sys.executable, cancel_grace_s=5.0)
    REGISTRY.run_started()
    try:
        host, _ = REGISTRY.host_for(spec)
        load = {
            "op": "load",
            "key": "k",
            "engine": fake_engine.said(),
            "model": "fake",
            "table": {"step_ms": -1},
        }
        host.request(load, timeout=30)

        def generate(name: str) -> dict[str, Any]:
            return {
                "op": "generate",
                "key": "k",
                "label": name,
                "prompt": "p",
                "options": {},
                "outputs": [
                    {
                        "port": "Image",
                        "ext": ".png",
                        "seed": 1,
                        "path": str(tmp_path / f"{name}.png"),
                    }
                ],
            }

        first = host.submit(generate("first"))
        assert host.wait_started(first, 30)
        events: list[dict[str, Any]] = []
        second = host.submit(generate("second"), events.append)
        assert host.wait_for_event("waiting", 1, timeout=30)
        assert not host.wait_started(second, 0)
        assert events[0]["for"] == "model" and events[0]["holder"] == "first"
        host.cancel(first)
        assert host.wait_started(second, 30)
        host.cancel(second)
        for rid in (first, second):
            with pytest.raises(Exception, match="cancelled"):
                host.wait(rid, 30)
    finally:
        REGISTRY.run_finished()


# ── Limits: a cancel between steps, a host that will not stop ───────────


def test_a_timeout_cancels_the_generation_between_steps(tmp_path: Path) -> None:
    # Steps of 100 ms that, like a GPU step, do not look at a cancel; 10,000
    # of them, so that only the cancel at the end of a step ends the call.
    source = _project(
        tmp_path,
        "[hosts.default]\ncancel_grace_s = 20\n"
        '[models.slow]\nengine = "fake"\nstep_ms = 100\nignore_cancel = true\n',
    )
    flow = _flow(_illustrator(model="slow", timeout_ms=300, options={"steps": 10_000}))
    count = len(_STARTED)
    with pytest.raises(ModelHostTimeout) as err:
        _run(flow, tmp_path, source)
    assert "timeout_ms = 300 and was cancelled" in str(err.value)
    (host,) = _started_since(count)
    # The host ended the call at a step's end and lived on, to be closed by
    # the run's end; no step ran on to write a file.
    assert host.event_counts["started"] == 1
    assert host._proc.returncode == 0
    assert not list((tmp_path / "out").rglob("*.png"))


def test_a_host_that_does_not_stop_is_killed_after_the_grace(tmp_path: Path) -> None:
    source = _project(
        tmp_path,
        "[hosts.default]\ncancel_grace_s = 0.5\n"
        '[models.stuck]\nengine = "fake"\nstep_ms = -1\nignore_cancel = true\n',
    )
    flow = _flow(_illustrator(model="stuck", timeout_ms=300))
    count = len(_STARTED)
    with pytest.raises(ModelHostTimeout, match="the host was stopped") as err:
        _run(flow, tmp_path, source)
    (host,) = _started_since(count)
    assert host._proc.returncode not in (0, None)
    # The limit, its host and the file that set it.
    connectors = Path(source).parent / ".wfpy" / "connectors.toml"
    assert f"cancel_grace_s = 0.5 s of host 'default', set in {connectors}" in str(err.value)


# ── The line of a firing the run's stop cancelled ───────────────────────


def _media_agent() -> Any:
    @agent(prompt="{in.Subject}", transport="http-media", model="media")
    class Media:
        class Ports:
            Subject = Port[str](direction="in")
            Image = Port[File](direction="out", ext=".png")

    return Media


def _talker() -> Any:
    @agent(prompt="say {in.Subject}")
    class Talk:
        class Ports:
            Subject = Port[str](direction="in")
            Image = Port[str](direction="out")

    return Talk


def _interrupted_request() -> Exception:
    """The error ``http-media`` returns for a request its run's stop
    cancelled: its client's ``Interrupted`` kept as the cause. The client
    imports httpx, which only the ``agent`` extra installs: without it the
    row is skipped, as ``tests/test_http_media.py`` is."""
    pytest.importorskip("httpx")
    from wfpy import _http_media_client

    error = RuntimeError(
        "i: model 'media' on transport='http-media': interrupted: the request was "
        "cancelled (a server may still finish, and bill, it)"
    )
    error.__cause__ = _http_media_client.Interrupted("interrupted")
    return error


_STOP_LINES = {
    # case: (the agent, the firing's error, whether a Ctrl-C was asked, said)
    "local-cancelled-by-the-stop": (
        _illustrator,
        lambda: client.ModelHostInterrupted(
            "i: model 'fake:test': the run was interrupted; the generation was "
            "cancelled at the end of a step"
        ),
        True,
        "stopped",
    ),
    "local-failing-while-the-stop-waits": (
        _illustrator,
        lambda: client.ModelHostError("out-of-memory", "i: model 'fake:test': out of memory"),
        True,
        "FAILED",
    ),
    "local-interrupted-with-no-stop-asked": (
        _illustrator,
        lambda: client.ModelHostInterrupted("i: model 'fake:test': the run was interrupted"),
        False,
        "FAILED",
    ),
    "http-media-cancelled-by-the-stop": (_media_agent, _interrupted_request, True, "stopped"),
    "http-media-failing-while-the-stop-waits": (
        _media_agent,
        lambda: RuntimeError("i: model 'media' on transport='http-media': HTTP 500"),
        True,
        "FAILED",
    ),
    "conversing-agent-while-the-stop-waits": (
        _talker,
        lambda: client.ModelHostInterrupted("the run was interrupted"),
        True,
        "FAILED",
    ),
}


@pytest.mark.parametrize("case", list(_STOP_LINES))
def test_a_firing_the_runs_stop_cancelled_is_said_stopped_not_failed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], case: str
) -> None:
    """At the first Ctrl-C, the line of a generation the stop cancelled says
    it was stopped by the run's stop, and nothing of API requests; a firing
    that fails otherwise, or an interrupt with no stop asked, or a
    conversing agent's error, still says FAILED with its reason. The record
    says the same outcome, and its cause is a firing that failed, never one
    the stop cancelled. The error the run ends with is the firing's."""
    from wfpy import _stop_runtime

    make, error_of, ask, said = _STOP_LINES[case]
    made: list[Any] = []
    first_init = _stop_runtime.StopRequest.__init__

    def recorded(self: Any) -> None:
        first_init(self)
        made.append(self)

    monkeypatch.setattr(_stop_runtime.StopRequest, "__init__", recorded)
    error = error_of()
    if make is not _talker:  # as each transport of a generation gives its error
        said_as = FailedGeneration("i", str(error).removeprefix("i: "), says_which=False)
        assert said_as.line() == str(error)
        error.failure = said_as  # type: ignore[attr-defined]

    def invoke(*args: Any, **kwargs: Any) -> Any:
        if ask:
            made[-1].request()  # what the Ctrl-C's handler does
        return "", [], error, {}

    monkeypatch.setattr("wfpy.runner._invoke_agent", invoke)
    with pytest.raises(BaseException) as ended:
        _run(_flow(make(), of=str if make is _talker else File), tmp_path, _project(tmp_path))
    if ask:
        assert isinstance(ended.value, wfpy.RunStopped), repr(ended.value)
    else:
        assert ended.value is error
    line = [x for x in capsys.readouterr().out.splitlines() if " on fire #0" in x]
    assert len(line) == 1, line
    if said == "stopped":
        assert line[0] == f"[wfpy][agent] i stopped on fire #0 by the run's stop (Ctrl-C): {error}"
    else:
        assert line[0] == f"[wfpy][agent] i FAILED on fire #0 after 0 API request(s): {error}"
    record = json.loads((tmp_path / "out" / "r" / "run.wf-run.json").read_text())
    (said_of_it,) = record["error"]["firingsFailedOrStopped"]
    assert said_of_it["outcome"] == ("stopped" if said == "stopped" else "failed")
    if ask and said == "stopped":
        # A firing the stop cancelled is no cause of the stop.
        assert "cause" not in record["error"], record["error"]
    elif ask:
        assert record["error"]["cause"]["message"] == str(error), record["error"]
        assert record["error"]["cause"]["type"] == type(error).__name__


# ── A host that dies ────────────────────────────────────────────────────


def test_a_host_that_dies_gives_the_firing_its_tokens_back(tmp_path: Path) -> None:
    # Every wait bounded well below the test's own limits.
    toml = (
        "[hosts.default]\nwait_timeout_s = 60\n"
        '[models.fragile]\nengine = "fake"\ncrash_at_step = 2\n'
    )
    source = _project(tmp_path, toml)
    flow = _flow(_illustrator(model="fragile", timeout_ms=60_000), ("a fox",))
    count = len(_STARTED)
    with pytest.raises(ModelHostDied) as err:
        _run(flow, tmp_path, source, "died")
    message = str(err.value)
    assert "exited with status 70" in message and "crashing at step 2" in message
    checkpoint = json.loads((tmp_path / "out" / "died" / "run.wf-checkpoint.json").read_text())
    # The firing gave its token back: the resume fires it again.
    assert {q["id"]: q["tokens"] for q in checkpoint["plan"]["queues"]}["s.Out-->i.Subject"] == [
        "a fox"
    ]

    Path(source).parent.joinpath(".wfpy", "connectors.toml").write_text(
        '[models.fragile]\nengine = "fake"\n'
    )
    resumed = _run(flow, tmp_path, source, "resumed", resume_from=str(tmp_path / "out" / "died"))
    assert _png_facts(resumed["Image"][0])["prompt"] == "a fox, watercolor"
    first, second = _started_since(count)
    assert first.pid != second.pid


def test_a_dead_host_is_replaced_while_another_run_keeps_the_registry(tmp_path: Path) -> None:
    """A run in progress keeps the registry's hosts, a dead one included: the
    next firing that needs that host must see it is dead and start another."""
    source = _project(
        tmp_path,
        "[hosts.default]\nwait_timeout_s = 60\n"
        '[models.fragile]\nengine = "fake"\ncrash_at_step = 1\n'
        '[models.sound]\nengine = "fake"\n',
    )
    count = len(_STARTED)
    REGISTRY.run_started()  # another run in progress in this process
    try:
        with pytest.raises(ModelHostDied):
            # A timeout of its own bounds the firing if the death went unseen.
            _run(_flow(_illustrator(model="fragile", timeout_ms=30_000)), tmp_path, source, "died")
        (dead,) = _started_since(count)
        assert not dead.alive()
        out = _run(_flow(_illustrator(model="sound")), tmp_path, source, "after")
        assert _png_facts(out["Image"][0])["model"] == "sound"
        first, second = _started_since(count)
        assert first is dead and second.alive()
    finally:
        REGISTRY.run_finished()


@pytest.mark.skipif(os.name != "posix", reason="a kill signal from outside")
def test_a_host_whose_death_is_not_read_yet_is_not_reused() -> None:
    """Between a host's death and its reader's end of the pipe, the registry
    still holds it: the next firing starts another at once, and does not wait
    for that end."""
    with _host("death-unread") as host:
        gate = threading.Event()
        ended = host._ended
        # The reader reads the end of stdout, then waits here before it
        # marks the host dead and leaves the registry.
        host._ended = lambda: (gate.wait(30), ended())
        try:
            assert host.pid is not None
            os.kill(host.pid, signal.SIGKILL)
            assert host._wait_exit(30)
            again, started = REGISTRY.host_for(host.spec)
            assert started and again is not host and again.alive()
            assert not host._ended_event.is_set()  # its end is still held
        finally:
            gate.set()


@pytest.mark.skipif(os.name != "posix", reason="a kill signal from outside")
def test_a_host_killed_mid_generation_fails_the_firing(tmp_path: Path) -> None:
    # The limits only bound the test if the host's death went unseen.
    source = _project(
        tmp_path,
        '[hosts.default]\ncancel_grace_s = 5\n[models.slow]\nengine = "fake"\nstep_ms = -1\n',
    )
    flow = _flow(_illustrator(model="slow", timeout_ms=30_000))
    count = len(_STARTED)
    failure: list[BaseException] = []

    def target() -> None:
        try:
            _run(flow, tmp_path, source)
        except BaseException as exc:  # noqa: BLE001 - read below
            failure.append(exc)

    runner = threading.Thread(target=target)
    runner.start()
    deadline = time.monotonic() + 60
    while len(_STARTED) == count and time.monotonic() < deadline:
        time.sleep(0.01)
    (host,) = _started_since(count)
    assert host.wait_for_event("started", 1, timeout=60)
    os.kill(host.pid, signal.SIGKILL)
    runner.join(timeout=60)
    assert not runner.is_alive()
    assert len(failure) == 1 and isinstance(failure[0], ModelHostDied)
    assert "killed by signal 9" in str(failure[0])


# ── A failed validator: a new seed, never a repair prompt ───────────────

_REJECT_ATTEMPT_0 = (
    "import sys; data = open(sys.argv[1], 'rb').read(); "
    "sys.exit(1 if b'\"attempt\": 0' in data else 0)"
)
_REJECT_ALL = "import sys; sys.exit(1)"


def test_a_failed_validator_generates_again_with_a_new_seed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capfd: Any
) -> None:
    import wfpy.runner as runner_module

    def no_repair(*args: Any, **kwargs: Any) -> str:
        raise AssertionError("a repair prompt was built for a model")

    monkeypatch.setattr(runner_module, "_build_validation_repair_prompt", no_repair)
    source = _project(tmp_path)
    validators = [
        {
            "cmd": sys.executable,
            "args": ["-c", _REJECT_ATTEMPT_0, "{file}"],
            "max_repair_attempts": 2,
        }
    ]
    flow = _flow(_illustrator(output_validators=validators))
    out = _run(flow, tmp_path, source)
    facts = _png_facts(out["Image"][0])
    assert facts["attempt"] == 1
    assert facts["seed"] == gen.firing_seed(0, "i", 0, 1, "Image")
    assert facts["seed"] != gen.firing_seed(0, "i", 0, 0, "Image")
    generated = sorted(p.name for p in (tmp_path / "out" / "r" / "work" / "generated").iterdir())
    assert generated == ["i__Image__0__a0.png", "i__Image__0__a1.png"]
    assert "generating again with a new seed" in capfd.readouterr().out


def test_an_exhausted_validator_delivers_the_last_file(tmp_path: Path, caplog: Any) -> None:
    source = _project(tmp_path)
    validators = [
        {"cmd": sys.executable, "args": ["-c", _REJECT_ALL, "{file}"], "max_repair_attempts": 1}
    ]
    flow = _flow(_illustrator(output_validators=validators))
    with caplog.at_level("WARNING"):
        out = _run(flow, tmp_path, source)
    assert _png_facts(out["Image"][0])["attempt"] == 1
    assert "delivering best-effort output" in caplog.text


def test_a_reply_that_does_not_parse_fails_the_firing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import wfpy._invoke_runtime as invoke_runtime

    def broken(*args: Any, **kwargs: Any) -> tuple[str, list[Any], None, dict[str, Any]]:
        return "not json at all", [], None, {}

    monkeypatch.setattr(invoke_runtime, "invoke_generation", broken)
    source = _project(tmp_path)
    flow = _flow(_illustrator())
    with pytest.raises(ValueError):
        _run(flow, tmp_path, source)
    # Nothing was written, least of all the reply's text into a .png.
    assert not list((tmp_path / "out" / "r").rglob("*.png"))


# ── The host's lifecycle ────────────────────────────────────────────────


def test_no_host_is_started_when_a_plan_is_built(tmp_path: Path) -> None:
    from wfpy.runner import _build_workflow_graph, build_plan

    flow = _flow(_illustrator())
    count = len(_STARTED)
    build_plan(_build_workflow_graph(flow._wfpy_workflow))
    assert _started_since(count) == []


def test_a_replay_of_every_firing_starts_no_host(tmp_path: Path) -> None:
    source = _project(tmp_path)
    flow = _flow(_illustrator(), ("one", "two"))
    first = _run(flow, tmp_path, source, "first")
    steps = json.loads((tmp_path / "out" / "first" / "run.wf-queues.json").read_text())["steps"]
    count = len(_STARTED)
    replayed = _run(
        flow,
        tmp_path,
        source,
        "replayed",
        resume_from=str(tmp_path / "out" / "first"),
        at_step=len(steps),
    )
    assert _started_since(count) == []
    assert [_png_facts(p)["seed"] for p in replayed["Image"]] == [
        _png_facts(p)["seed"] for p in first["Image"]
    ]


def test_the_host_ends_with_the_last_run_in_the_process(tmp_path: Path) -> None:
    source = _project(tmp_path)
    flow = _flow(_illustrator())
    count = len(_STARTED)
    REGISTRY.run_started()  # another run in progress in this process
    try:
        _run(flow, tmp_path, source, "inside")
        (host,) = _started_since(count)
        assert host.alive()
        _run(flow, tmp_path, source, "again")
        assert _started_since(count) == [host]
    finally:
        REGISTRY.run_finished()
    assert not host.alive() and host._proc.returncode == 0
    _run(flow, tmp_path, source, "after")
    later = _started_since(count)
    assert len(later) == 2 and not later[1].alive()


def test_what_a_library_prints_does_not_reach_the_protocol(tmp_path: Path, caplog: Any) -> None:
    source = _project(tmp_path, '[models.noisy]\nengine = "fake"\nstdout_noise = true\n')
    flow = _flow(_illustrator(model="noisy"))
    with caplog.at_level("WARNING", logger="wfpy.model_host"):
        out = _run(flow, tmp_path, source)
    assert _png_facts(out["Image"][0])["prompt"] == "a fox, watercolor"
    # The protocol's stream carried nothing else: the reader read the reply
    # after the noise, so a line of noise there would have been logged.
    assert "not JSON" not in caplog.text


def test_the_host_writes_only_absolute_paths_with_the_port_extension(tmp_path: Path) -> None:
    for output in (
        {"path": "relative.png", "ext": ".png"},
        {"path": str(tmp_path / "x.txt"), "ext": ".png"},
        {"path": str(tmp_path / "x.txt"), "ext": ".txt"},
    ):
        with pytest.raises(host_program.HostError) as err:
            host_program._check_output(output)
        assert err.value.code == "bad-request"
    assert list(tmp_path.iterdir()) == []


def _wait_for_exit(pid: int, timeout: float) -> bool:
    """Whether process ``pid`` (not a child of the tests) ended within
    ``timeout``: on Linux the kernel says so (a pidfd becomes readable)."""
    if hasattr(os, "pidfd_open"):
        try:
            fd = os.pidfd_open(pid)
        except ProcessLookupError:
            return True
        try:
            return bool(select.select([fd], [], [], timeout)[0])
        finally:
            os.close(fd)
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        time.sleep(0.05)
    return False


@pytest.mark.skipif(os.name != "posix", reason="a kill signal from outside")
def test_a_host_ends_when_its_wfpy_is_killed(tmp_path: Path) -> None:
    """A wfpy killed outright closes no pipe and runs no exit handler: its
    host reads the end of its stdin and exits by itself."""
    parent_script = tmp_path / "parent.py"
    parent_script.write_text(
        "import sys\n"
        "from wfpy._model_host_client import REGISTRY, HostSpec\n"
        "host, _ = REGISTRY.host_for(HostSpec(name='orphan', python=sys.executable))\n"
        "print(host.pid, flush=True)\n"
        "sys.stdin.read()\n"
    )
    src = str(Path(wfpy.__file__).resolve().parent.parent)
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([src, os.environ.get("PYTHONPATH", "")])}
    parent = subprocess.Popen(
        [sys.executable, str(parent_script)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        env=env,
    )
    host_pid = None
    try:
        assert parent.stdout is not None
        assert select.select([parent.stdout], [], [], 60)[0], "the parent printed no host pid"
        host_pid = int(parent.stdout.readline())
        parent.kill()
        parent.wait(timeout=30)
        assert _wait_for_exit(host_pid, 30), f"host {host_pid} outlived its wfpy"
        host_pid = None
    finally:
        if parent.poll() is None:
            parent.kill()
            parent.wait(timeout=30)
        if host_pid is not None:
            try:
                os.kill(host_pid, signal.SIGKILL)
            except ProcessLookupError:
                pass


def test_the_host_interpreter_order(monkeypatch: pytest.MonkeyPatch) -> None:
    assert host_python(None) == sys.executable
    monkeypatch.setenv("WFPY_MODEL_PYTHON", "/opt/py/bin/python3")
    assert host_python(None) == "/opt/py/bin/python3"
    assert host_python("/srv/venv/bin/python") == "/srv/venv/bin/python"


def test_a_failure_the_engine_reports_names_the_agent_model_and_host(tmp_path: Path) -> None:
    source = _project(tmp_path, '[models.broken]\nengine = "fake"\nfail = "out-of-memory"\n')
    flow = _flow(_illustrator(model="broken"))
    with pytest.raises(Exception) as err:
        _run(flow, tmp_path, source)
    assert getattr(err.value, "code", None) == "out-of-memory"
    message = str(err.value)
    assert message.startswith("i: the fake engine was told to fail with out-of-memory")
    assert "This was the engine 'fake' with the model 'broken', on the host 'default'." in message


def test_a_model_table_naming_an_undeclared_host_is_an_error(tmp_path: Path) -> None:
    source = _project(tmp_path, '[models.far]\nengine = "fake"\nhost = "gpu2"\n')
    with pytest.raises(ValueError, match="host 'gpu2'"):
        _run(_flow(_illustrator(model="far")), tmp_path, source)


# ── Video, and a default limit per medium ───────────────────────────────


def test_a_video_agent_writes_an_animated_gif(tmp_path: Path) -> None:
    """A GIF of the frames asked, its length in the run's record."""

    @agent(
        prompt="{in.Subject}",
        transport="local",
        model="fake",
        options={"frames": 5, "fps": 10, "size": "16x16"},
    )
    class Clip:
        class Ports:
            Subject = Port[str](direction="in")
            Video = Port[File](direction="out", ext=".gif")

    assert Clip._wfpy_meta.agent_spec.timeout_ms == 3_600_000
    Subjects = _subjects("waves")

    @workflow(outputs={"Video": File})
    def flow() -> None:
        s = Subjects()
        c = Clip()
        connect(s.Out, c.Subject)
        connect(c.Video, "Video")

    out = _run(flow, tmp_path, _project(tmp_path))
    assert _gif_frames(out["Video"][0]) == 5
    record = json.loads((tmp_path / "out" / "r" / "run.wf-run.json").read_text())
    ((video,),) = [made["outputs"] for made in record["generated"] if made["instance"] == "c"]
    facts = {name: video[name] for name in ("width", "height", "frames", "fps", "seconds")}
    assert facts == {"width": 16, "height": 16, "frames": 5, "fps": 10, "seconds": 0.5}


@pytest.mark.parametrize(
    ("said", "seconds"),
    [
        ({"width": 8, "height": 8, "frames": 81, "fps": 16}, 5.062),
        # A GIF's merged frame keeps its time, at the file's own rate.
        ({"frames": 1, "framesMade": 9, "fps": 8, "fileFps": 8.33}, 1.08),
        ({"frames": 81, "fps": 16, "seconds": 5}, 5),
        ({"width": 8, "height": 8}, None),
        ({"frames": 81}, None),
        ({"frames": 81, "fps": 0}, None),
    ],
)
def test_a_video_s_length_is_said_where_it_is_known(
    said: dict[str, Any], seconds: float | None
) -> None:
    """As its engine said it, else of its frames and their rate."""
    assert gen._with_its_length(said).get("seconds") == seconds


def test_a_video_whose_engine_said_no_frames_has_a_line_without_them() -> None:
    assert gen._video_figures({"width": 8, "height": 8, "seconds": 2.5}, None, None) == ", 2.5 s"
    assert gen._video_figures({"width": 8, "height": 8}, None, None) == ""


def _wav_facts(path: str | Path) -> dict[str, Any]:
    """A WAV's format, its samples and the facts of its ``ICMT`` chunk."""
    import wave

    with wave.open(str(path), "rb") as read:
        facts: dict[str, Any] = {
            "rate": read.getframerate(),
            "channels": read.getnchannels(),
            "width": read.getsampwidth(),
            "samples": read.getnframes(),
            "frames": read.readframes(read.getnframes()),
        }
    data = Path(path).read_bytes()
    assert struct.unpack("<I", data[4:8])[0] == len(data) - 8
    at = data.index(b"ICMT")
    (length,) = struct.unpack("<I", data[at + 4 : at + 8])
    facts.update(json.loads(data[at + 8 : at + 8 + length].rstrip(b"\x00")))
    return facts


def test_an_audio_agent_writes_a_wav_of_the_seconds_asked(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """An agent with a ``.wav`` output port makes sounds: the fake engine
    writes a mono 16-bit WAV at 16 kHz, ``seconds`` long (2 s where not
    given), its pitch from the seed; the run's line says its length, rate
    and channels, and the agent's limit is a sound's."""

    @agent(prompt="{in.Subject}", transport="local", model="fake",
           options={"seconds": 1.5, "seed": 7, "steps": 2})  # fmt: skip
    class Sound:
        class Ports:
            Subject = Port[str](direction="in")
            Sound = Port[File](direction="out", ext=".wav")

    @agent(prompt="{in.Subject}", transport="local", model="fake", options={"seed": 8})
    class Plain:
        class Ports:
            Subject = Port[str](direction="in")
            Sound = Port[File](direction="out", ext=".wav")

    assert Sound._wfpy_meta.agent_spec.timeout_ms == 600_000
    Subjects = _subjects("rain on a tin roof")

    @workflow(outputs={"Sound": File, "Plain": File})
    def flow() -> None:
        s = Subjects()
        a, b = Sound(), Plain()
        connect(s.Out, a.Subject)
        connect(s.Out, b.Subject)
        connect(a.Sound, "Sound")
        connect(b.Sound, "Plain")

    out = _run(flow, tmp_path, _project(tmp_path))
    sound, plain = _wav_facts(out["Sound"][0]), _wav_facts(out["Plain"][0])
    assert (sound["rate"], sound["channels"], sound["width"]) == (16_000, 1, 2)
    assert sound["samples"] == 24_000 and plain["samples"] == 32_000
    seed = gen.firing_seed(7, "a", 0, 0, "Sound")
    assert (sound["prompt"], sound["seed"], sound["steps"]) == ("rain on a tin roof", seed, 2)
    assert sound["frames"][:4000] != plain["frames"][:4000]
    said = capsys.readouterr().out
    assert f"generated Sound: 1.5 s, 16000 Hz, mono, seed {seed}, " in said, said
    record = json.loads((tmp_path / "out" / "r" / "run.wf-run.json").read_text())
    assert record.get("error") is None


def test_an_audio_agent_on_a_fake_model_is_bounded_and_writes_wav_only(tmp_path: Path) -> None:
    """``seconds`` past 600 is refused where the class is made (the
    feature's ``max``); the fake engine writes a .wav only, said before the
    run."""
    with pytest.raises(TypeError) as long:

        @agent(prompt="{in.Subject}", transport="local", model="fake", options={"seconds": 601})
        class Long:
            class Ports:
                Subject = Port[str](direction="in")
                Image = Port[File](direction="out", ext=".wav")

    assert "Long: transport='local': option 'seconds' must be at most 600, not 601" in str(
        long.value
    )

    @agent(prompt="{in.Subject}", transport="local", model="fake")
    class Flac:
        class Ports:
            Subject = Port[str](direction="in")
            Image = Port[File](direction="out", ext=".flac")

    with pytest.raises(connectors_files.Refusal) as err:
        _run(_flow(Flac), tmp_path, _project(tmp_path))
    assert str(err.value).splitlines()[1:] == [
        "  Agent 'i' writes a .flac file, and its model 'fake' writes .wav only.",
        "    Give its output Image the extension .wav, or choose another model for 'i'.",
    ]


def test_an_agent_with_no_input_fires_once_on_its_template(tmp_path: Path) -> None:
    @agent(prompt="a quiet harbour", transport="local", model="fake")
    class Still:
        class Ports:
            Image = Port[File](direction="out", ext=".png")

    @workflow(outputs={"Image": File})
    def flow() -> None:
        s = Still()
        connect(s.Image, "Image")

    out = _run(flow, tmp_path, _project(tmp_path))
    assert [_png_facts(p)["prompt"] for p in out["Image"]] == ["a quiet harbour"]


def test_a_parameter_fills_its_placeholder(tmp_path: Path) -> None:
    @agent(prompt="{in.Subject} in {param.style}", transport="local", model="fake")
    class Styled:
        style: str

        class Ports:
            Subject = Port[str](direction="in")
            Image = Port[File](direction="out", ext=".png")

    Subjects = _subjects("a fox")

    @workflow(outputs={"Image": File})
    def flow() -> None:
        s = Subjects()
        g = Styled(style="ink")
        connect(s.Out, g.Subject)
        connect(g.Image, "Image")

    out = _run(flow, tmp_path, _project(tmp_path))
    assert _png_facts(out["Image"][0])["prompt"] == "a fox in ink"


# ── An agent with no template ───────────────────────────────────────────

#: The ways to give no template: the prompt is then the text inputs.
_NO_TEMPLATE: dict[str, dict[str, Any]] = {
    "empty": {"prompt": ""},
    "blank": {"prompt": " \n "},
    "usePrompt=False": {"prompt": "{in.Subject} in oil", "usePrompt": False},
    "use_prompt=False": {"prompt": "{in.Subject} in oil", "use_prompt": False},
}


def _untemplated(**fields: Any) -> Any:
    """Two text inputs, Place declared before Subject."""

    @agent(transport="local", model="fake", **fields)
    class Untemplated:
        class Ports:
            Place = Port[str](direction="in")
            Subject = Port[str](direction="in")
            Image = Port[File](direction="out", ext=".png")

    return Untemplated


def _untemplated_flow(untemplated: Any, body: str = "", breaker: Any = None) -> Any:
    """Counts 1, 2 (1 alone into an ``if_()`` body; 1, 2, 3 with a breaker)
    made into a subject and a place for ``untemplated``, in the workflow's
    own scope or in the body of a ``loop()`` or an ``if_()``."""
    last = 1 if body == "if" else 3 if breaker is not None else 2

    @task
    class Count:
        _n: int = 0

        class Ports:
            Out = Port[int](direction="out")

        @action(consumes={}, produces={"Out": 1})
        @guard(lambda self: self._n < last)
        def go(self) -> int:
            self._n += 1
            return self._n

    @task
    class Words:
        class Ports:
            In = Port[int](direction="in")
            Subject = Port[str](direction="out")
            Place = Port[str](direction="out")

        @action(consumes={"In": 1}, produces={"Subject": 1, "Place": 1})
        def go(self, n: int) -> dict[str, str]:
            return {"Subject": f"a fox {n}", "Place": f"a hill {n}"}

    @task
    class Keep:
        _n: int = 0

        class Ports:
            In = Port[File](direction="in")
            Out = Port[File](direction="out", ext=".png")

        @action(consumes={"In": 1}, produces={"Out": 1})
        def go(self, image: Any) -> Any:
            self._n += 1
            if breaker is not None and breaker.broken and self._n == 2:
                raise RuntimeError("broken on the second image")
            return image

    def wire(start: Any) -> None:
        w, g, k = Words(), untemplated(), Keep()
        connect(start, w.In)
        connect(w.Subject, g.Subject)
        connect(w.Place, g.Place)
        connect(g.Image, k.In)
        connect(k.Out, "Image")

    @workflow(outputs={"Image": File})
    def flow() -> None:
        if body == "loop":
            lp = loop([1, 2])
            with lp:
                wire(lp.item)
        elif body == "if":
            c = Count()
            cond = if_(True)
            with cond.then:
                wire(c.Out)
        else:
            c = Count()
            wire(c.Out)

    return flow


def _prompts(out: Any) -> list[str]:
    return [_png_facts(path)["prompt"] for path in out["Image"]]


@pytest.mark.parametrize("body", ["", "loop", "if"], ids=["workflow", "loop", "if"])
@pytest.mark.parametrize("form", list(_NO_TEMPLATE))
def test_with_no_template_the_prompt_is_the_text_inputs_in_port_order(
    tmp_path: Path, form: str, body: str
) -> None:
    flow = _untemplated_flow(_untemplated(**_NO_TEMPLATE[form]), body)
    out = _run(flow, tmp_path, _project(tmp_path))
    expected = ["a hill 1, a fox 1"] if body == "if" else ["a hill 1, a fox 1", "a hill 2, a fox 2"]
    assert _prompts(out) == expected


def test_a_resume_and_a_replay_of_an_agent_with_no_template_give_the_same_prompts(
    tmp_path: Path,
) -> None:
    """The restore of a generation agent reads no context budget either:
    ``"abc"`` fails a conversing agent's run (the bound of its history), and
    is ignored here, in a run, a resume and a replay from the journal."""
    source = _project(tmp_path)
    expected = [f"a hill {n}, a fox {n}" for n in (1, 2, 3)]
    breaker = _Breaker()
    flow = _untemplated_flow(_untemplated(prompt="", context_budget="abc"), breaker=breaker)
    out_dir = tmp_path / "out"
    with pytest.raises(RuntimeError, match="broken on the second image"):
        _run(flow, tmp_path, source, "failed", max_workers=1)
    breaker.broken = False
    resumed = _run(
        flow, tmp_path, source, "resumed", resume_from=str(out_dir / "failed"), max_workers=1
    )
    assert _prompts(resumed) == expected

    clean = _run(flow, tmp_path, source, "clean", max_workers=1)
    assert _prompts(clean) == expected
    steps = json.loads((out_dir / "clean" / "run.wf-queues.json").read_text())["steps"]
    for step in (len(steps) // 2, len(steps)):
        replayed = _run(
            flow,
            tmp_path,
            source,
            f"at{step}",
            resume_from=str(out_dir / "clean"),
            at_step=step,
            max_workers=1,
        )
        assert _prompts(replayed) == expected


_GIVES_NO_PROMPT = "and the agent has no text input, so the model would be given no prompt"
_OR_A_TEXT_INPUT = "or give the agent a text input, whose text is then the prompt"


@pytest.mark.parametrize(
    ("fields", "says"),
    [
        ({"prompt": ""}, f"the prompt is blank {_GIVES_NO_PROMPT}: write a prompt"),
        ({"prompt": "  "}, f"the prompt is blank {_GIVES_NO_PROMPT}: write a prompt"),
        (
            {"prompt": "a harbour", "usePrompt": False},
            f"usePrompt=False drops the prompt {_GIVES_NO_PROMPT}: remove usePrompt=False",
        ),
        (
            {"prompt": "", "use_prompt": False},
            f"use_prompt=False drops the prompt {_GIVES_NO_PROMPT}: write a prompt and "
            "remove use_prompt=False",
        ),
        # A negative prompt is not a prompt.
        (
            {"prompt": "", "options": {"negative_prompt": "fog"}},
            f"the prompt is blank {_GIVES_NO_PROMPT}: write a prompt",
        ),
    ],
)
def test_no_template_and_no_text_input_is_refused_when_the_class_is_made(
    fields: dict[str, Any], says: str
) -> None:
    with pytest.raises(TypeError) as err:

        @agent(transport="local", model="fake", **fields)
        class Restyle:
            class Ports:
                Image = Port[File](direction="out", ext=".png")

    assert str(err.value) == f"Restyle: transport='local': {says}, {_OR_A_TEXT_INPUT}"


def test_a_picture_with_no_text_is_for_the_engine_to_take() -> None:
    @agent(transport="local", model="fake")
    class Restyle:
        class Ports:
            Ref = Port[File](direction="in", ext=".png")
            Image = Port[File](direction="out", ext=".png")

    from wfpy import _engines

    assert _unfit(Restyle, _engines.fake()) == []
    assert _unfit(Restyle) == [
        "Agent 'i' gives its model no text, and 'm' needs one to make pictures.",
        "  Write a prompt for 'i', or give it a text input.",
    ]


def test_an_agent_with_no_input_and_no_template_is_refused_and_a_parameter_is_a_template() -> None:
    with pytest.raises(TypeError, match=_GIVES_NO_PROMPT):

        @agent(transport="local", model="fake", fireable_without_input=1)
        class Still:
            class Ports:
                Image = Port[File](direction="out", ext=".png")

    @agent(prompt="{param.style}", transport="local", model="fake")
    class Styled:
        style: str

        class Ports:
            Image = Port[File](direction="out", ext=".png")

    assert Styled._wfpy_meta.agent_spec.prompt == "{param.style}"


# ── The fields a generation agent does not read ─────────────────────────


def _tools_mode_of_a_conversing_run(value: Any) -> str | None:
    """What a conversing agent's run reads ``cli_tools_mode=value`` as, or
    None for a value its run fails on."""
    from types import SimpleNamespace

    from wfpy._agent_cli_runtime import _normalize_cli_tools_mode

    try:
        return _normalize_cli_tools_mode(SimpleNamespace(cli_tools_mode=value))  # type: ignore[arg-type]
    except ValueError:
        return None


@pytest.mark.parametrize(
    "value",
    [
        None,
        "",
        "wfpy-none",
        "NONE",
        " off ",
        "disabled",
        "native",
        "On",
        " enabled ",
        "garbage",
        " ",
        "wfpy_none",
    ],
)
def test_a_tools_mode_is_taken_only_when_a_conversing_run_reads_it_as_the_default(
    value: Any,
) -> None:
    """Every spelling of the default is taken, and anything else refused:
    ``native`` says the model runs tools, and a value that is no mode fails a
    conversing agent's run, so it is refused here, not accepted to fail."""
    if _tools_mode_of_a_conversing_run(value) == "wfpy-none":
        assert _illustrator(cliToolsMode=value)._wfpy_meta.agent_spec.cli_tools_mode is not None
    else:
        with pytest.raises(TypeError, match="no conversation and no tools: remove cliToolsMode="):
            _illustrator(cliToolsMode=value)
        with pytest.raises(TypeError, match="remove cli_tools_mode="):
            _illustrator(cli_tools_mode=value)


def test_a_generation_agent_reads_no_tools_mode_of_the_run(tmp_path: Path) -> None:
    """The run's ``--agent-cli-tools-mode`` is the conversing agents': a
    value no conversing agent runs with does not fail a generation agent's
    firing, nor its debug record, which says it read none."""
    assert _tools_mode_of_a_conversing_run("garbage") is None
    source = _project(tmp_path)
    # An agent's own mode, when it is one, is read before the run's: with
    # none given (None), the firing would read the run's.
    out = _run(
        _flow(_illustrator(cli_tools_mode=None)),
        tmp_path,
        source,
        "own-none",
        agent_cli_tools_mode="garbage",
    )
    assert _prompts(out) == ["a fox, watercolor"]
    # The debug record reads the run's first.
    out = _run(
        _flow(_illustrator()),
        tmp_path,
        source,
        "r",
        agent_cli_tools_mode="garbage",
        agent_debug=True,
    )
    assert _prompts(out) == ["a fox, watercolor"]
    debug = tmp_path / "out" / "r" / "agent-debug"
    request = json.loads((debug / "i__request__0.json").read_text())
    assert request["agentSpec"]["cliToolsMode"] is None
    assert request["agentSpec"]["effectivePrompt"] == "{in.Subject}, watercolor"


#: Each field a generation agent ignores, or forces, at a value that no
#: conversing agent runs with where there is one (``context_budget``: the bound
#: of its history fails), and at an unusual one where there is none.
_IGNORED_AT_ODD_VALUES: dict[str, dict[str, Any]] = {
    "context_budget-text": {"context_budget": "abc"},
    "context_budget-none": {"context_budget": None},
    "context_budget-negative": {"contextBudget": -5},
    "truncation_strategy": {"truncationStrategy": "garbage"},
    "use_skill": {"use_skill": "maybe"},
    "use_skill_hooks": {"useSkillHooks": False},
    "lsp_language_id": {"lspLanguageId": 5},
    "lsp_severity_threshold": {"lspSeverityThreshold": "garbage"},
    "lsp_max_repair_attempts": {"lsp_max_repair_attempts": "x"},
    "stateful": {"stateful": "garbage"},
}


@pytest.mark.parametrize("label", list(_IGNORED_AT_ODD_VALUES))
def test_a_field_said_ignored_or_forced_is_not_read_by_a_run(tmp_path: Path, label: str) -> None:
    fields = _IGNORED_AT_ODD_VALUES[label]
    cls = _illustrator(**fields)
    assert cls._wfpy_meta.agent_spec.stateful is False
    out = _run(_flow(cls, ("a fox", "a hare")), tmp_path, _project(tmp_path))
    assert _prompts(out) == ["a fox, watercolor", "a hare, watercolor"]


def test_a_restore_of_a_generation_agent_does_not_bound_its_history_by_the_budget() -> None:
    """A checkpoint writes a history or sessions only when an agent has them,
    which a generation agent never does: one written while the class was a
    conversing agent (its transport changed before the resume) is put back
    without reading the budget, and without its sessions."""
    from types import SimpleNamespace

    from wfpy import _checkpoint_runtime as checkpoint

    cls = _illustrator(context_budget="abc")
    actor = SimpleNamespace(
        kind="agent",
        meta=cls._wfpy_meta,
        instance=cls(),
        chat_history=[],
        agent_cli_session_ids={},
        agent_fire_budget=None,
    )
    said = [{"role": "user", "content": "a fox"}, {"role": "assistant", "content": "ok"}]
    checkpoint.restore_actor_state(
        actor, {"chatHistory": said, "agentCliSessionIds": {"opencode": "s1"}}
    )
    assert actor.chat_history == said and actor.agent_cli_session_ids == {}


@pytest.mark.parametrize("budget", ["abc", None])
def test_a_context_budget_ignored_here_fails_a_conversing_agents_run(
    tmp_path: Path, budget: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """What makes ``context_budget="abc"`` and ``None`` above values a
    conversing agent refuses: its run (its reply made up here, no model)
    fails on them."""
    monkeypatch.setattr(
        "wfpy.runner._invoke_agent",
        lambda *a, **k: ('{"Out": "ok"}', [{"role": "assistant", "content": "ok"}], None, {}),
    )

    @agent(prompt="say {in.Subject}", context_budget=budget)
    class Talk:
        class Ports:
            Subject = Port[str](direction="in")
            Out = Port[str](direction="out")

    Subjects = _subjects("a fox")

    @workflow(outputs={"Out": str})
    def flow() -> None:
        s, t = Subjects(), Talk()
        connect(s.Out, t.Subject)
        connect(t.Out, "Out")

    with pytest.raises(TypeError, match="not supported between instances"):
        _run(flow, tmp_path, _project(tmp_path))


# ── What the sidecar's feature says of `local`, held by runs ──────────

_LOCAL = gen.agent_transports()["transports"]["local"]


def _export_name(field: str) -> str:
    from wfpy._agent_source import _export_name as name

    return name(field)


def test_the_fields_the_feature_says_ignored_or_forced_are_those_run_at_odd_values() -> None:
    """`test_a_field_said_ignored_or_forced_is_not_read_by_a_run` runs each
    of them: the feature names no other."""
    run_at = {_export_name(key) for fields in _IGNORED_AT_ODD_VALUES.values() for key in fields}
    assert run_at == {*_LOCAL["fields"]["ignored"], *_LOCAL["fields"]["forced"]}


def _used_prompt(tmp_path: Path) -> None:
    out = _run(_flow(_illustrator(prompt="{in.Subject}, ink")), tmp_path, _project(tmp_path))
    assert _prompts(out) == ["a fox, ink"]


def _used_use_prompt(tmp_path: Path) -> None:
    out = _run(_flow(_illustrator(usePrompt=False)), tmp_path, _project(tmp_path))
    assert _prompts(out) == ["a fox"]


def _used_model(tmp_path: Path) -> None:
    source = _project(tmp_path, '[models.other]\nengine = "fake"\n')
    out = _run(_flow(_illustrator(model="other")), tmp_path, source)
    assert _png_facts(out["Image"][0])["model"] == "other"


def _used_timeout(tmp_path: Path) -> None:
    source = _project(tmp_path, '[models.slow]\nengine = "fake"\nstep_ms = 100\n')
    flow = _flow(_illustrator(model="slow", timeoutMs=300, options={"steps": 10_000}))
    with pytest.raises(ModelHostTimeout, match="timeout_ms = 300"):
        _run(flow, tmp_path, source)


def _used_fireable(tmp_path: Path) -> None:
    @agent(prompt="{in.Subject}, ink", transport="local", model="fake", fireableWithoutInput=1)
    class Illustrate:
        class Ports:
            Subject = Port[str](direction="in")
            Image = Port[File](direction="out", ext=".png")

    @workflow(outputs={"Image": File})
    def flow() -> None:
        i = Illustrate()
        connect(i.Image, "Image")

    assert _prompts(_run(flow, tmp_path, _project(tmp_path))) == [", ink"]


def _used_validators(tmp_path: Path) -> None:
    validators = [
        {"cmd": sys.executable, "args": ["-c", _REJECT_ALL, "{file}"], "max_repair_attempts": 1}
    ]
    out = _run(_flow(_illustrator(outputValidators=validators)), tmp_path, _project(tmp_path))
    assert _png_facts(out["Image"][0])["attempt"] == 1


def _used_transport(tmp_path: Path) -> None:
    count = len(_STARTED)
    out = _run(_flow(_illustrator()), tmp_path, _project(tmp_path))
    assert len(_started_since(count)) == 1  # a model host made the image
    assert _prompts(out) == ["a fox, watercolor"]


def _used_options(tmp_path: Path) -> None:
    out = _run(_flow(_illustrator(options={"steps": 3})), tmp_path, _project(tmp_path))
    assert _png_facts(out["Image"][0])["steps"] == 3


#: How a run acts on each field the feature says `local` uses.
_USED: dict[str, Callable[[Path], None]] = {
    "prompt": _used_prompt,
    "usePrompt": _used_use_prompt,
    "model": _used_model,
    "timeoutMs": _used_timeout,
    "fireableWithoutInput": _used_fireable,
    "outputValidators": _used_validators,
    "transport": _used_transport,
    "options": _used_options,
}


@pytest.mark.parametrize("field", _LOCAL["fields"]["used"])
def test_a_field_the_feature_says_used_is_acted_on_by_a_run(tmp_path: Path, field: str) -> None:
    _USED[field](tmp_path)


def test_the_prompt_is_as_the_feature_says() -> None:
    """The runs are `test_with_no_template_the_prompt_is_the_text_inputs_in_port_order`
    and `test_an_agent_with_no_input_and_no_template_is_refused_and_a_parameter_is_a_template`."""
    assert _LOCAL["prompt"] == {
        "template": True,
        "withoutTemplate": "textInputs",
        "refusedWithoutTemplate": "noTextInput",
    }


def _at_bound(tmp_path: Path, key: str, value: Any) -> dict[str, Any]:
    """The facts of the file a run makes with option ``key`` at ``value``."""
    said = _LOCAL["options"][key]
    video = said["kinds"] == ["video"]
    sound = said["kinds"] == ["audio"]
    options = {key: value}
    if said.get("needsRole"):
        options["roles"] = {"Ref": said["needsRole"]}

    ports: dict[str, Any] = {"Subject": Port[str](direction="in")}
    if said.get("needsRole"):
        ports["Ref"] = Port[File](direction="in", ext=".png")
    ports["Image"] = Port[File](
        direction="out", ext=".gif" if video else ".wav" if sound else ".png"
    )
    Bound = agent(prompt="{in.Subject}", transport="local", model="fake", options=options)(
        type("Bound", (), {"Ports": type("Ports", (), ports)})
    )
    Subjects = _subjects("a fox")
    reference = _image_file(tmp_path, "ref", "png")

    @workflow(inputs={"Ref": File} if said.get("needsRole") else {}, outputs={"Image": File})
    def flow() -> None:
        s, b = Subjects(), Bound()
        connect(s.Out, b.Subject)
        if said.get("needsRole"):
            connect("Ref", b.Ref)
        connect(b.Image, "Image")

    inputs = {"Ref": str(reference)} if said.get("needsRole") else None
    out = run(
        flow, inputs, out_dir=str(tmp_path / "out"), run_id="r", source_path=_project(tmp_path)
    )
    (made,) = out["Image"]
    if video:
        return {"frames": _gif_frames(made)}
    if sound:
        return _wav_facts(made)
    return _png_facts(made)


@pytest.mark.parametrize(
    ("key", "bound"),
    [
        (key, bound)
        for key, said in _LOCAL["options"].items()
        for bound in ("min", "max")
        # A bound said exclusive (`minExclusive`) is refused itself.
        if bound in said and not (bound == "min" and said.get("minExclusive"))
    ],
)
def test_an_option_at_a_bound_the_feature_says_is_taken_by_a_run(
    tmp_path: Path, key: str, bound: str
) -> None:
    value = _LOCAL["options"][key][bound]
    facts = _at_bound(tmp_path, key, value)
    if key == "frames":
        assert facts["frames"] == value
    if key in ("steps", "seed"):
        assert facts[key] == (value if key == "steps" else gen.firing_seed(0, "b", 0, 0, "Image"))


def test_a_size_at_the_side_the_feature_says_is_made_by_a_run(tmp_path: Path) -> None:
    side = _LOCAL["options"]["size"]["maxSide"]
    facts = _at_bound(tmp_path, "size", f"{side}x8")
    assert tuple(facts["size"]) == (side, 8)


# ── An agent on an existing transport is made as before ─────────────────

_EXISTING_TRANSPORTS = ("http", "acp", "opencode-cli", "claude-cli", "codex-cli", "mock")


@pytest.mark.parametrize("transport", _EXISTING_TRANSPORTS)
def test_an_existing_transport_keeps_its_timeout_and_its_export(transport: str) -> None:
    """``timeout_ms`` given by neither spelling is resolved when the class is
    made: on the transports that converse it is 120,000 ms as before, and the
    graph export is the one of an agent that writes it."""
    from wfpy._graph_export import export_graph_json
    from wfpy.runner import _build_workflow_graph

    def make(**timeout: Any) -> Any:
        @agent(prompt="Summarize.", transport=transport, **timeout)
        class Summarize:
            class Ports:
                Text = Port[str](direction="in")
                Summary = Port[str](direction="out")

        @workflow(inputs={"Text": str}, outputs={"Summary": str})
        def flow() -> None:
            s = Summarize()
            connect("Text", s.Text)
            connect(s.Summary, "Summary")

        return Summarize, flow

    implicit, implicit_flow = make()
    explicit, explicit_flow = make(timeout_ms=120_000)
    camel, _ = make(timeoutMs=45_000)
    assert implicit._wfpy_meta.agent_spec.timeout_ms == 120_000
    assert camel._wfpy_meta.agent_spec.timeout_ms == 45_000
    assert implicit._wfpy_meta.agent_spec == explicit._wfpy_meta.agent_spec

    def exported(flow: Any) -> str:
        return json.dumps(export_graph_json(_build_workflow_graph(flow._wfpy_workflow)))

    assert exported(implicit_flow) == exported(explicit_flow)
    assert '"timeoutMs", "value": "120000"' in exported(implicit_flow)


# ── Image inputs: the entry shape of a binary file ──────────────────────
# The payload is written here in the shape the staging gives a binary File
# input ({"path", "sizeBytes", "binary", "mediaType", "note"}, no "content");
# the firing that passes a real image through the staging comes with it.


def _restyle() -> Any:
    @agent(prompt="the same scene at dusk", transport="local", model="fake")
    class Restyle:
        class Ports:
            Reference = Port[File](direction="in", ext=".png")
            Image = Port[File](direction="out", ext=".png")

    return Restyle


def _invoke(cls: Any, tmp_path: Path, file_inputs: dict[str, Any]) -> Any:
    meta = cls._wfpy_meta
    payload = {"instance": "r", "parameters": {}, "inputs": {}, "fileInputs": file_inputs}
    options = {
        "source_path": _project(tmp_path),
        "_wf_instance_path": "r",
        "_wf_fire_count": 0,
        "_wf_attempt": 0,
        "_wf_out_dir": str(tmp_path / "files"),
        "_wf_input_ports": meta.input_ports,
    }
    REGISTRY.run_started()
    try:
        return gen.invoke_generation(
            meta.agent_spec,
            json.dumps(payload),
            plan_options=options,
            output_ports=meta.output_ports,
        )
    finally:
        REGISTRY.run_finished()


def _binary_entry(path: Path, media: str = "image/png") -> dict[str, Any]:
    return {
        "path": str(path),
        "sizeBytes": path.stat().st_size,
        "binary": True,
        "mediaType": media,
        "note": "a binary file, passed by its path",
    }


def test_an_image_input_reaches_the_model_by_its_path(tmp_path: Path) -> None:
    reference = tmp_path / "day.png"
    reference.write_bytes(fake_engine.code._png(8, 8, bytes((10, 20, 30)), "{}"))
    text, messages, error, meta = _invoke(
        _restyle(), tmp_path, {"Reference": _binary_entry(reference)}
    )
    assert error is None and messages == []
    path = json.loads(text)["outputs"]["Image"]
    facts = _png_facts(path)
    assert facts["inputs"] == {
        "reference": {
            "kind": "png",
            "name": "day.png",
            "path": str(reference.resolve()),
            "sizeBytes": reference.stat().st_size,
        }
    }
    assert facts["prompt"] == "the same scene at dusk"
    assert meta["seeds"] == {"Image": gen.firing_seed(0, "r", 0, 0, "Image")}


def test_an_image_input_that_is_not_an_image_is_a_bad_input(tmp_path: Path) -> None:
    reference = tmp_path / "day.png"
    reference.write_bytes(b"\x00not an image at all")
    _, _, error, _ = _invoke(_restyle(), tmp_path, {"Reference": _binary_entry(reference)})
    assert getattr(error, "code", None) == "bad-input"
    assert "reference" in str(error)


def test_a_binary_file_on_a_text_input_names_the_fix(tmp_path: Path) -> None:
    cls = _illustrator(prompt="{in.Subject}")
    picture = tmp_path / "subject.png"
    picture.write_bytes(fake_engine.code._png(4, 4, bytes((1, 2, 3)), "{}"))
    _, _, error, _ = _invoke(cls, tmp_path, {"Subject": _binary_entry(picture)})
    assert isinstance(error, ValueError)
    assert "'Subject' is a text input" in str(error)
    assert (
        "give the port one of the extensions of an image input (.png, .jpg, .jpeg, .webp), "
        "or a role in options['roles']"
    ) in str(error)


# ── Image inputs through the staging ────────────────────────────────────
# A File token from the workflow's inputs, staged as any agent's input is
# (_agent_staging_runtime._build_file_input_meta), reaches the host: no entry
# is written by hand here. The local transport stages no copy, so the host
# opens the file the token names.

#: A 1 by 1 JPEG and a 1 by 1 lossless WebP, as Pillow writes them.
_JPEG = base64.b64decode(
    "/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDABALDA4MChAODQ4SERATGCgaGBYWGDEjJR0oOjM9PDkzODdASFxOQERXR"
    "Tc4UG1RV19iZ2hnPk1xeXBkeFxlZ2P/wAALCAABAAEBAREA/8QAFAABAAAAAAAAAAAAAAAAAAAAAP/EABQQAQAAAAA"
    "AAAAAAAAAAAAAAAD/2gAIAQEAAD8AP//Z"
)
_WEBP = base64.b64decode("UklGRh4AAABXRUJQVlA4TBEAAAAvAAAAAAdQvCIXpf+BiOh/AAA=")
_IMAGES = {
    "png": (".png", lambda: fake_engine.code._png(2, 2, bytes((10, 20, 30)), "{}")),
    "jpeg": (".jpg", lambda: _JPEG),
    "webp": (".webp", lambda: _WEBP),
}


def _image_file(tmp_path: Path, name: str, kind: str) -> Path:
    ext, data = _IMAGES[kind]
    path = tmp_path / "pictures" / f"{name}{ext}"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data())
    return path


def _staged_flow(cls: Any, ports: tuple[str, ...]) -> Any:
    @workflow(inputs={port: File for port in ports}, outputs={"Image": File})
    def flow() -> None:
        agent_ = cls()
        for port in ports:
            connect(port, getattr(agent_, port))
        connect(agent_.Image, "Image")

    return flow


def _no_staged_copy(tmp_path: Path) -> None:
    staged = [p for p in (tmp_path / "out").rglob("*") if "agent-inputs" in p.parts]
    assert staged == []


@pytest.mark.parametrize("kind", ["png", "jpeg", "webp"])
def test_an_image_token_reaches_the_host_by_its_own_path(tmp_path: Path, kind: str) -> None:
    ext = _IMAGES[kind][0]

    @agent(prompt="the same scene at dusk", transport="local", model="fake")
    class Restyle:
        class Ports:
            Reference = Port[File](direction="in", ext=ext)
            Image = Port[File](direction="out", ext=".png")

    reference = _image_file(tmp_path, "day", kind)
    out = run(
        _staged_flow(Restyle, ("Reference",)),
        {"Reference": str(reference)},
        out_dir=str(tmp_path / "out"),
        run_id="r",
        source_path=_project(tmp_path),
    )
    facts = _png_facts(out["Image"][0])
    assert facts["inputs"] == {
        "reference": {
            "kind": kind,
            "name": reference.name,
            "path": str(reference.resolve()),
            "sizeBytes": reference.stat().st_size,
        }
    }
    _no_staged_copy(tmp_path)


def test_a_mask_and_its_reference_reach_the_host_by_their_own_paths(tmp_path: Path) -> None:
    @agent(
        prompt="fill the gap",
        transport="local",
        model="fake",
        options={"roles": {"Photo": "reference", "Hole": "mask"}},
    )
    class Inpaint:
        class Ports:
            Photo = Port[File](direction="in", ext=".jpg")
            Hole = Port[File](direction="in", ext=".png")
            Image = Port[File](direction="out", ext=".png")

    photo, hole = _image_file(tmp_path, "photo", "jpeg"), _image_file(tmp_path, "hole", "png")
    out = run(
        _staged_flow(Inpaint, ("Photo", "Hole")),
        {"Photo": str(photo), "Hole": str(hole)},
        out_dir=str(tmp_path / "out"),
        run_id="r",
        source_path=_project(tmp_path),
    )
    inputs = _png_facts(out["Image"][0])["inputs"]
    assert {role: (i["kind"], i["path"]) for role, i in inputs.items()} == {
        "reference": ("jpeg", str(photo.resolve())),
        "mask": ("png", str(hole.resolve())),
    }
    _no_staged_copy(tmp_path)


def test_a_text_file_on_an_image_input_is_a_bad_input_that_names_its_role(
    tmp_path: Path,
) -> None:
    """The staging reads a text file into the entry's content; a generation
    agent passes its path all the same, and the engine finds no image."""
    reference = tmp_path / "pictures" / "day.png"
    reference.parent.mkdir(parents=True)
    reference.write_text("a sunny day on the harbour\n")
    with pytest.raises(ModelHostError) as err:
        run(
            _staged_flow(_restyle(), ("Reference",)),
            {"Reference": str(reference)},
            out_dir=str(tmp_path / "out"),
            run_id="r",
            source_path=_project(tmp_path),
        )
    assert err.value.code == "bad-input"
    says = f"the reference image is not a PNG, JPEG, WebP or GIF: {reference.resolve()}. "
    assert says in str(err.value)


@pytest.mark.parametrize(
    ("data", "says"),
    [
        (
            fake_engine.code._png(2, 2, bytes((1, 2, 3)), "{}"),
            "its file is binary (image/png): give the port one of the extensions of an image "
            "input (.png, .jpg, .jpeg, .webp), or a role",
        ),
        (b"%PDF-1.7\n" + b"1 0 obj << >> endobj\n" * 20, "its file is binary (application/pdf)"),
    ],
)
def test_a_binary_file_on_a_text_input_fails_the_firing(
    tmp_path: Path, data: bytes, says: str
) -> None:
    @agent(prompt="{in.Notes}, watercolor", transport="local", model="fake")
    class FromNotes:
        class Ports:
            Notes = Port[File](direction="in")
            Image = Port[File](direction="out", ext=".png")

    notes = tmp_path / "notes"
    notes.write_bytes(data)
    with pytest.raises(ValueError) as err:
        run(
            _staged_flow(FromNotes, ("Notes",)),
            {"Notes": str(notes)},
            out_dir=str(tmp_path / "out"),
            run_id="r",
            source_path=_project(tmp_path),
        )
    assert "input 'Notes' is a text input of the prompt" in str(err.value)
    assert says in str(err.value)
    if "pdf" in says:
        assert "extension" not in str(err.value)


def test_a_gif_on_a_gif_port_is_told_what_makes_an_image_input(tmp_path: Path) -> None:
    """Where its engine takes no video, as the driver. The fake engine takes
    one, and a .gif is a video to it."""
    source = _project(
        tmp_path,
        '[engines.still]\npath = "engines/still"\n[models.still]\nengine = "still"\nmodel = "x"\n',
    )
    still = Path(source).with_name("engines") / "still"
    shutil.copytree(Path(str(fake_engine.code.__file__)).parent, still)
    data = (still / "engine.toml").read_text()
    assert data.count(', "video", "sound"]') == 3
    (still / "engine.toml").write_text(data.replace(', "video", "sound"]', "]"))

    @agent(prompt="the same scene, animated", transport="local", model="still")
    class FromGif:
        class Ports:
            Clip = Port[File](direction="in", ext=".gif")
            Image = Port[File](direction="out", ext=".png")

    clip = tmp_path / "clip.gif"
    clip.write_bytes(fake_engine.code._gif(2, 2, [bytes((1, 2, 3))], 10, "{}"))
    with pytest.raises(ValueError) as err:
        run(
            _staged_flow(FromGif, ("Clip",)),
            {"Clip": str(clip)},
            out_dir=str(tmp_path / "out"),
            run_id="r",
            source_path=source,
        )
    assert (
        "its file is binary (image/gif): its port's extension, .gif, is not one of an image "
        "input's (.png, .jpg, .jpeg, .webp); give the port one of those, or a role in "
        "options['roles']"
    ) in str(err.value)


def _failed_firings(folder: Path) -> list[dict[str, Any]]:
    record = json.loads((folder / "out" / "r" / "run.wf-run.json").read_text(encoding="utf-8"))
    failed: list[dict[str, Any]] = record["error"]["firingsFailedOrStopped"]
    return failed


@pytest.mark.parametrize("case", ["missing", "directory", "unreadable", "none"])
def test_an_image_input_with_no_file_says_why(tmp_path: Path, case: str) -> None:
    pictures = tmp_path / "pictures"
    pictures.mkdir()
    reference = {"missing": pictures / "nowhere.png", "directory": pictures}.get(
        case, pictures / "locked.png"
    )
    if case == "unreadable":
        reference.write_bytes(fake_engine.code._png(2, 2, bytes((1, 2, 3)), "{}"))
        reference.chmod(0)
        if os.access(reference, os.R_OK):
            pytest.skip("a file of mode 000 is readable here (root)")
    try:
        with pytest.raises(ValueError) as err:
            run(
                _staged_flow(_restyle(), ("Reference",)),
                {"Reference": None if case == "none" else str(reference)},
                out_dir=str(tmp_path / "out"),
                run_id="r",
                source_path=_project(tmp_path),
            )
    finally:
        if case == "unreadable":
            reference.chmod(0o644)
    says = {
        "missing": f"the file of the image input 'Reference' does not exist: {reference}",
        "directory": f"the image input 'Reference' was given a folder, not a file: {reference}",
        "unreadable": "the file of the image input 'Reference' cannot be read (Permission "
        f"denied): {reference}",
        "none": "the token of the image input 'Reference' is not the path of a file: None",
    }[case]
    # wfpy's own refusal is said as a host's: whose it is, and in fields.
    (name,) = [f["instance"] for f in _failed_firings(tmp_path)]
    assert str(err.value) == f"{name}: {says}"
    (firing,) = _failed_firings(tmp_path)
    assert (firing["code"], firing["reason"], firing["host"]) == ("bad-input", says, "default")


# ── The [hosts.*] and [models.*] tables ─────────────────────────────────


def _tables(tmp_path: Path, user: str, workspace: str) -> tuple[Path, Path]:
    user_file, ws_file = tmp_path / "user.toml", tmp_path / "ws.toml"
    user_file.write_text(user)
    ws_file.write_text(workspace)
    return user_file, ws_file


def test_each_key_of_a_table_is_one_kind() -> None:
    """What defines a thing, what grants or limits one defined elsewhere,
    and what is the thing's own: each key of each kind of table is one of
    them, so that a new key says which."""
    from wfpy import connectors

    kinds = connectors.TABLE_KEYS
    every = {
        "models": {*connectors._MODEL_KEYS, *connectors._HTTP_MODEL_KEYS},
        "loras": set(connectors._LORA_KEYS),
        "hosts": set(connectors._HOST_KEYS),
        "connectors": {"command", "env", "http_api", "model", "mode"}
        | {"stuck_timeout_ms", "stuck_retries"},
    }
    for kind, keys in every.items():
        said = [key for part in kinds[kind].values() for key in part]
        assert sorted(said) == sorted(keys), kind
    assert kinds["models"]["grants"] == ("download", "token_env", "api_key_env", "endpoint")


@pytest.mark.parametrize(
    ("user", "workspace", "models", "grants"),
    [
        # Only grants and limits, from either file: no model.
        ('[models.v]\ndownload = true\ntoken_env = "T"\n', "", [], ["v"]),
        ("", '[models.v]\nhost = "gpu"\nresidency = "run"\ndtype = "float16"\n', [], ["v"]),
        # A grant joined to the project's model of that name.
        ("[models.v]\ndownload = true\n", '[models.v]\nmodel = "org/v"\n', ["v"], []),
        # A name that is a hub id is the repository it names.
        ('[models."org/v"]\ndownload = true\n', "", ["org/v"], []),
        # An engine that loads no repository defines one.
        ("", '[models.v]\nengine = "fake"\n', ["v"], []),
        ("", '[models.v]\nengine = "http"\n', ["v"], []),
    ],
)
def test_a_table_is_a_model_by_its_repository_or_its_engine(
    tmp_path: Path, user: str, workspace: str, models: list[str], grants: list[str]
) -> None:
    from wfpy import connectors

    user_file, ws_file = _tables(tmp_path, user, workspace)
    assert sorted(connectors.load_models(user=user_file, workspace=ws_file)) == models
    found = connectors.model_grants(user=user_file, workspace=ws_file)
    assert [grant.name for grant in found] == grants


@pytest.mark.parametrize("key", ['revision = "abc"', 'variant = "fp16"', 'engine = "diffusers"'])
def test_a_table_that_says_what_is_loaded_and_not_which_model_is_refused(
    tmp_path: Path, key: str
) -> None:
    from wfpy import connectors

    user_file, ws_file = _tables(tmp_path, "", f"[models.vega]\n{key}\n")
    with pytest.raises(ValueError) as err:
        connectors.load_models(user=user_file, workspace=ws_file)
    said = str(err.value)
    assert said.startswith(f"{ws_file}: [models.vega] gives {key.split()[0]} and no model =")


def test_the_workspace_overrides_the_user_file_key_by_key(tmp_path: Path) -> None:
    from wfpy import connectors

    user, ws = _tables(
        tmp_path,
        '[hosts.gpu]\npython = "/srv/py"\ndevice = "cuda:0"\n'
        'env = { HF_HOME = "/data/hf", A = "1" }\n'
        '[models.vega]\nmodel = "segmind/Segmind-Vega"\nhost = "gpu"\n',
        '[hosts.gpu]\ndevice = "cuda:1"\nenv = { A = "2" }\n[models.vega]\ndtype = "float16"\n',
    )
    hosts = connectors.load_hosts(user=user, workspace=ws)
    models = connectors.load_models(user=user, workspace=ws)
    gpu = hosts["gpu"]
    assert (gpu.python, gpu.device, gpu.source) == ("/srv/py", "cuda:1", "workspace")
    assert dict(gpu.env) == {"HF_HOME": "/data/hf", "A": "2"}
    assert (gpu.max_concurrent, gpu.load_timeout_s, gpu.wait_timeout_s) == (1, 900.0, 3600.0)
    vega = models["vega"]
    assert (vega.engine, vega.model, vega.host, vega.dtype) == (
        "diffusers",
        "segmind/Segmind-Vega",
        "gpu",
        "float16",
    )


def test_a_dtype_by_part_is_merged_part_by_part(tmp_path: Path) -> None:
    """``dtype`` is a string or a table by part, ``default`` for the parts
    it does not name; the workspace's part replaces the user's, and a
    string is the default part."""
    from wfpy import connectors

    user, ws = _tables(
        tmp_path,
        '[models.a]\nmodel = "o/a"\ndtype = { vae = "float32" }\n'
        '[models.b]\nmodel = "o/b"\ndtype = "bfloat16"\n'
        '[models.c]\nmodel = "o/c"\ndtype = { default = "float16", vae = "float32" }\n'
        '[models.d]\nmodel = "o/d"\n',
        '[models.a]\ndtype = "float16"\n[models.b]\ndtype = { vae = "float32" }\n'
        '[models.c]\ndtype = { vae = "bfloat16" }\n'
        '[models.d]\ndtype = { default = "bfloat16", image_encoder = "float32" }\n',
    )
    models = connectors.load_models(user=user, workspace=ws)
    said = {name: (t.dtype, dict(t.dtype_parts)) for name, t in models.items()}
    assert said == {
        "a": ("float16", {"vae": "float32"}),
        "b": ("bfloat16", {"vae": "float32"}),
        "c": ("float16", {"vae": "bfloat16"}),
        "d": ("bfloat16", {"image_encoder": "float32"}),
    }


def test_two_tables_of_one_load_share_a_model_however_they_are_written(tmp_path: Path) -> None:
    """A key that says what the engine does without it makes no other model,
    nor one that is empty; a part of the ``dtype``, an offload and the tiling
    do."""
    from wfpy import _generation_runtime as gen
    from wfpy import connectors

    written = {
        "plain": 'dtype = "float16"',
        "same1": 'dtype = "float16"\noffload = "none"\nvae_tiling = false',
        "same2": 'dtype = { default = "float16" }',
        "same3": 'dtype = "float16"\nrevision = ""\nvariant = ""',
        "parts": 'dtype = { default = "float16", vae = "float32" }',
        "auto1": 'dtype = { default = "auto", vae = "float32" }',
        "auto2": 'dtype = { vae = "float32" }',
        "moved": 'dtype = "float16"\noffload = "model"',
        "tiled": 'dtype = "float16"\nvae_tiling = true',
    }
    text = "".join(f'[models.{n}]\nmodel = "o/x"\n{said}\n' for n, said in written.items())
    models = connectors.load_models(workspace=_tables(tmp_path, "", text)[1])
    keys = {name: gen._model_key(models[name], "video", None, None) for name in written}
    assert keys["plain"] == keys["same1"] == keys["same2"] == keys["same3"]
    assert keys["auto1"] == keys["auto2"]
    assert len({keys[name] for name in ("plain", "parts", "auto1", "moved", "tiled")}) == 5


@pytest.mark.parametrize(
    ("dtype", "says"),
    [
        ('{ vae = "half" }', "dtype.vae must be one of auto, float32, float16, bfloat16"),
        ('{ "vae/x" = "float32" }', "dtype names the part 'vae/x', which is no part's name"),
        ("16", "dtype must be a string or a table of strings by part"),
    ],
)
def test_a_dtype_by_part_written_wrong_is_refused(tmp_path: Path, dtype: str, says: str) -> None:
    from wfpy import connectors

    user, ws = _tables(tmp_path, "", f'[models.a]\nmodel = "o/a"\ndtype = {dtype}\n')
    with pytest.raises(connectors.SettingRefused, match=re.escape(says)):
        connectors.load_models(user=user, workspace=ws)


@pytest.mark.parametrize(
    ("user", "workspace", "says"),
    [
        ('[hosts.gpu]\ndevcie = "cuda"\n', "", "user.toml: [hosts.gpu] has no key 'devcie'"),
        ("", "[hosts.gpu]\nmax_concurrent = true\n", "ws.toml: [hosts.gpu]: max_concurrent must"),
        ("[hosts.gpu]\ncancel_grace_s = 0\n", "", "cancel_grace_s must be greater than 0"),
        # Under twice the period of a download's events, every download stops.
        ("", "[hosts.gpu]\ndownload_stall_s = 1.5\n", "download_stall_s must be 2 s or more"),
        ("[hosts.gpu]\ndownload_stall_s = 0\n", "", "user.toml: [hosts.gpu]: download_stall_s"),
        ("[models.m]\nstep_ms = 5\n", "", "has no key 'step_ms'"),
        ("[models.m]\nengine = 3\n", "", "user.toml: [models.m]: engine must be an engine's name"),
        ('[models.m]\nengine = "fake"\n', '[models.m]\nfail_at = "save"\n', "ws.toml: [models.m]"),
        ('[models.m]\ndtype = "fp8"\n', "", "dtype must be one of"),
        ("models = 3\n", "", "`models` must be a table of tables"),
        # A table that defines no model has its values checked as a model's.
        ('[models.m]\nresidency = "always"\n', "", "user.toml: [models.m]: residency must be"),
        ('[models.m]\napi_key_env = "a b"\n', "", "user.toml: [models.m]: api_key_env names"),
        ('[models.m]\nendpoint = "ftp://h"\n', "", "endpoint 'ftp://h' is not an http://"),
        ('[models.m]\ntoken_env = "a b"\n', "", "user.toml: [models.m]: token_env names"),
        ("", "[models.m]\ndownload = true\n", "ws.toml: [models.m]: download = true is read"),
    ],
)
def test_a_table_written_wrong_names_its_file_and_key(
    tmp_path: Path, user: str, workspace: str, says: str
) -> None:
    from wfpy import connectors

    user_file, ws_file = _tables(tmp_path, user, workspace)
    with pytest.raises(ValueError) as err:
        connectors.load_hosts(user=user_file, workspace=ws_file)
        connectors.load_models(user=user_file, workspace=ws_file)
    assert says in str(err.value)


def test_a_conversing_connector_file_is_read_as_before(tmp_path: Path) -> None:
    from wfpy import connectors

    user, ws = _tables(
        tmp_path,
        '[connectors.opencode]\ncommand = "opencode acp"\n'
        '[models.vega]\nmodel = "segmind/Segmind-Vega"\n',
        '[hosts.default]\ndevice = "cpu"\n',
    )
    found = connectors.load_connectors(user=user, workspace=ws)
    assert set(found) >= {"opencode"}
    assert "vega" not in found and "default" not in found


# ── Review: what a firing sends, and what it leaves ─────────────────────


def test_an_input_with_no_token_fills_the_empty_string(tmp_path: Path) -> None:
    @agent(
        prompt="{in.Subject}, watercolor",
        transport="local",
        model="fake",
        fireable_without_input=1,
    )
    class Illustrate:
        class Ports:
            Subject = Port[str](direction="in")
            Image = Port[File](direction="out", ext=".png")

    @workflow(outputs={"Image": File})
    def flow() -> None:
        i = Illustrate()
        connect(i.Image, "Image")

    out = _run(flow, tmp_path, _project(tmp_path))
    assert _png_facts(out["Image"][0])["prompt"] == ", watercolor"


def test_a_generation_that_ends_after_its_limit_is_a_timeout_and_leaves_no_file(
    tmp_path: Path,
) -> None:
    # The decode after the last step, which a cancel does not end, runs past
    # the limit and within the grace: the call ends well, and late.
    source = _project(
        tmp_path,
        '[hosts.default]\ncancel_grace_s = 20\n[models.late]\nengine = "fake"\ndecode_ms = 1500\n',
    )
    with pytest.raises(ModelHostTimeout, match="ended after the limit, and its files are removed"):
        _run(_flow(_illustrator(model="late", timeout_ms=300)), tmp_path, source)
    assert not list((tmp_path / "out").rglob("*.png"))


def test_a_reply_naming_a_file_that_does_not_exist_fails(tmp_path: Path) -> None:
    reply = json.dumps({"outputs": {"Image": str(tmp_path / "gone.png")}})
    with pytest.raises(ValueError, match="no file for output 'Image'"):
        gen.parse_reply(reply, {"Image": None})


def test_a_generation_agent_reads_no_tool_registry(tmp_path: Path, caplog: Any) -> None:
    broken = tmp_path / "agent-tools.json"
    broken.write_text("{ not json")
    with caplog.at_level("WARNING"):
        _run(_flow(_illustrator()), tmp_path, _project(tmp_path), agent_tool_registry=str(broken))
    assert "agent tool registry" not in caplog.text


def test_the_fake_engine_writes_png_gif_and_wav_only(tmp_path: Path) -> None:
    @agent(prompt="{in.Subject}", transport="local", model="fake")
    class Photo:
        class Ports:
            Subject = Port[str](direction="in")
            Image = Port[File](direction="out", ext=".jpg")

    with pytest.raises(connectors_files.Refusal) as err:
        _run(_flow(Photo), tmp_path, _project(tmp_path))
    assert str(err.value).splitlines()[1:] == [
        "  Agent 'i' writes a .jpg file, and its model 'fake' writes .png only.",
        "    Give its output Image the extension .png, or choose another model for 'i'.",
    ]


def test_the_fake_engine_takes_a_real_models_call_and_bounds_what_it_writes(
    tmp_path: Path,
) -> None:
    """A size and a frame count a real model is called at (Wan 2.1 1.3B's
    832x480 with 81 frames, an image at 4096x4096) run on the fake engine:
    the frames asked are written, each smaller where the file would hold
    more than 2048 by 2048 pixels, and the reply says what was asked, as
    the real engine's does. A size within the bound is written as asked."""

    @agent(prompt="{in.Subject}", transport="local", model="fake",
           options={"frames": 81, "size": "832x480"})  # fmt: skip
    class Clip:
        class Ports:
            Subject = Port[str](direction="in")
            Video = Port[File](direction="out", ext=".gif")

    Subjects = _subjects("waves")

    @workflow(outputs={"Video": File, "Image": File, "Small": File})
    def flow() -> None:
        s = Subjects()
        c, i, j = Clip(), _illustrator(options={"size": "4096x4096"})(), _illustrator()()
        for node in (c, i, j):
            connect(s.Out, node.Subject)
        connect(c.Video, "Video")
        connect(i.Image, "Image")
        connect(j.Image, "Small")

    out = _run(flow, tmp_path, _project(tmp_path))
    assert _gif_frames(out["Video"][0]) == 81
    width, height = struct.unpack("<HH", Path(out["Video"][0]).read_bytes()[6:10])
    assert width * height * 81 <= 2048 * 2048 and (width, height) == (299, 172)
    assert _png_facts(out["Image"][0])["size"] == (2048, 2048)
    assert _png_facts(out["Small"][0])["size"] == (64, 64)
    record = json.loads((tmp_path / "out" / "r" / "run.wf-run.json").read_text())
    assert "Error" not in json.dumps(record.get("error"))


@pytest.mark.parametrize(
    ("options", "says"),
    [
        ({"frames": 1025, "size": "16x16"},
         "the fake engine writes at most 1,024 frames to a file, each frame asked, and output "
         "port 'Video' asks for 1,025"),
        ({"frames": 1024, "size": "8192x8192"}, None),
    ],
    ids=["frames", "the-most"],
)  # fmt: skip
def test_the_fake_engine_bounds_what_it_writes_in_every_dimension(
    tmp_path: Path, options: dict[str, Any], says: str | None
) -> None:
    """A frame count past 1,024 is refused before the steps, in words, so
    that every frame asked is written; the most it takes is written within
    2048 by 2048 pixels in all."""

    @agent(prompt="{in.Subject}", transport="local", model="fake", options=options)
    class Clip:
        class Ports:
            Subject = Port[str](direction="in")
            Video = Port[File](direction="out", ext=".gif")

    Subjects = _subjects("waves")

    @workflow(outputs={"Video": File})
    def flow() -> None:
        s, c = Subjects(), Clip()
        connect(s.Out, c.Subject)
        connect(c.Video, "Video")

    if says is not None:
        with pytest.raises(ModelHostError) as err:
            _run(flow, tmp_path, _project(tmp_path))
        assert err.value.code == "bad-options" and says in str(err.value)
        return
    out = _run(flow, tmp_path, _project(tmp_path))
    width, height = struct.unpack("<HH", Path(out["Video"][0]).read_bytes()[6:10])
    assert width * height * 1024 <= 2048 * 2048 and _gif_frames(out["Video"][0]) == 1024


# ── Review: the tables ──────────────────────────────────────────────────


def test_a_relative_host_python_is_the_projects_and_refused_in_the_users_file(
    tmp_path: Path,
) -> None:
    from wfpy import connectors

    root = tmp_path / "project"
    (root / ".wfpy").mkdir(parents=True)
    ws_file = root / ".wfpy" / "connectors.toml"
    ws_file.write_text(
        '[hosts.gpu]\npython = ".venv/bin/python"\n[hosts.cpu]\npython = "python3"\n'
    )
    user_file = tmp_path / "user.toml"
    user_file.write_text("")
    hosts = connectors.load_hosts(user=user_file, workspace=ws_file)
    assert hosts["gpu"].python == str(root / ".venv/bin/python")
    assert hosts["cpu"].python == "python3"

    user_file.write_text('[hosts.gpu]\npython = "venv/bin/python"\n')
    ws_file.write_text("")
    with pytest.raises(ValueError, match="user.toml: \\[hosts.gpu\\]: python 'venv/bin/python'"):
        connectors.load_hosts(user=user_file, workspace=ws_file)


def test_a_host_interpreter_that_cannot_start_names_the_agent_and_the_table(
    tmp_path: Path,
) -> None:
    source = _project(tmp_path, '[hosts.default]\npython = "/nonexistent/bin/python"\n')
    with pytest.raises(ModelHostStartError) as err:
        _run(_flow(_illustrator()), tmp_path, source)
    message = str(err.value)
    assert "This was the engine 'fake' with the model 'fake:test', on the host 'default'" in message
    assert "cannot start '/nonexistent/bin/python'" in message
    assert ".wfpy/connectors.toml: [hosts.default] python" in message


# ── Review: the host's protocol ─────────────────────────────────────────


def test_the_host_answers_a_malformed_request_and_lives_on() -> None:
    out = io.StringIO()
    host = host_program.Host(out)
    host.serve(
        io.BytesIO(
            b'{"id": 1, "op": "hello", "protocol": 1, "maxConcurrent": "two"}\n'
            b'{"id": 2, "op": "cancel", "target": [1]}\n'
            b'{"id": [3], "op": "hello", "protocol": 1}\n' + b"[" * 100_000 + b"\n"
            # Nested past the decoder's depth: it raises RecursionError.
            b"not json\n"
            b'{"id": 4, "op": "hello", "protocol": 1}\n'
            # The end of stdin cut this one: it is not run.
            b'{"id": 5, "op": "hello", "protocol": 1}'
        )
    )
    replies = [json.loads(line) for line in out.getvalue().splitlines()]
    assert [(r["id"], r["ok"]) for r in replies] == [
        (1, False),
        (2, False),
        (None, False),
        (None, False),
        (None, False),
        (4, True),
    ]
    assert {r["error"]["code"] for r in replies if not r["ok"]} == {"bad-request"}
    assert "a request that is not JSON" in replies[4]["error"]["message"]


class _Lines:
    """What a host writes, line by line, for a test that reads it while the
    host's threads write."""

    def __init__(self) -> None:
        self._guard = threading.Condition()
        self._text = ""

    def write(self, text: str) -> None:
        with self._guard:
            self._text += text
            self._guard.notify_all()

    def flush(self) -> None:
        pass

    def messages(self) -> list[dict[str, Any]]:
        with self._guard:
            return [json.loads(line) for line in self._text.splitlines()]

    def wait_for(self, ready: Callable[[list[dict[str, Any]]], bool], timeout: float) -> bool:
        deadline = time.monotonic() + timeout
        with self._guard:
            while not ready([json.loads(line) for line in self._text.splitlines()]):
                left = deadline - time.monotonic()
                if left <= 0:
                    return False
                self._guard.wait(left)
            return True


def test_a_second_generation_with_the_id_of_one_in_flight_is_refused(tmp_path: Path) -> None:
    out = _Lines()
    host = host_program.Host(out)  # type: ignore[arg-type]
    host.handle(b'{"id": 1, "op": "hello", "protocol": 1}')
    host.run("load", 2, _load_request("k", step_ms=-1))
    host.handle(json.dumps({"id": 7, **_generate_request(tmp_path, "k", "first")}).encode())
    assert out.wait_for(lambda ms: any(m.get("event") == "started" for m in ms), 30)
    try:
        second = _generate_request(tmp_path, "k", "second")
        # Refused at once; taken, it would wait for the model the first holds.
        assert _bounded(lambda: host.run("generate", 7, second), 10) == [None]
        [refused] = [m for m in out.messages() if m["id"] == 7 and "ok" in m]
        assert refused["error"] == {
            "code": "bad-request",
            "message": "a generation with id 7 is in flight",
        }
    finally:
        host.cancel(7)
    # The first one goes on, and is the one the cancel ends.
    assert out.wait_for(lambda ms: [m for m in ms if m["id"] == 7 and "ok" in m][1:], 30)
    assert [m for m in out.messages() if m["id"] == 7 and "ok" in m][1]["error"]["code"] == (
        "cancelled"
    )


def test_the_host_writes_no_line_wfpy_would_not_read() -> None:
    out = io.StringIO()
    host = host_program.Host(out)
    host.fail(1, "failed", "E" * 3_000_000)
    host.reply(2, outputs=["x" * 3_000_000])
    host.send({"id": 3, "event": "step", "pad": "x" * 3_000_000})
    lines = out.getvalue().splitlines()
    assert len(lines) == 2
    assert all(len(line) <= host_program.MAX_LINE_BYTES for line in lines)
    assert host_program.MAX_LINE_BYTES * 4 <= client.STDOUT_LINE_BYTES
    failed, replaced = (json.loads(line) for line in lines)
    assert lines[0].startswith('{"id": 1, "ok": false')
    assert " [cut] " in failed["error"]["message"]
    size = len(json.dumps({"id": 2, "ok": True, "outputs": ["x" * 3_000_000]}))
    assert replaced == {
        "id": 2,
        "ok": False,
        "error": {
            "code": "failed",
            "message": f"the host's reply was {size:,} bytes, more than the "
            f"{host_program.MAX_LINE_BYTES:,} a line of the protocol may have",
        },
    }


def _read_through_a_pipe(
    host: ModelHost, data: bytes, on_line: Callable[[bytes, bool], None], limit: int
) -> None:
    """What ``host``'s reader makes of ``data``, written to a pipe at once."""
    read_end, write_end = os.pipe()

    def write() -> None:
        with os.fdopen(write_end, "wb") as stream:
            stream.write(data)

    writer = threading.Thread(target=write, daemon=True)
    writer.start()
    with os.fdopen(read_end, "rb") as stream:
        host._read(stream, on_line, limit, False)
    writer.join(30)


@pytest.mark.skipif(os.name != "posix", reason="the reader polls on POSIX")
def test_a_reply_past_the_line_limit_fails_its_request_and_names_the_limit() -> None:
    host = ModelHost(HostSpec(name="wide-reply", python=sys.executable))
    rid = host.register()
    wide = {"id": rid, "ok": False, "error": {"code": "failed", "message": "E" * (2 << 20)}}
    _read_through_a_pipe(
        host, json.dumps(wide).encode() + b"\n", host._on_stdout, client.STDOUT_LINE_BYTES
    )
    assert host.wait_until(rid, lambda p: p.done, 0).done
    with pytest.raises(ModelHostError) as err:
        host.result(rid)
    assert "more than 1,048,576 bytes, the protocol's limit" in str(err.value)
    assert str(err.value).endswith("EEEE")  # what the line starts with, and no more
    assert len(str(err.value)) < 1000


@pytest.mark.skipif(os.name != "posix", reason="the reader polls on POSIX")
def test_every_stderr_line_kept_is_cut_however_it_was_read() -> None:
    host = ModelHost(HostSpec(name="wide-stderr", python=sys.executable))
    # Lines that fit in one read of the pipe, and one that does not.
    data = b"".join(b"W" * 60_000 + b"\n" for _ in range(60)) + b"Z" * 3_000_000 + b"\nend\n"
    _read_through_a_pipe(host, data, host._on_stderr, client.STDERR_LINE_BYTES)
    tail = list(host._stderr_tail)
    assert len(tail) == client.STDERR_TAIL and tail[-1] == "end"
    assert max(len(line) for line in tail) <= client.STDERR_LINE_BYTES + len(client._CUT)
    assert tail[-2] == "Z" * 500 + " [cut] " + "Z" * 500


def test_the_host_keeps_a_bounded_number_of_early_cancels() -> None:
    host = host_program.Host(io.StringIO())
    for target in range(1000, 1300):
        host.cancel(target)
    assert len(host._early_cancels) == host_program._EARLY_CANCELS
    assert 1299 in host._early_cancels and 1000 not in host._early_cancels


def _load_request(key: str, **settings: Any) -> dict[str, Any]:
    engine = fake_engine.said()
    return {"op": "load", "key": key, "engine": engine, "model": key, "table": settings}


def _generate_request(tmp_path: Path, key: str, name: str, steps: int = 4) -> dict[str, Any]:
    return {
        "op": "generate",
        "key": key,
        "label": name,
        "prompt": "p",
        "options": {"steps": steps},
        "outputs": [
            {"port": "Image", "ext": ".png", "seed": 1, "path": str(tmp_path / f"{name}.png")}
        ],
    }


def _bounded(target: Callable[[], Any], seconds: float) -> list[Any]:
    """Run ``target`` on a thread: what it returned or raised, or an empty
    list if it was still running after ``seconds``. A copy: a target that
    ends later, freed by what the test does next, must not fill it."""
    result: list[Any] = []

    def run_it() -> None:
        try:
            result.append(target())
        except BaseException as exc:  # noqa: BLE001 - the caller reads it
            result.append(exc)

    thread = threading.Thread(target=run_it, daemon=True)
    thread.start()
    thread.join(seconds)
    return list(result)


@contextlib.contextmanager
def _host(name: str, **spec: Any) -> Iterator[ModelHost]:
    """A host of the registry for one test, ended at its end."""
    REGISTRY.run_started()
    try:
        host, _ = REGISTRY.host_for(HostSpec(name=name, python=sys.executable, **spec))
        yield host
    finally:
        REGISTRY.run_finished()


@pytest.mark.parametrize("slots", [1, 2])
def test_a_device_runs_as_many_generations_at_once_as_its_slots(tmp_path: Path, slots: int) -> None:
    with _host(f"slots-{slots}", max_concurrent=slots) as host:
        for key in ("k1", "k2"):
            host.request(_load_request(key, step_ms=-1), timeout=30)
        first = host.submit(_generate_request(tmp_path, "k1", "first"))
        assert host.wait_started(first, 30)
        events: list[dict[str, Any]] = []
        second = host.submit(_generate_request(tmp_path, "k2", "second"), events.append)
        if slots == 1:
            assert host.wait_for_event("waiting", 1, timeout=30)
            assert events[0]["for"] == "device" and not host.wait_started(second, 0)
        else:
            assert host.wait_started(second, 30)
            assert host.event_counts["waiting"] == 0
        for rid in (first, second):
            host.cancel(rid)
            with pytest.raises(ModelHostError, match="cancelled"):
                host.wait(rid, 30)


def test_the_wait_for_a_model_is_bounded_by_wait_timeout_s(tmp_path: Path) -> None:
    with _host("wait-bound", wait_timeout_s=0.5, cancel_grace_s=5.0) as host:
        load = _load_request("k", step_ms=-1)
        host.request(load, timeout=30)
        first = host.submit(_generate_request(tmp_path, "k", "first"))
        assert host.wait_started(first, 30)
        second = _bounded(
            lambda: generate(host, load, _generate_request(tmp_path, "k", "second"), timeout_s=60),
            30,
        )
        assert second, "the wait for the model was not bounded"
        assert isinstance(second[0], ModelHostTimeout)
        # A host built in code: no file, and not wfpy's default.
        assert (
            "waited longer than wait_timeout_s = 0.5 s of host 'wait-bound', for the model "
            "and the device"
        ) in str(second[0])
        assert host.alive()  # the waiting call was cancelled, the host lives
        host.cancel(first)
        with pytest.raises(ModelHostError, match="cancelled"):
            host.wait(first, 30)
        # The host ended the call that waited: the next one finds the model free.
        events: list[dict[str, Any]] = []
        third = host.submit(_generate_request(tmp_path, "k", "third"), events.append)
        assert host.wait_started(third, 30)
        assert [e["event"] for e in events] == ["started"]
        host.cancel(third)
        with pytest.raises(ModelHostError, match="cancelled"):
            host.wait(third, 30)


def test_timeout_ms_counts_from_the_start_and_not_the_wait(tmp_path: Path) -> None:
    with _host("from-started") as host:
        load = _load_request("k", step_ms=100)
        host.request(load, timeout=30)
        first = host.submit(_generate_request(tmp_path, "k", "first", steps=25))
        assert host.wait_started(first, 30)
        # Waits about 2.4 s for the model, longer than its own limit, then
        # generates in 0.2 s.
        _, reply = generate(
            host, load, _generate_request(tmp_path, "k", "second", steps=2), timeout_s=1.0
        )
        assert reply["waitMs"] >= 1000
        host.wait(first, 30)


def test_a_cancel_read_before_its_generation_cancels_it(tmp_path: Path) -> None:
    with _host("early-cancel") as host:
        host.request(_load_request("k", step_ms=-1), timeout=30)
        # The cancel takes the next id, and the generation the one after.
        target = host._next_id + 2
        host.cancel(target)
        rid = host.submit(_generate_request(tmp_path, "k", "late"))
        assert rid == target
        try:
            with pytest.raises(ModelHostError, match="cancelled"):
                host.wait(rid, 30)
        finally:
            host.cancel(rid)


def test_a_load_has_a_limit_of_its_own_and_its_models_process_is_killed_past_it(
    tmp_path: Path,
) -> None:
    """A load in the library offers no point at which to stop: past its
    limit, the host kills the model's process, answers within the grace,
    and is kept; the run's end then closes it."""
    source = _project(
        tmp_path,
        '[hosts.default]\nload_timeout_s = 0.5\n[models.heavy]\nengine = "fake"\nload_ms = 30000\n',
    )
    count = len(_STARTED)
    with pytest.raises(
        ModelHostTimeout,
        match="loading took longer than load_timeout_s = 0.5 s",
    ) as err:
        _run(_flow(_illustrator(model="heavy", timeout_ms=60_000)), tmp_path, source)
    assert "; the model's process was stopped, and the host kept. This was the " in str(err.value)
    (host,) = _started_since(count)
    assert host._proc.returncode == 0


def test_a_load_is_not_counted_against_timeout_ms(tmp_path: Path) -> None:
    source = _project(tmp_path, '[models.heavy]\nengine = "fake"\nload_ms = 1500\n')
    out = _run(_flow(_illustrator(model="heavy", timeout_ms=500)), tmp_path, source)
    assert _png_facts(out["Image"][0])["model"] == "heavy"


@pytest.mark.skipif(os.name != "posix", reason="SIGSTOP")
def test_a_frozen_host_holds_a_firing_no_longer_than_its_limit(tmp_path: Path) -> None:
    source = _project(tmp_path, "[hosts.default]\ncancel_grace_s = 0.5\n")
    flow = _flow(_illustrator(timeout_ms=500))
    count = len(_STARTED)
    REGISTRY.run_started()
    try:
        _run(flow, tmp_path, source, "first")  # the host is up, the model loaded
        (host,) = _started_since(count)
        os.kill(host.pid, signal.SIGSTOP)
        started = time.monotonic()
        with pytest.raises(ModelHostTimeout, match="did not answer the load within timeout_ms"):
            _run(flow, tmp_path, source, "frozen")
        assert time.monotonic() - started < 10
        assert not host.alive()
    finally:
        REGISTRY.run_finished()


@pytest.mark.skipif(os.name != "posix", reason="a sh script")
def test_a_host_that_ends_at_once_says_its_last_lines(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Its end is seen before ``start`` goes on past the thread that sees it:
    the thread that reads its log is there already."""
    python = tmp_path / "python"
    python.write_text("#!/bin/sh\necho 'no such library' >&2\nexit 3\n")
    python.chmod(0o755)
    host = ModelHost(HostSpec(name="default", python=str(python)))
    start = threading.Thread.start

    def started(thread: threading.Thread) -> None:
        start(thread)
        if thread.name.endswith("-stdout"):
            until = time.monotonic() + 30
            while host._dead is None and time.monotonic() < until:
                time.sleep(0.005)

    monkeypatch.setattr(threading.Thread, "start", started)
    said = "exited with status 3; the end of its stderr:\nno such library"
    with pytest.raises(ModelHostStartError, match=said):
        host.start()


@pytest.mark.skipif(os.name != "posix", reason="a pipe that is polled")
def test_a_host_gone_between_two_looks_of_its_log_has_its_last_lines_read() -> None:
    """The log's reader looks, finds nothing, and then finds the host gone:
    what the host wrote between the two is read before the reader ends."""
    read, write = os.pipe()
    host = ModelHost(HostSpec(name="default", python=sys.executable))

    def exited() -> bool:
        os.write(write, b"no such library\n")
        os.close(write)
        return True

    host._exited = exited  # type: ignore[method-assign]
    with os.fdopen(read, "rb", buffering=0) as log:
        assert b"".join(host._chunks(log, True)) == b"no such library\n"


@pytest.mark.skipif(os.name != "posix", reason="SIGSTOP")
def test_a_write_to_a_host_that_reads_nothing_has_a_deadline() -> None:
    host = ModelHost(HostSpec(name="frozen-write", python=sys.executable, cancel_grace_s=1.0))
    _STARTED.append(host)
    host.start()
    os.kill(host.pid, signal.SIGSTOP)
    # More than a pipe holds: the write waits for a reader that never reads.
    load = {"op": "load", "pad": "x" * (1 << 20)}
    done = _bounded(lambda: generate(host, load, {}, timeout_s=1.0), 30)
    host.kill()
    assert done, "the write had no deadline"
    assert isinstance(done[0], ModelHostTimeout)
    # The settings that made the limit, and the figure rounded.
    assert str(done[0]) == (
        "model host 'frozen-write' did not read a request in 2.0 s (the time left of "
        "timeout_ms = 1000 and cancel_grace_s = 1 s of host 'frozen-write'); the host was "
        "stopped"
    )


@pytest.mark.skipif(os.name != "posix", reason="SIGSTOP")
def test_close_kills_a_host_whose_writer_is_stuck(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(client, "CLOSE_WAIT_S", 1.0)
    host = ModelHost(HostSpec(name="stuck-writer", python=sys.executable))
    _STARTED.append(host)
    host.start()
    os.kill(host.pid, signal.SIGSTOP)
    writer = threading.Thread(
        target=_bounded,
        args=(lambda: host.submit({"op": "hello", "pad": "x" * (1 << 20)}, timeout=120), 130),
        daemon=True,
    )
    writer.start()
    deadline = time.monotonic() + 30
    while not host._write_lock.locked() and time.monotonic() < deadline:
        time.sleep(0.01)
    closed = _bounded(lambda: host.close(wait_s=1.0), 30)
    host.kill()
    assert closed, "close() waited for the stuck writer"
    writer.join(30)
    assert not writer.is_alive()


@pytest.mark.parametrize(
    "end",
    [
        "close",
        "kill",
        pytest.param("death", marks=pytest.mark.skipif(os.name != "posix", reason="SIGKILL")),
    ],
)
def test_a_host_that_ended_closed_its_pipes_while_still_held(end: str) -> None:
    """A traceback or a log record can hold a host after it ended: its pipes
    are closed when it ends, not when the object is freed."""
    host = ModelHost(HostSpec(name=f"pipes-{end}", python=sys.executable))
    _STARTED.append(host)
    host.start()
    if end == "close":
        host.close()
    elif end == "kill":
        host.kill()
    else:
        os.kill(host.pid, signal.SIGKILL)
    for reader in host._readers:
        reader.join(30)
    proc = host._proc
    assert proc is not None and proc.stdin is not None
    assert proc.stdout is not None and proc.stderr is not None
    assert (proc.stdin.closed, proc.stdout.closed, proc.stderr.closed) == (True, True, True)


@pytest.mark.skipif(os.name != "posix", reason="sessions")
def test_a_host_has_a_session_of_its_own() -> None:
    with _host("session") as host:
        assert host.pid is not None and os.getsid(host.pid) == host.pid


@pytest.mark.skipif(
    not Path("/proc/self/environ").exists(),
    reason="reads the host's environment from Linux's /proc/<pid>/environ",
)
def test_a_host_sends_no_hugging_face_token_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HF_HUB_DISABLE_IMPLICIT_TOKEN", raising=False)
    monkeypatch.delenv("HF_HUB_DISABLE_TELEMETRY", raising=False)
    with _host("hf-env", env=(("HF_HUB_DISABLE_TELEMETRY", "0"),)) as host:
        raw = Path(f"/proc/{host.pid}/environ").read_bytes().decode("utf-8", "replace")
    env = dict(item.split("=", 1) for item in raw.split("\0") if "=" in item)
    assert env["HF_HUB_DISABLE_IMPLICIT_TOKEN"] == "1"
    assert env["HF_HUB_DISABLE_TELEMETRY"] == "0"  # the table's env wins


# ── Review: a host's stderr and the processes it starts ─────────────────


def _wrapper(tmp_path: Path, before: str) -> str:
    """An interpreter for a host's table: runs ``before``, then the host."""
    path = tmp_path / "python-wrapper"
    path.write_text(
        f"#!{sys.executable}\n"
        "import os, subprocess, sys\n"
        f"{before}\n"
        "os.execv(sys.executable, [sys.executable] + sys.argv[1:])\n"
    )
    path.chmod(0o755)
    return str(path)


@pytest.mark.skipif(os.name != "posix", reason="a script as an interpreter")
def test_a_flood_on_stderr_is_cut_in_the_message_of_a_death(tmp_path: Path) -> None:
    python = _wrapper(tmp_path, "sys.stderr.write('x' * 8_000_000); sys.stderr.flush()")
    source = _project(
        tmp_path,
        f'[hosts.default]\npython = "{python}"\n'
        '[models.fragile]\nengine = "fake"\ncrash_at_step = 1\n',
    )
    with pytest.raises(ModelHostDied) as err:
        _run(_flow(_illustrator(model="fragile", timeout_ms=30_000)), tmp_path, source)
    message = str(err.value)
    assert "crashing at step 1" in message and "[cut]" in message
    assert len(message) < 100_000


@pytest.mark.skipif(os.name != "posix", reason="process groups")
@pytest.mark.parametrize(
    "own_session",
    [
        # Killed with the group, which is signalled only before the reap.
        pytest.param(
            False,
            marks=pytest.mark.skipif(not _WAITID, reason="os.waitid with WNOWAIT"),
        ),
        True,
    ],
)
def test_a_helper_of_a_host_that_dies_does_not_hold_the_firing(
    tmp_path: Path, own_session: bool
) -> None:
    """A process the host started holds its pipes: in the host's group it is
    killed with the host; in a session of its own, the host's readers end
    anyway once the host has."""
    pid_file = tmp_path / "helper.pid"
    python = _wrapper(
        tmp_path,
        f"helper = subprocess.Popen(['sleep', '60'], start_new_session={own_session})\n"
        f"open({str(pid_file)!r}, 'w').write(str(helper.pid))",
    )
    source = _project(
        tmp_path,
        f'[hosts.default]\npython = "{python}"\n'
        '[models.fragile]\nengine = "fake"\ncrash_at_step = 1\n',
    )
    count = len(_STARTED)
    started = time.monotonic()
    try:
        with pytest.raises(ModelHostDied):
            _run(_flow(_illustrator(model="fragile", timeout_ms=30_000)), tmp_path, source)
        assert time.monotonic() - started < 15
        (host,) = _started_since(count)
        assert not any(reader.is_alive() for reader in host._readers)
        helper = int(pid_file.read_text())
        assert _wait_for_exit(helper, 0 if own_session else 10) is not own_session
    finally:
        if pid_file.exists():
            try:
                os.kill(int(pid_file.read_text()), signal.SIGKILL)
            except ProcessLookupError:
                pass


# ── Review: how a host ends ─────────────────────────────────────────────


def _child_env(tmp_path: Path) -> dict[str, str]:
    """The environment of a wfpy in a child process: this wfpy, and no
    connectors file of whoever runs the tests."""
    src = str(Path(wfpy.__file__).resolve().parent.parent)
    return {
        **os.environ,
        "PYTHONPATH": os.pathsep.join([src, os.environ.get("PYTHONPATH", "")]),
        "XDG_CONFIG_HOME": str(tmp_path / "config"),
    }


_STILL = """
from wfpy import File, Port, agent, connect, workflow

def flow_of(model, steps=4):
    @agent(
        prompt="a harbour", transport="local", model=model,
        options={"steps": steps}, timeout_ms=600_000,
    )
    class Still:
        class Ports:
            Image = Port[File](direction="out", ext=".png")

    @workflow(outputs={"Image": File})
    def flow():
        s = Still()
        connect(s.Image, "Image")

    return flow
"""


def _script(tmp_path: Path, body: str) -> Path:
    path = tmp_path / "script.py"
    path.write_text(_STILL + body)
    return path


@pytest.mark.skipif(
    not Path("/proc/self/fd").is_dir(), reason="counts its descriptors in Linux's /proc/self/fd"
)
def test_many_runs_leave_no_descriptor_thread_or_host_behind(tmp_path: Path) -> None:
    script = _script(
        tmp_path,
        """
import gc, json, os, sys, threading
from wfpy import run
from wfpy._model_host_client import ModelHost

flow = flow_of("fake")

def counts():
    gc.collect()
    hosts = sum(isinstance(o, ModelHost) for o in gc.get_objects())
    return [len(os.listdir("/proc/self/fd")), threading.active_count(), hosts]

def runs(prefix, n):
    for i in range(n):
        run(flow, out_dir=sys.argv[1], run_id=f"{prefix}{i}", source_path=sys.argv[2])

runs("warm", 2)  # imports, logging, what a first run sets up once
before = counts()
runs("r", 20)
print(json.dumps({"before": before, "after": counts()}))
""",
    )
    source = _project(tmp_path)
    done = subprocess.run(
        [sys.executable, str(script), str(tmp_path / "out"), source],
        capture_output=True,
        text=True,
        env=_child_env(tmp_path),
        timeout=300,
    )
    assert done.returncode == 0, done.stderr[-2000:]
    counts = json.loads(done.stdout.strip().splitlines()[-1])
    assert counts["after"] == counts["before"] and counts["after"][2] == 0, counts


@pytest.mark.skipif(os.name != "posix", reason="SIGINT to itself")
@pytest.mark.parametrize("nested", [False, True])
def test_an_interrupt_cancels_the_runs_generations_and_no_other_runs(
    tmp_path: Path, nested: bool
) -> None:
    script = _script(
        tmp_path,
        """
import json, os, signal, sys, threading, time
from pathlib import Path
from wfpy import run
from wfpy._model_host_client import REGISTRY

# A process started in the background inherits SIGINT ignored, and Python
# then leaves it so: the test needs Ctrl-C's own handler.
signal.signal(signal.SIGINT, signal.default_int_handler)
hosts = []
first_host = threading.Event()
REGISTRY.on_start.append(lambda host: (hosts.append(host), first_host.set()))
sent = {}
other = {}

# Both built here: building a workflow is not a thing two threads do at once.
quick, slow = flow_of("quick", 10), flow_of("slow", 10_000)
if sys.argv[3] == "nested":
    inner = slow

    @workflow(outputs={"Image": File})
    def slow():
        c = inner()
        connect(c.Image, "Image")

def other_run():
    # The other run starts once this one generates: run() builds its graph
    # through a module global (graph._current_graph), which two builds at
    # once would share.
    first_host.wait(60)
    hosts[0].wait_for_event("started", 1, timeout=60)
    try:
        out = run(quick, out_dir=sys.argv[1], run_id="other", source_path=sys.argv[2])
        other["files"] = len(out["Image"])
    except BaseException as exc:
        other["error"] = repr(exc)

def interrupt():
    first_host.wait(60)
    hosts[0].wait_for_event("started", 2, timeout=60)
    # Both generate: the other run's started last, and has written no file.
    written = list(Path(sys.argv[1], "other").rglob("*.png"))
    sent["other_in_flight"] = not other and not written
    sent["at"] = time.monotonic()
    os.kill(os.getpid(), signal.SIGINT)

threading.Thread(target=other_run).start()
threading.Thread(target=interrupt, daemon=True).start()
try:
    run(slow, out_dir=sys.argv[1], run_id="slow", source_path=sys.argv[2])
    result = {"interrupted": False}
except KeyboardInterrupt:
    result = {"interrupted": True, "after_s": time.monotonic() - sent["at"]}
while "files" not in other and "error" not in other:
    time.sleep(0.05)
result.update(other=other, hosts=len(hosts), other_in_flight=sent["other_in_flight"])
print(json.dumps(result))
""",
    )
    source = _project(
        tmp_path,
        "[hosts.default]\nmax_concurrent = 2\n"
        '[models.slow]\nengine = "fake"\nstep_ms = 100\nignore_cancel = true\n'
        '[models.quick]\nengine = "fake"\nstep_ms = 100\n',
    )
    done = subprocess.run(
        [sys.executable, str(script), str(tmp_path / "out"), source, "nested" if nested else ""],
        capture_output=True,
        text=True,
        env=_child_env(tmp_path),
        timeout=120,
    )
    assert done.returncode == 0, done.stderr[-2000:]
    result = json.loads(done.stdout.strip().splitlines()[-1])
    # The slow generation's 10,000 steps would take 1,000 s.
    assert result["interrupted"] and result["after_s"] < 10, result
    # The other run, generating at the signal, kept its host, and its
    # generation ended well.
    assert result["other_in_flight"], result
    assert result["other"] == {"files": 1} and result["hosts"] == 1, result


_IN_A_BODY = """
import json, os, signal, subprocess, sys, threading, time
from pathlib import Path
from wfpy import action, guard, if_, loop, run, task
from wfpy._model_host_client import REGISTRY, ModelHost

signal.signal(signal.SIGINT, signal.default_int_handler)
out_dir, source, body = sys.argv[1], sys.argv[2], sys.argv[3]
times, steps, with_other = int(sys.argv[4]), int(sys.argv[5]), sys.argv[6] == "other"
hosts = []
REGISTRY.on_start.append(hosts.append)
# A run in progress the whole time: the host ends only if it is killed.
REGISTRY.run_started()
other, sent, result = {}, {}, {}

@agent(
    prompt="{in.Subject}", transport="local", model="slow",
    options={"steps": steps}, timeout_ms=600_000,
)
class Slow:
    class Ports:
        Subject = Port[str](direction="in")
        Image = Port[File](direction="out", ext=".png")

@task
class Text:
    class Ports:
        In = Port[int](direction="in")
        Out = Port[str](direction="out")

    @action(consumes={"In": 1}, produces={"Out": 1})
    def go(self, x: int) -> str:
        return f"a harbour, {x}"

@task
class One:
    _sent: bool = False

    class Ports:
        Out = Port[int](direction="out")

    @action(consumes={}, produces={"Out": 1})
    @guard(lambda self: not self._sent)
    def go(self) -> int:
        self._sent = True
        return 1

# A generation in a control body fires on the scheduler's thread, which
# the Ctrl-C reaches in the generation's own wait.
@workflow(outputs={"Image": File})
def slow():
    if body == "loop":
        lp = loop([1])
        with lp:
            t, s = Text(), Slow()
            connect(lp.item, t.In)
            connect(t.Out, s.Subject)
            connect(s.Image, "Image")
    else:
        one = One()
        cond = if_(True)
        with cond.then:
            t, s = Text(), Slow()
            connect(one.Out, t.In)
            connect(t.Out, s.Subject)
            connect(s.Image, "Image")

quick, again = flow_of("quick", 10), flow_of("slow", 2)
cancelled = threading.Event()
cancel = ModelHost.cancel

def cancel_and_tell(self, *args, **kwargs):
    cancel(self, *args, **kwargs)
    cancelled.set()

ModelHost.cancel = cancel_and_tell

def other_run():
    # Once the slow run generates: one build at a time (graph._current_graph).
    while not hosts:
        time.sleep(0.01)
    hosts[0].wait_for_event("started", 1, timeout=60)
    try:
        out = run(quick, out_dir=out_dir, run_id="other", source_path=source)
        other["files"] = len(out["Image"])
    except BaseException as exc:
        other["error"] = repr(exc)

def interrupt():
    while not hosts:
        time.sleep(0.01)
    hosts[0].wait_for_event("started", 2 if with_other else 1, timeout=60)
    if steps == 1:
        # Its one step is over, and the only one on the host: the generation
        # is in its decode, which a cancel does not stop.
        hosts[0].wait_for_event("step", 1, timeout=60)
    sent["other_in_flight"] = not other and not list(Path(out_dir, "other").rglob("*.png"))
    sent["at"] = time.monotonic()
    os.kill(os.getpid(), signal.SIGINT)
    if times == 2:
        # At once once the cancel is written: on a free-threaded Python, just
        # before the main thread sleeps in the grace's wait, which must wake.
        cancelled.wait(60)
        sent["second"] = True
        os.kill(os.getpid(), signal.SIGINT)

if with_other:
    threading.Thread(target=other_run).start()
threading.Thread(target=interrupt, daemon=True).start()
try:
    run(slow, out_dir=out_dir, run_id="slow", source_path=source)
    result["interrupted"] = False
except KeyboardInterrupt:
    result.update(
        interrupted=True, after_s=time.monotonic() - sent["at"], second=sent.get("second", False)
    )
result["left"] = sorted(p.name for p in Path(out_dir, "slow").rglob("*.png"))
if times == 1:
    # The model is free again: the cancelled generation let it go.
    try:
        out = run(again, out_dir=out_dir, run_id="again", source_path=source)
        result["again"] = len(out["Image"])
    except Exception as exc:
        result["again"] = repr(exc)
if with_other:
    while not other:
        time.sleep(0.05)
    result.update(other=other, other_in_flight=sent["other_in_flight"])
if times == 2:
    # A program's stop at once signals no process: the host kills its
    # model's process, which ignores the cancel, at half the grace, and
    # lives on.
    result["status_at_return"] = hosts[0]._proc.poll()

    def workers():
        found = subprocess.run(
            ["pgrep", "-P", str(hosts[0].pid), "-f", "_model_host.py --worker"],
            capture_output=True,
            text=True,
        )
        return found.stdout.split()

    deadline = time.monotonic() + 30
    while workers() and time.monotonic() < deadline:
        time.sleep(0.05)
    result["workers"] = workers()
result.update(hosts=len(hosts), status=hosts[0]._proc.poll())
REGISTRY.run_finished()
print(json.dumps(result))
"""


#: The slow model of each case, and its steps: steps a cancel ends; a step
#: of 60 s that ignores it, as a GPU step does; one step, then a decode of
#: 1.5 s, which a cancel does not stop.
_SLOW_MODEL = {
    "steps": ("step_ms = 100", 10_000),
    "stubborn": ("step_ms = 60000\nignore_cancel = true", 10_000),
    "decode": ("decode_ms = 1500", 1),
}


@pytest.mark.skipif(os.name != "posix", reason="SIGINT to itself")
@pytest.mark.parametrize(
    ("body", "times", "model"),
    [("loop", 1, "steps"), ("if", 1, "steps"), ("loop", 2, "stubborn"), ("loop", 1, "decode")],
)
def test_an_interrupt_in_a_generation_of_a_control_body_cancels_it(
    tmp_path: Path, body: str, times: int, model: str
) -> None:
    """Once: the generation is cancelled, its model let go, and another run
    keeps its host and its generation; one that ends anyway, in a decode a
    cancel does not stop, leaves no file. Twice: the second interrupt, in the
    cancel's grace, ends the run at once; the host, which a program's run
    signals no process of, kills the model's process, which ignores the
    cancel, at half the grace (3 s here), and lives on."""
    script = _script(tmp_path, _IN_A_BODY)
    slow, steps = _SLOW_MODEL[model]
    with_other = times == 1 and model == "steps"
    grace = 3 if times == 2 else 30
    source = _project(
        tmp_path,
        "[hosts.default]\nmax_concurrent = 2\nwait_timeout_s = 5\n"
        f"cancel_grace_s = {grace}\n"
        f'[models.slow]\nengine = "fake"\n{slow}\n'
        '[models.quick]\nengine = "fake"\nstep_ms = 100\n',
    )
    done = subprocess.run(
        [
            sys.executable,
            str(script),
            str(tmp_path / "out"),
            source,
            body,
            str(times),
            str(steps),
            "other" if with_other else "alone",
        ],
        capture_output=True,
        text=True,
        env=_child_env(tmp_path),
        timeout=120,
    )
    assert done.returncode == 0, done.stderr[-3000:]
    # A firing the second interrupt left running can log its end after it.
    result = json.loads([line for line in done.stdout.splitlines() if line.startswith("{")][-1])
    # 10,000 steps would take 1,000 s, and the grace is 30 s; with two
    # interrupts, the run returned before the grace ended (the host lived).
    assert result["interrupted"] and result["after_s"] < 10, result
    if times == 2:
        # Sent once the cancel was written: the second interrupt ended it.
        assert result["second"], result
    assert result["left"] == [] and result["hosts"] == 1, result
    if with_other:
        assert result["other_in_flight"] and result["other"] == {"files": 1}, result
    if times == 1:
        assert result["again"] == 1 and result["status"] is None, result
    else:
        assert result["status_at_return"] is None, result
        assert result["workers"] == [] and result["status"] is None, result


@pytest.mark.skipif(os.name != "posix", reason="SIGINT to itself")
def test_an_interrupt_while_a_host_starts_ends_the_start_at_once(tmp_path: Path) -> None:
    script = _script(
        tmp_path,
        """
import json, os, signal, sys, threading, time
from wfpy import run
from wfpy._model_host_client import REGISTRY, ModelHost

signal.signal(signal.SIGINT, signal.default_int_handler)
hosts, sent = [], {}
REGISTRY.on_start.append(hosts.append)
hello = threading.Event()
send = ModelHost.send

def send_and_tell(self, rid, message, **kwargs):
    send(self, rid, message, **kwargs)
    if message.get("op") == "hello":
        hello.set()

ModelHost.send = send_and_tell

def interrupt():
    hello.wait(60)  # written; its interpreter sleeps 30 s before the host reads it
    sent["at"] = time.monotonic()
    os.kill(os.getpid(), signal.SIGINT)

flow = flow_of("fake")
threading.Thread(target=interrupt, daemon=True).start()
try:
    run(flow, out_dir=sys.argv[1], run_id="r", source_path=sys.argv[2])
    result = {"interrupted": False}
except KeyboardInterrupt:
    result = {"interrupted": True, "after_s": time.monotonic() - sent["at"]}
result["status"] = hosts[0]._proc.poll()
print(json.dumps(result))
""",
    )
    python = _wrapper(tmp_path, "import time; time.sleep(30)")
    source = _project(tmp_path, f'[hosts.default]\npython = "{python}"\n')
    done = subprocess.run(
        [sys.executable, str(script), str(tmp_path / "out"), source],
        capture_output=True,
        text=True,
        env=_child_env(tmp_path),
        timeout=120,
    )
    assert done.returncode == 0, done.stderr[-3000:]
    result = json.loads(done.stdout.strip().splitlines()[-1])
    assert result["interrupted"] and result["after_s"] < 10, result
    assert result["status"] == -signal.SIGKILL, result


def test_a_run_that_starts_while_the_host_closes_gets_a_new_host_once_it_ended(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Releasing its model takes the host 2 s once its stdin ends.
    source = _project(tmp_path, '[models.heavy]\nengine = "fake"\nrelease_ms = 2000\n')
    first, second = _flow(_illustrator(model="heavy")), _flow(_illustrator(model="heavy"))
    closing = threading.Event()
    close = ModelHost.close

    def signalled_close(self: ModelHost, *args: Any, **kwargs: Any) -> None:
        closing.set()
        close(self, *args, **kwargs)

    monkeypatch.setattr(ModelHost, "close", signalled_close)
    count = len(_STARTED)
    earlier_running: list[list[bool]] = []

    def at_start(host: ModelHost) -> None:
        earlier_running.append([h.running() for h in _STARTED[count:] if h is not host])

    REGISTRY.on_start.append(at_start)
    try:
        firsts = _bounded_thread(lambda: _run(first, tmp_path, source, "first"))
        assert closing.wait(60), "the first run did not close its host"
        out = _run(second, tmp_path, source, "second")
        assert len(out["Image"]) == 1
        firsts.join(60)
    finally:
        REGISTRY.on_start.remove(at_start)
    assert len(_started_since(count)) == 2
    # The second host started once the first had ended: never two at once.
    assert earlier_running == [[], [False]]


def _bounded_thread(target: Callable[[], Any]) -> threading.Thread:
    thread = threading.Thread(target=target, daemon=True)
    thread.start()
    return thread


@pytest.mark.skipif(os.name != "posix", reason="SIGSTOP")
def test_a_request_to_a_host_whose_stdin_is_closed_fails_at_once() -> None:
    host = ModelHost(HostSpec(name="closed-stdin", python=sys.executable))
    _STARTED.append(host)
    host.start()
    try:
        os.kill(host.pid, signal.SIGSTOP)  # it does not read the end of stdin
        assert host._proc is not None and host._proc.stdin is not None
        host._proc.stdin.close()
        with pytest.raises(ModelHostDied, match="reads no more requests"):
            host.submit({"op": "hello", "protocol": 1}, timeout=30)
        assert host._pending == {}
    finally:
        host.kill()


@pytest.mark.skipif(not _WAITID, reason="os.waitid with WNOWAIT")
@pytest.mark.parametrize("end", ["close", "kill", "death"])
def test_no_signal_reaches_the_group_of_a_reaped_host(
    end: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A reaped process id can be another process's: every signal to the
    host's group is sent while the host is not reaped yet."""
    host = ModelHost(HostSpec(name=f"reaped-{end}", python=sys.executable))
    _STARTED.append(host)
    host.start()
    sent: list[tuple[str, int | None]] = []
    kill, killpg = os.kill, os.killpg

    def recorded(send: Callable[[int, int], None]) -> Callable[[int, int], None]:
        def send_and_record(pid: int, sig: int) -> None:
            if pid == host.pid and host._proc is not None:
                sent.append((send.__name__, host._proc.returncode))
            send(pid, sig)

        return send_and_record

    monkeypatch.setattr(os, "kill", recorded(kill))
    monkeypatch.setattr(os, "killpg", recorded(killpg))
    if end == "close":
        host.close()
    elif end == "kill":
        host.kill()
    else:
        kill(host.pid, signal.SIGKILL)
        for reader in host._readers:
            reader.join(30)
    host.kill()  # once more: the host is reaped, and nothing is sent
    host.close()
    assert host._proc is not None and host._proc.returncode is not None
    assert sent and all(returncode is None for _, returncode in sent), sent


def test_a_run_interrupted_before_its_request_is_sent_sends_none(tmp_path: Path) -> None:
    """As when the interrupt comes while the host starts: the run's requests
    are known to it before they are written."""
    with _host("interrupted-first") as host:
        written = _ops_written(host)
        generations = client.Generations()
        generations.interrupt()
        load = _load_request("k", step_ms=-1)
        request = _generate_request(tmp_path, "k", "never")
        done = _bounded(
            lambda: generate(host, load, request, timeout_s=60, generations=generations), 30
        )
        assert done and isinstance(done[0], client.ModelHostInterrupted), done
        assert written == []


def _ops_written(host: ModelHost) -> list[str]:
    """The ``op`` of each line written to ``host`` from now on, as written."""
    ops: list[str] = []
    write = host._write

    def write_and_tell(data: bytes, *args: Any, **kwargs: Any) -> None:
        write(data, *args, **kwargs)
        ops.append(str(json.loads(data).get("op")))

    host._write = write_and_tell  # type: ignore[method-assign]
    return ops


class _InterruptInWrite:
    """``select`` and ``os`` as the client's write uses them, raising
    ``KeyboardInterrupt`` once, when armed: in the wait for room in the pipe,
    before a byte is written, or as ``os.write`` returns, its count lost."""

    POLLIN, POLLOUT = select.POLLIN, select.POLLOUT

    def __init__(self, where: str) -> None:
        self.where, self.armed = where, False

    def fire(self, where: str) -> None:
        if self.armed and self.where == where:
            self.armed = False
            raise KeyboardInterrupt

    def poll(self) -> Any:
        poller, outer, out = select.poll(), self, []

        class Poller:
            def register(self, fd: int, mask: int) -> None:
                out.append(mask & select.POLLOUT)
                poller.register(fd, mask)

            def poll(self, timeout: int) -> list[tuple[int, int]]:
                if any(out):
                    outer.fire("poll")
                return poller.poll(timeout)

        return Poller()

    def __getattr__(self, name: str) -> Any:
        return getattr(os, name)

    def write(self, fd: int, data: Any) -> int:
        count = os.write(fd, data)
        self.fire("write")
        return count


@pytest.mark.skipif(os.name != "posix", reason="the write's poll")
@pytest.mark.parametrize("when", ["before the first byte", "as the write returns", "after it"])
def test_an_interrupt_around_a_requests_write_cancels_only_what_the_host_has(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, when: str
) -> None:
    """An interrupt before a byte of the request is written leaves nothing to
    cancel: a cancel would wait the grace for a request the host never got,
    then kill the host. One after the write cancels it: the host has it. One
    raised as the write returns loses what it wrote: the line's fate is not
    known, and the host is killed."""
    with _host(f"write-{when[:5]}", cancel_grace_s=5.0) as host:
        load = _load_request("k", step_ms=100)
        host.request(load, timeout=30)
        written = _ops_written(host)
        interrupt = _InterruptInWrite("write" if when == "as the write returns" else "poll")
        monkeypatch.setattr(client, "select", interrupt)
        monkeypatch.setattr(client, "os", interrupt)
        write = host._write

        def interrupted_write(data: bytes, *args: Any, **kwargs: Any) -> None:
            if b'"op": "generate"' not in data:
                write(data, *args, **kwargs)
                return
            if when == "after it":
                write(data, *args, **kwargs)
                raise KeyboardInterrupt
            interrupt.armed = True
            write(data, *args, **kwargs)

        host._write = interrupted_write  # type: ignore[method-assign]
        # 10,000 steps of 100 ms: what ends it is a cancel.
        request = _generate_request(tmp_path, "k", "interrupted", steps=10_000)
        with pytest.raises(KeyboardInterrupt):
            generate(host, load, request, timeout_s=600, generations=client.Generations())
        assert not interrupt.armed
        if when == "as the write returns":
            assert not host.running() and written == ["load"], written
            return
        assert host.running()  # not killed after a grace
        expected = ["load"] if when == "before the first byte" else ["load", "generate", "cancel"]
        assert written == expected, written
        # The model is free: nothing generates on it any more.
        host._write = write  # type: ignore[method-assign]
        assert host.request(_generate_request(tmp_path, "k", "after"), timeout=30)["ok"]


@pytest.mark.skipif(os.name != "posix", reason="sessions")
@pytest.mark.parametrize("end", ["close", "kill"])
def test_ending_a_host_ends_its_readers_while_a_helper_writes_to_its_stdout(
    tmp_path: Path, end: str
) -> None:
    """A helper in a session of its own is out of the host's group: its
    writes keep the host's stdout busy after the host has ended. Ending the
    host stops its readers anyway, and the helper's next write fails."""
    pid_file = tmp_path / "helper.pid"
    chatter = (
        "import sys, time\n"
        "while True:\n"
        "    sys.stdout.write('chatter\\n')\n"
        "    sys.stdout.flush()\n"
        "    time.sleep(0.05)\n"
    )
    python = _wrapper(
        tmp_path,
        f"helper = subprocess.Popen([sys.executable, '-c', {chatter!r}], start_new_session=True)\n"
        f"open({str(pid_file)!r}, 'w').write(str(helper.pid))",
    )
    host = ModelHost(HostSpec(name=f"chatter-{end}", python=python))
    _STARTED.append(host)
    try:
        host.start()
        started = time.monotonic()
        if end == "close":
            host.close()
        else:
            host.kill()
        for reader in host._readers:
            reader.join(10)
        assert not any(reader.is_alive() for reader in host._readers)
        assert time.monotonic() - started < 15
        assert _wait_for_exit(int(pid_file.read_text()), 10), "the helper's pipe stayed open"
    finally:
        host.kill()
        if pid_file.exists():
            try:
                os.kill(int(pid_file.read_text()), signal.SIGKILL)
            except ProcessLookupError:
                pass


@contextlib.contextmanager
def _interrupt_when(ready: Callable[[], object]) -> Iterator[None]:
    """A Ctrl-C in this thread, the main one, once ``ready`` has returned:
    another thread waits on it, then signals this one."""

    def interrupt(signum: int, frame: Any) -> None:
        raise KeyboardInterrupt

    previous = signal.signal(signal.SIGALRM, interrupt)
    main = threading.main_thread().ident
    assert main is not None
    guard = threading.Lock()
    over = False

    def wait_then_signal() -> None:
        ready()
        with guard:
            if not over:
                signal.pthread_kill(main, signal.SIGALRM)

    _bounded_thread(wait_then_signal)
    try:
        yield
    finally:
        with guard:
            over = True
        signal.signal(signal.SIGALRM, previous)


_ON_THE_MAIN_THREAD = pytest.mark.skipif(
    os.name != "posix" or threading.current_thread() is not threading.main_thread(),
    reason="SIGALRM on the main thread",
)


@_ON_THE_MAIN_THREAD
def test_an_interrupt_in_a_generations_own_wait_interrupts_the_runs_others_at_once(
    tmp_path: Path,
) -> None:
    with _host("own-wait", max_concurrent=2, cancel_grace_s=1.0) as host:
        load = _load_request("k", step_ms=60_000, ignore_cancel=True)
        host.request(load, timeout=30)
        generations = client.Generations()
        sibling = host.register()  # another request of the same run
        generations.add(host, sibling)
        order: list[str] = []
        kill = host.kill

        def kill_and_tell() -> None:
            order.append("killed")
            kill()

        def watch() -> None:
            pending = host.wait_until(sibling, lambda p: p.interrupted or p.done, 30)
            order.append(f"sibling interrupted={pending.interrupted}")

        host.kill = kill_and_tell  # type: ignore[method-assign]
        watcher = _bounded_thread(watch)
        request = _generate_request(tmp_path, "k", "stubborn")
        with (
            pytest.raises(KeyboardInterrupt),
            _interrupt_when(lambda: host.wait_for_event("started", 1, timeout=30)),
        ):
            generate(host, load, request, timeout_s=600, generations=generations)
        watcher.join(30)
        # Marked at the interrupt: the step ignored the cancel, and the host
        # killed the model's process within the grace, and lives on.
        assert order == ["sibling interrupted=True"], order
        assert host.running()


@_ON_THE_MAIN_THREAD
def test_an_interrupt_during_a_timeouts_cancel_waits_out_that_cancel_only(
    tmp_path: Path,
) -> None:
    with _host("interrupted-stop", cancel_grace_s=1.0) as host:
        load = _load_request("k", step_ms=60_000, ignore_cancel=True)
        host.request(load, timeout=30)
        request = _generate_request(tmp_path, "k", "stubborn")
        cancels: list[int] = []
        cancel = host.cancel
        sent = threading.Event()

        def cancel_and_tell(rid: int, *args: Any, **kwargs: Any) -> None:
            cancels.append(rid)
            cancel(rid, *args, **kwargs)
            sent.set()

        host.cancel = cancel_and_tell  # type: ignore[method-assign]
        started = time.monotonic()
        with pytest.raises(KeyboardInterrupt), _interrupt_when(lambda: sent.wait(30)):
            generate(host, load, request, timeout_s=0.5)
        # The interrupt comes in the grace of the cancel sent at the limit:
        # it waits that out, and sends no second cancel with a grace of its
        # own. The limit and the grace are 1.5 s. The host killed the model's
        # process, which ignored the cancel, and lives on.
        assert len(cancels) == 1, cancels
        assert time.monotonic() - started < 1.5 + 5
        assert host.running()


class _PollSpy:
    """``select`` as the client uses it, telling ``full`` when a write has
    waited for room in the pipe and found none."""

    POLLIN, POLLOUT = select.POLLIN, select.POLLOUT

    def __init__(self, full: threading.Event) -> None:
        self._full = full

    def poll(self) -> Any:
        full, poller, masks = self._full, select.poll(), []

        class Spy:
            def register(self, fd: int, mask: int) -> None:
                masks.append(mask)
                poller.register(fd, mask)

            def poll(self, timeout: int) -> list[tuple[int, int]]:
                ready = poller.poll(timeout)
                if not ready and any(mask & select.POLLOUT for mask in masks):
                    full.set()
                return ready

        return Spy()


@_ON_THE_MAIN_THREAD
def test_an_interrupt_in_the_middle_of_a_write_kills_the_host(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    host = ModelHost(HostSpec(name="cut-write", python=sys.executable))
    _STARTED.append(host)
    host.start()
    try:
        os.kill(host.pid, signal.SIGSTOP)
        # More than a pipe holds: the interrupt comes once the write has
        # filled the pipe and waits for the host, which reads nothing.
        full = threading.Event()
        monkeypatch.setattr(client, "select", _PollSpy(full))
        with pytest.raises(KeyboardInterrupt), _interrupt_when(lambda: full.wait(30)):
            host.submit({"op": "nothing", "pad": "x" * (1 << 20)}, timeout=30)
        assert host._proc is not None and host._proc.returncode == -signal.SIGKILL
    finally:
        host.kill()


@pytest.mark.skipif(os.name != "posix", reason="a script as an interpreter")
def test_a_slow_start_of_one_table_does_not_hold_another_tables(tmp_path: Path) -> None:
    slow = HostSpec(name="slow-start", python=_wrapper(tmp_path, "import time; time.sleep(20)"))
    count = len(_STARTED)
    REGISTRY.run_started()
    starting = _bounded_thread(lambda: _bounded(lambda: REGISTRY.host_for(slow), 60))
    try:
        deadline = time.monotonic() + 30
        while not (_started_since(count) and _started_since(count)[0].pid):
            assert time.monotonic() < deadline
            time.sleep(0.01)
        quick, _ = REGISTRY.host_for(HostSpec(name="quick-start", python=sys.executable))
        # Started, and answered, while the slow table's start goes on.
        assert quick.python_version and starting.is_alive()
    finally:
        _started_since(count)[0].kill()  # ends the slow start at once
        starting.join(30)
        REGISTRY.run_finished()


@pytest.mark.skipif(os.name != "posix", reason="SIGSTOP")
def test_a_cancel_and_the_wait_for_its_end_share_one_grace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The cancel's write waits behind a write the host reads late: the grace
    counts that wait too."""
    with _host("one-grace", cancel_grace_s=2.0) as host:
        load = _load_request("k", step_ms=60_000, ignore_cancel=True)
        host.request(load, timeout=30)
        request = _generate_request(tmp_path, "k", "stubborn")
        assert host.pid is not None
        pid = host.pid

        def stall() -> None:
            host.wait_for_event("started", 1, timeout=30)
            os.kill(pid, signal.SIGSTOP)
            _bounded_thread(lambda: host.submit({"op": "nothing", "pad": "x" * (1 << 20)}))
            time.sleep(1.5)  # the host reads again 1.5 s into the generation
            os.kill(pid, signal.SIGCONT)

        asked: list[float] = []
        deadlines: list[float] = []
        cancel, stopped = host.cancel, client._stopped

        def cancel_and_tell(rid: int, *args: Any, **kwargs: Any) -> None:
            asked.append(time.monotonic())
            cancel(rid, *args, **kwargs)

        def stopped_and_tell(host_: ModelHost, rid: int, deadline: float) -> Any:
            deadlines.append(deadline)
            return stopped(host_, rid, deadline)

        host.cancel = cancel_and_tell  # type: ignore[method-assign]
        monkeypatch.setattr(client, "_stopped", stopped_and_tell)
        _bounded_thread(stall)
        started = time.monotonic()
        with pytest.raises(ModelHostTimeout, match="did not stop within cancel_grace_s"):
            generate(host, load, request, timeout_s=0.5)
        # The grace was counted from before the cancel was written, which
        # waited behind the stalled write, and not from after it.
        assert len(asked) == 1 and len(deadlines) == 1, (asked, deadlines)
        assert deadlines[0] - 2.0 <= asked[0], (deadlines, asked)
        # The limit at 0.5 s, then 2 s of grace.
        assert time.monotonic() - started < 2.5 + 5


@pytest.mark.skipif(os.name != "posix", reason="a kill signal from outside")
def test_a_close_that_comes_while_the_host_ends_returns_once_it_has_ended() -> None:
    REGISTRY.run_started()
    try:
        host, _ = REGISTRY.host_for(HostSpec(name="ending", python=sys.executable))
        on_end = host._on_end
        assert on_end is not None
        in_end, close_waits = threading.Event(), threading.Event()
        order: list[str] = []

        class Ended(client._Latch):
            def wait(self, timeout: float | None = None) -> bool:
                close_waits.set()
                return super().wait(timeout)

        def held_end(ended: ModelHost) -> None:
            in_end.set()
            close_waits.wait(30)  # the end goes on once the close waits for it
            order.append("ended")
            on_end(ended)

        host._ended_event = Ended()
        host._on_end = held_end
        assert host.pid is not None
        os.kill(host.pid, signal.SIGKILL)
        assert in_end.wait(30)  # the reader is ending it
        host.close()
        order.append("closed")
        assert order == ["ended", "closed"]
        assert host not in REGISTRY.hosts()
        proc = host._proc
        assert proc is not None and proc.stdin is not None and proc.stdin.closed
    finally:
        REGISTRY.run_finished()


@pytest.mark.skipif(os.name != "posix", reason="fork")
@pytest.mark.parametrize("slow_start", [False, True])
def test_a_host_ends_when_its_wfpy_is_killed_while_a_fork_holds_its_stdin(
    tmp_path: Path, slow_start: bool
) -> None:
    """With a slow start, wfpy is killed before the host has read its parent,
    which is then another process: the host sees that wfpy's own process is
    gone."""
    script = tmp_path / "parent.py"
    script.write_text(
        "import os, sys, threading, time, warnings\n"
        "from wfpy._model_host_client import REGISTRY, HostSpec\n"
        "hosts = []\n"
        "REGISTRY.on_start.append(hosts.append)\n"
        "spec = HostSpec(name='watched', python=sys.argv[1])\n"
        "threading.Thread(target=REGISTRY.host_for, args=(spec,), daemon=True).start()\n"
        "while not hosts or hosts[0].pid is None:\n"
        "    time.sleep(0.01)\n"
        "while sys.argv[2] == 'started' and not hosts[0].python_version:\n"
        "    time.sleep(0.01)\n"
        "warnings.simplefilter('ignore')  # fork with threads: what a library does\n"
        "child = os.fork()\n"
        "if child == 0:\n"
        "    time.sleep(120)  # a forked worker: it holds the host's stdin\n"
        "    os._exit(0)\n"
        "print(hosts[0].pid, child, flush=True)\n"
        "time.sleep(600)\n"
    )
    # A slow start: the interpreter sleeps 2 s before the host's main runs.
    python = _wrapper(tmp_path, "import time; time.sleep(2)") if slow_start else sys.executable
    parent = subprocess.Popen(
        [sys.executable, str(script), python, "starting" if slow_start else "started"],
        stdout=subprocess.PIPE,
        env=_child_env(tmp_path),
    )
    pids: list[int] = []
    try:
        assert parent.stdout is not None
        assert select.select([parent.stdout], [], [], 60)[0], "the parent printed no host pid"
        pids = [int(pid) for pid in parent.stdout.readline().split()]
        host_pid, child_pid = pids
        parent.kill()
        parent.wait(timeout=30)
        started = time.monotonic()
        assert _wait_for_exit(host_pid, 15), f"host {host_pid} outlived its wfpy"
        assert time.monotonic() - started < 2 * slow_start + host_program.PARENT_POLL_S + 5
        os.kill(child_pid, 0)  # the fork was alive, and held the host's stdin
    finally:
        if parent.poll() is None:
            parent.kill()
            parent.wait(timeout=30)
        for pid in pids:
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass


# ── Review, third round: waits a run's interrupt ends, and pid namespaces ──


def test_a_run_interrupted_while_it_waits_for_a_closing_host_starts_none() -> None:
    """The close goes on; the run stops waiting at once, starts no host only
    to kill it, and its end leaves that close to the run that began it."""
    spec = HostSpec(name="slow-close", python=sys.executable)
    REGISTRY.run_started()
    host, _ = REGISTRY.host_for(spec)
    try:
        # Releasing its model takes the host 30 s once its stdin ends.
        host.request(_load_request("k", release_ms=30_000), timeout=30)
        closer = _bounded_thread(REGISTRY.run_finished)
        assert host._closing.wait(30)
        count = len(_STARTED)
        REGISTRY.run_started()  # the interrupted run
        generations = client.Generations()
        generations.interrupt()
        done = _bounded(lambda: REGISTRY.host_for(spec, generations), 10)
        assert done and isinstance(done[0], client.ModelHostInterrupted), done
        assert "while model host 'slow-close' closed" in str(done[0])
        assert _started_since(count) == [] and host.running()
        # A close of its own would wait for the release, then kill at 10 s.
        assert _bounded(REGISTRY.run_finished, 5) == [None]
        assert host.running()
    finally:
        host.kill()
        closer.join(30)


def test_a_run_interrupted_before_a_host_starts_starts_none() -> None:
    count = len(_STARTED)
    generations = client.Generations()
    generations.interrupt()
    with pytest.raises(client.ModelHostInterrupted, match="was to start"):
        REGISTRY.host_for(HostSpec(name="never-started", python=sys.executable), generations)
    assert _started_since(count) == []


@pytest.mark.skipif(os.name != "posix", reason="a script as an interpreter")
def test_a_run_interrupted_while_another_run_starts_its_table_stops_waiting(
    tmp_path: Path,
) -> None:
    slow = HostSpec(name="slow-lock", python=_wrapper(tmp_path, "import time; time.sleep(20)"))
    count = len(_STARTED)
    REGISTRY.run_started()
    first = _bounded_thread(lambda: _bounded(lambda: REGISTRY.host_for(slow), 60))
    try:
        deadline = time.monotonic() + 30
        while not (_started_since(count) and _started_since(count)[0].pid):
            assert time.monotonic() < deadline
            time.sleep(0.01)
        generations = client.Generations()
        generations.interrupt()
        # It waits on the first run's start of the table, which goes on.
        done = _bounded(lambda: REGISTRY.host_for(slow, generations), 10)
        assert done and isinstance(done[0], client.ModelHostInterrupted), done
        assert "while model host 'slow-lock' started" in str(done[0])
        assert first.is_alive() and len(_started_since(count)) == 1
    finally:
        _started_since(count)[0].kill()
        first.join(30)
        REGISTRY.run_finished()


def test_the_wait_for_a_host_to_end_is_bounded_and_interruptible() -> None:
    with _host("wait-ended") as host:
        generations = client.Generations()
        generations.interrupt()
        with pytest.raises(client.ModelHostInterrupted, match="closed"):
            host.wait_ended(30, generations)
        assert host.running()  # left to the close under way
        host.wait_ended(0.3)  # a host that does not end within the limit
        assert not host.running()


@pytest.mark.skipif(os.name != "posix", reason="process ids")
def test_a_wfpy_pid_of_another_user_counts_as_alive() -> None:
    try:
        os.kill(1, 0)
    except PermissionError:
        pass
    else:
        pytest.skip("process 1 is the tests' own to signal here")
    assert host_program._exists(1)


def _dead_pid() -> int:
    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    proc.wait()
    return proc.pid


def _host_alone(parent: int, namespace: str) -> subprocess.CompletedProcess[bytes]:
    """The host program run by hand with the watch's variables, asked hello."""
    env = {**os.environ, client.PARENT_ENV: str(parent), client.PID_NS_ENV: namespace}
    return subprocess.run(
        [sys.executable, "-I", str(client.HOST_FILE)],
        input=b'{"id": 1, "op": "hello", "protocol": 1}\n',
        capture_output=True,
        env=env,
        timeout=60,
    )


@pytest.mark.skipif(os.name != "posix", reason="the pid watch is POSIX only")
def test_a_host_whose_wfpy_is_gone_at_its_start_reads_no_request() -> None:
    done = _host_alone(_dead_pid(), client._pid_namespace() or "")
    assert done.returncode == 0 and done.stdout == b"", done
    assert b"is gone; ending" in done.stderr


@pytest.mark.skipif(not Path("/proc/self/ns/pid").exists(), reason="pid namespaces")
def test_a_host_in_another_pid_namespace_does_not_watch_wfpys_pid() -> None:
    """A dead pid of another namespace is no news: the host answers, and
    says once that it does not watch it."""
    done = _host_alone(_dead_pid(), "0:1")
    assert done.returncode == 0 and json.loads(done.stdout)["ok"], done
    assert done.stderr.count(b"does not watch it") == 1, done.stderr


def _bwrap_unshares_pids() -> str | None:
    """``bwrap``, if it starts a process in a pid namespace of its own here."""
    bwrap = shutil.which("bwrap")
    if bwrap is None or os.name != "posix":
        return None
    try:
        done = subprocess.run(
            [bwrap, "--dev-bind", "/", "/", "--unshare-pid", "--proc", "/proc", "true"],
            capture_output=True,
            timeout=30,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return bwrap if done.returncode == 0 else None


_BWRAP = _bwrap_unshares_pids()


@pytest.mark.skipif(_BWRAP is None, reason="bwrap with --unshare-pid")
def test_a_host_in_a_sandbox_of_its_own_pid_namespace_generates(tmp_path: Path) -> None:
    python = tmp_path / "sandboxed-python"
    python.write_text(
        f"#!/bin/sh\nexec {_BWRAP} --dev-bind / / --unshare-pid --proc /proc "
        f'--die-with-parent {sys.executable} "$@"\n'
    )
    python.chmod(0o755)
    count = len(_STARTED)
    source = _project(tmp_path, f'[hosts.default]\npython = "{python}"\n')
    out = _run(_flow(_illustrator()), tmp_path, source)
    assert len(out["Image"]) == 1
    (host,) = _started_since(count)
    notes = [line for line in host._stderr_tail if "does not watch it" in line]
    assert len(notes) == 1, list(host._stderr_tail)


@pytest.mark.skipif(os.name != "posix", reason="pidfd and kill")
def test_a_plan_executed_outside_run_ends_its_host_before_wfpy_exits(tmp_path: Path) -> None:
    script = _script(
        tmp_path,
        """
import sys
from wfpy.runner import _build_workflow_graph, build_plan, execute_plan
from wfpy._model_host_client import REGISTRY

hosts = []
REGISTRY.on_start.append(hosts.append)
flow = flow_of("lingering")
plan = build_plan(_build_workflow_graph(flow._wfpy_workflow))
plan.options["source_path"] = sys.argv[2]
execute_plan(plan, out_dir=sys.argv[1])
print(hosts[0].pid, flush=True)
""",
    )
    # Releasing its model takes the host 3 s once its stdin ends.
    source = _project(tmp_path, '[models.lingering]\nengine = "fake"\nrelease_ms = 3000\n')
    done = subprocess.run(
        [sys.executable, str(script), str(tmp_path / "out"), source],
        capture_output=True,
        text=True,
        env=_child_env(tmp_path),
        timeout=120,
    )
    assert done.returncode == 0, done.stderr[-2000:]
    host_pid = int(done.stdout.strip().splitlines()[-1])
    try:
        assert _wait_for_exit(host_pid, 0.5), "the host outlived the wfpy that started it"
    finally:
        try:
            os.kill(host_pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


# ── LoRAs on the fake engine, and the [loras.*] tables ──────────────────


def test_the_fake_engine_ignores_loras_whose_names_wfpy_resolved(tmp_path: Path) -> None:
    """The fake engine has no weights to put an adapter into: it ignores
    ``loras``, after wfpy has resolved each name, so a name of nothing fails
    a firing on it as on a real model."""
    source = _project(tmp_path, '[loras.style]\nmodel = "org/style"\n')
    out = _run(
        _flow(_illustrator(options={"loras": {"style": 0.5, "org/other": 1}})), tmp_path, source
    )
    assert Path(out["Image"][0]).is_file()
    with pytest.raises(ValueError, match=r"names 'stlye', which is no \[loras\.\*\] table"):
        _run(_flow(_illustrator(options={"loras": {"stlye": 1}})), tmp_path, source, run_id="r2")


@pytest.mark.parametrize(
    ("user", "workspace", "says"),
    [
        ('[loras.s]\nmodle = "org/s"\n', "", "user.toml: [loras.s] has no key 'modle'"),
        ("", "[loras.s]\nweight_name = 3\n", "ws.toml: [loras.s]: weight_name must"),
        (
            "",
            '[loras.s]\nweight_name = "lora.bin"\n',
            "weight_name names a .safetensors file inside the repository or folder",
        ),
        ("", '[loras.s]\nweight_name = "../s.safetensors"\n', "by a relative path"),
        ("", '[loras.s]\nweight_name = "/s.safetensors"\n', "by a relative path"),
        ("", '[loras.s]\ntoken_env = "not a name"\n', "token_env"),
        (
            "",
            "[loras.s]\ndownload = true\n",
            "download = true is read from the user's connectors file only",
        ),
    ],
)
def test_a_lora_table_written_wrong_names_its_file_and_key(
    tmp_path: Path, user: str, workspace: str, says: str
) -> None:
    from wfpy import connectors

    user_file, ws_file = _tables(tmp_path, user, workspace)
    with pytest.raises(ValueError) as err:
        connectors.load_loras(user=user_file, workspace=ws_file)
    assert says in str(err.value)
    if "download" in says:
        assert "wfpy models pull --lora s" in str(err.value)


def test_a_lora_table_is_read_key_by_key(tmp_path: Path) -> None:
    from wfpy import connectors

    user, ws = _tables(
        tmp_path,
        '[loras.style]\nmodel = "org/style"\ndownload = true\ntoken_env = "HF_TOKEN"\n',
        '[loras.style]\nrevision = "abc"\nweight_name = "sub/style.safetensors"\n',
    )
    style = connectors.load_loras(user=user, workspace=ws)["style"]
    assert (style.model, style.revision, style.weight_name) == (
        "org/style",
        "abc",
        "sub/style.safetensors",
    )
    assert style.download is True and style.token_env == "HF_TOKEN"
    assert style.source == "workspace"


def test_an_http_media_firing_without_httpx_names_the_extra(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The class is made and planned without httpx; its firing says which
    extra to install, before any request (tests/test_http_media.py holds
    the transport with it)."""
    monkeypatch.setitem(sys.modules, "wfpy._http_media_client", None)
    monkeypatch.delattr(wfpy, "_http_media_client", raising=False)
    source = _project(tmp_path, '[models.m]\nengine = "http"\nendpoint = "http://127.0.0.1:9/v1"\n')

    @agent(prompt="{in.Subject}, watercolor", transport="http-media", model="m")
    class Remote:
        class Ports:
            Subject = Port[str](direction="in")
            Image = Port[File](direction="out", ext=".png")

    flow = _flow(Remote)
    with pytest.raises(
        RuntimeError, match=r"needs httpx, from wfpy's agent extra: pip install 'wfpy\[agent\]'"
    ):
        _run(flow, tmp_path, source)
