"""The sidecar's `agentTransports`: what an editor is told of each transport.

The feature (`agentTransports` of `sidecar.features`, built by
`_generation_runtime.agent_transports`) lets an editor draw an agent's form
from the node's transport without knowing wfpy's code, and never offer what
the decorator refuses. These tests hold every part of it to the decorator:
a field said to be refused is refused when given, one said to be ignored is
accepted, an option said to be taken is taken with a value of its type and
range, and one the transport does not list is refused. What a run does with
what the feature says (a field used, ignored or forced, an option at a
bound, a kind available or not built) is held by runs, in
`tests/test_generation_agents.py` (the fake engine) and
`tests/test_generation_diffusers.py` (the diffusers engine on its
stand-ins).
"""

from __future__ import annotations

import dataclasses
import json
from types import SimpleNamespace
from typing import Any

import pytest

from wfpy import File, Port, _engines, agent
from wfpy import _generation_runtime as gen
from wfpy import _model_host as host_program
from wfpy._agent_cli_runtime import TRANSPORT_ALIASES, _normalize_cli_tools_mode
from wfpy.core import AgentSpec
from wfpy.sidecar import FEATURES, _handle_request, features

driver = host_program._driver()

FEATURE = gen.agent_transports()
LOCAL = FEATURE["transports"]["local"]
HTTP = FEATURE["transports"]["http-media"]
GENERATION = list(gen.GENERATION_TRANSPORTS)


def _class(
    transport: str = "local",
    ext: str = ".png",
    images: tuple[str, ...] = (),
    prompt: str = "{in.Subject}",
    **kwargs: Any,
) -> Any:
    """An agent class with a text input, an image input for each of
    `images`, and one output of extension `ext`."""
    ports: dict[str, Any] = {"Subject": Port[str](direction="in")}
    for name in images:
        ports[name] = Port[File](direction="in", ext=".png")
    ports["Image"] = Port[File](direction="out", ext=ext)
    klass = type("Gen", (), {"Ports": type("Ports", (), ports)})
    if transport in gen.GENERATION_TRANSPORTS:
        kwargs.setdefault("model", "fake")
    return agent(prompt=prompt, transport=transport, **kwargs)(klass)


def _unfit(made: Any) -> list[str]:
    """What the default engine does not do for an agent of class ``made``,
    said before a run."""
    meta = made._wfpy_meta
    engine = _engines.driver()
    ask = gen.ask_of("a", meta.agent_spec, meta.input_ports, meta.output_ports, engine)
    return _engines.lines(_engines.misfits(engine, ask, "m"))


def _snake(name: str) -> str:
    """A field of `AgentSpec` from the name the export gives it."""
    if name == "reasoningEffort":
        return "variant"
    return "".join(f"_{c.lower()}" if c.isupper() else c for c in name)


def test_the_sidecar_reports_the_feature_beside_its_flags() -> None:
    assert features() == {**FEATURES, "agentTransports": FEATURE}
    assert json.loads(json.dumps(FEATURE)) == FEATURE
    response = _handle_request({"op": "getCapabilities"})
    assert response.diagnostic["features"]["agentTransports"] == FEATURE
    # Every other feature is a flag: a reader of flags reads this one as none.
    assert all(value is True or value is False for value in FEATURES.values())


def test_every_transport_the_decorator_takes_is_listed_with_its_spellings() -> None:
    assert FEATURE["aliases"] == TRANSPORT_ALIASES
    assert set(FEATURE["transports"]) == set(TRANSPORT_ALIASES.values())
    for name, said in FEATURE["transports"].items():
        assert said["generation"] is (name in gen.GENERATION_TRANSPORTS), name


@pytest.mark.parametrize(
    "transport", [t for t, said in FEATURE["transports"].items() if not said["generation"]]
)
def test_a_conversing_transport_refuses_options(transport: str) -> None:
    assert FEATURE["transports"][transport]["fields"] == {"refused": ["options"]}
    with pytest.raises(TypeError, match="options= is for a generation agent"):
        _class(transport=transport, options={"steps": 2})


def test_a_reserved_transport_is_said_reserved_with_the_decorator_s_refusal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # None is reserved in this version: the rule, on a transport made so.
    assert [t for t, said in FEATURE["transports"].items() if said["status"] == "reserved"] == []
    monkeypatch.setattr(gen, "_NOT_BUILT", ("http-media",))
    said = gen.agent_transports()["transports"]["http-media"]
    assert said["status"] == "reserved"
    assert set(said) == {"generation", "status", "refusal"}
    with pytest.raises(TypeError) as err:
        _class(transport="http-media")
    assert str(err.value) == f"Gen: {said['refusal']}"


@pytest.mark.parametrize("transport", GENERATION)
def test_the_fields_of_a_generation_transport_are_every_field_of_an_agent_once(
    transport: str,
) -> None:
    said = FEATURE["transports"][transport]
    fields = said["fields"]
    named = [*fields["used"], *fields["forced"], *fields["ignored"], *fields["refused"]]
    assert len(named) == len(set(named))
    assert sorted(_snake(name) for name in named) == sorted(
        f.name for f in dataclasses.fields(AgentSpec)
    )
    assert said["required"] == ["model"]
    with pytest.raises(TypeError, match="needs model="):
        _class(transport=transport, model="")


def test_provider_and_endpoint_are_used_on_http_media_and_refused_on_local() -> None:
    assert {"provider", "endpoint"} <= set(HTTP["fields"]["used"])
    assert {"provider", "endpoint"} <= set(LOCAL["fields"]["refused"])
    made = _class(transport="http-media", provider="openai", endpoint="http://127.0.0.1:1/v1")
    assert made._wfpy_meta.agent_spec.endpoint == "http://127.0.0.1:1/v1"
    for bad in ("ftp://h/v1", "http://user:pw@h/v1", "http://h/v1?k=1", "nohost"):
        with pytest.raises(TypeError, match="endpoint="):
            _class(transport="http-media", endpoint=bad)


# A value other than the default, for each field the decorator takes.
_GIVEN: dict[str, Any] = {
    "claudeAgent": "reviewer",
    "useClaudeAgent": True,
    "skill": "kernel",
    "askUser": True,
    "askPermissions": True,
    "mcpServers": ["files"],
    "mcpServerConfigs": [{"name": "files", "command": "x"}],
    "lspServers": [{"command": "clangd"}],
    "lspCommand": "clangd",
    "lspArgs": ["--x"],
    "lspExtraFlags": ["-O2"],
    "connector": "opencode",
    "mode": "build",
    "reasoningEffort": "high",
    "mockOutputs": {"Image": "x.png"},
    "provider": "openai",
    "endpoint": "http://localhost:1",
    "useSkill": False,
    "useSkillHooks": True,
    "contextBudget": 10,
    "truncationStrategy": "summarize",
    "lspLanguageId": "python",
    "lspSeverityThreshold": "warning",
    "lspMaxRepairAttempts": 5,
    "cliToolsMode": "native",
}


_EACH_FIELD = [
    (transport, kind, field)
    for transport in GENERATION
    for kind in ("refused", "ignored")
    for field in FEATURE["transports"][transport]["fields"][kind]
]


@pytest.mark.parametrize(
    ("transport", "field"), [(t, f) for t, kind, f in _EACH_FIELD if kind == "refused"]
)
def test_a_field_said_refused_is_refused_when_given(transport: str, field: str) -> None:
    with pytest.raises(TypeError) as err:
        _class(transport=transport, **{field: _GIVEN[field]})
    assert f"{field}=" in str(err.value)


@pytest.mark.parametrize(
    ("transport", "field"), [(t, f) for t, kind, f in _EACH_FIELD if kind == "ignored"]
)
def test_a_field_said_ignored_is_accepted(transport: str, field: str) -> None:
    made = _class(transport=transport, **{field: _GIVEN[field]})
    assert made._wfpy_meta.agent_spec.transport == transport


@pytest.mark.parametrize("transport", GENERATION)
def test_a_forced_field_takes_its_value(transport: str) -> None:
    said = FEATURE["transports"][transport]
    assert said["fields"]["forced"] == {"stateful": False}
    assert _class(transport=transport, stateful=True)._wfpy_meta.agent_spec.stateful is False
    # The rest of what is said of a field is one rule for both transports.
    for key in ("defaultValues", "refusedValues", "prompt"):
        assert said[key] == LOCAL[key]


def test_a_refused_field_is_taken_at_the_spellings_of_its_default_only() -> None:
    taken = LOCAL["defaultValues"]
    assert set(taken) == {"cliToolsMode"}
    # Every spelling a conversing run reads as its default is taken, in any
    # case and with spaces around it; any other value is refused, those a
    # conversing run reads as another mode and those it fails on alike.
    for mode in ("wfpy-none", "none", "disabled", "off"):
        assert mode in taken["cliToolsMode"]
        for spelled in (mode, mode.upper(), f" {mode} "):
            assert _normalize_cli_tools_mode(SimpleNamespace(cli_tools_mode=spelled)) != "native"
            _class(cliToolsMode=spelled)
    assert len(taken["cliToolsMode"]) == 4
    for mode in ("native", "on", "enabled", "garbage", "wfpy_none"):
        with pytest.raises(TypeError, match="cliToolsMode="):
            _class(cliToolsMode=mode)
    # None and "" are the default, unwritten.
    _class(cliToolsMode=None)
    _class(cliToolsMode="")


def test_the_refused_values_of_a_field_it_takes_are_refused() -> None:
    refused = LOCAL["refusedValues"]
    assert refused == {"outputValidators": {"kind": ["lsp"]}}
    with pytest.raises(TypeError, match="outputValidators of kind 'lsp'"):
        _class(outputValidators=[{"cmd": "clangd", "kind": "lsp"}])
    _class(outputValidators=[{"cmd": "true", "args": ["{file}"]}])


@pytest.mark.parametrize("kind", list(gen.KINDS))
def test_each_kind_has_its_extensions_and_its_limit(kind: str) -> None:
    said = LOCAL["kinds"][kind]
    for ext in said["extensions"]:
        made = _class(ext=ext)
        assert made._wfpy_meta.agent_spec.timeout_ms == said["timeoutMs"]
    # Whether an engine of this version makes it: the runs that hold the
    # status are in tests/test_generation_diffusers.py.
    assert said["status"] in ("available", "notBuilt")
    assert ("note" in said) is (said["status"] == "notBuilt")


def test_the_prompt_is_said_as_the_decorator_takes_it() -> None:
    assert LOCAL["prompt"] == {
        "template": True,
        "withoutTemplate": "textInputs",
        "refusedWithoutTemplate": "noTextInput",
    }
    for blank in ({"prompt": ""}, {"prompt": "  "}, {"usePrompt": False}):
        # A text input: taken, the prompt is its text.
        _class(**{"prompt": "{in.Subject}", **blank})
        # No text input: refused.
        with pytest.raises(TypeError, match="the model would be given no prompt"):
            agent(transport="local", model="fake", **{"prompt": "x", **blank})(
                type(
                    "Still",
                    (),
                    {
                        "Ports": type(
                            "Ports", (), {"Image": Port[File](direction="out", ext=".png")}
                        )
                    },
                )
            )


def _valid(key: str, said: dict[str, Any]) -> Any:
    """A value of the type and range the feature gives an option."""
    if "values" in said:
        return said["values"][0]
    return {
        "int": said.get("min", 1),
        "number": said.get(
            "max", said["min"] + 0.5 if said.get("minExclusive") else said.get("min", 0.5)
        ),
        "bool": not said.get("default", False),
        "str": "x",
        "size": "64x64",
        "roles": {"Ref": "reference"},
        "table": {"org/lora": said["valueType"]["max"]} if "valueType" in said else {},
    }[said["type"]]


@pytest.mark.parametrize(
    ("transport", "key"),
    [(t, key) for t in GENERATION for key in FEATURE["transports"][t]["options"]],
)
def test_an_option_said_taken_is_taken_with_a_value_of_its_type(transport: str, key: str) -> None:
    said = FEATURE["transports"][transport]["options"][key]

    # A sampler is a string an editor offers from `values`, and loras a
    # table of names to numbers: types an editor knows.
    said_as = {"sampler": "str", "loras": "table"}
    assert said["type"] == said_as.get(key, gen.OPTIONS[key].kind)
    ext = {"image": ".png", "video": ".gif", "audio": ".wav"}[said["kinds"][0]]
    images = ("Ref",) if said["type"] == "roles" or said.get("needsRole") else ()
    options = {key: _valid(key, said)}
    if said.get("needsRole"):
        options["roles"] = {"Ref": said["needsRole"]}
    made = _class(transport=transport, ext=ext, images=images, options=options)
    assert made._wfpy_meta.agent_spec.options == options
    if "min" in said:
        below = said["min"] - 1 if said["type"] == "int" else said["min"] - 0.5
        words = "more than" if said.get("minExclusive") else "at least"
        with pytest.raises(TypeError, match=f"option '{key}' must be {words}"):
            _class(transport=transport, ext=ext, images=images, options={**options, key: below})
        if said.get("minExclusive"):
            # The bound itself is refused where the class is made.
            with pytest.raises(TypeError, match=f"option '{key}' must be more than"):
                _class(transport=transport, ext=ext, images=images,
                       options={**options, key: said["min"]})  # fmt: skip
        else:
            _class(transport=transport, ext=ext, images=images,
                   options={**options, key: said["min"]})  # fmt: skip
    if "max" in said:
        with pytest.raises(TypeError, match=f"option '{key}' must be at most"):
            _class(
                transport=transport,
                ext=ext,
                images=images,
                options={**options, key: said["max"] + 1},
            )
    elif said["type"] in ("int", "number"):
        # No bound said is no bound: a large value is taken.
        _class(transport=transport, ext=ext, images=images, options={**options, key: 10**6})


def test_shift_says_its_bound_as_exclusive_and_0_is_refused_where_the_class_is_made() -> None:
    """The proposal's "more than 0": the feature says ``min`` 0 with
    ``minExclusive``, and a class of ``shift = 0`` is refused when it is
    made, not at its firing."""
    said = FEATURE["transports"]["local"]["options"]["shift"]
    assert said["min"] == 0 and said["minExclusive"] is True
    for value in (0, 0.0, -1):
        with pytest.raises(TypeError, match="option 'shift' must be more than 0"):
            _class(transport="local", ext=".png", images=(), options={"shift": value})
    assert _class(transport="local", ext=".png", images=(), options={"shift": 0.01})
    others = [
        key
        for t in GENERATION
        for key, entry in FEATURE["transports"][t]["options"].items()
        if entry.get("minExclusive")
    ]
    assert set(others) == {"shift", "seconds"}


def test_a_sampler_is_one_of_the_names_said() -> None:
    """The names an editor offers are those the default engine takes. The
    decorator takes any (a model may be another engine's), and the check
    before a run refuses the others (tests/test_agent_and_its_engine.py)."""
    said = LOCAL["options"]["sampler"]
    assert said["values"] == [
        "euler", "euler-a", "heun", "dpm++-2m", "dpm++-2m-karras", "dpm++-2m-sde",
        "dpm++-2m-sde-karras", "unipc", "ddim", "lcm",
    ]  # fmt: skip
    for name in said["values"]:
        _class(options={"sampler": name})
    for other in ("Euler", "dpm++", "", "karras"):
        assert _unfit(_class(options={"sampler": other})), other
        assert not _unfit(_class(options={"sampler": "euler"}))


def test_extra_on_local_refuses_the_keys_said() -> None:
    """``extra`` on ``local`` is a table whose keys the default engine sets
    itself are refused, each before a run; another key is taken."""
    said = LOCAL["options"]["extra"]
    assert said["type"] == "table"
    assert said["refusedKeys"] == list(FEATURE["engines"]["diffusers"]["refusedExtra"])
    assert len(said["refusedKeys"]) == 27
    for key in said["refusedKeys"]:
        assert f"options['extra']['{key}']" in _unfit(_class(options={"extra": {key: 1}}))[0]
    assert not _unfit(_class(options={"extra": {"clip_skip": 2, "guidance_rescale": 0.7}}))


def test_loras_takes_names_with_weights_in_the_range_said() -> None:
    """``loras`` on ``local`` is a table of names to weights, each weight
    within the range the feature says, for an image; a name is resolved at
    the firing, so the decorator takes any name without spaces round it."""
    said = LOCAL["options"]["loras"]
    assert said["type"] == "table" and said["keys"] == "lora" and said["kinds"] == ["image"]
    assert said["valueType"]["type"] == "number"
    low, high = said["valueType"]["min"], said["valueType"]["max"]
    assert (low, high) == gen.LORA_WEIGHTS
    _class(options={"loras": {"a": low, "org/b": high, "./c": 0, "d": 0.75}})
    _class(options={"loras": {}})
    for weight in (low - 0.01, high + 0.01, float("nan"), float("inf"), True, "1", None):
        with pytest.raises(TypeError, match=r"options\['loras'\]\['a'\] must be a number from"):
            _class(options={"loras": {"a": weight}})
    for name in ("", " a", "a ", 3):
        with pytest.raises(TypeError, match="is not the name of a LoRA"):
            _class(options={"loras": {name: 1}})
    for value in (["a"], "a", 1.0):
        with pytest.raises(TypeError, match="option 'loras' must be a dict"):
            _class(options={"loras": value})
    with pytest.raises(TypeError, match="is for image agents, and this one makes videos"):
        _class(ext=".gif", options={"loras": {"a": 1}})


def test_an_option_for_video_only_is_said_so() -> None:
    video_only = sorted(k for k, said in LOCAL["options"].items() if said["kinds"] == ["video"])
    assert video_only == ["fps", "frames", "vae_tiling"]
    with pytest.raises(TypeError, match="is for video agents, and this one makes images"):
        _class(options={"frames": 8})
    with pytest.raises(TypeError, match="is for video agents, and this one makes images"):
        _class(options={"vae_tiling": False})


def test_the_kinds_are_one_table_the_host_holds_too() -> None:
    """The kinds an agent can be, in the feature, the decorator and the
    host's own table (`driver.KIND_EXTS`, which imports nothing of
    wfpy): a new kind is an entry of `gen.KINDS`."""
    assert list(LOCAL["kinds"]) == list(gen.KINDS) == list(driver.KIND_EXTS)
    for name, kind in gen.KINDS.items():
        assert tuple(LOCAL["kinds"][name]["extensions"]) == kind.exts
        assert driver.KIND_EXTS[name] == kind.exts
        assert gen.DEFAULT_TIMEOUT_MS[name] == kind.timeout_ms
    with pytest.raises(TypeError) as err:
        _class(ext=".txt")
    for kind in gen.KINDS.values():
        assert f"({', '.join(kind.exts)})" in str(err.value)


def test_an_audio_agent_takes_seconds_and_no_option_of_a_picture() -> None:
    """``seconds`` (more than 0, at most 600) is an audio agent's only option of its
    own; a size, frames, a sampler, roles and the rest of a picture's are
    refused in words that say it makes sounds."""
    said = LOCAL["options"]["seconds"]
    assert said == {
        "type": "number", "kinds": ["audio"], "min": 0, "minExclusive": True, "max": 600
    }  # fmt: skip
    audio_only = sorted(k for k, s in LOCAL["options"].items() if s["kinds"] == ["audio"])
    assert audio_only == ["seconds"]
    for ext in gen.AUDIO_EXTS:
        made = _class(ext=ext, options={"seconds": 4.5, "steps": 10, "seed": 3})
        assert made._wfpy_meta.agent_spec.timeout_ms == 600_000
    for value in (0, -1.0):
        with pytest.raises(TypeError, match="option 'seconds' must be more than 0"):
            _class(ext=".wav", options={"seconds": value})
    with pytest.raises(TypeError, match="is for audio agents, and this one makes images"):
        _class(options={"seconds": 2})
    taken = {k for k, s in LOCAL["options"].items() if "audio" in s["kinds"]}
    assert taken == {
        "seed", "steps", "guidance", "negative_prompt", "revision", "variant", "shift",
        "seconds", "extra", "roles",
    }  # fmt: skip
    for key, value in (
        ("size", "64x64"), ("frames", 9), ("fps", 8), ("sampler", "euler"),
        ("loras", {"a": 1}), ("vae_tiling", True), ("strength", 0.5),
    ):  # fmt: skip
        with pytest.raises(TypeError, match=f"option '{key}' is for .*this one makes sounds$"):
            _class(ext=".wav", options={key: value})
    assert _unfit(_class(ext=".wav", options={"extra": {"num_waveforms_per_prompt": 2}})) == [
        "Agent 'a' sets options['extra']['num_waveforms_per_prompt'], which wfpy sets itself.",
        "  Remove it, and use one output port for each sound instead.",
    ]
    assert _unfit(_class(options={"extra": {"audio_end_in_s": 2}})) == [
        "Agent 'a' sets options['extra']['audio_end_in_s'], which is for sound, and it makes "
        "pictures.",
        "  Remove it.",
    ]


def test_an_audio_agent_takes_no_image_input_and_runs_on_local_only() -> None:
    """The image input is the default engine's to refuse, before the run."""
    assert _unfit(_class(ext=".wav", images=("Ref",)))[0] == (
        "Agent 'a' gives its model a picture, and 'm' makes sound from text only."
    )
    with pytest.raises(TypeError, match="a video or audio agent runs on transport='local'"):
        _class(transport="http-media", ext=".wav")
    assert "audio" not in HTTP["kinds"]


def test_vae_tiling_is_a_bool_said_on_by_default() -> None:
    """A video's decode runs out of a GPU of 32 GB untiled at CogVideoX-2b's
    defaults: the schema says the default an agent that gives none has."""
    said = LOCAL["options"]["vae_tiling"]
    assert said == {"type": "bool", "kinds": ["video"], "default": True}
    _class(ext=".mp4", options={"vae_tiling": False})
    for value in (0, 1, "false", None):
        with pytest.raises(TypeError, match=r"option 'vae_tiling' must be true or false"):
            _class(ext=".mp4", options={"vae_tiling": value})


def test_a_sampler_is_for_images_and_its_refusal_on_a_video_says_why() -> None:
    assert LOCAL["options"]["sampler"]["kinds"] == ["image"]
    with pytest.raises(TypeError) as err:
        _class(ext=".mp4", options={"sampler": "euler"})
    assert str(err.value).endswith(
        "option 'sampler' is for image agents, and this one makes videos: a video model takes "
        "no sampler of wfpy's table in this version: Wan's, LTX's and Sana's schedulers are of "
        "flow matching, and CogVideoX's shifts its noise schedule (snr_shift_scale), which "
        "every scheduler of the table drops"
    )
    # The host refuses one in the same words.
    assert gen._ONE_KIND_WHY["video"]["sampler"] == driver._NO_SAMPLER


def test_loras_on_a_video_are_refused_with_the_reason() -> None:
    with pytest.raises(TypeError) as err:
        _class(ext=".mp4", options={"loras": {"style": 1.0}})
    assert str(err.value).endswith(
        "option 'loras' is for image agents, and this one makes videos: the engine loads LoRAs "
        "into image models only in this version: its check that a LoRA is taken whole (the "
        "layers its file has weights for, counted against the layers that took it) is held to "
        "image pipelines, and to no video model's transformer"
    )
    assert gen._ONE_KIND_WHY["video"]["loras"] == driver._NO_VIDEO_LORA


@pytest.mark.parametrize(
    ("ext", "key", "said"),
    [
        # An argument of one kind's call, on an agent of the other kind:
        # not an option it would refuse.
        (".png", "num_frames", "which is for video, and it makes pictures."),
        (".png", "frame_rate", "which is for video, and it makes pictures."),
        (".mp4", "num_images_per_prompt", "which is for pictures, and it makes video."),
        # An argument of the agent's own kind: the option to use instead.
        (".mp4", "num_frames", "Remove it, and use options['frames'] instead."),
        (
            ".png",
            "num_images_per_prompt",
            "Remove it, and use one output port for each image instead.",
        ),
    ],
)
def test_an_owned_argument_in_extra_is_said_for_the_agent_s_kind(
    ext: str, key: str, said: str
) -> None:
    reason, fix = _unfit(_class(ext=ext, options={"extra": {key: 2}}))
    assert reason.startswith(f"Agent 'a' sets options['extra']['{key}'], which ")
    assert said in (reason.partition("], ")[2], fix.strip())


@pytest.mark.parametrize(
    ("transport", "key"),
    [
        (t, key)
        for t in GENERATION
        for key in sorted(set(gen.OPTIONS) - set(FEATURE["transports"][t]["options"]))
    ],
)
def test_an_option_a_transport_does_not_list_is_refused(transport: str, key: str) -> None:
    # An option of the transport for a kind it does not make (frames on
    # http-media) is refused for the kind.
    with pytest.raises(TypeError, match=f"no option '{key}'|option '{key}' is for video"):
        _class(transport=transport, options={key: 1})


def test_a_size_is_bounded_and_an_mp4_s_a_multiple() -> None:
    said = LOCAL["options"]["size"]
    _class(options={"size": f"{said['maxSide']}x8"})
    with pytest.raises(TypeError, match="at most"):
        _class(options={"size": f"{said['maxSide'] + 1}x8"})
    multiple = said["multipleOf"][".mp4"]
    _class(ext=".mp4", options={"size": f"{multiple * 4}x{multiple * 2}"})
    with pytest.raises(TypeError, match=f"multiple of {multiple}"):
        _class(ext=".mp4", options={"size": f"{multiple * 4 + 1}x{multiple * 2}"})


def test_the_roles_offered_are_those_a_run_takes() -> None:
    said = LOCAL["options"]["roles"]
    assert said["roles"] == ["reference", "mask", "video", "sound"]
    assert said["kinds"] == ["image", "video", "audio"]
    for ext, role in said["byExtension"].items():
        port = {"P": Port[File](direction="in", ext=ext)}
        assert gen.given_roles(port, {}) == {"P": role}
    for role in ("video", "sound"):
        _class(images=("Any",), ext=".wav", options={"roles": {"Any": role}})
    served = FEATURE["transports"]["http-media"]["options"]["roles"]
    assert served["roles"] == ["reference", "mask"] and served["kinds"] == ["image"]
    assert set(served["byExtension"].values()) == {"reference"}
    _class(images=("Ref",), options={"roles": {"Ref": "reference"}})
    _class(images=("Ref", "Mask"), options={"roles": {"Ref": "reference", "Mask": "mask"}})
    assert said["needs"] == {"mask": "reference"}
    with pytest.raises(TypeError, match="'mask' needs one with 'reference'"):
        _class(images=("Mask",), options={"roles": {"Mask": "mask"}})
    for role in sorted(set(gen.ROLES) - set(said["roles"])):
        with pytest.raises(TypeError, match=f"the role '{role}'"):
            _class(images=("Ref", "Other"), options={"roles": {"Ref": "reference", "Other": role}})


def test_strength_needs_a_reference_and_negative_prompt_is_a_template() -> None:
    assert LOCAL["options"]["strength"]["needsRole"] == "reference"
    with pytest.raises(TypeError, match="option 'strength'"):
        _class(options={"strength": 0.5})
    assert LOCAL["options"]["negative_prompt"]["template"] is True
    _class(options={"negative_prompt": "not {in.Subject}"})
    with pytest.raises(TypeError, match="negative_prompt"):
        _class(options={"negative_prompt": "{out.Image}"})


# ── http-media: what its dialects take ───────────────────────────────────


def test_http_media_makes_images_only() -> None:
    assert list(HTTP["kinds"]) == ["image"]
    assert HTTP["kinds"]["image"] == LOCAL["kinds"]["image"]
    for ext in gen.VIDEO_EXTS:
        with pytest.raises(TypeError, match="makes images in this version"):
            _class(transport="http-media", ext=ext)
    assert all(said["kinds"] == ["image"] for said in HTTP["options"].values())


def test_api_is_one_of_the_dialects_said() -> None:
    from wfpy._http_media_runtime import DIALECTS

    said = HTTP["options"]["api"]
    assert said["values"] == list(DIALECTS) and said["default"] == "openai"
    assert set(HTTP["dialects"]) == set(DIALECTS)
    for name in said["values"]:
        _class(transport="http-media", options={"api": name})
    for other in ("OpenAI", "comfyui", "", "vllm"):
        with pytest.raises(TypeError, match="option 'api' must be one of"):
            _class(transport="http-media", options={"api": other})


def test_extra_on_http_media_refuses_the_keys_said() -> None:
    said = HTTP["options"]["extra"]
    assert said["type"] == "table"
    for key in said["refusedKeys"]:
        with pytest.raises(TypeError, match=r"is a field the transport writes itself"):
            _class(transport="http-media", options={"extra": {key: 1}})
    _class(transport="http-media", options={"extra": {"user": "x", "response_format": "url"}})
    with pytest.raises(TypeError, match="not a JSON value"):
        _class(transport="http-media", options={"extra": {"x": float("nan")}})
    # A dialect's own fields of an option, when the decorator names it.
    for api, dialect in HTTP["dialects"].items():
        for field in dialect["ownedFields"]:
            with pytest.raises(TypeError, match=rf"the field api='{api}' gives options\["):
                _class(transport="http-media", options={"api": api, "extra": {field: 1}})


_DIALECT_VALUES = {
    "size": "64x64",
    "steps": 4,
    "seed": 3,
    "negative_prompt": "blur",
    "guidance": 5.0,
    "quality": "low",
    "background": "opaque",
    "moderation": "low",
    "output_compression": 50,
}


@pytest.mark.parametrize("api", list(HTTP["dialects"]))
@pytest.mark.parametrize("route", ["generations", "edits"])
def test_a_dialect_named_refuses_what_its_route_does_not_take(api: str, route: str) -> None:
    """Each option said not taken by a dialect's route is refused when the
    decorator names the dialect; each other one is taken; a mask, and an
    extension, as said."""
    said = HTTP["dialects"][api][route]
    images = ("Ref",) if route == "edits" else ()
    for option, value in _DIALECT_VALUES.items():
        options = {"api": api, option: value}
        if option in said["notTaken"]:
            with pytest.raises(TypeError, match=f"option '{option}' is not taken by api='{api}'"):
                _class(transport="http-media", images=images, options=options)
        else:
            _class(transport="http-media", images=images, options=options)
        # Without the dialect named, the class is taken: the firing checks.
        _class(transport="http-media", images=images, options={option: value})
    for ext in gen.IMAGE_EXTS:
        if ext in said["extensions"]:
            _class(transport="http-media", images=images, ext=ext, options={"api": api})
        else:
            with pytest.raises(TypeError, match=f"api='{api}' {route} make"):
                _class(transport="http-media", images=images, ext=ext, options={"api": api})
    if route == "edits":
        masked = {"api": api, "roles": {"Ref": "reference", "Mask": "mask"}}
        if said["mask"]:
            _class(transport="http-media", images=("Ref", "Mask"), options=masked)
        else:
            with pytest.raises(TypeError, match="takes no mask"):
                _class(transport="http-media", images=("Ref", "Mask"), options=masked)
