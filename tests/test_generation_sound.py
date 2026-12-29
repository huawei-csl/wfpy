"""A sound from a prompt on the diffusers engine, against the stand-ins:
Stable Audio Open's pipeline (``StableAudioPipeline``), as diffusers 0.43
runs it (`tests/manual/check_real_model.py --drift` holds the stand-in to
it). One call for each output port, each with its own seed; the sound's
length from ``options["seconds"]``; a .wav written by the standard library,
a .flac, .mp3 or .ogg by the host's ffmpeg (imageio-ffmpeg's); a sound of
numbers that are not finite, or of silence, refused; the cancel through the
pipeline's older ``callback``; torchsde, which its scheduler needs, said
before any weight; and a gated repository's words."""

from __future__ import annotations

import json
import struct
import wave
from pathlib import Path
from typing import Any

import pytest

import test_generation_diffusers as diffusers_tests
from test_generation_diffusers import (
    COMMIT,
    STUBS,
    _cli,
    _events,
    _load,
    _project,
    _run,
    _safetensors,
    _stub_host,
    _subjects,
    _venv,
)
from wfpy import File, Port, agent, connect, workflow
from wfpy import _generation_runtime as gen
from wfpy._model_host_client import ModelHostError

stub_python = diffusers_tests.stub_python
_user_connectors_file = diffusers_tests._user_connectors_file
_no_host_interpreter_from_the_tester = diffusers_tests._no_host_interpreter_from_the_tester
FFMPEG = str(STUBS / "bin" / "ffmpeg")


def _audio_pipeline(root: Path, *, vae: dict[str, Any] | None = None) -> Path:
    """Stable Audio Open's folder as its repository lays it out: the
    components its model_index.json names (its projection model a class of
    ``diffusers.pipelines.stable_audio``, its scheduler the one torchsde
    runs), each folder's config and safetensors weights, a T5 tokenizer
    with its tokenizer.json. The VAE's config is 44.1 kHz stereo, the
    transformer's ``sample_size`` 1024: 47.55 s at most, as the real one."""
    index = {
        "_class_name": "StableAudioPipeline",
        "_diffusers_version": "0.43.0",
        "projection_model": ["stable_audio", "StableAudioProjectionModel"],
        "scheduler": ["diffusers", "CosineDPMSolverMultistepScheduler"],
        "text_encoder": ["transformers", "T5EncoderModel"],
        "tokenizer": ["transformers", "T5TokenizerFast"],
        "transformer": ["diffusers", "StableAudioDiTModel"],
        "vae": ["diffusers", "AutoencoderOobleck"],
    }
    root.mkdir(parents=True, exist_ok=True)
    (root / "model_index.json").write_text(json.dumps(index))
    configs = {
        "transformer": {"sample_size": 1024},
        "vae": {"sampling_rate": 44100, "downsampling_ratios": [2, 4, 4, 8, 8],
                "audio_channels": 2, **(vae or {})},
        "projection_model": {"min_value": 0, "max_value": 512},
        "text_encoder": {},
    }  # fmt: skip
    weights = {"transformer": 4, "vae": 1, "projection_model": 1, "text_encoder": 1}
    for part, config in configs.items():
        (root / part).mkdir(exist_ok=True)
        (root / part / "config.json").write_text(json.dumps(config))
        name = (
            "model.safetensors" if part == "text_encoder" else "diffusion_pytorch_model.safetensors"
        )
        _safetensors(root / part / name, weights[part])
    (root / "tokenizer").mkdir(exist_ok=True)
    (root / "tokenizer" / "spiece.model").write_bytes(b"\x0a\x0bsentencepiece")
    (root / "tokenizer" / "tokenizer.json").write_text("{}")
    (root / "scheduler").mkdir(exist_ok=True)
    (root / "scheduler" / "scheduler_config.json").write_text(json.dumps({"sigma_max": 500}))
    return root


def _audio_model(tmp_path: Path, name: str = "sao", table: str = "", **layout: Any) -> str:
    folder = _audio_pipeline(tmp_path / "models" / name, **layout)
    return f"[models.{name}]\nmodel = {json.dumps(str(folder))}\n{table}\n"


def _audio_load(folder: Path, **fields: Any) -> dict[str, Any]:
    return _load(folder, kind="audio", variant=None, **fields)


def _sound_request(
    tmp_path: Path, folder: Path, options: dict[str, Any], exts: tuple[str, ...] = (".wav",)
) -> dict[str, Any]:
    return {
        "op": "generate",
        "key": str(folder),
        "label": "a",
        "prompt": "rain on a tin roof",
        "negativePrompt": "Low quality.",
        "options": options,
        "outputs": [
            {"port": f"S{n}", "ext": ext, "seed": 7 + n, "path": str(tmp_path / f"s{n}{ext}")}
            for n, ext in enumerate(exts)
        ],
    }


def _sound_agent(model: str = "sao", exts: tuple[str, ...] = (".wav",), **kwargs: Any) -> Any:
    ports = {f"Sound{n or ''}": Port[File](direction="out", ext=ext) for n, ext in enumerate(exts)}
    ports["Subject"] = Port[str](direction="in")
    made = type("Foley", (), {"Ports": type("Ports", (), ports)})
    return agent(prompt="{in.Subject}", transport="local", model=model, **kwargs)(made)


def _sound_flow(maker: Any, exts: tuple[str, ...] = (".wav",)) -> Any:
    Subjects = _subjects("rain on a tin roof")
    names = [f"Sound{n or ''}" for n in range(len(exts))]

    @workflow(outputs={name: File for name in names})
    def sounds() -> None:
        s, f = Subjects(), maker()
        connect(s.Out, f.Subject)
        for name in names:
            connect(getattr(f, name), name)

    return sounds


#: A flow file of one sound agent on the model ``sao``.
SOUND_FLOW = (
    "from wfpy import File, Port, agent, connect, workflow\n\n\n"
    '@agent(prompt="rain", transport="local", model="sao", options={"seconds": 2})\n'
    "class Sound:\n    class Ports:\n"
    '        Sound = Port[File](direction="out", ext=".wav")\n\n\n'
    '@workflow(outputs={"Sound": File})\n'
    'def sounds():\n    s = Sound()\n    connect(s.Sound, "Sound")\n'
)


def _wav(path: str | Path) -> dict[str, Any]:
    """A WAV's rate, channels, frames, its loudest sample, and the facts of
    its ``LIST``/``INFO``/``ICMT`` chunk."""
    with wave.open(str(path), "rb") as read:
        frames = read.readframes(read.getnframes())
        said = {
            "rate": read.getframerate(),
            "channels": read.getnchannels(),
            "width": read.getsampwidth(),
            "frames": read.getnframes(),
        }
    samples = struct.unpack(f"<{len(frames) // 2}h", frames)
    said["loudest"] = max(abs(v) for v in samples)
    data = Path(path).read_bytes()
    assert struct.unpack("<I", data[4:8])[0] == len(data) - 8
    at = data.index(b"ICMT")
    (length,) = struct.unpack("<I", data[at + 4 : at + 8])
    said["facts"] = json.loads(data[at + 8 : at + 8 + length].rstrip(b"\x00"))
    return said


def test_a_sound_agent_makes_one_sound_per_port_each_with_its_seed(
    tmp_path: Path, stub_python: str, capsys: pytest.CaptureFixture[str]
) -> None:
    """One call of Stable Audio's pipeline for each output port: its length
    in ``audio_end_in_s``, its steps, guidance and negative prompt, one
    waveform, its own seed, a tensor out, the cancel's callback after every
    step. A .wav of the call's channels at the VAE's rate, 16-bit, with the
    generation's facts in its comment; a .flac through the host's ffmpeg.
    The run's line says each sound's length, rate and channels."""
    source = _project(tmp_path, stub_python, _audio_model(tmp_path), IMAGEIO_FFMPEG_EXE=FFMPEG)
    exts = (".wav", ".flac")
    options = {"seconds": 1.5, "steps": 3, "guidance": 6.5, "seed": 40,
               "negative_prompt": "Low quality."}  # fmt: skip
    out = _run(_sound_flow(_sound_agent(exts=exts, options=options), exts), tmp_path, source)
    wav = _wav(out["Sound"][0])
    assert {k: wav[k] for k in ("rate", "channels", "width", "frames")} == {
        "rate": 44100, "channels": 2, "width": 2, "frames": 66150,
    }  # fmt: skip
    assert 0.45 * 32767 < wav["loudest"] <= 0.5 * 32767 + 1
    calls = _events(tmp_path, "pipe.call")
    seeds = [c["seeds"][0] for c in calls]
    assert len(set(seeds)) == 2
    assert wav["facts"]["seed"] == seeds[0] and wav["facts"]["prompt"] == "rain on a tin roof"
    assert wav["facts"]["seconds"] == 1.5 and wav["facts"]["steps"] == 3
    flac = Path(out["Sound1"][0]).read_bytes()
    assert flac.startswith(b"fLaC")
    encoded = json.loads(flac[4:])
    assert (encoded["rate"], encoded["channels"], encoded["frames"]) == (44100, 2, 66150)
    assert json.loads(encoded["comment"])["seed"] == seeds[1]
    assert {(c["seconds"], c["steps"], c["guidance"], c["waveforms"]) for c in calls} == {
        (1.5, 3, 6.5, 1)
    }
    assert {(c["negative_prompt"], c["output_type"], c["callback"], c["callback_steps"])
            for c in calls} == {("Low quality.", "pt", True, 1)}  # fmt: skip
    [ffmpeg] = _events(tmp_path, "ffmpeg")
    assert ffmpeg["argv"][ffmpeg["argv"].index("-metadata") + 1].startswith("comment={")
    # No part of the writer is left beside the sounds.
    assert (
        sorted(p.name for p in Path(out["Sound"][0]).parent.iterdir() if p.name.startswith("."))
        == []
    )
    said = capsys.readouterr().out
    assert f"generated Sound: 1.5 s, 44100 Hz, stereo, seed {seeds[0]}," in said
    assert f"generated Sound1: 1.5 s, 44100 Hz, stereo, seed {seeds[1]}," in said


def test_a_sound_without_seconds_is_the_pipelines_own_length(
    tmp_path: Path, stub_python: str
) -> None:
    """No ``audio_end_in_s`` given: the pipeline's longest, its
    transformer's ``sample_size`` of its VAE's hops, 47.55 s here as Stable
    Audio Open's; its default steps (100) are the steps said."""
    folder = _audio_pipeline(tmp_path / "models" / "sao")
    with _stub_host(tmp_path, stub_python) as host:
        host.request(_audio_load(folder), timeout=60)
        reply = host.request(_sound_request(tmp_path, folder, {"steps": 2}), timeout=60)
    [item] = reply["outputs"]
    # diffusers cuts the waveform at int(audio_end_in_s * rate) samples.
    made = int(1024 * 2048 / 44100 * 44100) / 44100
    assert (item["seconds"], item["sampleRate"], item["channels"]) == (round(made, 6), 44100, 2)
    assert reply["steps"] == 2 and reply["pipeline"] == "StableAudioPipeline"
    [call] = _events(tmp_path, "pipe.call")
    assert call["seconds"] == pytest.approx(1024 * 2048 / 44100)


def test_a_sound_longer_than_the_model_makes_is_refused_in_its_words(
    tmp_path: Path, stub_python: str
) -> None:
    """Past the model's longest, the pipeline's own check refuses it before
    its first step (``bad-options``, the model kept); past wfpy's bound,
    the engine refuses it before the call."""
    folder = _audio_pipeline(tmp_path / "models" / "sao")
    with _stub_host(tmp_path, stub_python) as host:
        host.request(_audio_load(folder), timeout=60)
        with pytest.raises(ModelHostError) as long:
            host.request(_sound_request(tmp_path, folder, {"seconds": 60}), timeout=60)
        with pytest.raises(ModelHostError) as past:
            host.request(_sound_request(tmp_path, folder, {"seconds": 601}), timeout=60)
        kept = host.request(
            _sound_request(tmp_path, folder, {"seconds": 0.5, "steps": 1}), timeout=60
        )
    assert long.value.code == "bad-options"
    assert (
        "StableAudioPipeline refused the options: The total audio length requested (60.0s) "
        "is longer than the model maximum possible length (47.55" in str(long.value)
    )
    assert past.value.code == "bad-options"
    assert (
        "options['seconds'] is 601, and wfpy writes a sound of more than 0 and at most 600 "
        "seconds" in str(past.value)
    )
    assert kept["outputs"][0]["seconds"] == 0.5
    assert len(_events(tmp_path, "from_pretrained")) == 1


@pytest.mark.parametrize(("kind", "said"), [("nan", "numbers that are not finite"),
                                            ("silent", "silence")])  # fmt: skip
def test_a_sound_of_numbers_not_finite_or_of_silence_is_not_delivered(
    tmp_path: Path, stub_python: str, kind: str, said: str
) -> None:
    folder = _audio_pipeline(tmp_path / "models" / "sao")
    with _stub_host(tmp_path, stub_python, WFPY_STUB_SOUND=kind) as host:
        host.request(_audio_load(folder), timeout=60)
        with pytest.raises(ModelHostError) as err:
            host.request(_sound_request(tmp_path, folder, {"seconds": 1, "steps": 1}), timeout=60)
    assert err.value.code == "blank-output"
    assert f"output port 'S0' got {said} from the model, and it was not delivered" in str(err.value)
    assert 'set dtype = "float32" in [models.' in str(err.value)
    assert not list(tmp_path.glob("s*.wav")) and not list(tmp_path.glob(".s*"))


def test_a_compressed_sound_needs_the_hosts_ffmpeg_and_a_wav_does_not(
    tmp_path: Path, stub_python: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A .mp3 on a host whose imageio-ffmpeg finds no ffmpeg is refused
    before any step (``engine-missing``) in words that name the install and
    the .wav; a .wav is written; an ffmpeg that fails leaves no file."""
    monkeypatch.delenv("IMAGEIO_FFMPEG_EXE", raising=False)
    folder = _audio_pipeline(tmp_path / "models" / "sao")
    with _stub_host(tmp_path, stub_python, WFPY_STUB_NO_FFMPEG=1) as host:
        host.request(_audio_load(folder), timeout=60)
        with pytest.raises(ModelHostError) as missing:
            host.request(
                _sound_request(tmp_path, folder, {"seconds": 1}, (".wav", ".mp3")), timeout=60
            )
        steps = len(_events(tmp_path, "pipe.step"))
        host.request(_sound_request(tmp_path, folder, {"seconds": 1, "steps": 1}), timeout=60)
    assert missing.value.code == "engine-missing"
    assert "cannot write a .mp3 file: it has no ffmpeg. Install it with: " in str(missing.value)
    assert "-m pip install imageio-ffmpeg, or give the output port the extension .wav" in str(
        missing.value
    )
    assert steps == 0
    with _stub_host(
        tmp_path, stub_python, IMAGEIO_FFMPEG_EXE=FFMPEG, WFPY_STUB_FFMPEG_FAILS=1
    ) as host:
        host.request(_audio_load(folder), timeout=60)
        with pytest.raises(ModelHostError) as failed:
            host.request(
                _sound_request(tmp_path, folder, {"seconds": 1, "steps": 1}, (".wav", ".ogg")),
                timeout=60,
            )
    assert failed.value.code == "failed"
    assert "the host's ffmpeg could not write a .ogg file" in str(failed.value)
    assert "Detail: ffmpeg ended with 1: " in str(failed.value)
    assert not list(tmp_path.glob("s1.*")) and not list(tmp_path.glob(".s*"))
    # The generation delivers every sound or none: the .wav is gone too.
    assert not (tmp_path / "s0.wav").exists()


def test_a_sound_is_cancelled_at_the_end_of_a_step(tmp_path: Path, stub_python: str) -> None:
    """The cancel reaches the pipeline through its older ``callback`` (it
    has no ``callback_on_step_end``): the generation ends at the next step,
    nothing is written, and the model stays loaded."""
    folder = _audio_pipeline(tmp_path / "models" / "sao")
    with _stub_host(tmp_path, stub_python, WFPY_STUB_STEP_S=0.05) as host:
        host.request(_audio_load(folder), timeout=60)
        rid = host.submit(_sound_request(tmp_path, folder, {"seconds": 1, "steps": 100_000}))
        assert host.wait_for_event("step", 2, timeout=60)
        host.cancel(rid)
        with pytest.raises(ModelHostError) as stopped:
            host.wait(rid, 30)
        host.forget(rid)
        host.request(_sound_request(tmp_path, folder, {"seconds": 1, "steps": 1}), timeout=60)
    assert stopped.value.code == "cancelled"
    assert len(_events(tmp_path, "from_pretrained")) == 1


def test_a_sound_model_without_torchsde_is_said_before_any_weight(
    tmp_path: Path, tmp_path_factory: pytest.TempPathFactory
) -> None:
    """Stable Audio Open's scheduler runs on torchsde, which diffusers
    guards: without it the library makes a stand-in of the class that
    raises at the load. The load says it (``engine-missing``) before any
    weight is read, naming the scheduler, and the install line."""
    python = _venv(tmp_path_factory.mktemp("no-torchsde") / "venv", stubs=True, torchsde=False)
    folder = _audio_pipeline(tmp_path / "models" / "sao")
    with _stub_host(tmp_path, python) as host:
        with pytest.raises(ModelHostError) as err:
            host.request(_audio_load(folder), timeout=60)
    assert err.value.code == "engine-missing"
    assert "torchsde" in str(err.value)
    assert "CosineDPMSolverMultistepScheduler" in str(err.value)
    assert f"{python} -m pip install torchsde" in str(err.value)
    assert _events(tmp_path, "from_pretrained") == []


def test_a_picture_agent_on_a_sound_model_and_a_sound_agent_on_a_picture_model_are_told(
    tmp_path: Path, stub_python: str
) -> None:
    """The kind of the agent's ports against the class the model names,
    before any weight: each told what it names and what to give."""
    sound = _audio_pipeline(tmp_path / "models" / "sao")
    picture = diffusers_tests._pipeline(tmp_path / "models" / "m")
    with _stub_host(tmp_path, stub_python) as host:
        for request, said in (
            (_load(sound, variant=None),
             "it is a sound model (StableAudioPipeline), and the agent's output ports are "
             "images: give the agent audio output ports (.wav, .flac, .mp3, .ogg)"),
            (_audio_load(picture),
             "the agent's output ports are sounds, but this is an image model "
             "(StableDiffusionXLPipeline). Give the agent a sound model, or output ports of "
             "images."),
        ):  # fmt: skip
            with pytest.raises(ModelHostError) as err:
                host.request(request, timeout=60)
            assert err.value.code == "unsupported-pipeline"
            assert said in str(err.value), str(err.value)
    assert _events(tmp_path, "from_pretrained") == []


def test_a_gated_sound_model_says_what_to_do_and_never_the_token(
    tmp_path: Path, stub_python: str, monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    """Stable Audio Open is gated: without a token, the run's download says
    to accept the licence on the model's page and to name a token variable
    in the table (``no-access``); with ``token_env`` naming a token the hub
    refuses, that the account has not accepted it. The token's value is in
    no message; ``wfpy models inspect`` says the same with ``--token-env``."""
    repo = tmp_path / "hub" / "stabilityai--stable-audio-open-1.0"
    _audio_pipeline(repo / "files")
    (repo / "commit").write_text(COMMIT)
    (repo / "gated").write_text("")
    table = '[models.sao]\nmodel = "stabilityai/stable-audio-open-1.0"\n'
    page = "https://huggingface.co/stabilityai/stable-audio-open-1.0"
    for token_env in ("", "WFPY_TEST_SAO_TOKEN"):
        source = _project(
            tmp_path, stub_python,
            table + (f'token_env = "{token_env}"\n' if token_env else ""),
            download=True, WFPY_TEST_SAO_TOKEN="hf_not_accepted", WFPY_STUB_TOKEN="hf_accepted",
        )  # fmt: skip
        with pytest.raises(ModelHostError) as err:
            _run(_sound_flow(_sound_agent(options={"seconds": 1})), tmp_path, source)
        said = str(err.value)
        assert err.value.code == "no-access", said
        assert "hf_not_accepted" not in said and "hf_accepted" not in said
        if token_env:
            assert (
                f"The hub refused the token in {token_env} for the model "
                f"stabilityai/stable-audio-open-1.0. The account that token belongs to has not "
                f"accepted the model's licence, or the token cannot read it. Open {page} while "
                "signed in as that account, and accept the licence. Then try again."
            ) in said
        else:
            assert (
                "The model stabilityai/stable-audio-open-1.0 is gated: the hub gives its files "
                "only to an account that accepted its licence, and wfpy sent no token. Open "
                f"{page} while signed in, and accept the licence. Then make a read token at "
                "https://huggingface.co/settings/tokens, put it in a variable of the host's "
                "environment (HF_TOKEN, for example), and name that variable in the model's "
                'table: token_env = "HF_TOKEN".'
            ) in said
    Path(source).write_text(SOUND_FLOW)
    capsys.readouterr()
    status = _cli(monkeypatch, "models", "needed", source, "--sizes", "--json")
    needed = capsys.readouterr()
    assert status == 0
    [row] = json.loads(needed.out)["needed"]
    assert row["refusedUnread"].startswith(
        "the hub's files were not read. The hub refused the token in WFPY_TEST_SAO_TOKEN"
    )
    assert "hf_not_accepted" not in needed.out + needed.err
    assert _cli(monkeypatch, "models", "inspect", "stabilityai/stable-audio-open-1.0",
                "--workspace", str(Path(source).parent), "--json") == 0  # fmt: skip
    inspected = json.loads(capsys.readouterr().out)
    assert inspected["access"] == "refused" and inspected["verdict"] == "unknown"
    assert "give its name to --token-env: --token-env HF_TOKEN" in inspected["reason"]


def test_sound_is_available_on_the_diffusers_engine_in_the_sidecars_feature() -> None:
    kinds = gen.agent_transports()["transports"]["local"]["kinds"]
    assert kinds["audio"] == {
        "status": "available",
        "extensions": [".wav", ".flac", ".mp3", ".ogg"],
        **{k: v for k, v in kinds["audio"].items() if k not in ("status", "extensions")},
    }
    assert "note" not in kinds["audio"]


def test_the_stand_in_ffmpeg_is_run_by_its_path() -> None:
    """The writer runs ffmpeg by the path imageio-ffmpeg gives: the
    stand-in is a script the host's interpreter need not run."""
    assert Path(FFMPEG).stat().st_mode & 0o111
    assert Path(FFMPEG).read_text().startswith("#!/usr/bin/env python3\n")
