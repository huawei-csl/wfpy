"""A sound from a prompt on the diffusers engine, against the stand-ins:
Stable Audio Open's pipeline (``StableAudioPipeline``), as diffusers 0.43
runs it (`engines/diffusers/tests/manual/check_real_model.py --drift` holds the stand-in to
it). One call for each output port, each with its own seed; the sound's
length from ``options["seconds"]``; a .wav written by the standard library,
a .flac, .mp3 or .ogg by the host's ffmpeg (imageio-ffmpeg's); a sound of
numbers that are not finite, or of silence, refused; the cancel through the
pipeline's older ``callback``; torchsde, which its scheduler needs, said
before any weight; and a gated repository's words."""

from __future__ import annotations

import json
import struct
import time
import wave
from pathlib import Path
from typing import Any

import pytest

import diffusers_engine
import test_generation_diffusers as diffusers_tests
from test_generation_diffusers import (
    COMMIT,
    STUBS,
    _cli,
    _events,
    _load,
    _persons_host,
    _project,
    _run,
    _safetensors,
    _stub_host,
    _subjects,
    _until,
    _venv,
)
from wfpy import File, Port, agent, connect, workflow
from wfpy import _generation_runtime as gen
from wfpy._failure_fields import fields_of
from wfpy._model_host_client import ModelHostError

driver = diffusers_engine.code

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
        "name": "m",
        "kind": "audio",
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


def test_a_cancel_between_two_sounds_starts_no_call_of_the_next(
    tmp_path: Path, stub_python: str
) -> None:
    """It comes as the first is written, after that call's last step. The next
    call's first step would end it too, once the model had begun again."""
    folder, gate = _audio_pipeline(tmp_path / "models" / "a"), tmp_path / "gate"
    gate.mkdir()
    held = {"WFPY_STUB_GATE": gate, "WFPY_STUB_GATED": "write-1"}
    with _stub_host(tmp_path, stub_python, **held) as host:
        host.request(_audio_load(folder), timeout=60)
        rid = host.submit(_sound_request(tmp_path, folder, {"steps": 2}, (".wav", ".wav")))
        deadline = time.monotonic() + 60
        while not (gate / "write-1.reached").exists() and time.monotonic() < deadline:
            time.sleep(0.02)
        host.cancel(rid)
        # A second request answered: the cancel, sent before it, is there.
        host.request(_audio_load(folder), timeout=60)
        (gate / "write-1.open").touch()
        with pytest.raises(ModelHostError) as err:
            host.wait(rid, 30)
        host.forget(rid)
    assert err.value.code == "cancelled"
    assert len(_events(tmp_path, "pipe.call")) == 1
    assert not (tmp_path / "s0.wav").exists() and not (tmp_path / "s1.wav").exists()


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
    assert reply["steps"] == 2
    [call] = _events(tmp_path, "pipe.call")
    assert call["seconds"] == pytest.approx(1024 * 2048 / 44100)


def test_a_sound_longer_than_the_model_makes_is_refused_in_its_words(
    tmp_path: Path, stub_python: str
) -> None:
    """Past the model's longest (its configs': 47.55 s), and past wfpy's
    bound, the engine refuses it before the call (``bad-options``, the
    model kept), in words that say the most and what to ask for."""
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
    assert str(long.value).startswith(
        "the model makes at most 47.55 seconds of sound, and the agent asks for 60 "
        "(options['seconds']). Ask for 47.55 or less. Detail: its transformer's sample_size "
        "1024 times its VAE's hop length 2048, over its sampling rate 44100"
    ), str(long.value)
    assert past.value.code == "bad-options"
    assert str(past.value).startswith(
        "the agent asks for 601 seconds of sound (options['seconds']). wfpy makes more than 0 "
        "and at most 600. Ask for 600 or less."
    ), str(past.value)
    assert kept["outputs"][0]["seconds"] == 0.5
    assert len(_events(tmp_path, "pipe.call")) == 1
    assert len(_events(tmp_path, "from_pretrained")) == 1


@pytest.mark.parametrize(("kind", "dtype", "said"), [
    ("nan", "float16", "the model broke down at float16 for output 'S0', so nothing was saved. "
                       'Set dtype = "float32" in [models.'),
    ("nan", "float32", "the model broke down at float32 for output 'S0', so nothing was saved. "
                       "Try another prompt or seed. The model stays loaded."),
    ("silent", "float16", "the model made only silence for output 'S0', so nothing was saved. Try "
                          'another prompt or seed. If it happens every time, set dtype = '
                          '"float32" in [models.'),
    ("silent", "float32", "the model made only silence for output 'S0', so nothing was saved. Try "
                          "another prompt or seed. The model stays loaded."),
])  # fmt: skip
def test_a_sound_of_numbers_not_finite_or_of_silence_is_not_delivered(
    tmp_path: Path, stub_python: str, kind: str, dtype: str, said: str
) -> None:
    """Numbers that are not finite are a breakdown at the model's dtype
    (float32 is the cure, unless it is float32 already); silence is first a
    prompt or a seed's, and the dtype only if it comes every time."""
    folder = _audio_pipeline(tmp_path / "models" / "sao")
    with _stub_host(tmp_path, stub_python, WFPY_STUB_SOUND=kind) as host:
        host.request(_audio_load(folder, dtype=dtype), timeout=60)
        with pytest.raises(ModelHostError) as err:
            host.request(_sound_request(tmp_path, folder, {"seconds": 1, "steps": 1}), timeout=60)
    assert err.value.code == "blank-output"
    assert str(err.value).startswith(said), str(err.value)
    assert not list(tmp_path.glob("s*.wav")) and not list(tmp_path.glob(".s*"))


def test_a_sound_that_runs_out_of_memory_releases_its_model(
    tmp_path: Path, stub_python: str
) -> None:
    folder = _audio_pipeline(tmp_path / "models" / "sao")
    with _stub_host(tmp_path, stub_python, WFPY_STUB_OOM="generate") as host:
        host.request(_audio_load(folder), timeout=60)
        with pytest.raises(ModelHostError) as err:
            host.request(_sound_request(tmp_path, folder, {"steps": 2}), timeout=60)
    assert err.value.code == "out-of-memory"
    assert err.value.released
    # Of a sound: no size is one of its options, and it runs in float16.
    assert str(err.value).endswith(
        "Give the host more memory, ask for fewer seconds, or set an offload in [models.m]."
    ), str(err.value)


@pytest.mark.parametrize("fails", ["oom", "error"])
def test_an_error_as_a_sound_is_written_keeps_the_model(
    tmp_path: Path, stub_python: str, fails: str
) -> None:
    """The pipeline has ended its call: its samples are read for the file."""
    folder = _audio_pipeline(tmp_path / "models" / "sao")
    with _stub_host(tmp_path, stub_python, WFPY_STUB_WRITE_FAILS=fails) as host:
        host.request(_audio_load(folder), timeout=60)
        with pytest.raises(ModelHostError) as err:
            host.request(_sound_request(tmp_path, folder, {"steps": 2}), timeout=60)
        assert not list(tmp_path.glob("s*.wav")) and not list(tmp_path.glob(".s*"))
        assert host.request(_sound_request(tmp_path, folder, {"steps": 2}), timeout=60)["outputs"]
    assert err.value.code == ("out-of-memory" if fails == "oom" else "failed")
    assert not err.value.released
    assert len(_events(tmp_path, "from_pretrained")) == 1


def test_a_sound_has_no_name_of_its_own_before_every_sound_is_made(
    tmp_path: Path, stub_python: str
) -> None:
    """While the second port's call is held, the first port's sound is under a
    hidden name; both have their own once both are made. Each says the time of
    its own call, and the steps said are those of one call, the pipeline's own
    where the agent gives none; those of the second call are said past the
    first's."""
    folder = _audio_pipeline(tmp_path / "models" / "sao")
    gate = tmp_path / "gate"
    gate.mkdir()
    out = tmp_path / "out"
    out.mkdir()
    settings = {"WFPY_STUB_GATE": gate, "WFPY_STUB_GATED": "call-2"}

    def names() -> list[str]:
        return sorted(path.name for path in out.iterdir())

    with _stub_host(tmp_path, stub_python, **settings) as host:
        host.request(_audio_load(folder), timeout=60)
        request = _sound_request(out, folder, {"seconds": 0.5}, (".wav", ".wav"))
        steps: list[Any] = []
        made = host.submit(request, on_event=steps.append)
        assert _until(lambda: (gate / "call-2.reached").exists())
        assert names() == [".s0.part.wav"]
        (gate / "call-2.open").touch()
        reply = host.wait(made, 60)
        host.forget(made)
        assert names() == ["s0.wav", "s1.wav"]
    assert [item["path"] for item in reply["outputs"]] == [o["path"] for o in request["outputs"]]
    assert all(type(item["ms"]) is int and item["seconds"] == 0.5 for item in reply["outputs"])
    assert reply["steps"] == 100
    said = [(e["step"], e["steps"]) for e in steps if e["event"] == "step"]
    assert said == [(step, 200) for step in range(1, 201)]


def test_a_sound_whose_decode_fails_releases_its_model(tmp_path: Path, stub_python: str) -> None:
    """A ValueError before the first step is the pipeline's check of the
    options, and one after it is a pipeline that failed, not called again. An
    option no sound has is refused before any call, and the model kept."""
    folder = _audio_pipeline(tmp_path / "models" / "sao")
    with _stub_host(tmp_path, stub_python, WFPY_STUB_SOUND="value") as host:
        host.request(_audio_load(folder), timeout=60)
        with pytest.raises(ModelHostError) as unknown:
            host.request(_sound_request(tmp_path, folder, {"frames": 8}), timeout=60)
        with pytest.raises(ModelHostError) as failed:
            host.request(_sound_request(tmp_path, folder, {"steps": 1}), timeout=60)
    assert (unknown.value.code, unknown.value.released) == ("bad-options", False)
    assert "the diffusers engine takes no option frames for a sound" in str(unknown.value)
    assert (failed.value.code, failed.value.released) == ("failed", True)
    assert "raised ValueError: the decode of the sound failed" in str(failed.value)


def test_a_sound_that_the_disk_refuses_leaves_none_and_keeps_its_model(
    tmp_path: Path, stub_python: str
) -> None:
    """The second port's folder takes no file: the first port's sound, written
    well, is not left either, and the model is not loaded again."""
    folder = _audio_pipeline(tmp_path / "models" / "sao")
    request = _sound_request(tmp_path, folder, {"steps": 1}, (".wav", ".wav"))
    (tmp_path / "shut").mkdir(mode=0o500)
    request["outputs"][1]["path"] = str(tmp_path / "shut" / "s1.wav")
    with _stub_host(tmp_path, stub_python) as host:
        host.request(_audio_load(folder), timeout=60)
        with pytest.raises(ModelHostError, match="PermissionError") as err:
            host.request(request, timeout=60)
        left = [path.name for path in tmp_path.iterdir() if path.suffix == ".wav"]
        host.request(_sound_request(tmp_path, folder, {"steps": 1}, (".wav",)), timeout=60)
    assert (err.value.code, err.value.released, left) == ("failed", False, [])
    assert len(_events(tmp_path, "from_pretrained")) == 1


def test_the_facts_in_a_sound_name_its_model_and_its_steps(
    tmp_path: Path, stub_python: str
) -> None:
    """The model as a person can find it, a repository or a folder, and not the
    name a table of theirs gives it; the steps, the agent having given none."""
    folder = _audio_pipeline(tmp_path / "models" / "sao")
    with _stub_host(tmp_path, stub_python) as host:
        host.request(_audio_load(folder, name="rain"), timeout=60)
        request = {**_sound_request(tmp_path, folder, {"seconds": 0.5}), "name": "rain"}
        [item] = host.request(request, timeout=60)["outputs"]
    facts = _wav(item["path"])["facts"]
    assert (facts["model"], facts["steps"]) == (str(folder), 100)
    # Both names: an editor may read the first, and every file has the second.
    assert item["bytes"] == item["sizeBytes"] == Path(item["path"]).stat().st_size


def test_a_negative_prompt_that_a_sound_did_not_use_is_said(
    tmp_path: Path, stub_python: str, capsys: pytest.CaptureFixture[str]
) -> None:
    table = _audio_model(tmp_path)
    source = _project(tmp_path, stub_python, table)
    options = {"seconds": 0.5, "steps": 1, "guidance": 1.0, "negative_prompt": "hum"}
    _run(_sound_flow(_sound_agent(options=options)), tmp_path, source)
    assert (
        "[wfpy][agent] f: the negative prompt was not used: StableAudioPipeline ran without "
        "classifier-free guidance at guidance 1, and drops the negative prompt without it: raise "
        "options['guidance'] above 1, or remove options['negative_prompt']"
    ) in capsys.readouterr().out


def test_a_compressed_sound_needs_the_hosts_ffmpeg_and_a_wav_does_not(
    tmp_path: Path, stub_python: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A .mp3 on a host whose imageio-ffmpeg finds no ffmpeg is refused
    before any step (``engine-missing``) in words that say how to give it one
    and name the .wav; a .wav is written; an ffmpeg that fails leaves no
    file."""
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
    said = str(missing.value)
    assert "cannot write a .mp3 file: the package imageio-ffmpeg is installed there, and" in said
    # The package is there: to install it again would mend nothing.
    assert "pip install" not in said and "name one with IMAGEIO_FFMPEG_EXE in the host's" in said
    assert "or give the output port the extension .wav, which wfpy writes itself. Detail: " in said
    assert steps == 0
    (tmp_path / "s0.wav").unlink()  # the one that ended well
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
    assert str(failed.value).startswith(
        "the host's ffmpeg could not write the .ogg file for output 'S1', so nothing was saved. "
        "Give the port the extension .wav, which wfpy writes itself."
    ), str(failed.value)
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
             "the model is a sound model (StableAudioPipeline), and the agent's output ports are "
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
            tmp_path, stub_python, table,
            download=True, WFPY_TEST_SAO_TOKEN="hf_not_accepted", WFPY_STUB_TOKEN="hf_accepted",
        )  # fmt: skip
        _persons_host(source, monkeypatch)
        if token_env:
            # Not the hub's own variable: the person's own file names it.
            with (tmp_path / "config" / "wfpy" / "connectors.toml").open("a") as own:
                own.write(f'token_env = "{token_env}"\n')
        with pytest.raises(ModelHostError) as err:
            _run(_sound_flow(_sound_agent(options={"seconds": 1})), tmp_path, source)
        said = str(err.value)
        assert err.value.code == "no-access", said
        assert "hf_not_accepted" not in said and "hf_accepted" not in said
        # In fields, from the download's process on: the page to open, and the
        # variable to look at or to set (`_failure_fields`).
        fields = fields_of(err.value)
        assert (fields["code"], fields["page"]) == ("no-access", page)
        assert fields["reason"] in said and fields["fix"] in said
        assert "hf_" not in json.dumps(fields)
        assert (token_env or "HF_TOKEN") in fields["reason" if token_env else "fix"]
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
                "environment (HF_TOKEN, for example), and name that variable in [models.sao]: "
                'token_env = "HF_TOKEN".'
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
    page = "https://huggingface.co/stabilityai/stable-audio-open-1.0"
    assert (row["refusedUnreadCode"], row["page"]) == ("no-access", page)
    # The end of its pull says the page too, beside its message.
    assert _cli(monkeypatch, "models", "pull", "sao", "--workspace", str(Path(source).parent),
                "--json-lines") == 1  # fmt: skip
    end = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert (end["outcome"], end["code"], end["page"]) == ("failed", "no-access", page)
    assert page in end["message"] and not {"address", "file"} & set(end)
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


def test_a_sound_is_written_interleaved_and_clamped(tmp_path: Path, stub_python: str) -> None:
    """The WAV holds its samples as the format does, one of each channel in
    turn (left, right, left, ...), each scaled to 16 bits, rounded half to
    even, a sample past the full scale clamped to it: read back with
    ``wave`` from two channels of known samples."""
    folder = _audio_pipeline(tmp_path / "models" / "sao")
    with _stub_host(tmp_path, stub_python, WFPY_STUB_SOUND="known") as host:
        host.request(_audio_load(folder), timeout=60)
        reply = host.request(
            _sound_request(tmp_path, folder, {"seconds": 0.01, "steps": 1}), timeout=60
        )
    [item] = reply["outputs"]
    with wave.open(item["path"], "rb") as read:
        assert (read.getnchannels(), read.getsampwidth()) == (2, 2)
        frames = read.readframes(read.getnframes())
    samples = struct.unpack(f"<{len(frames) // 2}h", frames)
    assert samples[:12] == (8192, -8192, 16384, -16384, 32767, -32767) * 2
    assert len(samples) == 2 * item["samples"]


def test_a_length_past_the_models_longest_is_refused_before_any_weight(
    tmp_path: Path, stub_python: str, monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    """``seconds`` past 600 is refused where the class is made (the
    feature says the bound); past the model's own longest, read from its
    configs (the transformer's ``sample_size`` times the VAE's hop length,
    over its rate), the check before the run refuses it, and ``wfpy models
    needed`` says it, before any weight is read."""
    with pytest.raises(TypeError) as made:
        _sound_agent(options={"seconds": 700})
    assert "option 'seconds' must be at most 600, not 700" in str(made.value)
    assert gen.agent_transports()["transports"]["local"]["options"]["seconds"]["max"] == 600
    source = _project(tmp_path, stub_python, _audio_model(tmp_path))
    Path(source).write_text(SOUND_FLOW.replace('{"seconds": 2}', '{"seconds": 60}'))
    capsys.readouterr()
    assert _cli(monkeypatch, "models", "needed", source, "--json") == 1
    [row] = json.loads(capsys.readouterr().out)["needed"]
    [refusal] = row["refusals"]
    assert refusal["kind"] == "length" and refusal["agent"] == "s"
    assert refusal["reason"] == (
        "Agent 's' cannot use the model 'sao'. This model makes at most 47.55 seconds of sound, "
        "and 's' asks for 60."
    )
    assert refusal["fix"] == "Ask for 47.55 seconds or less in options['seconds'] of 's'."
    with pytest.raises(Exception) as run:
        _run(_sound_flow(_sound_agent(options={"seconds": 60})), tmp_path, source)
    assert "This model makes at most 47.55 seconds of sound" in str(run.value), str(run.value)
    assert _events(tmp_path, "from_pretrained") == []


def _encode(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, **env: str) -> Any:
    """`_encode_sound` of a WAV by the stand-in ffmpeg, in this process."""
    from wfpy import _model_host as host

    log = tmp_path / "ffmpeg.jsonl"
    monkeypatch.setenv("WFPY_STUB_LOG", str(log))
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    part = tmp_path / ".s.ogg.wfpy-part.wav"
    with wave.open(str(part), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(8000)
        out.writeframes(b"\x00\x10" * 80)
    made = tmp_path / ".s.ogg.wfpy-part.ogg"
    return host, str(part), str(made), log


def _ffmpeg_pids(log: Path) -> list[int]:
    if not log.exists():
        return []
    return [json.loads(line)["pid"] for line in log.read_text().splitlines()]


def _gone(pid: int, bound_s: float = 10.0) -> bool:
    import os
    import time

    deadline = time.monotonic() + bound_s
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        try:
            if os.waitpid(pid, os.WNOHANG)[0] == pid:
                return True
        except ChildProcessError:
            pass
        time.sleep(0.05)
    return False


def test_an_encode_past_its_bound_or_cancelled_ends_its_ffmpeg_and_says_no_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ffmpeg past ``SOUND_ENCODE_S`` is killed and said in plain words,
    the command (which holds the prompt) in no message; a cancel during the
    encode kills it at once; an error text that is not UTF-8 is read with
    replacement."""
    host, part, made, log = _encode(tmp_path, monkeypatch, WFPY_STUB_FFMPEG_SLEEP="30")
    monkeypatch.setattr(host, "SOUND_ENCODE_S", 0.5)
    facts = json.dumps({"prompt": "a secret prompt"})
    with pytest.raises(host.HostError) as late:
        host._encode_sound(FFMPEG, part, made, facts, "S", ".ogg", lambda: False)
    assert late.value.code == "failed"
    assert late.value.message == (
        "the host's ffmpeg did not finish writing the .ogg file for output 'S' within 0.5 "
        "seconds, so nothing was saved. Give the port the extension .wav, which wfpy writes "
        "itself."
    )
    assert "secret" not in late.value.message and FFMPEG not in late.value.message
    [pid] = _ffmpeg_pids(log)
    assert _gone(pid)
    monkeypatch.setattr(host, "SOUND_ENCODE_S", 300)
    with pytest.raises(host.Cancelled):
        host._encode_sound(FFMPEG, part, made, facts, "S", ".ogg", lambda: True)
    assert _gone(_ffmpeg_pids(log)[-1], 2.0)
    monkeypatch.setenv("WFPY_STUB_FFMPEG_SLEEP", "0")
    monkeypatch.setenv("WFPY_STUB_FFMPEG_FAILS", "bytes")
    with pytest.raises(host.HostError) as failed:
        host._encode_sound(FFMPEG, part, made, facts, "S", ".ogg", lambda: False)
    assert failed.value.message.endswith(
        "Detail: ffmpeg ended with 1: /runs/caf\ufffd.ogg: Invalid argument"
    ), failed.value.message


@pytest.mark.skipif(not __import__("sys").platform.startswith("linux"), reason="prctl")
def test_an_encode_ends_with_a_worker_killed_outright(tmp_path: Path) -> None:
    """On Linux ffmpeg dies with the worker's thread that started it (the
    kernel's ``PR_SET_PDEATHSIG``): a worker killed outright during the
    encode leaves no ffmpeg; and the firing that is not delivered removes
    the parts the sound was written through, with its path."""
    import os
    import signal
    import subprocess
    import sys
    import time

    from wfpy import _generation_runtime
    from wfpy import _model_host as host

    log = tmp_path / "ffmpeg.jsonl"
    part = tmp_path / ".s.ogg.wfpy-part.wav"
    with wave.open(str(part), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(8000)
        out.writeframes(b"\x00\x10" * 80)
    made = tmp_path / ".s.ogg.wfpy-part.ogg"
    made.write_bytes(b"OggS")
    code = (
        "import sys, threading; sys.path.insert(0, sys.argv[1]);"
        "from wfpy import _model_host as h;"
        "t = threading.Thread(target=h._encode_sound, args=(sys.argv[2], sys.argv[3], sys.argv[4],"
        " '{}', 'S', '.ogg', lambda: False)); t.start(); t.join()"
    )
    env = {**os.environ, "WFPY_STUB_LOG": str(log), "WFPY_STUB_FFMPEG_SLEEP": "60"}
    worker = subprocess.Popen(
        [sys.executable, "-c", code, str(Path(host.__file__).parents[1]), FFMPEG, str(part),
         str(made)],
        env=env, stdin=subprocess.DEVNULL,
    )  # fmt: skip
    try:
        deadline = time.monotonic() + 30
        while not _ffmpeg_pids(log) and time.monotonic() < deadline:
            time.sleep(0.05)
        [pid] = _ffmpeg_pids(log)
        worker.send_signal(signal.SIGKILL)
        worker.wait(30)
        assert _gone(pid)
    finally:
        if worker.poll() is None:
            worker.kill()
            worker.wait()
    output = {"path": str(tmp_path / "s.ogg")}
    _generation_runtime._remove_outputs([output])
    assert not part.exists() and not made.exists()


def test_the_no_access_words_of_search_and_inspect_name_the_option(tmp_path: Path) -> None:
    """``search`` and ``inspect`` refused by a gated repository's hub
    (`_hub_failure`) say the variable is named by --token-env; a pull's
    download, by the table it reads: a LoRA's ``[loras.<name>]``."""

    class GatedRepoError(Exception):
        pass

    for token_env, said in (
        (None, "give its name to --token-env: --token-env HF_TOKEN."),
        ("T", "The hub refused the token in T for the model org/m."),
    ):
        made = driver._hub_failure(
            GatedRepoError("401 Client Error: Access to model org/m is restricted"),
            "org/m", None, {"model": "org/m", "tokenEnv": token_env},
        )  # fmt: skip
        assert made.code == "no-access"
        assert said in made.message, made.message
        assert made.message.endswith(
            "Detail: 401 Client Error: Access to model org/m is restricted"
        )
    lora = str(driver.gated_said("org/l", None, request={"kind": "lora", "name": "ink"}))
    assert lora.endswith('name that variable in [loras.ink]: token_env = "HF_TOKEN".')
    model = str(driver.gated_said("org/m", None, request={"name": "sao"}))
    assert model.endswith('name that variable in [models.sao]: token_env = "HF_TOKEN".')


def test_a_sound_class_that_cannot_be_cancelled_is_refused_where_it_is_named() -> None:
    """``inspect`` and ``search`` ask `_check_kind` of the class the model
    names: a sound pipeline that takes no callback at its steps cannot be
    stopped part way, and is refused in words that say so."""

    class EndlessSoundPipeline:
        def __call__(self, prompt: str, audio_length_in_s: float = 10.0) -> None:
            pass

    with pytest.raises(driver.Refused) as err:
        driver._check_kind(EndlessSoundPipeline, "audio", "org/x")
    assert err.value.code == "unsupported-pipeline"
    assert err.value.message == (
        "org/x: wfpy cannot run this model: it could not be stopped part way through a sound. "
        "Choose another sound model. Detail: the call of EndlessSoundPipeline takes neither "
        "callback_on_step_end nor callback with callback_steps"
    )


def test_a_sound_model_no_agent_can_use_is_refused_before_its_download(
    tmp_path: Path, stub_python: str, monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    """The check before a run reads the hub for each sound model it would
    download: one whose class needs a sound to start from
    (`NEVER_GIVEN`, ``inputs``) and one asked for more seconds than it
    makes (``length``) refuse the run before any download, each in a sound
    agent's words; Stable Audio's own class, asked for what it makes, is not
    refused and is downloaded."""

    for name in ("inpaint", "long", "sao"):
        repo = tmp_path / "hub" / f"org--{name}"
        _audio_pipeline(repo / "files")
        (repo / "commit").write_text(COMMIT)
    index = tmp_path / "hub" / "org--inpaint" / "files" / "model_index.json"
    text = index.read_text()
    assert '"StableAudioPipeline"' in text
    index.write_text(text.replace('"StableAudioPipeline"', '"StableAudio3InpaintPipeline"'))
    tables = "".join(f'[models.{n}]\nmodel = "org/{n}"\n' for n in ("inpaint", "long", "sao"))
    source = _project(tmp_path, stub_python, tables, download=True)
    said = {
        "inpaint": (2, "inputs", "Agent 's' cannot use the model 'inpaint'. This model "
                    "needs 'audio'. wfpy's diffusers engine can give a sound model only a prompt.",
                    "Choose another model."),
        "long": (60, "length", "Agent 's' cannot use the model 'long'. This model makes at most "
                 "47.55 seconds of sound, and 's' asks for 60.",
                 "Ask for 47.55 seconds or less in options['seconds'] of 's'."),
    }  # fmt: skip
    for name, (seconds, kind, reason, fix) in said.items():
        flow = Path(source).parent / f"flow_{name}.py"
        flow.write_text(
            SOUND_FLOW.replace('{"seconds": 2}', f'{{"seconds": {seconds}}}').replace(
                '"sao"', f'"{name}"'
            )
        )
        capsys.readouterr()
        assert _cli(monkeypatch, "models", "needed", str(flow), "--sizes", "--json") == 1
        [row] = json.loads(capsys.readouterr().out)["needed"]
        [refusal] = row["refusals"]
        assert (refusal["kind"], refusal["reason"], refusal["fix"]) == (kind, reason, fix)
        with pytest.raises(Exception) as refused:
            _run(_sound_flow(_sound_agent(name, options={"seconds": seconds})), tmp_path, source)
        # `_sound_flow` names its agent f, the file s.
        assert reason.replace("'s'", "'f'") in str(refused.value), str(refused.value)

    def fetched() -> list[Any]:
        return [
            e for e in _events(tmp_path, "hub.snapshot")
            if not (e.get("dry_run") or e.get("local_files_only"))
        ]  # fmt: skip

    assert fetched() == [] and _events(tmp_path, "from_pretrained") == []
    out = _run(_sound_flow(_sound_agent("sao", options={"seconds": 2})), tmp_path, source)
    assert out and fetched(), "Stable Audio's own class is downloaded and run"
    class StableAudio3AudioToAudioPipeline:
        def __call__(self, prompt: Any = None, audio: Any = None, duration: float = 1.0) -> None:
            pass

    with pytest.raises(driver.Refused) as err:
        driver._check_inputs_given(
            StableAudio3AudioToAudioPipeline, "StableAudio3AudioToAudioPipeline", "org/x"
        )
    assert err.value.message == (
        "org/x: This model needs 'audio'. wfpy's diffusers engine can give a sound model only a "
        "prompt. Choose another model. Detail: StableAudio3AudioToAudioPipeline's call raises "
        "without 'audio'."
    )


def test_a_sound_class_that_needs_a_sound_is_refused_by_name_and_a_mismatch_first() -> None:
    """`_check_kind`, which the load, ``inspect`` and ``search`` ask: a
    sound class in `NEVER_GIVEN` is refused to a sound agent for what
    it needs, and to a picture agent for making sounds; a video class
    whose call needs more is refused to a sound agent for making videos. A sound
    agent gives no picture, so a sound call that needs one is refused."""

    class StableAudio3InpaintPipeline:
        def __call__(self, prompt: Any = None, duration: float = 10.0, audio: Any = None,
                     callback_on_step_end: Any = None) -> None:  # fmt: skip
            pass

    class WanAnimatePipeline:
        def __call__(self, image: Any, pose_video: Any, face_video: Any, prompt: Any = None,
                     num_frames: int = 9, callback_on_step_end: Any = None) -> None:  # fmt: skip
            pass

    class PictureToSound:
        def __call__(self, prompt: Any, image: Any, duration: float = 1.0) -> None:
            pass

    for cls, kind, words in (
        (StableAudio3InpaintPipeline, "audio", "This model needs 'audio'."),
        (StableAudio3InpaintPipeline, "image", "the model is a sound model"),
        (WanAnimatePipeline, "audio", "but this is a video model"),
        (WanAnimatePipeline, "video", "This model needs 'pose_video' and"),
    ):
        with pytest.raises(driver.Refused) as err:
            driver._check_kind(cls, kind, "org/x")
        assert words in err.value.message, (cls, kind, err.value.message)
    assert driver._arguments_never_given(PictureToSound) == ["image"]


def test_packages_of_a_class_and_of_a_component_are_said_together(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A model whose class and whose component each lack a package
    (`CLASS_PACKAGES`, `COMPONENT_PACKAGES`) is told of both, each with why,
    in one line that installs both."""

    monkeypatch.setattr(driver, "_found", lambda module: False)
    component = "CosineDPMSolverMultistepScheduler"
    for own, why in (
        ("WanImageToVideoPipeline", "calls ftfy at every prompt"),
        ("Cosmos2TextToImagePipeline", "makes cosmos_guardrail's CosmosSafetyChecker"),
    ):
        facts = driver.packages_lacking([own, component], "default")
        assert facts is not None and len(facts["packages"]) == 2 and "torchsde" in facts["packages"]
        assert facts["install"].endswith(" ".join(facts["packages"]))
        assert why in facts["detail"], facts["detail"]
        assert f"The model's {component} needs torchsde, and without it" in facts["detail"]
    alone = driver.packages_lacking([component], "default")
    assert alone is not None and f"The model's {component} needs it, and" in alone["detail"]


def test_inspect_says_the_longest_sound_a_model_makes(
    tmp_path: Path, stub_python: str, monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    """``wfpy models inspect`` reads the longest sound from the model's
    configs on the hub, as the check before a run does: ``seconds``'s
    ``max`` and its rule."""
    repo = tmp_path / "hub" / "stabilityai--stable-audio-open-1.0"
    _audio_pipeline(repo / "files")
    (repo / "commit").write_text(COMMIT)
    source = _project(tmp_path, stub_python, "", download=True)
    capsys.readouterr()
    assert _cli(monkeypatch, "models", "inspect", "stabilityai/stable-audio-open-1.0",
                "--workspace", str(Path(source).parent), "--json") == 0  # fmt: skip
    inspected = json.loads(capsys.readouterr().out)
    seconds = inspected["options"]["forms"]["seconds"]
    assert seconds["max"] == 47.55, seconds
    assert seconds["rule"] == (
        "this model makes at most 47.55 seconds of sound (its transformer's sample_size 1024 "
        "times its VAE's hop length 2048, over its sampling rate 44100); a longer one is "
        "refused before the run"
    )
