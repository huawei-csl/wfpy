"""wfpy's own engine: a picture of one colour, a moving one, a tone, whose
colours or pitch come from the seed.

It loads nothing and needs nothing beyond the standard library, so wfpy's
tests run the whole process path (the protocol, a cancel, the death of a
host, the seeds) on every Python of CI. It writes ``.png``, ``.gif`` and
``.wav`` files only: a sound is a sine of one pitch, mono, 16-bit at 16 kHz,
``options["seconds"]`` long (2 s where not given).

Its table's keys make it slow, fail or die on cue: ``load_ms`` and
``step_ms`` (a negative time blocks), ``decode_ms`` (the time after the last
step, which a cancel does not end, as a pipeline's decode), ``release_ms``,
``fail`` with ``fail_at``, ``exit_at_step``, ``ignore_cancel``,
``stdout_noise``; ``gate`` (a folder) with ``gated`` (some of ``load``,
``generate``, ``step2`` for the end of the second step, ``release``, by
commas) stops it at those points until a test opens them (`_gate`).
``weights_mb`` and ``call_mb`` are what it takes of the host's memory, as wfpy
measures a model on CUDA. Three cues more are the host's to play and not this
file's: ``crash_at_step``, ``look_ms`` and the word ``pool`` in ``gated``
(``_model_host._FakeCues``).

It ignores ``loras``, as it ignores ``sampler`` and ``guidance``: it has no
weights to put an adapter into, and wfpy has resolved the LoRAs' names before
the request, so a name of no table fails a firing on it as on a real model.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import struct
import sys
import time
import zlib
from typing import Any

#: The longest a negative time blocks, and a gate waits.
_BLOCK_CAP_S = 600.0
#: How often a wait looks at what it waits for: longer than a cancel takes to
#: arrive, so that a gate opened just after one is not passed before it.
_POLL_S = 0.2
#: The most pixels the fake engine writes to one file, frames counted: two
#: thousand by two thousand, which a test never needs, and a mistyped size
#: would otherwise ask of the memory.
_MAX_PIXELS = 2048 * 2048
#: The most frames the fake engine writes to a file: every frame asked is
#: written, so that a later node may rely on the count, and a count past
#: this is refused before the steps (more than any model's card asks).
_MAX_FRAMES = 1024
#: A GIF's side is two bytes.
_GIF_MAX_SIDE = 65535
#: The longest sound the fake engine writes, in seconds: ten minutes, 19.2 MB
#: at its rate, past any test's need; a longer one is refused before the
#: steps, as a frame count past `_MAX_FRAMES` is.
_MAX_SECONDS = 600
#: The fake engine's sound: mono, 16-bit, at this rate, and this long where
#: ``options["seconds"]`` is not given.
_RATE = 16_000
_SECONDS = 2.0


def load(request: dict[str, Any], job: Any) -> dict[str, Any]:
    table = request["table"]
    if table.get("fail") and table.get("fail_at") == "load":
        raise job.error(str(table["fail"]), _told_to_fail(table))
    _gate(table, "load", None)
    _block(int(table.get("load_ms", 0)), None)
    return {"model": request["model"], "table": table, "call_mb": 0}


def weights_mb(request: dict[str, Any], job: Any) -> int | None:
    if request["table"].get("fail_at") == "load":
        return None  # its load fails, and takes no room
    return int(request["table"].get("weights_mb") or 0) or None


def generate(model: dict[str, Any], request: dict[str, Any], job: Any) -> None:
    table, options = model["table"], request["options"]
    if table.get("fail") and table.get("fail_at", "generate") == "generate":
        raise job.error(str(table["fail"]), _told_to_fail(table))
    # What it cannot write is refused before the steps, not after them.
    for output in request["outputs"]:
        _check_output(output, options, job)
    if table.get("stdout_noise"):
        # A library that prints: descriptor 1 is stderr by now.
        print("fake engine: a line a library printed to stdout", flush=True)
    # The inputs are read first, as a pipeline reads them before its steps.
    inputs = {role: _read_input(role, path, job) for role, path in request["inputs"].items()}
    steps = int(options.get("steps") or 4)
    # A step that ignores the cancel, as a GPU's does: the generation ends at
    # the step's end (``job.step``).
    cancel = None if table.get("ignore_cancel") else job
    _gate(table, "generate", job)
    for step in range(1, steps + 1):
        _block(int(table.get("step_ms", 0)), cancel)
        job.step(step, steps)
        _gate(table, f"step{step}", job)
        if table.get("exit_at_step") == step:
            # The model's process dies, and the host lives on.
            sys.stderr.write(f"fake engine: its process exits at step {step}, as told\n")
            sys.stderr.flush()
            os._exit(71)
    # The decode after the last step: a cancel does not end it.
    _block(int(table.get("decode_ms", 0)), None)
    if table.get("call_mb") is not None:
        model["call_mb"] = max(model["call_mb"], int(table["call_mb"]))
        job.holds(call_mb=model["call_mb"])
    for output in request["outputs"]:
        job.wrote(output, **_write(request, output, steps, inputs))


def release(model: dict[str, Any], job: Any) -> None:
    _gate(model["table"], "release", None)
    _block(int(model["table"].get("release_ms", 0)), None)


def _gate(table: dict[str, Any], point: str, job: Any) -> None:
    """At ``point`` of a model whose ``gated`` names it: say so by the file
    ``<gate>/<point>.reached`` and wait, up to the cap, for the file
    ``<gate>/<point>.open``, which a test writes when it has seen what it
    waits for. A cancel ends the wait of a generation."""
    folder = str(table.get("gate") or "")
    if not folder or point not in str(table.get("gated") or "").split(","):
        return
    with open(os.path.join(folder, f"{point}.reached"), "a", encoding="utf-8") as fp:
        fp.write(f"{os.getpid()}\n")
    deadline = time.monotonic() + _BLOCK_CAP_S
    while not os.path.exists(os.path.join(folder, f"{point}.open")):
        if time.monotonic() > deadline:
            return
        if job is None:
            time.sleep(_POLL_S)
        elif job.cancelled(_POLL_S):
            raise job.Cancelled()


def _told_to_fail(table: dict[str, Any]) -> str:
    return f"the fake engine was told to fail with {table['fail']}"


def _check_output(output: dict[str, Any], options: dict[str, Any], job: Any) -> None:
    port, ext = output["port"], output["ext"]
    if ext == ".wav":
        seconds = float(options.get("seconds") or _SECONDS)
        if not 0 < seconds <= _MAX_SECONDS:
            raise job.error(
                "bad-options",
                f"output port {port!r} asks for a sound of {seconds:g} seconds, but the fake "
                f"engine writes a sound of more than 0 and at most {_MAX_SECONDS} seconds. "
                "Set options['seconds'] within that.",
            )
        return
    frames = int(options.get("frames") or 8) if ext == ".gif" else 1
    if frames > _MAX_FRAMES:
        raise job.error(
            "bad-options",
            f"the fake engine writes at most {_MAX_FRAMES:,} frames to a file, each frame "
            f"asked, and output port {port!r} asks for {frames:,}",
        )


def _block(ms: int, job: Any) -> None:
    """Spend ``ms`` milliseconds, or block (a negative ``ms``) up to the cap.
    A cancel ends the wait at once where ``job`` is given."""
    if ms == 0:
        return
    seconds = _BLOCK_CAP_S if ms < 0 else ms / 1000.0
    if job is not None:
        if job.cancelled(seconds):
            raise job.Cancelled()
        return
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        time.sleep(min(_POLL_S, max(0.0, deadline - time.monotonic())))


def _read_input(role: str, path: str, job: Any) -> dict[str, Any]:
    """What it reads of a file it is given: that it is a file of its role, by
    its first bytes, and the file it opened, which a test compares with the
    token's."""
    said = role if role in _KINDS else f"{role} image"
    try:
        with open(path, "rb") as fp:
            head = fp.read(16)
    except OSError as exc:
        why = exc.strerror or exc
        raise job.error("bad-input", f"the {said} cannot be read ({why}): {path}") from exc
    read, kinds = _KINDS.get(role, (_image_kind, "a PNG, JPEG, WebP or GIF"))
    kind = read(head)
    if kind is None:
        raise job.error("bad-input", f"the {said} is not {kinds}: {path}")
    return {
        "name": os.path.basename(path),
        "path": path,
        "kind": kind,
        "sizeBytes": os.path.getsize(path),
    }


def _write(
    request: dict[str, Any], output: dict[str, Any], steps: int, inputs: dict[str, Any]
) -> dict[str, Any]:
    """Write one output, its facts in the file; what the run says of it."""
    options, path, seed = request["options"], output["path"], int(output["seed"])
    facts = {
        "model": request["model"],
        "prompt": request["prompt"],
        "negativePrompt": request["negative_prompt"],
        "seed": seed,
        "steps": steps,
        "port": output["port"],
        "inputs": inputs,
        "instance": request["agent"],
        "fireCount": request["fire"],
        "attempt": request["attempt"],
    }
    text = json.dumps(facts, sort_keys=True)
    if output["ext"] == ".wav":
        seconds = float(options.get("seconds") or _SECONDS)
        samples = _write_wav(path, seconds, _pitch(seed), text)
        return {
            "seconds": round(samples / _RATE, 6),
            "sampleRate": _RATE,
            "channels": 1,
            "samples": samples,
            "format": "wav",
        }
    # The size and the frames asked are said as the real engine says them;
    # past `_MAX_PIXELS` each frame is written smaller (`_written_size`).
    if output["ext"] == ".png":
        width, height = _size(options, (64, 64))
        frames, rate = 1, {}
        written = _written_size(width, height, frames)
        data = _png(*written, _colour(seed, 0), text)
    else:
        width, height = _size(options, (32, 32))
        frames = int(options.get("frames") or 8)
        colours = [_colour(seed, index) for index in range(frames)]
        written = _written_size(width, height, frames, _GIF_MAX_SIDE)
        fps = int(options.get("fps") or 8)
        centis = max(1, round(100 / fps))
        data = _gif(*written, colours, centis, text)
        # The rate asked, the file's where its hundredths of a second make
        # another, and the length, as the real engine says them.
        rate = {"fps": fps, "seconds": round(frames * centis / 100, 3)}
        if centis * fps != 100:
            rate["fileFps"] = round(100 / centis, 2)
    with open(path, "wb") as fp:
        fp.write(data)
    return {
        "width": width,
        "height": height,
        "frames": frames,
        **rate,
        **({"written": list(written)} if written != (width, height) else {}),
    }


def _written_size(width: int, height: int, frames: int, side: int | None = None) -> tuple[int, int]:
    """The size the fake engine writes each frame at: the size asked where
    the file holds at most `_MAX_PIXELS` (its frames counted
    together), else that size scaled down on both sides, at least 1 by 1;
    the frame count is always the one asked."""
    scale = min(1.0, (_MAX_PIXELS / (width * height * frames)) ** 0.5)
    if side is not None:
        # A GIF's side is two bytes.
        scale = min(scale, side / max(width, height))
    if scale >= 1.0:
        return width, height
    return max(1, int(width * scale)), max(1, int(height * scale))


def _image_kind(head: bytes) -> str | None:
    if head.startswith(b"\x89PNG\r\n\x1a\n"):
        return "png"
    if head.startswith(b"\xff\xd8\xff"):
        return "jpeg"
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return "webp"
    if head.startswith(b"GIF8"):
        return "gif"
    return None


def _video_kind(head: bytes) -> str | None:
    if head[4:8] == b"ftyp":
        return "mp4"
    if head.startswith(b"\x1a\x45\xdf\xa3"):
        return "webm"
    return "gif" if head.startswith(b"GIF8") else None


def _sound_kind(head: bytes) -> str | None:
    if head[:4] == b"RIFF" and head[8:12] == b"WAVE":
        return "wav"
    if head.startswith(b"fLaC"):
        return "flac"
    if head.startswith(b"OggS"):
        return "ogg"
    # A tag, or the 11 bits that begin a frame.
    if head.startswith(b"ID3") or (head[:1] == b"\xff" and head[1:2] >= b"\xe0"):
        return "mp3"
    return None


#: The roles that are no picture: what reads the first bytes, and the kinds.
_KINDS = {
    "video": (_video_kind, "an MP4, WebM or GIF"),
    "sound": (_sound_kind, "a WAV, FLAC, MP3 or Ogg"),
}


def _size(options: dict[str, Any], default: tuple[int, int]) -> tuple[int, int]:
    text = options.get("size")
    if not text:
        return default
    width, _, height = str(text).partition("x")
    return int(width), int(height)


def _colour(seed: int, index: int) -> bytes:
    return hashlib.sha256(f"{seed}:{index}".encode()).digest()[:3]


def _pitch(seed: int) -> float:
    """The fake sound's pitch, from the seed: 220 to 880 Hz."""
    return 220.0 + int.from_bytes(_colour(seed, 0)[:2], "big") % 661


def _write_wav(path: str, seconds: float, pitch: float, text: str) -> int:
    """A mono 16-bit WAV at `_RATE` of a sine at ``pitch``, at half
    the full scale, ``seconds`` long (one sample at least), with the facts
    in a ``LIST``/``ICMT`` chunk; written a second at a time. Its samples."""
    import wave

    samples = max(1, round(seconds * _RATE))
    step = 2 * math.pi * pitch / _RATE
    with wave.open(path, "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(_RATE)
        for start in range(0, samples, _RATE):
            count = min(_RATE, samples - start)
            out.writeframes(
                struct.pack(
                    f"<{count}h",
                    *(round(16383 * math.sin(step * (start + i))) for i in range(count)),
                )
            )
    _append_wav_comment(path, text)
    return samples


def _png(width: int, height: int, rgb: bytes, text: str) -> bytes:
    """A valid PNG of one colour with a ``parameters`` text chunk."""

    def chunk(kind: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(kind + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", crc)

    row = b"\x00" + rgb * width
    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"tEXt", b"parameters\x00" + text.encode("latin-1", "replace"))
        + chunk(b"IDAT", zlib.compress(row * height))
        + chunk(b"IEND", b"")
    )


def _gif(width: int, height: int, colours: list[bytes], delay_cs: int, text: str) -> bytes:
    """An animated GIF, one colour per frame, looping, with a comment."""
    palette = colours[:256]
    table = b"".join(palette) + b"\x00\x00\x00" * (256 - len(palette))
    out = bytearray(b"GIF89a")
    # A global table of 256 colours: flag 1, resolution 7, size 2 ** (7 + 1).
    out += struct.pack("<HHBBB", width, height, 0xF7, 0, 0) + table
    out += b"\x21\xff\x0bNETSCAPE2.0\x03\x01\x00\x00\x00"
    out += b"\x21\xfe" + _sub_blocks(text.encode("ascii", "replace"))
    for index in range(len(colours)):
        out += b"\x21\xf9\x04\x00" + struct.pack("<H", delay_cs) + b"\x00\x00"
        out += b"\x2c" + struct.pack("<HHHHB", 0, 0, width, height, 0)
        pixels = bytes([index % 256]) * (width * height)
        out += b"\x08" + _sub_blocks(_lzw_literals(pixels))
    out += b"\x3b"
    return bytes(out)


def _sub_blocks(data: bytes) -> bytes:
    blocks = bytearray()
    for start in range(0, len(data), 255):
        part = data[start : start + 255]
        blocks += bytes([len(part)]) + part
    return bytes(blocks) + b"\x00"


def _lzw_literals(pixels: bytes) -> bytes:
    """GIF's LZW with literal codes only: nine-bit codes, and a clear code
    every 250 of them, before the decoder's table reaches 512 entries and its
    codes ten bits. Larger than real LZW, and right by construction."""
    clear, end = 256, 257
    out = bytearray()
    bits = 0
    count = 0

    def emit(code: int) -> None:
        nonlocal bits, count
        bits |= code << count
        count += 9
        while count >= 8:
            out.append(bits & 0xFF)
            bits >>= 8
            count -= 8

    emit(clear)
    for index, pixel in enumerate(pixels):
        if index and index % 250 == 0:
            emit(clear)
        emit(pixel)
    emit(end)
    if count:
        out.append(bits & 0xFF)
    return bytes(out)


def _append_wav_comment(path: str, text: str) -> None:
    """Append a ``LIST``/``INFO``/``ICMT`` chunk of ``text`` to a WAV file,
    and its RIFF size, as the fake engine's file has it."""
    comment = text.encode("ascii", "replace") + b"\x00"
    if len(comment) % 2:
        comment += b"\x00"
    chunk = b"ICMT" + struct.pack("<I", len(comment)) + comment
    listed = b"LIST" + struct.pack("<I", 4 + len(chunk)) + b"INFO" + chunk
    with open(path, "r+b") as fp:
        fp.seek(0, os.SEEK_END)
        fp.write(listed)
        size = fp.tell()
        fp.seek(4)
        fp.write(struct.pack("<I", size - 8))
