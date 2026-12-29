"""What a file an engine wrote holds, read with the standard library, for
``wfpy engines check``."""

from __future__ import annotations

import struct
import wave
from pathlib import Path
from typing import Any, Mapping

from wfpy import _engines

#: What is read of a file, by the name `job.wrote` has for it.
MEASURED = {
    "seconds": "length",
    "sampleRate": "rate",
    "channels": "number of channels",
    "width": "width",
    "height": "height",
    "frames": "number of frames",
}
_OF_A_SOUND = ("seconds", "sampleRate", "channels", "samples")
_OF_A_PICTURE = ("width", "height")
_OF_A_VIDEO = ("frames", "framesMade", "fps", "fileFps")


def begins_as(ext: str, data: bytes) -> bool:
    """Whether ``data`` begins as a file of that extension does."""
    if ext == ".mp4":
        return data[4:8] == b"ftyp"
    if ext in (".wav", ".webp"):
        return data[:4] == b"RIFF" and data[8:12] == (b"WAVE" if ext == ".wav" else b"WEBP")
    starts = {
        ".png": (b"\x89PNG\r\n",),
        ".jpg": (b"\xff\xd8\xff",),
        ".jpeg": (b"\xff\xd8\xff",),
        ".gif": (b"GIF8",),
        ".flac": (b"fLaC", b"ID3"),
        ".ogg": (b"OggS",),
        ".mp3": (b"ID3", b"\xff\xfb", b"\xff\xfa", b"\xff\xf3", b"\xff\xf2", b"\xff\xe3"),
    }
    return data.startswith(starts[ext])


def file_fault(path: str, ext: str, reply: dict[str, Any]) -> str:
    """What is wrong with a file an engine wrote; "" where nothing is."""
    data = Path(path).read_bytes()
    if not begins_as(ext, data):
        return f"the file does not begin as a {ext} file does."
    if ext == ".wav":
        sound = wav_read(path)
        if sound is not None and sound[3] and not any(sound[3]):
            return "the sound is only silence."
        if sound is not None and not sound[3]:
            return "the sound has no samples."
    return ""


def wav_read(path: str) -> tuple[int, int, int, bytes] | None:
    """A WAV's rate, channels, frames and samples; None where Python's reader
    does not take it (samples as floats)."""
    try:
        with wave.open(path) as sound:
            count = sound.getnframes()
            return sound.getframerate(), sound.getnchannels(), count, sound.readframes(count)
    except (wave.Error, EOFError):
        return None


def facts_of(path: str) -> dict[str, float]:
    """What a file says of itself, under the names of ``job.wrote``."""
    if path.endswith(".wav"):
        sound = wav_read(path)
        if sound is None:
            return {}
        return {"seconds": sound[2] / sound[0], "sampleRate": sound[0], "channels": sound[1]}
    head = Path(path).read_bytes()[:24]
    if path.endswith(".png"):
        width, height = struct.unpack(">II", head[16:24])
        return {"width": width, "height": height}
    if path.endswith(".gif"):
        width, height = struct.unpack("<HH", head[6:10])
        return {"width": width, "height": height, "frames": _gif_frames(Path(path).read_bytes())}
    return {}


def _gif_frames(data: bytes) -> int:
    def colours(flags: int) -> int:
        return 3 << (flags & 7) + 1 if flags & 0x80 else 0

    at, count = 13 + colours(data[10]), 0
    while at < len(data) and data[at] in (0x21, 0x2C):
        if data[at] == 0x2C:
            count += 1
            at += 11 + colours(data[at + 9])
        else:
            at += 2
        while at < len(data) and data[at]:  # its parts, each after its length
            at += data[at] + 1
        at += 1
    return count


def strange_facts(kind: str, said: Mapping[str, Any]) -> str:
    """What an engine reports of a file that such a file does not have; ""
    where there is none."""
    wrong: tuple[str, ...]
    if kind == "audio":
        what, wrong = "a sound", (*_OF_A_PICTURE, *_OF_A_VIDEO)
    elif kind == "image":
        what, wrong = "a picture", (*_OF_A_SOUND, *_OF_A_VIDEO)
    else:
        return ""
    has = [
        f"{key}={said[key]}"
        for key in wrong
        # One frame is right of a picture.
        if said.get(key) is not None and not (key == "frames" and said[key] == 1)
    ]
    return f"job.wrote says {_engines._listed(has)} of {what}, which has none." if has else ""


def size_said(reply: dict[str, Any]) -> str:
    """A file's figures, for a line."""
    said = reply["outputs"][0]
    if said.get("seconds"):
        return f": {said['seconds']:.2f} s of sound"
    if said.get("width") and said.get("height"):
        frames = f", {said['frames']} frames" if int(said.get("frames") or 1) > 1 else ""
        return f": {said['width']} by {said['height']}{frames}"
    return ""


def content(path: str) -> bytes:
    """What of a file is the engine's making: its samples or its pixels, and
    not the text beside them, which names the seed."""
    data = Path(path).read_bytes()
    if path.endswith(".wav"):
        sound = wav_read(path)
        return data if sound is None else sound[3]
    if path.endswith(".png"):
        found, at = b"", 8
        while at + 8 <= len(data):
            size, name = struct.unpack(">I4s", data[at : at + 8])
            found += data[at + 8 : at + 8 + size] if name in (b"IHDR", b"IDAT") else b""
            at += size + 12
        return found
    if path.endswith(".mp4"):
        at = 0
        while at + 8 <= len(data):
            size, name = struct.unpack(">I4s", data[at : at + 8])
            if name == b"mdat":
                return data[at + 8 : at + size] if size > 1 else data[at + 16 :]
            if size < 8:
                break
            at += size
    return data
