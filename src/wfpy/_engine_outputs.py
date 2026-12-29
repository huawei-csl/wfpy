"""What a file an engine wrote holds, read with the standard library, for
``wfpy engines check``; and what a graphics card holds for a process."""

from __future__ import annotations

import array
import re
import struct
import subprocess
import wave
import zlib
from pathlib import Path
from typing import Any


def on_the_card(pid: int | None) -> int | None:
    """What the NVIDIA cards hold for a process, in MB; None where nothing
    says it (another card, no card, a process it does not name)."""
    try:
        said = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=10,
        ).stdout
    except (OSError, subprocess.TimeoutExpired):
        return None
    rows = re.findall(r"^(\d+), *(\d+)$", said, re.M)
    mine = [int(mb) for who, mb in rows if int(who) == pid]
    return sum(mine) if mine else None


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
    elif path.endswith(".gif"):
        width, height = struct.unpack("<HH", head[6:10])
    else:
        return {}
    return {"width": width, "height": height}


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


def write_picture(path: str, role: str) -> None:
    """A picture to give an engine: colours that change across it, or for a
    mask a white square on black."""
    side = 256
    rows = b""
    for y in range(side):
        row = array.array("B", [0])
        for x in range(side):
            inside = 64 <= x < 192 and 64 <= y < 192
            row.extend([255 * inside] * 3 if role == "mask" else [x, y, 128])
        rows += row.tobytes()

    def part(name: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data)) + name + data + struct.pack(">I", zlib.crc32(name + data))
        )

    Path(path).write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + part(b"IHDR", struct.pack(">IIBBBBB", side, side, 8, 2, 0, 0, 0))
        + part(b"IDAT", zlib.compress(rows))
        + part(b"IEND", b"")
    )
