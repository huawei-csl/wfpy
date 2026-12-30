"""The small files ``wfpy engines check --real`` gives an engine: a picture, a
mask, a sound and a clip, each made here with the standard library."""

from __future__ import annotations

import array
import math
import re
import struct
import wave
import zlib
from pathlib import Path

#: How long the sound and the clip last. Models cut a video into pieces of
#: about a second, so one second alone could be too short for one.
SECONDS = 2
FPS = 25


def write_sample(role: str, folder: str) -> str:
    """The file for an input of that role, in ``folder``."""
    if role == "video":
        path = f"{folder}/clip.mp4"
        write_clip(path)
    elif role == "sound":
        path = f"{folder}/sound.wav"
        write_sound(path)
    else:
        path = f"{folder}/{role}.png"
        write_picture(path, role)
    return path


def write_picture(path: str, role: str) -> None:
    """Colours that change across the picture, or for a mask a white square on
    black."""
    side = 256
    rows = b""
    for y in range(side):
        row = array.array("B", [0])
        for x in range(side):
            inside = 64 <= x < 192 and 64 <= y < 192
            row.extend([255 * inside] * 3 if role == "mask" else [x, y, 128])
        rows += row.tobytes()

    def part(name: bytes, data: bytes) -> bytes:
        check = struct.pack(">I", zlib.crc32(name + data))
        return struct.pack(">I", len(data)) + name + data + check

    Path(path).write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + part(b"IHDR", struct.pack(">IIBBBBB", side, side, 8, 2, 0, 0, 0))
        + part(b"IDAT", zlib.compress(rows))
        + part(b"IEND", b"")
    )


def write_sound(path: str) -> None:
    """A tone that goes up, on one channel."""
    rate = 44100
    count = SECONDS * rate
    samples = array.array(
        "h",
        (
            round(12000 * math.sin(2 * math.pi * (220 + 110 * n / count) * n / rate))
            for n in range(count)
        ),
    )
    if struct.pack("=h", 1) != struct.pack("<h", 1):
        samples.byteswap()
    with wave.open(path, "wb") as sound:
        sound.setparams((1, 2, rate, 0, "NONE", "NONE"))
        sound.writeframes(samples.tobytes())


# ── The clip ──────────────────────────────────────────────────────────────

#: The clip's side, in blocks of 16 pixels.
_BLOCKS = 8


def write_clip(path: str) -> None:
    """An .mp4 of a light square that crosses a grey picture.

    Its video is H.264, which every reader of videos takes, in the form that
    needs no encoder: each block of 16 by 16 pixels holds its bytes as they
    are (``I_PCM``), here one brightness and one colour a block."""
    count, side = SECONDS * FPS, 16 * _BLOCKS
    # The two headers: the baseline profile, level 3; no entropy coder of
    # its own, and no smoothing between the blocks.
    size = _BLOCKS - 1
    first = _nal(0x67, bytes([66, 0xC0, 30]), [0, 0, 2, 0, "0", size, size, "11", "0", "0"])
    second = _nal(0x68, b"", [0, 0, "0", "0", 0, 0, 0, "0", "00", 0, 0, 0, "1", "0", "0"])
    frames = []
    for n in range(count):
        # A whole picture (7), its number (one bit more or less than the last
        # one's), no smoothing, then the blocks.
        head: list[int | str] = [0, 7, 0, "0000", n % 2, "0", "0", 0, 1]
        at = (_BLOCKS - 2) * n // (count - 1)
        blocks = []
        for y in range(_BLOCKS):
            for x in range(_BLOCKS):
                lit = at <= x < at + 2 and 3 <= y < 5
                light, colour = (225, 90) if lit else (40 + 10 * (x + y), 128)
                blocks.append(bytes([light]) * 256 + bytes([colour]) * 128)
        frames.append(_nal(0x65, b"", head, blocks))
    config = (
        bytes([1, *first[1:4], 0xFF, 0xE1])
        + struct.pack(">H", len(first)) + first + b"\x01"
        + struct.pack(">H", len(second)) + second
    )  # fmt: skip
    samples = [struct.pack(">I", len(frame)) + frame for frame in frames]
    kind = _box(b"ftyp", b"isom", struct.pack(">I", 512), b"isomiso2avc1mp41")
    data = _box(b"mdat", *samples)
    matrix = struct.pack(">9I", 0x10000, 0, 0, 0, 0x10000, 0, 0, 0, 0x40000000)
    # Its times are counted in thousandths of a second.
    lasts, none = 1000 * SECONDS, bytes(4)
    entry = _box(
        b"avc1", bytes(6), struct.pack(">H", 1), bytes(16), struct.pack(">HH", side, side),
        struct.pack(">II", 72 << 16, 72 << 16), none, struct.pack(">H", 1), bytes(32),
        struct.pack(">Hh", 24, -1), _box(b"avcC", config),
    )  # fmt: skip
    table = _box(
        b"stbl",
        _box(b"stsd", none, struct.pack(">I", 1), entry),
        _box(b"stts", none, struct.pack(">3I", 1, count, 1000 // FPS)),
        _box(b"stsc", none, struct.pack(">4I", 1, 1, count, 1)),
        _box(b"stsz", none, struct.pack(f">{count + 2}I", 0, count, *map(len, samples))),
        _box(b"stco", none, struct.pack(">2I", 1, len(kind) + 8)),
    )
    handler = _box(b"hdlr", bytes(8), b"vide", bytes(12), b"video\0")
    source = _box(b"dinf", _box(b"dref", none, struct.pack(">I", 1), _box(b"url ", b"\0\0\0\1")))
    media = _box(
        b"mdia",
        _box(b"mdhd", bytes(12), struct.pack(">2I", 1000, lasts), b"\x55\xc4\0\0"),
        handler,
        _box(b"minf", _box(b"vmhd", b"\0\0\0\1", bytes(8)), source, table),
    )
    track = _box(
        b"tkhd", b"\0\0\0\3", bytes(8), struct.pack(">3I", 1, 0, lasts), bytes(16), matrix,
        struct.pack(">2I", side << 16, side << 16),
    )  # fmt: skip
    movie = _box(
        b"mvhd", bytes(12), struct.pack(">2I", 1000, lasts), b"\0\1\0\0\1\0", bytes(10), matrix,
        bytes(24), struct.pack(">I", 2),
    )  # fmt: skip
    Path(path).write_bytes(kind + data + _box(b"moov", movie, _box(b"trak", track, media)))


def _box(name: bytes, *parts: bytes) -> bytes:
    data = b"".join(parts)
    return struct.pack(">I", len(data) + 8) + name + data


def _nal(
    kind: int, start: bytes, fields: list[int | str], blocks: list[bytes] | None = None
) -> bytes:
    """One unit of an H.264 stream: its byte of kind, ``start``, its fields (a
    number in the stream's own code of numbers, or bits as they are) and its
    blocks, then the bit that ends it."""
    bits = ""
    for field in fields:
        if isinstance(field, str):
            bits += field
        else:
            code = f"{field + 1:b}"
            bits += "0" * (len(code) - 1) + code
    if blocks is None:
        bits += "1"
        data = start + _bytes(bits)
    else:
        # Each block says it is of plain bytes (26 in the code of numbers),
        # and its bytes begin at a whole byte.
        plain = "000011010"
        data = _bytes(bits + plain) + blocks[0]
        data += b"".join(_bytes(plain) + block for block in blocks[1:]) + b"\x80"
    # Two bytes of zero never stand before a small one: that begins a unit.
    return bytes([kind]) + re.sub(b"\0\0(?=[\0-\3])", b"\0\0\3", data)


def _bytes(bits: str) -> bytes:
    bits += "0" * (-len(bits) % 8)
    return int(bits, 2).to_bytes(len(bits) // 8, "big")
