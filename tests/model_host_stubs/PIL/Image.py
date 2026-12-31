"""A stand-in for ``PIL.Image``: it reads the head of a PNG, JPEG, WebP or
uncompressed little-endian TIFF file, and writes a PNG of one colour (with
its text chunks), a fixed small JPEG or WebP, or the head of an animated GIF
(``save_all``, its frames recorded, and merged where two that follow are
equal, as Pillow's are), by the extension of the path. A GIF it wrote opens
with its count of frames (``n_frames``).

An image is of one colour, the first pixel's where the stand-in reads it;
one a pipeline made has values that spread around it (``spread``), which
``getextrema`` gives. As
Pillow does, a 16-bit grey PNG opens in mode ``I;16``, and converting it to
``RGB`` or ``L`` clips every value above 255 to white; a TIFF of 32-bit
integers opens in mode ``I`` and one of floats in mode ``F``, clipped the same
way; a JPEG keeps its EXIF orientation (``getexif``), which
``ImageOps.exif_transpose`` applies."""

from __future__ import annotations

import base64
import builtins
import os
import struct
import zlib
from typing import Any

import _wfpy_stub as stub

_JPEG = base64.b64decode(
    "/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAgGBgcGBQgHBwcJCQgKDBQNDAsLDBkSEw8UHRofHh0aHBwgJC4nICIsIx"
    "wcKDcpLDAxNDQ0Hyc5PTgyPC4zNDL/wAALCAABAAEBAREA/8QAFAABAAAAAAAAAAAAAAAAAAAACf/EABQQAQAAAAAA"
    "AAAAAAAAAAAAAAD/2gAIAQEAAD8AKp//2Q=="
)
_WEBP = base64.b64decode("UklGRh4AAABXRUJQVlA4TBEAAAAvAAAAAAdQvCIXpf+BiOh/AAA=")


class UnidentifiedImageError(OSError):
    pass


_WIDE = ("I;16", "I;16L", "I;16B", "I;16N", "I", "F")
#: ``Image.Transpose``'s values, and those that turn an image a quarter.
_TURNS = (2, 4, 5, 6)
_ORIENTATION = 0x0112


class Image:
    def __init__(
        self,
        mode: str,
        size: tuple[int, int],
        colour: tuple[int, ...],
        exif: dict[int, int] | None = None,
    ) -> None:
        self.mode = mode
        self.size = (int(size[0]), int(size[1]))
        self.colour = tuple(colour)
        self._exif = dict(exif or {})
        #: How far the values of an image a pipeline made spread from its
        #: colour (``getextrema``): 0 for an image of one colour.
        self.spread = 0
        #: The frames of a file read back (an animated GIF's).
        self.n_frames = 1

    def __enter__(self) -> Image:
        return self

    def __exit__(self, *exc: Any) -> None:
        return None

    def convert(self, mode: str) -> Image:
        colour = self.colour
        if self.mode in _WIDE and mode not in _WIDE:
            colour = tuple(max(0, min(255, int(c))) for c in colour)
        elif mode == "I" and self.mode != "I":
            colour = tuple(int(c) for c in colour)
        if mode == "L" and self.mode not in _WIDE and self.mode != "L":
            r, g, b = colour[:3]
            colour = ((r * 299 + g * 587 + b * 114) // 1000,) * 3
        return Image(mode, self.size, colour)

    def copy(self) -> Image:
        return Image(self.mode, self.size, self.colour, self._exif)

    def resize(self, size: tuple[int, int]) -> Image:
        return Image(self.mode, size, self.colour)

    def getexif(self) -> dict[int, int]:
        return dict(self._exif)

    def transpose(self, method: int) -> Image:
        width, height = self.size
        size = (height, width) if int(method) in _TURNS else (width, height)
        return Image(self.mode, size, self.colour, self._exif)

    def getextrema(self) -> Any:
        def band(c: Any) -> tuple[Any, Any]:
            return (c, c + self.spread) if c + self.spread <= 255 else (c - self.spread, c)

        if self.mode in _WIDE or self.mode == "L":
            return band(self.colour[0])
        return tuple(band(c) for c in self.colour)

    def point(self, lut: Any, mode: str | None = None) -> Image:
        """``lut`` a function: applied to each value, kept as an integer."""
        return Image(self.mode, self.size, tuple(int(lut(c)) for c in self.colour), self._exif)

    def save(self, fp: Any, format: str | None = None, **params: Any) -> None:
        path = str(fp)
        ext = os.path.splitext(path)[1].lower()
        info = params.get("pnginfo")
        text = dict(info.text) if info is not None else {}
        stub.record("image.save", path=path, ext=ext, size=list(self.size), text=text)
        stub.writes()
        if ext == ".png":
            data = _png(self.size, self.colour, text)
        elif ext in (".jpg", ".jpeg"):
            data = _JPEG
        elif ext == ".webp":
            data = _WEBP
        elif ext == ".gif":
            # An animated GIF of the frames (``save_all``): its header and
            # logical screen, the count of its frames, then the trailer. As
            # Pillow's writer, a frame equal to the one before it is not
            # written, its time added to that one's; each frame's time is
            # held in hundredths of a second, truncated.
            others = list(params.get("append_images") or []) if params.get("save_all") else []
            duration = params.get("duration")
            kept: list[list[Any]] = []
            for im in [self, *others]:
                same = kept and (
                    (kept[-1][0].colour, kept[-1][0].spread, kept[-1][0].size)
                    == (im.colour, im.spread, im.size)
                )
                if same and duration:
                    kept[-1][1] += duration
                elif not same:
                    kept.append([im, duration or 0])
            stub.record(
                "gif.save",
                path=path,
                frames=1 + len(others),
                written=len(kept),
                sizes=sorted({tuple(im.size) for im in [self, *others]}),
                duration=duration,
                centiseconds=[int(ms / 10) for _, ms in kept],
                loop=params.get("loop"),
            )
            data = (
                b"GIF89a"
                + struct.pack("<HH", *self.size)
                + b"\x00\x00\x00"
                + struct.pack("<H", len(kept))
                + b";"
            )
        else:
            raise ValueError(f"unknown file extension: {ext}")
        with builtins.open(path, "wb") as out:
            out.write(data)


def new(mode: str, size: tuple[int, int], color: Any = 0) -> Image:
    colour = tuple(color) if isinstance(color, (tuple, list)) else (int(color),) * 3
    return Image(mode, size, (colour[0], colour[1], colour[2]))


def open(fp: Any, mode: str = "r") -> Image:
    path = str(fp)
    with builtins.open(path, "rb") as source:
        data = source.read()
    head = data[:32]
    if head.startswith(b"\x89PNG\r\n\x1a\n"):
        width, height = struct.unpack(">II", head[16:24])
        depth, kind = head[24], head[25]
        if depth == 16 and kind == 0:
            return Image("I;16", (width, height), (_first_sample16(data),) * 3)
        return Image("RGB", (width, height), (0, 0, 0))
    if head.startswith(b"\xff\xd8\xff"):
        return _jpeg(data)
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return Image("RGB", (64, 64), (0, 0, 0))
    if head[:4] == b"II*\x00":
        return _tiff(data)
    if head.startswith(b"GIF89a"):
        width, height = struct.unpack("<HH", head[6:10])
        image = Image("P", (width, height), (0, 0, 0))
        (image.n_frames,) = struct.unpack("<H", head[13:15])
        return image
    raise UnidentifiedImageError(f"cannot identify image file {path!r}")


def _tiff(data: bytes) -> Image:
    """A greyscale TIFF of 32-bit samples, by its first sample: mode ``F``
    for floats (sample format 3), ``I`` for integers."""
    (offset,) = struct.unpack("<I", data[4:8])
    (count,) = struct.unpack("<H", data[offset : offset + 2])
    tags: dict[int, int] = {}
    for index in range(count):
        entry = data[offset + 2 + 12 * index : offset + 14 + 12 * index]
        tag, kind, _n = struct.unpack("<HHI", entry[:8])
        tags[tag] = struct.unpack(
            "<H" if kind == 3 else "<I", entry[8:10] if kind == 3 else entry[8:12]
        )[0]
    start = tags[273]
    if tags.get(339) == 3:
        (value,) = struct.unpack("<f", data[start : start + 4])
        return Image("F", (tags[256], tags[257]), (value,) * 3)
    (number,) = struct.unpack("<i", data[start : start + 4])
    return Image("I", (tags[256], tags[257]), (number,) * 3)


def _first_sample16(png: bytes) -> int:
    """The first pixel of a 16-bit grey PNG: whatever a row's filter, the
    first pixel of the first row is stored as it is."""
    at, idat = 8, b""
    while at < len(png):
        (length,) = struct.unpack(">I", png[at : at + 4])
        if png[at + 4 : at + 8] == b"IDAT":
            idat += png[at + 8 : at + 8 + length]
        at += 12 + length
    raw = zlib.decompress(idat)
    return int(struct.unpack(">H", raw[1:3])[0])


def _jpeg(data: bytes) -> Image:
    """A JPEG's size, from its frame header, and its EXIF orientation."""
    at, size, exif = 2, (64, 64), {}
    while at + 4 <= len(data) and data[at] == 0xFF:
        marker = data[at + 1]
        if marker in (0xD9, 0xDA):
            break
        (length,) = struct.unpack(">H", data[at + 2 : at + 4])
        body = data[at + 4 : at + 2 + length]
        if marker == 0xE1 and body.startswith(b"Exif\x00\x00"):
            orientation = _orientation(body[6:])
            if orientation is not None:
                exif[_ORIENTATION] = orientation
        elif marker in (0xC0, 0xC1, 0xC2):
            height, width = struct.unpack(">HH", body[1:5])
            size = (width, height)
        at += 2 + length
    return Image("RGB", size, (0, 0, 0), exif)


def _orientation(tiff: bytes) -> int | None:
    order = "<" if tiff[:2] == b"II" else ">"
    (first,) = struct.unpack(order + "I", tiff[4:8])
    (count,) = struct.unpack(order + "H", tiff[first : first + 2])
    for index in range(count):
        entry = tiff[first + 2 + 12 * index : first + 14 + 12 * index]
        tag, _kind, _n = struct.unpack(order + "HHI", entry[:8])
        if tag == _ORIENTATION:
            return int(struct.unpack(order + "H", entry[8:10])[0])
    return None


def _png(size: tuple[int, int], colour: tuple[int, int, int], text: dict[str, str]) -> bytes:
    def chunk(kind: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(kind + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", crc)

    width, height = size
    row = b"\x00" + bytes(colour) * width
    chunks = [chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))]
    for key, value in text.items():
        chunks.append(chunk(b"tEXt", key.encode("latin-1") + b"\x00" + value.encode("latin-1")))
    chunks.append(chunk(b"IDAT", zlib.compress(row * height)))
    chunks.append(chunk(b"IEND", b""))
    return b"\x89PNG\r\n\x1a\n" + b"".join(chunks)
