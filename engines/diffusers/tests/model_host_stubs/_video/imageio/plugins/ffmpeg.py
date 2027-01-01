"""imageio's ffmpeg plugin: the executable from imageio-ffmpeg, and a
writer of an .mp4 that writes an MP4 file's head and records its frames."""

from __future__ import annotations

import builtins
import struct
import time
from typing import Any

import _wfpy_stub as stub

try:
    import imageio_ffmpeg
except ImportError:  # as the real plugin: get_exe then fails with AttributeError
    imageio_ffmpeg = None


def get_exe() -> str:
    return imageio_ffmpeg.get_ffmpeg_exe()  # type: ignore[union-attr]


class _Writer:
    def __init__(self, path: str, kwargs: dict[str, Any]) -> None:
        self.path = path
        self.kwargs = kwargs
        self.frames: list[Any] = []

    def __enter__(self) -> _Writer:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def append_data(self, im: Any, meta: Any = None) -> None:
        self.frames.append(im)

    def close(self) -> None:
        exe = get_exe()
        # A slow write (``WFPY_STUB_WRITE_S``): a test cancels during it.
        stub.record("video.writing", path=self.path)
        time.sleep(stub.number("WRITE_S", 0))
        stub.writes()
        sizes = sorted({tuple(frame.size) for frame in self.frames})
        stub.record(
            "video.write",
            path=self.path,
            frames=len(self.frames),
            sizes=[list(size) for size in sizes],
            fps=self.kwargs.get("fps"),
            exe=exe,
        )
        head = struct.pack(">I", 24) + b"ftypisom" + struct.pack(">I", 512) + b"isomiso2"
        with builtins.open(self.path, "wb") as out:
            out.write(head + struct.pack(">I", 8) + b"mdat")
