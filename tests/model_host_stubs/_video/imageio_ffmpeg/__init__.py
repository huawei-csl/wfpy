"""A stand-in for imageio-ffmpeg 0.8: ``get_ffmpeg_exe`` names the binary,
or fails as the real one does when none is found
(``WFPY_STUB_NO_FFMPEG``)."""

from __future__ import annotations

import os

import _wfpy_stub as stub

__version__ = "0.8.2+stub"


def get_ffmpeg_exe() -> str:
    exe = os.getenv("IMAGEIO_FFMPEG_EXE", None)
    if exe:
        return exe
    if stub.setting("NO_FFMPEG"):
        raise RuntimeError(
            "No ffmpeg exe could be found. Install ffmpeg on your system, "
            "or set the IMAGEIO_FFMPEG_EXE environment variable."
        )
    return "/stub/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64"
