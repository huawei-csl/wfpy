"""A stand-in for imageio 2.39: ``get_writer`` of an .mp4 through its
ffmpeg plugin, which writes the head of an MP4 file (an ``ftyp`` box) and
records the frames it was given (``WFPY_STUB_LOG``). As the real plugin,
it needs imageio-ffmpeg: without it, ``plugins.ffmpeg.get_exe`` raises
AttributeError (the module the plugin reads it from is None)."""

from __future__ import annotations

from typing import Any

from imageio import plugins as plugins

__version__ = "2.39.0+stub"


def get_writer(uri: Any, format: Any = None, mode: str = "?", **kwargs: Any) -> Any:
    return plugins.ffmpeg._Writer(str(uri), kwargs)
