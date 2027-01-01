"""A stand-in for ``diffusers.utils``: the two writers of a video, as
diffusers 0.43's ``export_utils`` has them. ``export_to_video`` writes
through imageio's ffmpeg when imageio can be imported, raises the
library's AttributeError when imageio's ffmpeg plugin finds no
imageio-ffmpeg, and without imageio takes the legacy OpenCV path, which
needs ``cv2`` (no stand-in: an ImportError, as diffusers raises without
OpenCV). ``export_to_gif`` saves the frames through Pillow."""

from __future__ import annotations

import importlib
import importlib.util
from typing import Any

import _wfpy_stub as stub


def export_to_gif(image: list[Any], output_gif_path: str | None = None, fps: int = 10) -> str:
    assert output_gif_path is not None, "the engine names the file"
    image[0].save(
        output_gif_path,
        save_all=True,
        append_images=image[1:],
        optimize=False,
        duration=1000 // fps,
        loop=0,
    )
    return output_gif_path


def export_to_video(
    video_frames: list[Any],
    output_video_path: str | None = None,
    fps: int = 10,
    quality: float = 5.0,
    bitrate: int | None = None,
    macro_block_size: int | None = 16,
) -> str:
    assert output_video_path is not None, "the engine names the file"
    if importlib.util.find_spec("imageio") is None:
        stub.record("export_to_video.legacy", path=output_video_path)
        raise ImportError(
            "\nexport_to_video requires the OpenCV library but it was not found in your "
            "environment. You can install it with pip: `pip install opencv-python`\n"
        )
    imageio = importlib.import_module("imageio")
    try:
        imageio.plugins.ffmpeg.get_exe()
    except AttributeError:
        raise AttributeError(
            "Found an existing imageio backend in your environment. Attempting to export video "
            "with imageio. \nUnable to find a compatible ffmpeg installation in your environment "
            "to use with imageio. Please install via `pip install imageio-ffmpeg"
        ) from None
    with imageio.get_writer(
        output_video_path,
        fps=fps,
        quality=quality,
        bitrate=bitrate,
        macro_block_size=macro_block_size,
    ) as writer:
        for frame in video_frames:
            writer.append_data(frame)
    return output_video_path
