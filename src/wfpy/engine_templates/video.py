"""A video engine that works as it is: a block that moves over a stripe for
each word of the text, its colours by the seed.

The places to change are marked CHANGE. wfpy runs this file in a process of
its own, on the model host's Python, and hands each function a `job`: there is
nothing to import from wfpy. Import your model's library inside the functions,
not up here, so that wfpy can say what is missing before anything is loaded.
"""

import random
import struct


def load(request, job):
    """Called once. What it returns is the model: `generate` gets it back."""
    # CHANGE: load your model and return it. With PyTorch that is:
    #   import torch
    #   from their_library import TheirModel
    #   device = job.torch_device(torch)
    #   return TheirModel.from_pretrained(request["folder"]).to(device)
    return {"block": 8}


def generate(model, request, job):
    """Called each time an agent fires. It writes every file asked for."""
    words = request["prompt"].split()
    if not words:
        # How an engine says no: wfpy shows the sentence and keeps the model.
        raise job.error("bad-input", "There is no text to make a video of.")
    width, height = (int(side) for side in job.option("size").split("x"))
    frames, fps = job.option("frames"), job.option("fps")
    steps, outputs = job.option("steps"), request["outputs"]
    side = max(1, min(width, height) // model["block"])
    for number, output in enumerate(outputs):
        dice = random.Random(output["seed"])
        colours = b""
        for step in range(steps):
            # CHANGE: one step of your model. Each output has its own seed.
            colours = bytes(dice.randrange(256) for _ in range(3 * 128))
            # Say each step as it ends: it moves the bar, and it is where a
            # stop ends the work. The total is for all the outputs together.
            job.step(number * steps + step + 1, len(outputs) * steps)
        clip = []
        for frame in range(frames):
            left = (width - side) * frame // max(1, frames - 1)
            rows = []
            for y in range(height):
                row = bytearray([1 + (y * len(words) // height) % 127]) * width
                if y < side:
                    row[left : left + side] = bytes(side)
                rows.append(bytes(row))
            clip.append(b"".join(rows))
        # CHANGE: most libraries write the file themselves, to output["path"].
        write_gif(output["path"], width, height, colours, clip, fps)
        job.wrote(output, width=width, height=height, frames=frames, fps=fps)


def write_gif(path, width, height, colours, clip, fps):
    """A GIF of `clip`: each frame a byte a pixel, one of the 128 `colours`."""
    with open(path, "wb") as file:
        file.write(b"GIF89a" + struct.pack("<HHBBB", width, height, 0xF6, 0, 0) + colours)
        file.write(b"\x21\xff\x0bNETSCAPE2.0\x03\x01\x00\x00\x00")
        for pixels in clip:
            file.write(b"\x21\xf9\x04\x00" + struct.pack("<HH", round(100 / fps), 0))
            file.write(b"\x2c" + struct.pack("<HHHHB", 0, 0, width, height, 0) + b"\x07")
            # Codes of eight bits, begun anew before they would need nine.
            starts = range(0, len(pixels), 126)
            codes = b"".join(b"\x80" + pixels[n : n + 126] for n in starts) + b"\x81"
            for n in range(0, len(codes), 255):
                file.write(bytes([len(codes[n : n + 255])]) + codes[n : n + 255])
            file.write(b"\x00")
        file.write(b"\x3b")
