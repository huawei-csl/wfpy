"""A picture engine that works as it is: a stripe for each word of the text,
its colours by the seed.

The places to change are marked CHANGE. wfpy runs this file in a process of
its own, on the model host's Python, and hands each function a `job`: there is
nothing to import from wfpy. Import your model's library inside the functions,
not up here, so that wfpy can say what is missing before anything is loaded.
"""

import random
import struct
import zlib


def load(request, job):
    """Called once. What it returns is the model: `generate` gets it back."""
    # CHANGE: load your model and return it. With PyTorch that is:
    #   import torch
    #   from their_library import TheirModel
    #   device = job.torch_device(torch)
    #   return TheirModel.from_pretrained(request["folder"]).to(device)
    return {"contrast": 200}


def generate(model, request, job):
    """Called each time an agent fires. It writes every file asked for."""
    words = request["prompt"].split()
    if not words:
        # How an engine says no: wfpy shows the sentence and keeps the model.
        raise job.error("bad-input", "There is no text to make a picture of.")
    width, height = (int(side) for side in job.option("size").split("x"))
    steps, outputs = job.option("steps"), request["outputs"]
    for number, output in enumerate(outputs):
        dice = random.Random(output["seed"])
        stripes = [bytes([128, 128, 128]) for _ in words]
        for step in range(steps):
            # CHANGE: one step of your model. Each output has its own seed.
            for n, colour in enumerate(stripes):
                moved = (c + dice.randint(-1, 1) * model["contrast"] // steps for c in colour)
                stripes[n] = bytes(min(255, max(0, c)) for c in moved)
            # Say each step as it ends: it moves the bar, and it is where a
            # stop ends the work. The total is for all the outputs together.
            job.step(number * steps + step + 1, len(outputs) * steps)
        rows = [stripes[y * len(stripes) // height] * width for y in range(height)]
        # CHANGE: most libraries write the file themselves: picture.save(output["path"]).
        write_png(output["path"], width, height, rows)
        job.wrote(output, width=width, height=height)


def write_png(path, width, height, rows):
    """A PNG of `rows`, each three bytes a pixel."""

    def part(name, data):
        check = struct.pack(">I", zlib.crc32(name + data))
        return struct.pack(">I", len(data)) + name + data + check

    with open(path, "wb") as file:
        file.write(b"\x89PNG\r\n\x1a\n")
        file.write(part(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)))
        file.write(part(b"IDAT", zlib.compress(b"".join(b"\x00" + row for row in rows))))
        file.write(part(b"IEND", b""))
