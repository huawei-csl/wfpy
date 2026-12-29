"""A sound engine that works as it is: a note for each word of the text, its
pitch by the seed.

The places to change are marked CHANGE. wfpy runs this file in a process of
its own, on the model host's Python, and hands each function a `job`: there is
nothing to import from wfpy. Import your model's library inside the functions,
not up here, so that wfpy can say what is missing before anything is loaded.
"""

import math


def load(request, job):
    """Called once. What it returns is the model: `generate` gets it back."""
    # CHANGE: load your model and return it. With PyTorch that is:
    #   import torch
    #   from their_library import TheirModel
    #   device = job.torch_device(torch)
    #   return TheirModel.from_pretrained(request["folder"]).to(device)
    return {"rate": 16000}


def generate(model, request, job):
    """Called each time an agent fires. It writes every file asked for."""
    words = request["prompt"].split()
    if not words:
        # How an engine says no: wfpy shows the sentence and keeps the model.
        raise job.error("bad-input", "There is no text to make a sound of.")
    seconds, steps = job.option("seconds"), job.option("steps")
    outputs, rate = request["outputs"], model["rate"]
    count = int(seconds * rate)
    for number, output in enumerate(outputs):
        samples = [0.0] * count
        for step in range(steps):
            # CHANGE: one step of your model. Each output has its own seed.
            pitch = (200 + output["seed"] % 400) * (step + 1)
            for n in range(count):
                note = n * len(words) // count
                samples[n] += math.sin(2 * math.pi * pitch * (1 + note / 4) * n / rate)
            # Say each step as it ends: it moves the bar, and it is where a
            # stop ends the work. The total is for all the outputs together.
            job.step(number * steps + step + 1, len(outputs) * steps)
        # CHANGE: your model's samples, from -1 to 1. One channel is a plain
        # list, array or tensor; more are (channels, samples).
        job.write_sound(output, [sample / steps / 2 for sample in samples], rate)
