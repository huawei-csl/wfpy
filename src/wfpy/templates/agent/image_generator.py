"""Image generator
Makes a picture of the text it is given, with an image model on this machine.
"""
from wfpy import File, Port, agent


@agent(
    prompt="{in.Subject}, soft light, fine detail",
    transport="local",
    model="image-model",
    options={
        "size": "1024x1024",
        "steps": 30,
        "seed": 0,
        "negative_prompt": "blurry, text, watermark",
    },
)
class ImageGenerator:
    """A generation agent: one picture for each text on Subject.

    `model` names the [models.image-model] table of .wfpy/connectors.toml
    (or of ~/.config/wfpy/connectors.toml), which says the model (a hub id
    or a folder), its revision, its dtype and its host: rename it to your
    table, or write a hub id in its place. Nothing is loaded when the class
    is made or planned. The first firing starts the model host and loads
    the model; a model that is not in the cache fails that firing, and the
    message names `wfpy models pull` and `--allow-model-download`.

    The prompt is a template: {in.Subject} is the text on the port. Each
    firing writes one PNG, with a seed drawn from `seed`, the node and the
    firing. Needs the PyTorch build for your GPU, installed first, then
    `pip install "wfpy[local]"` (which brings PyPI's PyTorch otherwise).
    """

    class Ports:
        Subject = Port[str](direction="in")
        Image = Port[File](direction="out", ext=".png")
