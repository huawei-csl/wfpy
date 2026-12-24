"""Video generator
Makes a short video of the text it is given, with a video model on this machine.
"""
from wfpy import File, Port, agent


@agent(
    prompt="{in.Scene}, slow camera movement",
    transport="local",
    model="video-model",
    options={"size": "720x480", "frames": 49, "fps": 8, "steps": 50, "seed": 0},
)
class VideoGenerator:
    """A generation agent: one MP4 for each text on Scene.

    `model` names the [models.video-model] table of .wfpy/connectors.toml
    (or of ~/.config/wfpy/connectors.toml), which says the model (a hub id
    or a folder) and its host, and for a large model its `offload`: rename
    it to your table, or write a hub id in its place. Nothing is loaded when
    the class is made or planned; a model that is not in the cache fails
    the first firing, and the message names `wfpy models pull`.

    A video takes minutes: the agent's limit is an hour unless `timeout_ms`
    says otherwise. The model may change `frames` to a count it can make,
    and the run says the count written. Install the PyTorch build for your
    GPU first, then `pip install "wfpy[local,video]"` (`local` alone for a
    `.gif` port); the extra brings PyPI's PyTorch otherwise.
    """

    class Ports:
        Scene = Port[str](direction="in")
        Video = Port[File](direction="out", ext=".mp4")
