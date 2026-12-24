"""Image editor
Changes a picture as its instruction says, with an image server or a hosted API.
"""
from wfpy import File, Port, agent


@agent(
    prompt="{in.Instruction}",
    transport="http-media",
    model="image-server",
    options={"roles": {"Photo": "reference"}, "size": "1024x1024", "seed": 0},
)
class ImageEditor:
    """A generation agent on a server: the picture on Photo, changed as the
    text on Instruction says, one PNG a firing.

    `model` names the [models.image-server] table of .wfpy/connectors.toml
    (or of ~/.config/wfpy/connectors.toml), with `engine = "http"`, the
    server's `endpoint`, its dialect (`api`: openai, localai, vllm-omni,
    sd-server or sglang) and `api_key_env`, the variable that holds its key.
    For OpenAI's own API, write model="openai/<image model>" and set
    OPENAI_API_KEY instead. Nothing is sent when the class is made or
    planned; each firing is a request the provider may bill.

    Photo is the reference image of the edit (`roles`); a second image
    input in the role "mask" says where to change it. Needs
    `pip install "wfpy[agent]"`.
    """

    class Ports:
        Photo = Port[File](direction="in", ext=".png")
        Instruction = Port[str](direction="in")
        Image = Port[File](direction="out", ext=".png")
