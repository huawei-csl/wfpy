"""18: A model that draws is an agent too.

An image or video model is an ``@agent``: an actor with ports, wired with
the same ``connect()``, that fires when its inputs are ready. Only its
transport differs from a language model's. ``transport="local"`` runs the
model in a model host, a process that wfpy starts at the first firing that
needs it and keeps until the run ends, so that the next firing does not load
the model again. ``transport="http-media"`` asks an image server or a hosted
API for the picture instead.

A generation agent does not converse. Its ``prompt`` is a template, and each
``{in.Port}`` in it is the text of that input port. A ``File`` input with an
image extension is an image input: the model is given its path, in the role
that ``options["roles"]`` names (``reference``, or ``mask`` beside a
reference). Each output port gets one file a firing, and its extension says
whether the model makes an image (``.png``, ``.jpg``, ``.webp``) or a video
(``.mp4``, ``.gif``).

Here a ``Painter`` makes a picture from a subject (text to image), and a
``Restyler`` paints that picture again in a style (image to image). The
picture is a token like any other: it goes both to the workflow's output and
to the restyler.

``model="fake"`` keeps the example offline. wfpy's fake engine loads nothing,
needs nothing beyond the standard library, and writes a small PNG whose
colours come from the firing's seed, with the prompt it was given in the
file's ``parameters`` text chunk.

The same agents run a real model with no other change to the graph:

- **A local model.** Install the PyTorch build for your device first, then
  ``wfpy[local]``, whose accelerate would otherwise bring PyPI's build (see
  the README's Dependencies), put the model in the cache with
  ``wfpy models pull segmind/Segmind-Vega``, and write
  ``model="segmind/Segmind-Vega"``. A ``[models.<name>]`` table in
  ``.wfpy/connectors.toml`` can name the model instead, with its revision,
  dtype and host. A run downloads no model unless it is allowed to
  (``--allow-model-download``).
- **A hosted API.** Install ``wfpy[agent]``, write
  ``transport="http-media"`` and ``model="openai/<image model>"`` with
  ``OPENAI_API_KEY`` set, or name a ``[models.<name>]`` table of
  ``engine = "http"`` with its ``endpoint`` and ``api_key_env``. Leave out
  ``strength``, which only the local transport takes. Each firing is then a
  request that the provider may bill.

Run it::

    wfpy run examples/18_generation_agents.py -i "Subject=a lighthouse at dusk" -i Style=watercolour
    python examples/18_generation_agents.py

Expected output, the path of each picture in the folder of the run::

    {'Picture': ['.../wf-out/<run>/Picture.png'], 'Variation': ['.../wf-out/<run>/Variation.png']}
"""

from wfpy import File, Port, agent, connect, run, workflow


@agent(
    prompt="a poster of {in.Subject}, flat colours",
    transport="local",
    model="fake",
    # The seed of each firing is derived from this one, the node and the
    # firing: the same graph gives the same seeds in every run.
    options={"seed": 7, "size": "64x64"},
)
class Painter:
    """Text to image: one picture for each subject."""

    class Ports:
        Subject = Port[str](direction="in")
        Picture = Port[File](direction="out", ext=".png")


@agent(
    prompt="{in.Style}",
    transport="local",
    model="fake",
    # A single image input is the reference without a role; the role is
    # written here to show where it goes. `strength` says how far the model
    # may move from the reference (0 keeps it, 1 ignores it).
    options={"roles": {"Photo": "reference"}, "strength": 0.6, "seed": 7},
)
class Restyler:
    """Image to image: the picture it is given, painted again in a style."""

    class Ports:
        Photo = Port[File](direction="in", ext=".png")
        Style = Port[str](direction="in")
        Picture = Port[File](direction="out", ext=".png")


@workflow(
    inputs={"Subject": str, "Style": str},
    outputs={"Picture": File(ext=".png"), "Variation": File(ext=".png")},
)
def poster() -> None:
    painter = Painter()
    restyler = Restyler()
    connect("Subject", painter.Subject)
    connect(painter.Picture, restyler.Photo)
    connect("Style", restyler.Style)
    connect(painter.Picture, "Picture")
    connect(restyler.Picture, "Variation")


if __name__ == "__main__":
    print(run(poster, inputs={"Subject": "a lighthouse at dusk", "Style": "watercolour"}))
