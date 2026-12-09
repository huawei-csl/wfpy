"""Plotter
Draws a plot of the data in its request as a PNG image, with matplotlib.
"""
import sys

from wfpy import File, Port, agent


@agent(
    prompt=(
        "inputs.In holds data and says what to show of it. The data is written "
        "in it (CSV, JSON or a table) or it is the path of a data file: then "
        "read that file. Write a short Python script that draws the plot with "
        'matplotlib on the Agg backend (matplotlib.use("Agg")): a title, '
        "labelled axes, and a legend when there is more than one series. Save "
        "it as a PNG file in your working directory, run the script, and give "
        "the absolute path of the PNG file as the value of Plot. If no Python "
        "you can run has matplotlib, do not install it: give the text "
        '"matplotlib is not installed" as the value of Plot instead.'
    ),
    transport="acp",
    cli_tools_mode="native",
    stateful=False,
    output_validators=[
        {
            # A real PNG, read with the standard library only: its signature,
            # every chunk whole (its CRC), the header first and the end last,
            # and the image data inflating.
            "cmd": sys.executable,
            "args": [
                "-c",
                r"""
import sys, zlib
path = sys.argv[1]
data = open(path, "rb").read()
if not data:
    sys.exit(f"{path} is empty, not a PNG image")
if not data.startswith(b"\x89PNG\r\n\x1a\n"):
    text = data[:200].decode("utf-8", "replace").strip()
    sys.exit(f"{path} is not a PNG image" + (f": it holds the text {text!r}" if text.isprintable() else ""))
chunks, image, pos, kind = {}, b"", 8, b""
while pos < len(data):
    size = int.from_bytes(data[pos:pos + 4], "big")
    kind, body = data[pos + 4:pos + 8], data[pos + 8:pos + 8 + size]
    crc = data[pos + 8 + size:pos + 12 + size]
    if len(body) != size or len(crc) != 4 or zlib.crc32(kind + body) != int.from_bytes(crc, "big"):
        sys.exit(f"{path}: the PNG is cut short or damaged in its {kind.decode('latin-1')} chunk")
    if not chunks and kind != b"IHDR":
        sys.exit(f"{path}: the PNG does not start with its header (IHDR)")
    chunks.setdefault(kind, body)
    image += body if kind == b"IDAT" else b""
    pos += 12 + size
if b"IDAT" not in chunks or kind != b"IEND":
    sys.exit(f"{path}: the PNG has no image data (IDAT) or no end (IEND)")
width, height = int.from_bytes(chunks[b"IHDR"][:4], "big"), int.from_bytes(chunks[b"IHDR"][4:8], "big")
try:
    zlib.decompress(image)
except zlib.error as error:
    sys.exit(f"{path}: the image data of the PNG does not inflate ({error})")
if not width or not height:
    sys.exit(f"{path}: the PNG is {width} x {height} pixels")
print(f"{path}: a PNG image of {width} x {height} pixels")
""",
                "{file}",
            ],
            "ports": ["Plot"],
            "max_repair_attempts": 3,
        }
    ],
)
class Plotter:
    """A PNG, because every VS Code opens a PNG as an image.

    A double click on the file, on a viewer node after it, or in the Viewers
    list opens the built-in image preview, and a model that reads images
    reads a PNG. VS Code 1.149 previews an SVG too, but older ones open it
    as XML text, and few models read an SVG as an image. matplotlib writes a
    PNG with no display.

    Give a data file by its absolute path: the agent works in the run's
    folder. Each request stands alone (stateful=False): a plot is drawn
    from the data in its own request, never from an earlier one. A change
    ("now as a bar chart") is a new request with the data again; delete
    `stateful=False` when a loop sends only the change.

    The agent runs Python with its own tools. Without matplotlib it installs
    nothing: it gives "matplotlib is not installed" for Plot, the check
    fails on that text and asks for a repair, and after the last one the
    run logs a warning and hands that text on as the file.
    """

    class Ports:
        In = Port[str](direction="in")  # the data, inline or as a file path, and what to show
        Plot = Port[File](direction="out", ext=".png")
