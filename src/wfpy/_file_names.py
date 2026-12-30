"""The names of the files wfpy makes for the ports of a node.

A port may have any name (`Port[File](name="the/doc")`), a workflow's input
and output too, and a name is never a path: whatever is in it, its file is in
the folder the run made for it. Each file named after a port has its name
from here.
"""

from __future__ import annotations

import hashlib
import os
import unicodedata
from pathlib import Path

#: The most bytes of a name that go into a file's name, of the 255 a file's
#: name can have.
MOST_BYTES = 100

#: What no file's name can hold on this system, or parts a path on another.
_NOT_IN_A_NAME = frozenset('/\\<>:"|?*' if os.name == "nt" else "/\\")


def name_part(name: str) -> str:
    """The name of a port as one part of a file's name.

    The name itself where it can be one. Else what a file's name cannot hold
    is `_` (a `/`, a control character), as is each dot of a name of dots
    alone, a long name is cut, and a mark made of the whole name follows, so
    that two names have two files (`the/doc` is `the_doc-36c9f1cb`).
    """
    text = "".join(
        "_"
        if char in _NOT_IN_A_NAME or unicodedata.category(char) in ("Cc", "Cs", "Zl", "Zp")
        else char
        for char in name
    )
    if not text.strip("."):
        text = "_" * max(len(text), 1)
    text = text.encode("utf-8")[:MOST_BYTES].decode("utf-8", "ignore")
    if text == name:
        return name
    mark = hashlib.sha256(name.encode("utf-8", "surrogatepass")).hexdigest()[:8]
    return f"{text}-{mark}"


def output_file(
    folder: str | Path, node: str, port_name: str, fire_count: int, ext: str = ""
) -> Path:
    """The file of what the node `node` gives on `port_name` at a firing."""
    return Path(folder) / f"{node}__{name_part(port_name)}__{fire_count}{ext}"
