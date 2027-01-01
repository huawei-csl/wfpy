"""The package of the diffusers engine (`engines/diffusers`) as these tests find
it: this tree's own, as if pip had installed it, whatever else is installed."""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PROJECT = ROOT / "engines" / "diffusers"
#: The engine: its two files.
FOLDER = PROJECT / "src" / "wfpy_diffusers"
#: The stand-ins of its libraries, for a host's path.
STUBS = PROJECT / "tests" / "model_host_stubs"
_SAID = dict(
    re.findall(
        r'^(name|version|diffusers) = "([^"]+)"$',
        (PROJECT / "pyproject.toml").read_text(encoding="utf-8"),
        re.M,
    )
)
VERSION = _SAID["version"]


def metadata_in(folder: Path, name: str = "", engine: str = "", value: str = "") -> Path:
    """Write what pip keeps of an installed package into ``folder``: of this
    one, by its own ``pyproject.toml``, or of another that is called ``name``
    and has ``engine``, an entry point of ``value``."""
    name = name or _SAID["name"]
    kept = folder / f"{re.sub('[-_.]+', '_', name)}-{VERSION}.dist-info"
    kept.mkdir(parents=True)
    (kept / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {name}\nVersion: {VERSION}\n")
    (kept / "entry_points.txt").write_text(
        f"[wfpy.engines]\n{engine or 'diffusers'} = {value or _SAID['diffusers']}\n"
    )
    return kept


def paths_with(folder: Path) -> list[str]:
    """What a Python needs on its path to have it installed; the metadata are
    written into ``folder``."""
    metadata_in(folder)
    return [str(folder), str(FOLDER.parent)]


def put_on_the_path(folder: Path) -> None:
    """For this process, and for what it starts."""
    paths = paths_with(folder)
    sys.path[:0] = paths
    before = os.environ.get("PYTHONPATH")
    os.environ["PYTHONPATH"] = os.pathsep.join([*paths, *([before] if before else [])])
