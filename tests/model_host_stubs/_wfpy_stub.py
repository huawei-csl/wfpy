"""What the stand-ins of torch, diffusers and Pillow share.

wfpy's tests run the diffusers engine of the model host (``_model_host.py``)
in a real host process, on an interpreter whose site-packages hold these
stand-ins instead of the libraries (``tests/test_generation_diffusers.py``
makes that environment). They have the names, signatures and behaviour the
engine relies on, and record what the engine asked of them: each call is a
JSON line appended to the file that ``WFPY_STUB_LOG`` names. How they behave
is read from ``WFPY_STUB_*`` variables, which a test sets in the host's
``[hosts.*] env``. ``tests/manual/check_real_model.py`` compares their
signatures with those of the real libraries.
"""

from __future__ import annotations

import json
import os
import threading
from typing import Any

_LOCK = threading.Lock()
MIB = 1024 * 1024


def record(event: str, **fields: Any) -> None:
    path = os.environ.get("WFPY_STUB_LOG")
    if not path:
        return
    line = json.dumps({"event": event, "pid": os.getpid(), **fields}, default=repr)
    with _LOCK, open(path, "a", encoding="utf-8") as fp:
        fp.write(line + "\n")


def setting(name: str, default: str = "") -> str:
    return os.environ.get(f"WFPY_STUB_{name}", default)


def number(name: str, default: float) -> float:
    value = setting(name)
    return float(value) if value else default


def noise(where: str) -> None:
    """Print as a library does: to sys.stdout, and to descriptor 1."""
    if setting("NOISE"):
        print(f"stub {where}: a line printed to standard output", flush=True)
        os.write(1, f"stub {where}: a line written to descriptor 1\n".encode())
