"""What the stand-ins of torch, diffusers and Pillow share.

wfpy's tests run the diffusers engine of the model host (``_model_host.py``)
in a real host process, on an interpreter whose site-packages hold these
stand-ins instead of the libraries (``engines/diffusers/tests/test_generation_diffusers.py``
makes that environment). They have the names, signatures and behaviour the
engine relies on, and record what the engine asked of them: each call is a
JSON line appended to the file that ``WFPY_STUB_LOG`` names. How they behave
is read from ``WFPY_STUB_*`` variables, which a test sets in the host's
``[hosts.*] env``. ``engines/diffusers/tests/manual/check_real_model.py`` compares their
signatures with those of the real libraries.
"""

from __future__ import annotations

import contextlib
import json
import os
import threading
import time
from typing import Any, Iterator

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


def gate(point: str) -> None:
    """Stop at ``point`` when ``WFPY_STUB_GATED`` names it: say so by the file
    ``<WFPY_STUB_GATE>/<point>.reached`` and wait, ten minutes at most, for
    ``<point>.open`` there, which the test writes once it has seen what it
    waits for. Not a library's: a test's way to hold a call at a point."""
    folder = setting("GATE")
    if not folder or point not in setting("GATED").split(","):
        return
    with open(os.path.join(folder, f"{point}.reached"), "a", encoding="utf-8") as fp:
        fp.write(f"{os.getpid()}\n")
    deadline = time.monotonic() + 600
    while not os.path.exists(os.path.join(folder, f"{point}.open")):
        if time.monotonic() > deadline:
            return
        time.sleep(0.05)


_written = 0


def writes() -> None:
    """The writing of a file: this process's first one raises as
    ``WFPY_STUB_WRITE_FAILS`` says (``oom``: PyTorch's error, ``error``: one
    of the encoder's own, ``disk``: the system's, which names no file)."""
    global _written
    _written += 1
    gate(f"write-{_written}")
    fails = setting("WRITE_FAILS")
    if not fails or _written > 1:
        return
    if fails == "oom":
        import torch

        raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 64.00 MiB")
    if fails == "disk":
        raise OSError(27, "File too large")
    raise RuntimeError("the stand-in's encoder failed")


_calls = 0


def gate_call() -> None:
    """The gate of this process's nth call of a pipeline: ``call-1``, ``call-2``."""
    global _calls
    _calls += 1
    gate(f"call-{_calls}")


# ── The state a build of modules sets for the whole process ─────────────
#
# diffusers' from_pretrained builds each model's modules under accelerate's
# init_empty_weights (low_cpu_mem_usage, its default), and peft builds a
# LoRA's layers under its own copy of it (diffusers' load_lora_weights):
# both put a function of their own in place of nn.Module.register_parameter
# for the whole process, one that makes meta tensors, and put back at their
# end the function they read at their start. A build on another thread in
# that window reads the first one's function, makes meta modules, which fail
# where the weights are copied ("Cannot copy out of meta tensor"), and at its
# end may put the first one's function back for good. A model's build also
# sets torch's default dtype to its own, which a pipeline's call on another
# thread reads wherever it makes a tensor without naming a dtype: diffusers'
# LCMScheduler computes its scalings so, which overflow in float16 and make
# a grey picture with no error (``reads_build_state``).

#: The function in place of nn.Module.register_parameter, by name: torch's
#: own (""), or the one a build put there ("meta").
_REGISTER = {"in_place": ""}

#: torch's words when a module of meta tensors is moved to a device.
META_COPY = (
    "Cannot copy out of meta tensor; no data! Please use torch.nn.Module.to_empty() instead "
    "of torch.nn.Module.to() when moving module from meta to a different device."
)


@contextlib.contextmanager
def building(what: str) -> Iterator[None]:
    """Build ``what``'s modules as the libraries do: read the function in
    place, put the one that makes meta tensors there, and put back what was
    read. A build that finds another's function in place records
    ``build.overlap`` and fails as the real one does; the gate ``build``
    holds a build inside its window."""
    found = _REGISTER["in_place"]
    _REGISTER["in_place"] = "meta"
    record("build.begin", what=what)
    try:
        if found:
            record("build.overlap", what=what)
            raise NotImplementedError(META_COPY)
        gate("build")
        yield
    finally:
        _REGISTER["in_place"] = found
        record("build.end", what=what)


def reads_build_state(pipeline: str) -> bool:
    """Whether a step of ``pipeline``'s call reads the state a build on
    another thread set (a build's window is open): recorded as
    ``pipe.read_build_state``, and the call's picture is another one, with
    no error. The stand-in does not tell a LoRA's window from a model's."""
    if not _REGISTER["in_place"]:
        return False
    record("pipe.read_build_state", pipeline=pipeline)
    return True
