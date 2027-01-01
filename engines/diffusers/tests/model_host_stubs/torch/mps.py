"""A stand-in for ``torch.mps``: PyTorch's MPS allocator on a Mac's unified
memory. As CUDA's caching allocator, it keeps a block a tensor gave back for
a later tensor no larger than it (``driver_allocated_memory`` counts the
blocks kept) until ``empty_cache`` gives them back to the system.
``WFPY_STUB_MPS_KEPT_MB`` is what the Metal driver keeps allocated for a
process that has used the device once its cache is emptied (MPS's and
MPSGraph's own: 10 MB after a picture on an M1 Max).

``WFPY_STUB_MPS_LOW_WATERMARK_MB`` (none by default) stands for the
allocator's low watermark, which PyTorch's ``MPSAllocator.h`` describes as a
soft limit it keeps its allocations under by collecting its cached buffers
(``PYTORCH_MPS_LOW_WATERMARK_RATIO`` sets it, as a ratio of the device's
recommended working set): here an allocation that no kept block serves, and
that would take the driver's figure past it, first gives every kept block
back. So under memory pressure a call's figure can be higher at a step's end
than after the call, which is what the host's reading at each step's end is
for. That a real run gives its cached blocks back in that way, and when, is
assumed from that description, not measured: the Mac's round 7 measures it
(``figures.py`` under a low watermark, sampled every 5 ms during the call)."""

from __future__ import annotations

import threading

import _wfpy_stub as stub

_GUARD = threading.RLock()
_STATE = {"allocated": 0, "used": 0}
# The blocks given back by tensors and kept by the allocator, in bytes.
_CACHED: list[int] = []


def _kept() -> int:
    return int(stub.number("MPS_KEPT_MB", 0) * stub.MIB) if _STATE["used"] else 0


def _driver() -> int:
    return _STATE["allocated"] + sum(_CACHED) + _kept()


class _Memory:
    """``mb`` MiB allocated on the MPS device while this object lives: the
    smallest kept block that holds it, or a new one."""

    def __init__(self, mb: float) -> None:
        size = int(mb * stub.MIB)
        with _GUARD:
            _STATE["used"] = 1
            fitting = [block for block in _CACHED if block >= size]
            if fitting:
                self.size = min(fitting)
                _CACHED.remove(self.size)
            else:
                self.size = size
                low = stub.number("MPS_LOW_WATERMARK_MB", 0) * stub.MIB
                if low and _CACHED and _driver() + size > low:
                    released = sum(_CACHED)
                    _CACHED.clear()
                    stub.record("torch.mps.released_cached", released_mb=released // stub.MIB)
            _STATE["allocated"] += self.size

    def __del__(self) -> None:
        try:
            with _GUARD:
                _STATE["allocated"] -= self.size
                _CACHED.append(self.size)
        except Exception:  # noqa: BLE001 - at the interpreter's end
            pass


def current_allocated_memory() -> int:
    return _STATE["allocated"]


def driver_allocated_memory() -> int:
    return _driver()


def empty_cache() -> None:
    with _GUARD:
        _CACHED.clear()
        driver = _driver()
    stub.record(
        "torch.mps.empty_cache",
        allocated_mb=_STATE["allocated"] // stub.MIB,
        driver_mb=driver // stub.MIB,
    )
