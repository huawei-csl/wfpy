"""A stand-in for ``torch.mps``: PyTorch's MPS allocator on a Mac's unified
memory. As CUDA's caching allocator, it keeps the memory a tensor gave back
for the next one (``driver_allocated_memory`` counts it) until
``empty_cache`` gives it back to the system. ``WFPY_STUB_MPS_KEPT_MB`` is
what the Metal driver keeps allocated for a process that has used the
device once its cache is emptied (MPS's and MPSGraph's own: 10 MB after a
picture on an M1 Max)."""

from __future__ import annotations

import threading

import _wfpy_stub as stub

_GUARD = threading.RLock()
_STATE = {"allocated": 0, "driver": 0, "used": 0}


def _kept() -> int:
    return int(stub.number("MPS_KEPT_MB", 0) * stub.MIB) if _STATE["used"] else 0


class _Memory:
    """``mb`` MiB allocated on the MPS device while this object lives."""

    def __init__(self, mb: float) -> None:
        self.size = int(mb * stub.MIB)
        with _GUARD:
            _STATE["used"] = 1
            _STATE["allocated"] += self.size
            _STATE["driver"] = max(_STATE["driver"], _STATE["allocated"] + _kept())

    def __del__(self) -> None:
        try:
            with _GUARD:
                _STATE["allocated"] -= self.size
        except Exception:  # noqa: BLE001 - at the interpreter's end
            pass


def current_allocated_memory() -> int:
    return _STATE["allocated"]


def driver_allocated_memory() -> int:
    return _STATE["driver"]


def empty_cache() -> None:
    with _GUARD:
        _STATE["driver"] = _STATE["allocated"] + _kept()
    stub.record(
        "torch.mps.empty_cache",
        allocated_mb=_STATE["allocated"] // stub.MIB,
        driver_mb=_STATE["driver"] // stub.MIB,
    )
