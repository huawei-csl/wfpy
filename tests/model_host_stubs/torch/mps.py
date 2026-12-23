"""A stand-in for ``torch.mps``: PyTorch's MPS allocator on a Mac's unified
memory. As CUDA's caching allocator, it keeps the memory a tensor gave back
for the next one (``driver_allocated_memory`` counts it) until
``empty_cache`` gives it back to the system."""

from __future__ import annotations

import threading

import _wfpy_stub as stub

_GUARD = threading.RLock()
_STATE = {"allocated": 0, "driver": 0}


class _Memory:
    """``mb`` MiB allocated on the MPS device while this object lives."""

    def __init__(self, mb: float) -> None:
        self.size = int(mb * stub.MIB)
        with _GUARD:
            _STATE["allocated"] += self.size
            _STATE["driver"] = max(_STATE["driver"], _STATE["allocated"])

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
        _STATE["driver"] = _STATE["allocated"]
    stub.record(
        "torch.mps.empty_cache",
        allocated_mb=_STATE["allocated"] // stub.MIB,
        driver_mb=_STATE["driver"] // stub.MIB,
    )
