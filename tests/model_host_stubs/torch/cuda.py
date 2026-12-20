"""A stand-in for ``torch.cuda``: one device of the capability, kernels and
free memory the ``WFPY_STUB_*`` variables give, and PyTorch's caching
allocator on it. Memory a stand-in pipeline holds (``Memory``) is allocated
while the object lives and reserved until ``empty_cache`` gives back what
nothing allocates: as with the real allocator, a tensor that an error's
traceback still holds, or a cycle of references that no collection has
broken yet, keeps its memory however often the cache is emptied. With
``WFPY_STUB_BLOCK_MB``, the allocator reserves in blocks of that size, as
the real one reserves segments: what it holds can then pass what is
allocated within one generation, with no cache left from an earlier one."""

from __future__ import annotations

import threading
from typing import Any

import _wfpy_stub as stub

import torch

_GUARD = threading.RLock()
_STATE = {"allocated": 0, "reserved": 0, "peak": 0, "peak_reserved": 0}


def _in_blocks(size: int) -> int:
    """``size`` rounded up to the allocator's blocks (``WFPY_STUB_BLOCK_MB``)."""
    block = int(stub.number("BLOCK_MB", 0) * stub.MIB)
    return -(-size // block) * block if block > 0 else size


class _Memory:
    """``mb`` MiB allocated on the device while this object lives."""

    def __init__(self, mb: float) -> None:
        self.size = int(mb * stub.MIB)
        with _GUARD:
            _STATE["allocated"] += self.size
            _STATE["reserved"] = max(_STATE["reserved"], _in_blocks(_STATE["allocated"]))
            _STATE["peak"] = max(_STATE["peak"], _STATE["allocated"])
            _STATE["peak_reserved"] = max(_STATE["peak_reserved"], _STATE["reserved"])

    def __del__(self) -> None:
        try:
            with _GUARD:
                _STATE["allocated"] -= self.size
        except Exception:  # noqa: BLE001 - at the interpreter's end
            pass


OutOfMemoryError = torch.OutOfMemoryError


def is_available() -> bool:
    return stub.setting("CUDA", "1") == "1"


def device_count() -> int:
    return int(stub.setting("CUDA_COUNT", "1")) if is_available() else 0


def current_device() -> int:
    return 0


def get_device_capability(device: Any = None) -> tuple[int, int]:
    major, minor = stub.setting("CAPABILITY", "7.0").split(".")
    return int(major), int(minor)


def get_device_name(device: Any = None) -> str:
    return "Stub GPU"


def get_arch_list() -> list[str]:
    return [arch for arch in stub.setting("ARCHES", "sm_70,sm_80").split(",") if arch]


def mem_get_info(device: Any = None) -> tuple[int, int]:
    """The device's free memory: ``WFPY_STUB_FREE_MB`` less what this
    process reserves."""
    free = int(stub.number("FREE_MB", 30000) * stub.MIB) - _STATE["reserved"]
    return max(free, 0), int(32768 * stub.MIB)


def memory_allocated(device: Any = None) -> int:
    return _STATE["allocated"]


def memory_reserved(device: Any = None) -> int:
    return _STATE["reserved"]


def max_memory_allocated(device: Any = None) -> int:
    return _STATE["peak"]


def max_memory_reserved(device: Any = None) -> int:
    return _STATE["peak_reserved"]


def reset_peak_memory_stats(device: Any = None) -> None:
    with _GUARD:
        _STATE["peak"] = _STATE["allocated"]
        _STATE["peak_reserved"] = _STATE["reserved"]
    stub.record("torch.cuda.reset_peak_memory_stats", device=str(device))


def empty_cache() -> None:
    with _GUARD:
        _STATE["reserved"] = _in_blocks(_STATE["allocated"])
    stub.record(
        "torch.cuda.empty_cache",
        allocated_mb=_STATE["allocated"] // stub.MIB,
        reserved_mb=_STATE["reserved"] // stub.MIB,
    )
