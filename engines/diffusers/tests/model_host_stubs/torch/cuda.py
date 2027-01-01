"""A stand-in for ``torch.cuda``: one device of the capability, kernels and
free memory the ``WFPY_STUB_*`` variables give, and PyTorch's caching
allocator on it. The device is shared by every process of the stand-ins
that names one ``WFPY_STUB_DEVICE`` folder, as a host's model processes
share a card: each writes there what it holds (its reserved memory and its
CUDA context, ``WFPY_STUB_CONTEXT_MB``, made at its first call that uses the
device, as the real one is), and the free memory is the card's less all of
it, from the processes that are alive. Memory a stand-in pipeline holds (``Memory``) is allocated
while the object lives and reserved until ``empty_cache`` gives back what
nothing allocates: as with the real allocator, a tensor that an error's
traceback still holds, or a cycle of references that no collection has
broken yet, keeps its memory however often the cache is emptied. With
``WFPY_STUB_BLOCK_MB``, the allocator reserves in blocks of that size, as
the real one reserves segments: what it holds can then pass what is
allocated within one generation, with no cache left from an earlier one."""

from __future__ import annotations

import os
import threading
from typing import Any

import _wfpy_stub as stub

import torch

_GUARD = threading.RLock()
_STATE = {"allocated": 0, "reserved": 0, "peak": 0, "peak_reserved": 0, "context": -1}


def _touch() -> None:
    """The device used: the process's context made at its first use, and
    what it holds written to the device's folder."""
    with _GUARD:
        if _STATE["context"] < 0:
            context = int(stub.number("CONTEXT_MB", 0) * stub.MIB)
            free = int(stub.number("FREE_MB", 30000) * stub.MIB) - _others()
            if context > free:
                # As CUDA fails to make a context on a card that has no room
                # for it.
                raise RuntimeError("CUDA error: out of memory")
            _STATE["context"] = context
        folder = stub.setting("DEVICE")
        if not folder:
            return
        os.makedirs(folder, exist_ok=True)
        path = os.path.join(folder, str(os.getpid()))
        with open(path + ".tmp", "w", encoding="utf-8") as fp:
            fp.write(str(_STATE["reserved"] + _STATE["context"]))
        os.replace(path + ".tmp", path)


def _others() -> int:
    """What the other live processes of the device hold."""
    folder = stub.setting("DEVICE")
    total = 0
    if not folder or not os.path.isdir(folder):
        return 0
    for name in os.listdir(folder):
        if not name.isdigit() or int(name) == os.getpid():
            continue
        try:
            os.kill(int(name), 0)
        except ProcessLookupError:
            continue
        except OSError:
            pass
        try:
            with open(os.path.join(folder, name), encoding="utf-8") as fp:
                total += int(fp.read() or 0)
        except (OSError, ValueError):
            continue
    return total


def _in_blocks(size: int) -> int:
    """``size`` rounded up to the allocator's blocks (``WFPY_STUB_BLOCK_MB``)."""
    block = int(stub.number("BLOCK_MB", 0) * stub.MIB)
    return -(-size // block) * block if block > 0 else size


class _Memory:
    """``mb`` MiB allocated on the device while this object lives. With
    ``WFPY_STUB_FULL_DEVICE=1``, an allocation that needs more than the card
    has free fails as PyTorch's allocator fails it: once it has given its
    own process's cache back and tried again; another process's cache is
    not its to take."""

    def __init__(self, mb: float) -> None:
        # Nothing to give back if the allocation fails (``__del__`` runs).
        self.size = 0
        size = int(mb * stub.MIB)
        with _GUARD:
            allocated = _STATE["allocated"] + size
            reserved = max(_STATE["reserved"], _in_blocks(allocated))
            if stub.setting("FULL_DEVICE") == "1" and reserved > _STATE["reserved"]:
                room = (
                    int(stub.number("FREE_MB", 30000) * stub.MIB)
                    - max(_STATE["context"], 0)
                    - _others()
                )
                if reserved > room:
                    reserved = _in_blocks(allocated)
                if reserved > room:
                    raise torch.OutOfMemoryError(
                        f"CUDA out of memory. Tried to allocate {size / stub.MIB:.2f} MiB"
                    )
            self.size = size
            _STATE["allocated"] = allocated
            _STATE["reserved"] = reserved
            _STATE["peak"] = max(_STATE["peak"], _STATE["allocated"])
            _STATE["peak_reserved"] = max(_STATE["peak_reserved"], _STATE["reserved"])
        _touch()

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
    process reserves and its context, and what the other processes of the
    device hold. A build without CUDA (a Mac's, ``WFPY_STUB_CUDA=0``)
    refuses, as PyTorch's lazy CUDA initialisation does."""
    if not is_available():
        raise AssertionError("Torch not compiled with CUDA enabled")
    _touch()
    free = (
        int(stub.number("FREE_MB", 30000) * stub.MIB)
        - _STATE["reserved"]
        - _STATE["context"]
        - _others()
    )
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
    _touch()
    stub.record(
        "torch.cuda.empty_cache",
        allocated_mb=_STATE["allocated"] // stub.MIB,
        reserved_mb=_STATE["reserved"] // stub.MIB,
    )
