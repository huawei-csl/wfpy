"""A stand-in for PyTorch: what the diffusers engine of wfpy's model host uses
(see ``_wfpy_stub``)."""

from __future__ import annotations

from typing import Any

import _wfpy_stub as stub

__version__ = "2.14.1+stub"


class dtype:
    def __init__(self, name: str, itemsize: int) -> None:
        self.name = name
        self.itemsize = itemsize

    def __repr__(self) -> str:
        return f"torch.{self.name}"


float16 = dtype("float16", 2)
bfloat16 = dtype("bfloat16", 2)
float32 = dtype("float32", 4)
int16 = dtype("int16", 2)


class device:
    def __init__(self, spec: str) -> None:
        self.spec = str(spec)

    def __repr__(self) -> str:
        return f"device({self.spec!r})"

    def __str__(self) -> str:
        return self.spec


class Generator:
    def __init__(self, device: str = "cpu") -> None:
        self.device = str(device)
        self.seed: int | None = None

    def manual_seed(self, seed: int) -> Generator:
        self.seed = int(seed)
        return self


class OutOfMemoryError(RuntimeError):
    pass


def set_num_threads(count: int) -> None:
    stub.record("torch.set_num_threads", count=count)


class Tensor:
    """A tensor of one value repeated: enough for the first small operation
    a model's process runs on its device once its context is made."""

    def __init__(self, value: float, count: int, device: str) -> None:
        self.value = value
        self.count = count
        self.device = device

    def __mul__(self, other: float) -> Tensor:
        return Tensor(self.value * other, self.count, self.device)

    def sum(self) -> Tensor:
        return Tensor(self.value * self.count, 1, self.device)

    def item(self) -> float:
        return self.value


def isfinite(input: Any) -> Any:
    """As ``torch.isfinite``: of the stand-in diffusers' waveforms, which
    answer it as a tensor does (``Tensor.isfinite``)."""
    return input.isfinite()


def ones(*size: int, device: str | None = None, dtype: dtype | None = None) -> Tensor:
    count = 1
    for n in size:
        count *= int(n)
    if str(device or "cpu").startswith("cuda"):
        cuda._touch()
    stub.record("torch.ones", device=str(device))
    return Tensor(1.0, count, str(device or "cpu"))


# As the real package: `torch.cuda`, `torch.mps` and `torch.backends` are
# there once `torch` is. Last, since they import the names above.
from torch import backends as backends  # noqa: E402
from torch import cuda as cuda  # noqa: E402
from torch import mps as mps  # noqa: E402
