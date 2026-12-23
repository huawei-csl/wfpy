"""A stand-in for PyTorch: what the diffusers engine of wfpy's model host uses
(see ``_wfpy_stub``)."""

from __future__ import annotations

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


# As the real package: `torch.cuda`, `torch.mps` and `torch.backends` are
# there once `torch` is. Last, since they import the names above.
from torch import backends as backends  # noqa: E402
from torch import cuda as cuda  # noqa: E402
from torch import mps as mps  # noqa: E402
