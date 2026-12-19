"""A stand-in for ``torch.backends.mps``: there when ``WFPY_STUB_MPS`` is 1."""

import _wfpy_stub as stub


def is_available() -> bool:
    return stub.setting("MPS") == "1"
