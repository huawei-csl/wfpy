"""A Python on Linux that takes wfpy's macOS ways, for a test: what wfpy
knows of macOS is answered from Linux, as macOS answers it.

``install()`` makes ``sys.platform`` ``"darwin"``, so that wfpy's host and
client read a process's files and states through libproc and ask no
``prctl``; makes ``ctypes.CDLL("/usr/lib/libproc.dylib")`` a libproc
answered from ``/proc`` (``libproc_on_linux``); and makes ``os.waitid`` answer
a call for exited children with a stopped child too, as macOS 26.5.1 did
for the first Mac run (``CLD_STOPPED``, the stop's signal in ``si_status``),
and gives ``urllib`` the module it reads macOS's proxy settings from, with none.
What is not emulated: that macOS's own calls answer as these do, which the
second Mac kit's probes check on the machine.

A model host's interpreter runs it from a ``.pth`` file when
``WFPY_EMULATE_MACOS=1`` is in its environment (``macos_stub_python`` of
``engines/diffusers/tests/test_generation_diffusers.py``); a wfpy process by importing it
first.
"""

from __future__ import annotations

import os
import sys
from typing import Any


def waitid_as_on_macos(real: Any) -> Any:
    """``os.waitid`` as macOS answers it: a call that asks for exited
    children, and not for stopped ones, is answered for a stopped child."""

    def waitid(idtype: int, ident: int, options: int) -> Any:
        if options & os.WEXITED and not options & os.WSTOPPED:
            try:
                # Linux says ECHILD when no child is in a state asked for: a
                # child that has exited is none for this call alone.
                stopped = real(idtype, ident, os.WSTOPPED | os.WNOHANG | os.WNOWAIT)
            except ChildProcessError:
                stopped = None
            if stopped is not None and stopped.si_code == os.CLD_STOPPED:
                return stopped
        return real(idtype, ident, options)

    return waitid


_INSTALLED: list[bool] = []


def install() -> None:
    if _INSTALLED:
        return
    _INSTALLED.append(True)
    # Imported while the platform is still Linux's: ctypes and subprocess
    # read it as they are imported.
    import ctypes
    import subprocess  # noqa: F401

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from libproc_on_linux import LibprocOnLinux

    lib = LibprocOnLinux()
    real_cdll = ctypes.CDLL

    def cdll(name: Any, *args: Any, **kwargs: Any) -> Any:
        if name == "/usr/lib/libproc.dylib":
            return lib
        return real_cdll(name, *args, **kwargs)

    ctypes.CDLL = cdll  # type: ignore[misc,assignment]
    if hasattr(os, "waitid"):
        os.waitid = waitid_as_on_macos(os.waitid)
    # urllib.request reads macOS's proxy settings from this module there: none.
    import types

    scproxy = types.ModuleType("_scproxy")
    scproxy._get_proxy_settings = lambda: {"exclude_simple": False, "exceptions": []}  # type: ignore[attr-defined]
    scproxy._get_proxies = lambda: {}  # type: ignore[attr-defined]
    sys.modules.setdefault("_scproxy", scproxy)
    sys.platform = "darwin"


if os.environ.get("WFPY_EMULATE_MACOS") == "1" and sys.platform.startswith("linux"):
    install()
