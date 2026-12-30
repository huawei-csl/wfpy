"""wfpy's own engine, for the tests that speak to a host with no workflow:
what a request says of it, and its code, for the pictures it writes."""

from __future__ import annotations

import importlib.machinery
import importlib.util
import os
import types
from typing import Any

from wfpy import _engines
from wfpy import _model_host as host_program


def said() -> dict[str, Any]:
    """The ``engine`` of a request that names the fake one."""
    return _engines.fake().host_said("")


def _module() -> types.ModuleType:
    """Read as a model's process reads it, with no bytecode: a test that copies
    the engine's folder would have that in its copy."""
    file = os.path.join(_engines.fake().folder, "engine.py")
    loader = host_program._source_loader(importlib.machinery)("wfpy_fake_engine", file)
    spec = importlib.util.spec_from_file_location("wfpy_fake_engine", file, loader=loader)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


code = _module()
