"""The code of the diffusers engine, for the tests that ask one of its
functions with no host: loaded as a model's process loads it."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import engine_package
from wfpy import _model_host as host_program

FOLDER = str(engine_package.FOLDER)
_ENGINE = host_program.FolderEngine(FOLDER)
code: Any = _ENGINE._load_code()


def as_its_process_says(ask: Callable[..., Any], *given: Any) -> Any:
    """``ask(*given)``, and what the code says no with as the process of its
    model makes it the host's error."""
    try:
        return ask(*given)
    except code.Refused as refused:
        door: Any = None
        raise _ENGINE._said("load", refused, door) from None
