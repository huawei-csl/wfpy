"""The folder of the run a firing belongs to, carried with the run.

``run()`` names its run's folder in the plan's options (``_wf_run_out_dir``,
which a nested workflow's plan copies), and each firing has it in a context
variable for as long as it runs (`firing`, entered by ``runner._step_actor``
on whatever thread the firing runs). Two runs at once in one process each
see their own: a task by `run_out_dir`, a tool's process in its own
environment (`environ`), wfpy's own staging of an agent's files by
`current`. The process's ``WF_RUN_OUT_DIR``, which ``run()`` still sets
while it runs, names only the run started last.
"""

from __future__ import annotations

import contextlib
import contextvars
import os
from collections.abc import Iterator, Mapping
from pathlib import Path

#: The environment variable a tool's process, and the process, find the
#: run's folder in.
VARIABLE = "WF_RUN_OUT_DIR"

#: The plan's option ``run()`` names its run's folder in.
OPTION = "_wf_run_out_dir"

_FOLDER: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "wfpy_run_folder", default=None
)


def run_out_dir() -> Path:
    """The folder of the run whose firing calls it, where a task writes the
    files it makes (under ``work/``, a file is handed on by its own name).
    Right under two runs at once in one process, where ``WF_RUN_OUT_DIR``
    names only the run started last. Called by the firing itself (a thread
    the firing starts does not have it: pass the path on). Raises
    ``RuntimeError`` outside a firing of a run."""
    folder = _FOLDER.get()
    if folder is None:
        raise RuntimeError(
            "wfpy.run_out_dir() is called by a firing of a run only (a task's action, "
            "on the firing's own thread)"
        )
    return Path(folder)


def current() -> str | None:
    """The firing's run folder; outside a firing, the process's variable."""
    return _FOLDER.get() or os.environ.get(VARIABLE) or None


@contextlib.contextmanager
def firing(folder: str | None) -> Iterator[None]:
    """The firing that runs inside it belongs to the run of *folder* (None:
    a plan executed without ``run()``, whose firings keep what is set)."""
    if folder is None:
        yield
        return
    token = _FOLDER.set(folder)
    try:
        yield
    finally:
        _FOLDER.reset(token)


#: The folders of the process's runs in flight, in the order they started,
#: and the variable's value before the first of them: the variable names the
#: run in flight started last, and what it named before once none is. No
#: lock (`leave` may run on the main thread, which takes no lock another
#: thread can hold): two runs that start or end at the same instant may leave
#: it naming the other, which only code that reads the process's variable sees.
_IN_FLIGHT: list[str] = []
_BEFORE: list[str | None] = [None]


def enter(folder: str) -> None:
    """A run of the process begins: the process's variable names it."""
    if not _IN_FLIGHT:
        _BEFORE[0] = os.environ.get(VARIABLE)
    _IN_FLIGHT.append(folder)
    os.environ[VARIABLE] = folder


def leave(folder: str) -> None:
    """A run of the process ends: the variable names the run in flight
    started last, or what it named before the runs."""
    try:
        _IN_FLIGHT.remove(folder)
    except ValueError:
        return
    last = _IN_FLIGHT[-1:]
    if last:
        os.environ[VARIABLE] = last[0]
    elif _BEFORE[0] is None:
        os.environ.pop(VARIABLE, None)
    else:
        os.environ[VARIABLE] = _BEFORE[0]


def environ(base: Mapping[str, str] | None = None) -> dict[str, str]:
    """A child process's environment: *base* (the process's by default),
    with ``WF_RUN_OUT_DIR`` the firing's run folder when there is one."""
    env = dict(os.environ if base is None else base)
    folder = _FOLDER.get()
    if folder:
        env[VARIABLE] = folder
    return env
