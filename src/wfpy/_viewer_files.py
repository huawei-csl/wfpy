"""The files a run's viewers were given, which ``wfpy run`` says at its end.

A viewer's file is noted as the viewer's firing that took it has ended
(`runner._step_actor`), and nothing is read at the run's end: neither the
journal nor a queue, whose tokens may be of any size. So every file is known,
whatever the run keeps (``--no-queue-trace``), a nested workflow's and a
loop's too. A path is kept, never a text.

Under ``wfpy run`` alone (`_stop_runtime.the_process_is_the_run`): a library
caller's run has no `ViewerFiles` among its plan's options, and keeps nothing.
"""

from __future__ import annotations

import itertools
import os
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any, get_args

from wfpy._agent_validation_runtime import _is_resource_type
from wfpy.types import Resource

#: No path is longer, on any system: a longer text is not looked for.
_LONGEST = 32_767

#: The most items of one token looked at: a list may be of numbers, millions.
_LOOKED_AT = 10_000

#: Where a run's plan holds them among its options, which its nested
#: workflows' plans share.
OPTION = "_wf_viewer_files"


class ViewerFiles:
    """The files the viewers of one run took: by the viewer's instance path,
    in the order of the graph, each viewer's in the order it took them. A
    viewer adds to its own files alone, and fires once at a time."""

    def __init__(self, plan: Any) -> None:
        self._taken: dict[str, dict[str, None]] = {}
        #: Whether a viewer had fired before this run: one resumed from a
        #: checkpoint, which has not the files given before it.
        self.since_the_resume = False
        for path, viewer in _viewers(plan):
            self._taken[path] = {}
            self.since_the_resume |= viewer.fire_count > 0

    def note(self, plan: Any, viewer: Any, taken: Iterable[tuple[Any, Any]]) -> None:
        """What a firing of *viewer* that ended had taken, ``(queue, token)``
        each: the files among them that are there. A firing that ended fails
        for nothing noted of it."""
        try:
            files = [
                os.path.abspath(path)
                for queue, token in taken
                for path in _paths(token, _port_type(viewer, queue))
                if is_there(path)
            ]
        except Exception:  # noqa: BLE001 - a token with a reading of its own
            return
        if files:
            path = "/".join([*plan.overlay_path_prefix, viewer.name])
            self._taken.setdefault(path, {}).update(dict.fromkeys(files))

    def said(self) -> list[tuple[str, str]]:
        """Each viewer's instance path with each file it was given that is
        still there, a file given twice once."""
        return [
            (viewer, file)
            for viewer, files in self._taken.items()
            for file in files
            if os.path.exists(file)
        ]


def is_there(path: str) -> bool:
    """Whether *path* names a file or a folder that is there."""
    return len(path) <= _LONGEST and os.path.exists(path)


def _viewers(plan: Any, within: tuple[str, ...] = ()) -> Iterator[tuple[str, Any]]:
    """Each viewer of a plan, at any depth, with its instance path. A nested
    workflow's plan has its own (``overlay_path_prefix``) once it fires."""
    for actor in plan.actors:
        if actor.kind == "viewer":
            yield "/".join([*within, actor.name]), actor
        elif actor.kind == "workflow" and actor.sub_plan:
            yield from _viewers(actor.sub_plan, (*within, actor.name))


def _port_type(viewer: Any, queue: Any) -> Any:
    """The type of the viewer's input port that *queue* feeds."""
    for name, queues in viewer.in_queues.items():
        if any(one is queue for one in queues):
            port = viewer.meta.input_ports.get(name)
            return port.port_type if port is not None else None
    return None


def _paths(token: Any, port_type: Any) -> Iterator[str]:
    """The paths a token names: a file's, or each file's of a list. A text is
    one only where its port is declared a file's, or a list of files."""
    for one, of_type in itertools.islice(_each(token, port_type), _LOOKED_AT):
        if isinstance(one, Resource):
            yield str(one.path)  # a `File(Path(...), ext=...)`'s is no text
        elif isinstance(one, Path) or (isinstance(one, str) and _is_resource_type(of_type)):
            yield str(one)


def _each(token: Any, port_type: Any) -> Iterator[tuple[Any, Any]]:
    """A token, or each item of a list at any depth, with its type."""
    if isinstance(token, (list, tuple)):
        item_type = next(iter(get_args(port_type)), None)
        for one in token:
            yield from _each(one, item_type)
    else:
        yield token, port_type
