"""Shared graph context variable — avoids circular import between core and graph.

``_current_graph`` is the graph a workflow builder function connects into,
set by the runner while it executes the builder (``with graph:``). It reads
and writes as a module attribute, but is held per context (a context
variable): a builder runs on the thread that builds the graph, and two
graphs built at once on two threads (two runs, or two nested workflows
firing in parallel) each connect into their own.
"""

from __future__ import annotations

import contextvars
import sys
import types
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from wfpy.graph import WorkflowGraph

    # Module-level "current graph" — set by the runner when executing a
    # workflow builder function inside a context manager.
    _current_graph: WorkflowGraph | None

_CURRENT: contextvars.ContextVar[WorkflowGraph | None] = contextvars.ContextVar(
    "wfpy_current_graph", default=None
)


class _GraphContext(types.ModuleType):
    @property
    def _current_graph(self) -> WorkflowGraph | None:
        return _CURRENT.get()

    @_current_graph.setter
    def _current_graph(self, graph: WorkflowGraph | None) -> None:
        _CURRENT.set(graph)


sys.modules[__name__].__class__ = _GraphContext
