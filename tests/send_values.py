"""A node that sends the values it is given, one at each firing.

What a test uses where it needs several tokens on a port: a stream of
tokens comes from a node, never from a construct of the workflow.

    numbers = Sends(values=[1, 2, 3])
    connect(numbers.Out, double.In)
"""

from __future__ import annotations

from typing import Any

from wfpy import Port, action, guard, task


@task
class Sends:
    class Ports:
        Out = Port[Any](direction="out")

    values: list
    _at: int = 0

    @action(consumes={}, produces={"Out": 1})
    @guard(lambda self: self._at < len(self.values))
    def send(self) -> Any:
        value = self.values[self._at]
        self._at += 1
        return value
