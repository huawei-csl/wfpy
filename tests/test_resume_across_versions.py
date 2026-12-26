"""A resume refused for a run that another wfpy made.

A run's checkpoint and its journal record the wfpy that made it
(`wfpyVersion`). Where the graph of the source is not the run's, a run of
the same wfpy has had its wiring changed; a run of another wfpy may have the
same source, read by that wfpy into another graph (1.5.0 joins two ports
connected twice once, and names a node made without a name from its
definition). Before, both were told that their wiring changed.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

import wfpy
from wfpy import Port, action, connect, run, task, workflow


class _Broken:
    on = True


@task
class Count:
    _sent: bool = False

    class Ports:
        Out = Port[int](direction="out")

    @action(consumes={}, produces={"Out": 1})
    def go(self) -> int | None:
        if self._sent:
            return None
        self._sent = True
        return 2


@task
class Gate:
    class Ports:
        In = Port[int](direction="in")
        Out = Port[int](direction="out")

    @action(consumes={"In": 1}, produces={"Out": 1})
    def go(self, n: int) -> int:
        if _Broken.on:
            raise ValueError("gate is broken")
        return n


@workflow(outputs={"Out": int})
def flow() -> None:
    c, g = Count(), Gate()
    connect(c.Out, g.In)
    connect(g.Out, "Out")


def _failed_run(tmp_path: Path) -> Path:
    _Broken.on = True
    with pytest.raises(ValueError, match="gate is broken"):
        run(flow, out_dir=str(tmp_path), run_id="first", max_workers=1)
    return tmp_path / "first"


def _as_made_by(run_dir: Path, version: str | None) -> None:
    """The run as another wfpy would have written it: its version (none
    before 1.5.0), and a graph that wfpy read from the same source."""

    def changed(record: dict[str, Any]) -> dict[str, Any]:
        record = dict(record)
        record.pop("wfpyVersion", None)
        if version is not None:
            record["wfpyVersion"] = version
        record["graph"] = "the graph another wfpy read"
        return record

    checkpoint = run_dir / "run.wf-checkpoint.json"
    checkpoint.write_text(json.dumps(changed(json.loads(checkpoint.read_text()))))
    journal = run_dir / "run.wf-journal.jsonl"
    head, *rest = journal.read_text().splitlines()
    header = {"header": changed(json.loads(head)["header"])}
    journal.write_text("\n".join([json.dumps(header), *rest]) + "\n")


def test_a_run_records_the_wfpy_that_made_it(tmp_path: Path) -> None:
    run_dir = _failed_run(tmp_path)
    checkpoint = json.loads((run_dir / "run.wf-checkpoint.json").read_text())
    head = json.loads((run_dir / "run.wf-journal.jsonl").read_text().splitlines()[0])["header"]
    assert checkpoint["wfpyVersion"] == head["wfpyVersion"] == wfpy.__version__


@pytest.mark.parametrize(
    ("version", "made_by"),
    # A version no wfpy is (a PEP 440 local label): never the running one.
    [(None, "a wfpy before 1.5.0"), ("0.0.0+not.this.wfpy", "wfpy 0.0.0+not.this.wfpy")],
    ids=["before-1.5.0", "another-version"],
)
@pytest.mark.parametrize("at_step", [None, 1], ids=["checkpoint", "at-step"])
def test_a_run_of_another_wfpy_is_told_so(
    tmp_path: Path, version: str | None, made_by: str, at_step: int | None
) -> None:
    run_dir = _failed_run(tmp_path)
    _as_made_by(run_dir, version)
    _Broken.on = False
    try:
        with pytest.raises(ValueError) as refused:
            run(flow, out_dir=str(tmp_path), resume_from=str(run_dir), at_step=at_step)
    finally:
        _Broken.on = True
    where = run_dir / "run.wf-checkpoint.json" if at_step is None else run_dir
    assert str(refused.value) == (
        f"{where}: the workflow's graph is not the run's (its actors, their kinds or its "
        f"connections). The run was made by {made_by}, and this is wfpy {wfpy.__version__}, "
        "whose graph of the same source can differ: wfpy 1.5.0 joins two ports connected "
        "twice once, and names a node made without a name (in a comprehension, in a "
        "connect()) from its definition, and a node, an if_ or a loop by the name the "
        "statement that makes it binds it to, which a later second name does not change. "
        "If the source did not change, run the workflow "
        "again from its start: a resume, at a step too, takes the graph the run had. If it "
        "did, an action's code can change before a resume; its wiring cannot."
    )


def test_a_run_of_this_wfpy_whose_wiring_changed_is_told_so(tmp_path: Path) -> None:
    run_dir = _failed_run(tmp_path)
    _as_made_by(run_dir, wfpy.__version__)
    with pytest.raises(ValueError) as refused:
        run(flow, out_dir=str(tmp_path), resume_from=str(run_dir))
    assert str(refused.value).endswith(
        "the workflow's graph changed since the run (its actors, their kinds or its "
        "connections). An action's code can change before a resume; its wiring cannot."
    )
