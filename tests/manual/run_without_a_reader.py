"""``wfpy run`` whose output nobody reads any more: the pipes of its stdout
and stderr closed while it runs, as an IDE's window closed, with no SIGINT,
one, or two to its process group. Not collected by pytest (no ``test_``
name). Portable (Linux and macOS).

    python tests/manual/run_without_a_reader.py --work <empty folder> [--runs 300] [--seed 1]

The wfpy that runs is the one this interpreter imports (put its ``src`` on
``PYTHONPATH`` to choose one). Writes a small project into
``<work>/project`` and runs, each a fresh ``wfpy run`` started as a
terminal starts it (SIGINT's handler Python's own, a session of its own),
its stdout and stderr pipes that this script reads until it closes them:

  scenario  two tasks in a row, the first 4 s; both pipes closed once it
            started, then one SIGINT to the group
  stress    ``--runs`` runs of a chain of twelve firings whose tasks print,
            flushed and not, on both streams, before they sleep; the pipes
            closed at an instant drawn over the run, then no SIGINT, one,
            or two 50 ms apart, by turns

For each run: how the process ended (``SIGINT``, ``0``, another status, or
``hung`` past 60 s), whether the run's record, trace and checkpoint were
written, the error its record names, and whether the output came out
exactly once: from the record of a finished run, otherwise from a resume
with a reader (``--resume-from``, and ``--at-step`` with the record's
``resumableAtStep`` for a run stopped at once, which has no checkpoint). Ends
with two tables: how the runs ended, and their outputs. Exit 0 always:
read them.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import random
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ap = argparse.ArgumentParser()
ap.add_argument("--work", required=True, help="an empty folder: the project and its runs go there")
ap.add_argument("--runs", type=int, default=300, help="runs of the stress")
ap.add_argument("--seed", type=int, default=1, help="the draw of the instants")
ap.add_argument("--only", choices=["scenario", "stress"], default=None)
ap.add_argument("--verbose", action="store_true", help="a JSON line per run")
args = ap.parse_args()

WORK = Path(args.work).resolve()
PROJECT = WORK / "project"
EXPECTED = ["t0!?", "t1!?", "t2!?", "t3!?"]

FLOWS = """
import os, sys, time
from pathlib import Path
from wfpy import Port, action, connect, guard, task, workflow

MARK = Path(os.environ.get("WF_MARK", os.devnull))
PAUSE = float(os.environ.get("WF_PAUSE", "0.08"))


@task
class Slow:
    class Ports:
        In = Port[str](direction="in")
        Out = Port[str](direction="out")

    @action
    def go(self, In):
        MARK.touch()
        time.sleep(float(os.environ.get("WF_SLOW", "4")))
        return In + "!"


@task
class Next:
    class Ports:
        In = Port[str](direction="in")
        Out = Port[str](direction="out")

    @action
    def go(self, In):
        return In + "?"


@workflow(inputs={"Text": str}, outputs={"Out": str})
def quiet() -> None:
    a = Slow()
    b = Next()
    connect("Text", a.In)
    connect(a.Out, b.In)
    connect(b.Out, "Out")


@task
class Src:
    _n: int = 0

    class Ports:
        Out = Port[str](direction="out")

    @action(consumes={}, produces={"Out": 1})
    @guard(lambda self: self._n < 4)
    def emit(self) -> str:
        self._n += 1
        print(f"src gives t{self._n - 1}")
        return f"t{self._n - 1}"


@task
class A:
    class Ports:
        In = Port[str](direction="in")
        Out = Port[str](direction="out")

    @action(consumes={"In": 1}, produces={"Out": 1})
    def go(self, In: str) -> str:
        MARK.touch()
        print(f"a takes {In}", flush=True)
        print(f"a gives {In}!", file=sys.stderr, flush=True)
        time.sleep(PAUSE)
        return In + "!"


@task
class B:
    class Ports:
        In = Port[str](direction="in")
        Out = Port[str](direction="out")

    @action(consumes={"In": 1}, produces={"Out": 1})
    def go(self, In: str) -> str:
        for i in range(200):
            print(f"b works on {In}: {i}")
        print(f"b gives {In}?", file=sys.stderr)
        time.sleep(PAUSE)
        return In + "?"


@workflow(outputs={"Out": str})
def chain() -> None:
    s, a, b = Src(), A(), B()
    connect(s.Out, a.In)
    connect(a.Out, b.In)
    connect(b.Out, "Out")
"""

BOOT = (
    "import signal, sys; signal.signal(signal.SIGINT, signal.default_int_handler); "
    "sys.argv = sys.argv[1:]; from wfpy.cli import main; main()"
)


def _project() -> Path:
    (PROJECT / ".wfpy").mkdir(parents=True, exist_ok=True)
    (PROJECT / "pyproject.toml").write_text("[project]\nname = 'p'\n")
    source = PROJECT / "flows.py"
    source.write_text(FLOWS)
    return source


def _env(**extra: str) -> dict[str, str]:
    return {**os.environ, "XDG_CONFIG_HOME": str(WORK / "config"), **extra}


def _wfpy(argv: list[str], env: dict[str, str], piped: bool, logs: Path) -> subprocess.Popen[bytes]:
    if piped:
        return subprocess.Popen(
            [sys.executable, "-c", BOOT, "wfpy", *argv],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
            start_new_session=True,
            cwd=str(PROJECT),
        )
    with (logs / "out").open("wb") as out, (logs / "err").open("wb") as err:
        return subprocess.Popen(
            [sys.executable, "-c", BOOT, "wfpy", *argv],
            stdout=out,
            stderr=err,
            env=env,
            start_new_session=True,
            cwd=str(PROJECT),
        )


def _wait(proc: subprocess.Popen[bytes], bound: float) -> str:
    try:
        code = proc.wait(timeout=bound)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait()
        return "hung"
    if code == -signal.SIGINT:
        return "SIGINT"
    return str(code)


def _signal(proc: subprocess.Popen[bytes]) -> None:
    try:
        os.killpg(proc.pid, signal.SIGINT)
    except ProcessLookupError:
        pass


def _read(path: Path) -> Any:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def _trace_steps(run_dir: Path) -> int:
    """The steps of the run's trace, for a record that names no
    `resumableAtStep` (one written before wfpy said it)."""
    trace = _read(run_dir / "run.wf-queues.json") or {}
    return len(trace.get("steps") or [])


def _outputs_once(run_dir: Path, source: Path, workflow: str, expected: list[str]) -> str:
    """Whether the run's output came out exactly once: from its record when
    it finished, otherwise from a resume with a reader."""
    record = _read(run_dir / "run.wf-run.json")
    if record is None:
        return "no record"
    if not record.get("error"):
        return "once" if record.get("outputs", {}).get("Out") == expected else "not once"
    argv = ["run", str(source), "--workflow", workflow, "--out-dir", str(run_dir.parent)]
    argv += ["--run-id", run_dir.name + "-resumed", "--resume-from", str(run_dir)]
    if not (run_dir / "run.wf-checkpoint.json").is_file():
        # The step the record names (the last the trace and the journal on
        # disk hold whole); the trace's count where a record has none.
        steps = record["error"].get("resumableAtStep", _trace_steps(run_dir))
        if not steps:
            return "nothing to resume"
        argv += ["--at-step", str(steps)]
    logs = run_dir.parent
    proc = _wfpy(argv, _env(WF_PAUSE="0", WF_SLOW="0"), piped=False, logs=logs)
    ended = _wait(proc, 60)
    if ended != "0":
        return f"resume ended {ended}"
    resumed = _read(run_dir.parent / (run_dir.name + "-resumed") / "run.wf-run.json") or {}
    got = resumed.get("outputs", {}).get("Out")
    return "once" if got == expected else f"not once: {got}"


def _one(
    index: int,
    source: Path,
    workflow: str,
    inputs: list[str],
    signals: int,
    delay: float,
    expected: list[str],
    env: dict[str, str],
) -> dict[str, Any]:
    out = WORK / "runs" / str(index)
    mark = out / "started"
    out.mkdir(parents=True, exist_ok=True)
    argv = ["run", str(source), "--workflow", workflow, "--out-dir", str(out), "--run-id", "r"]
    for value in inputs:
        argv += ["--input", value]
    proc = _wfpy(argv, {**env, "WF_MARK": str(mark)}, piped=True, logs=out)
    deadline = time.monotonic() + 60
    while not mark.exists() and proc.poll() is None and time.monotonic() < deadline:
        time.sleep(0.005)
    time.sleep(delay)
    assert proc.stdout is not None and proc.stderr is not None
    proc.stdout.close()
    proc.stderr.close()
    for n in range(signals):
        if n:
            time.sleep(0.05)
        _signal(proc)
    ended = _wait(proc, 60)
    run_dir = out / "r"
    record = _read(run_dir / "run.wf-run.json")
    error = (record or {}).get("error") or {}
    cause = (error.get("cause") or {}).get("type")
    row = {
        "run": index,
        "signals": signals,
        "delay": round(delay, 3),
        "ended": ended,
        "record": record is not None,
        "trace": (run_dir / "run.wf-queues.json").is_file(),
        "checkpoint": (run_dir / "run.wf-checkpoint.json").is_file(),
        "error": error.get("message"),
        "cause": cause,
        "atOnce": bool(error.get("stoppedAtOnce")),
    }
    row["output"] = _outputs_once(run_dir, source, workflow, expected)
    if args.verbose:
        print(json.dumps(row), flush=True)
    return row


def _tables(rows: list[dict[str, Any]], title: str) -> None:
    print(f"\n{title}: {len(rows)} runs")
    print("\nHow they ended (by SIGINTs sent):")
    by = collections.defaultdict(collections.Counter)
    for row in rows:
        files = "+".join(name for name in ("record", "trace", "checkpoint") if row[name]) or "none"
        by[row["signals"]][(row["ended"], files, row["cause"] or "-")] += 1
    print(f"  {'signals':>7}  {'ended':>6}  {'files written':<25} {'error cause':<18} runs")
    for signals in sorted(by):
        for (ended, files, cause), count in sorted(by[signals].items()):
            print(f"  {signals:>7}  {ended:>6}  {files:<25} {cause:<18} {count}")
    print("\nTheir output (by SIGINTs sent):")
    outs = collections.defaultdict(collections.Counter)
    for row in rows:
        outs[row["signals"]][row["output"].split(":")[0]] += 1
    for signals in sorted(outs):
        listed = ", ".join(f"{what}: {count}" for what, count in sorted(outs[signals].items()))
        print(f"  {signals} SIGINT(s): {listed}")


def main() -> None:
    import wfpy

    WORK.mkdir(parents=True, exist_ok=True)
    print(f"wfpy {wfpy.__file__}", flush=True)
    source = _project()
    if args.only in (None, "scenario"):
        row = _one(0, source, "quiet", ['Text="x"'], 1, 0.0, ["x!?"], _env())
        _tables([row], "scenario")
    if args.only in (None, "stress"):
        draw = random.Random(args.seed)
        rows = []
        for index in range(1, args.runs + 1):
            rows.append(
                _one(
                    index, source, "chain", [], index % 3, draw.uniform(0.0, 0.6), EXPECTED, _env()
                )
            )
        _tables(rows, "stress")


if __name__ == "__main__":
    main()
