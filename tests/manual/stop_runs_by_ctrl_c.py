"""Ctrl-C during ``wfpy run`` of a project with a model host, by SIGINT to
the pid and to the process group, once and twice, on the fake engine and,
with ``--real``, on a real model. Not collected by pytest (no ``test_``
name). Portable (Linux and macOS): processes are read with ``ps``.

    python tests/manual/stop_runs_by_ctrl_c.py --work <empty folder> [--real <model table>]

Writes a small project into ``<work>/project`` (a source of two prompts, a
text task, a generation agent whose model is ``WF_MODEL``), with two fake
models in its connectors file (``slowfake``: 150 ms a step; ``stuckfake``:
a step that never ends and ignores a cancel, as a stuck GPU step does), and
runs, each a fresh ``wfpy run`` started as a terminal starts it (SIGINT's
handler Python's own, a session of its own):

  fake  whole                  uninterrupted, the reference outputs
  fake  once-pid               one SIGINT to the pid while it paints; resumed
                               by the command the run printed
  fake  twice-group            two SIGINTs to the group, 50 ms apart;
                               resumed at the step it names
  fake  stuck-twice            stuckfake: two SIGINTs to the group 1 s apart;
                               resumed at the step it names, on slowfake
  real  once-pid, twice-group  (with --real) the same on the real model, a
                               table of the user's own connectors file

Each case prints one JSON object: how the process ended (``ended_by_sigint``
for a run a Ctrl-C stopped; a shell shows it as 130), seconds from the last
SIGINT to the end, the lines wfpy printed (``wfpy: ...``), whether a
traceback was printed, the firings in the journal, the processes left (a
model host, or anything whose command names the project), live files left,
checkpoint; for a resume, whether its outputs are the reference's, file by
file by content (a PNG, known by its signature, by its chunks with the
run's own folder taken out of their text; any other file by its bytes; a
run with no outputs is never the same). Ends with a summary. Every wait is
bounded. Exit 0 always: read the output.

    python tests/manual/stop_runs_by_ctrl_c.py --work <that folder> --compare <run id> <run id>

compares the outputs of two runs already there, the same way, and does
nothing else.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ap = argparse.ArgumentParser()
ap.add_argument("--work", required=True, help="an empty folder: the project and its runs go there")
ap.add_argument("--python", default=sys.executable, help="the interpreter wfpy runs on")
ap.add_argument(
    "--src",
    default=str(Path(__file__).resolve().parents[2] / "src"),
    help="the wfpy to run (this checkout's src by default)",
)
ap.add_argument("--real", default=None, help="a model table of the user's connectors file")
ap.add_argument("--real-steps", type=int, default=12, help="the real model's steps a picture")
ap.add_argument(
    "--compare",
    nargs=2,
    metavar="RUN_ID",
    default=None,
    help="compare the outputs of two runs already in --work, and nothing else",
)
args = ap.parse_args()

WORK = Path(args.work).expanduser().resolve()
ROOT = WORK / "project"
OUT = ROOT / "wf-out"
if ROOT.exists() and not args.compare:
    sys.exit(f"{ROOT} exists: give an empty --work folder")


PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
RUN_FOLDER = re.compile(rb"/wf-out/[^/\"\\]+/")


def digest(path: Path) -> str:
    """A file's content, hashed: a PNG (by its signature, whatever its name)
    by its chunks with the run's own folder taken out of their text; any
    other file by its bytes."""
    raw = path.read_bytes()
    if raw.startswith(PNG_SIGNATURE):
        at, parts = len(PNG_SIGNATURE), []
        while at + 8 <= len(raw):
            n = int.from_bytes(raw[at : at + 4], "big")
            parts.append(raw[at + 4 : at + 8 + n])
            at += 12 + n
        raw = RUN_FOLDER.sub(b"/wf-out/<run>/", b"".join(parts))
    return hashlib.sha256(raw).hexdigest()[:16]


def outputs(rid: str) -> dict[str, list[str]]:
    """Each output of run ``rid``: a file by its content (``digest``), a
    value by its text, a path that names no file as ``missing``."""
    path = OUT / rid / "run.wf-run.json"
    if not path.is_file():
        return {}
    shown: dict[str, list[str]] = {}
    for k, v in (json.loads(path.read_text()).get("outputs") or {}).items():
        shown[k] = []
        for x in v if isinstance(v, list) else [v]:
            p = x.get("path") if isinstance(x, dict) else x
            if isinstance(p, str) and Path(p).is_file():
                shown[k].append(f"{Path(p).name} {digest(Path(p))}")
            elif isinstance(p, str) and Path(p).is_absolute():
                shown[k].append(f"{Path(p).name} missing")
            else:
                shown[k].append(json.dumps(x, sort_keys=True))
    return shown


if args.compare:
    first, second = (outputs(rid) for rid in args.compare)
    same = bool(first) and first == second
    print(json.dumps({"runs": args.compare, "same": same, "outputs": [first, second]}, indent=1))
    sys.exit(0)


FLOW = """
import os
from wfpy import File, Port, action, agent, connect, guard, task, workflow


@task
class Styles:
    _n: int = 0

    class Ports:
        Out = Port[str](direction="out")

    @action(consumes={}, produces={"Out": 1})
    @guard(lambda self: self._n < 2)
    def emit(self) -> str:
        self._n += 1
        return ["watercolour", "ink"][self._n - 1]


@task
class Words:
    class Ports:
        In = Port[str](direction="in")
        Out = Port[str](direction="out")

    @action(consumes={"In": 1}, produces={"Out": 1})
    def go(self, In: str) -> str:
        return f"a harbour at dawn, {In}"


@agent(prompt="{in.In}", transport="local", model=os.environ["WF_MODEL"],
       options={"steps": int(os.environ.get("WF_STEPS", "20")), "seed": 7})
class Paint:
    class Ports:
        In = Port[str](direction="in")
        Out = Port[File](direction="out", ext=".png")


@workflow(outputs={"Out": File})
def poster():
    s, w, p = Styles(), Words(), Paint()
    connect(s.Out, w.In)
    connect(w.Out, p.In)
    connect(p.Out, "Out")
"""

(ROOT / ".wfpy").mkdir(parents=True)
(ROOT / "pyproject.toml").write_text("[project]\nname = 'stop-check'\n")
(ROOT / "flow.py").write_text(FLOW)
(ROOT / ".wfpy" / "connectors.toml").write_text(
    '[models.slowfake]\nengine = "fake"\nstep_ms = 150\n'
    '\n[models.stuckfake]\nengine = "fake"\nstep_ms = -1\nignore_cancel = true\n'
)

BOOT = (
    "import signal, sys; signal.signal(signal.SIGINT, signal.default_int_handler); "
    "sys.argv = sys.argv[1:]; from wfpy.cli import main; main()"
)
MODEL = ["slowfake"]
STEPS = ["20"]
RESULTS: list[dict[str, Any]] = []


def env() -> dict[str, str]:
    src = os.pathsep.join(str(Path(p).expanduser().resolve()) for p in args.src.split(os.pathsep))
    e = {**os.environ, "PYTHONPATH": src, "WF_MODEL": MODEL[0], "WF_STEPS": STEPS[0]}
    e.pop("PYTHONDONTWRITEBYTECODE", None)
    return e


def start(rid: str, *words: str) -> tuple[subprocess.Popen[bytes], Path]:
    """``wfpy run`` with ``words``, or the poster workflow afresh."""
    err = WORK / f"{rid}.err"
    if not words:
        words = ("run", str(ROOT / "flow.py"), "--workflow", "poster")
    with (WORK / f"{rid}.out").open("w") as o, err.open("w") as e:
        proc = subprocess.Popen(
            [args.python, "-c", BOOT, "wfpy", *words, "--out-dir", str(OUT), "--run-id", rid],
            stdout=o,
            stderr=e,
            env=env(),
            start_new_session=True,
        )
    return proc, err


def processes() -> list[tuple[int, int, str]]:
    listing = subprocess.run(
        ["ps", "-ww", "-A", "-o", "pid=", "-o", "ppid=", "-o", "command="],
        capture_output=True,
        text=True,
        timeout=20,
    ).stdout
    rows = []
    for line in listing.splitlines():
        parts = line.split(None, 2)
        if len(parts) == 3 and parts[0].isdigit() and parts[1].isdigit():
            rows.append((int(parts[0]), int(parts[1]), parts[2]))
    return rows


def host_of(pid: int) -> bool:
    return any(ppid == pid and "_model_host.py" in cmd for _, ppid, cmd in processes())


def left() -> list[str]:
    me = os.getpid()
    return [
        f"{pid} {cmd[:100]}"
        for pid, _ppid, cmd in processes()
        if pid != me and ("_model_host.py" in cmd or str(ROOT) in cmd) and "ps -A" not in cmd
    ]


def firings(rid: str) -> list[str]:
    journal = OUT / rid / "run.wf-journal.jsonl"
    if not journal.is_file():
        return []
    return [json.loads(line).get("actor", "?") for line in journal.read_text().splitlines()[1:]]


def report(
    case: str,
    proc: subprocess.Popen[bytes],
    err: Path,
    sent: float | None,
    reference: dict[str, Any] | None = None,
) -> dict[str, Any]:
    try:
        code: Any = proc.wait(timeout=900)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait(timeout=60)
        code = "still running after 900 s: killed"
    ended = time.monotonic()
    time.sleep(1.0)  # a process that outlives wfpy has had its second
    rid = err.stem
    text = err.read_text(errors="replace")
    r: dict[str, Any] = {
        "case": case,
        "model": MODEL[0],
        "exit": code,
        "ended_by_sigint": code == -signal.SIGINT,
        "s_after_last_sigint": round(ended - sent, 2) if sent else None,
        "wfpy_lines": [line for line in text.splitlines() if line.startswith("wfpy: ")],
        "traceback": "Traceback" in text,
        "firings": firings(rid),
        "left_running": left(),
        "live_files": sorted(str(p.relative_to(OUT)) for p in OUT.rglob("*.live.json")),
        "checkpoint": (OUT / rid / "run.wf-checkpoint.json").is_file(),
    }
    if reference is not None:
        mine = outputs(rid)
        r["outputs_as_the_whole_run"] = bool(mine) and mine == reference
        r["outputs"] = mine
    if r["traceback"] or code not in (0, -signal.SIGINT):
        r["stderr_tail"] = text.splitlines()[-25:]
    print(json.dumps(r, indent=1), flush=True)
    RESULTS.append(r)
    return r


def painting(proc: subprocess.Popen[bytes], settle: float) -> None:
    deadline = time.monotonic() + 600
    while not host_of(proc.pid):
        if proc.poll() is not None or time.monotonic() > deadline:
            raise SystemExit(f"no model host started (exit {proc.poll()})")
        time.sleep(0.1)
    time.sleep(settle)  # the model loads, and its first steps run


def resume_words(r: dict[str, Any]) -> list[str] | None:
    """The command the run's last line prints, as a shell splits it."""
    for line in r["wfpy_lines"]:
        if "resume it" in line:
            words = shlex.split(line.split(": ", 2)[-1])
            return words[1:] if words[:2] == ["wfpy", "run"] else None
    return None


def resumed(case: str, r: dict[str, Any], rid: str, reference: dict[str, Any]) -> None:
    words = resume_words(r)
    if words is None:
        print(json.dumps({"case": case, "skipped": "no resume line"}), flush=True)
        return
    p, e = start(rid, *words)
    report(case, p, e, None, reference)


def series(kind: str, settle: float) -> None:
    p, e = start(f"{kind}-whole")
    report(f"{kind}: whole", p, e, None)
    whole = outputs(f"{kind}-whole")
    print(f"{kind}: whole outputs {whole}", flush=True)

    p, e = start(f"{kind}-once-pid")
    painting(p, settle)
    os.kill(p.pid, signal.SIGINT)
    r = report(f"{kind}: one SIGINT to the pid while it paints", p, e, time.monotonic())
    resumed(f"{kind}: resumed by the printed command", r, f"{kind}-once-resumed", whole)

    p, e = start(f"{kind}-twice-group")
    painting(p, settle)
    os.killpg(p.pid, signal.SIGINT)
    time.sleep(0.05)
    os.killpg(p.pid, signal.SIGINT)
    r = report(f"{kind}: two SIGINTs to the group, 50 ms apart", p, e, time.monotonic())
    resumed(f"{kind}: resumed at the printed step", r, f"{kind}-twice-resumed", whole)


series("fake", 1.5)

# A step that never ends and ignores the cancel: the first Ctrl-C waits; the
# second stops the run at once. Resumed on slowfake at the step it names.
MODEL[0] = "stuckfake"
p, e = start("fake-stuck-twice")
painting(p, 1.5)
os.killpg(p.pid, signal.SIGINT)
time.sleep(1.0)
os.killpg(p.pid, signal.SIGINT)
r = report("stuckfake: two SIGINTs to the group, 1 s apart", p, e, time.monotonic())
MODEL[0] = "slowfake"
resumed(
    "stuckfake: resumed at the printed step, on slowfake",
    r,
    "fake-stuck-resumed",
    outputs("fake-whole"),
)

if args.real:
    MODEL[0] = args.real
    STEPS[0] = str(args.real_steps)
    series("real", 4.0)

summary = [
    {k: r[k] for k in ("case", "exit", "ended_by_sigint", "s_after_last_sigint", "traceback")}
    | {
        "checkpoint": r["checkpoint"],
        "lines": len(r["wfpy_lines"]),
        "left": len(r["left_running"]),
        "live": len(r["live_files"]),
        **({"same": r["outputs_as_the_whole_run"]} if "outputs_as_the_whole_run" in r else {}),
    }
    for r in RESULTS
]
print(json.dumps({"summary": summary}, indent=1))
