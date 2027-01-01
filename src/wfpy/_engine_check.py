"""``wfpy engines check``: the test anybody runs on an engine (docs/engines.md).

Without ``--real`` nothing is loaded: ``engine.toml`` is read for every
mistake, and ``engine.py`` is loaded by the model host's own rule in a process
of its own (``_engine_probe``). With ``--real`` a model host runs the engine as
a run does, in the model's own process, and it is asked for a few small files,
a stop, something it must refuse, and a release (``_engine_trial``).

Each check is one line for a person: passed, failed with why, or not checked
with why."""

from __future__ import annotations

import contextlib
import dataclasses
import json
import os
import signal
import subprocess
import tempfile
import threading
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Iterator, Mapping

from wfpy import _child_group, _engines, connectors
from wfpy._engine_process import Programs
from wfpy._engines import _MAKES_SAID as MAKES
from wfpy._engines import CODE_FILE, DATA_FILE, Engine
from wfpy._engines import _listed as listed

if TYPE_CHECKING:
    from wfpy._model_host_client import HostSpec
    from wfpy.connectors import ModelTable

PASSED, FAILED, NOT_CHECKED = "passed", "failed", "not checked"
#: The functions of ``engine.py``, as an author writes them.
CALLS = {
    "load": "load(request, job)",
    "generate": "generate(model, request, job)",
    "start": "start(job)",
    "weights_mb": "weights_mb(request, job)",
    "release": "release(model, job)",
    "look": "look(request, job)",
    "fetch": "fetch(request, job)",
    "discard": "discard(request, job)",
    "search": "search(request, job)",
    "inspect": "inspect(request, job)",
}
#: How long loading an engine's code may take: it imports no library.
CODE_S = 60.0
#: The most lines of an engine's own that are shown below a check.
PRINTED = 10
#: What a writer compares against their own demo with, and gets wrong first.
UNSEEN_SAID = (
    'The check cannot see everything. Read "What the check cannot see" in docs/engines.md of '
    "wfpy's repository, and look at those things yourself."
)
SEEDS_SAID = (
    "An agent's options[\"seed\"] is a base. The engine is given each output's own seed, made "
    "from it, and the run's line says which. To compare with your library's own demo, use that "
    "number."
)


@dataclasses.dataclass(frozen=True)
class Check:
    """One check: its short name (for ``--json``), its outcome, its line,
    what the engine was making (``image``, ``video``, ``audio``, or ""), and
    what it printed meanwhile."""

    name: str
    outcome: str
    said: str
    kind: str = ""
    printed: tuple[str, ...] = ()


def passed(name: str, said: str) -> Check:
    return Check(name, PASSED, said)


def failed(name: str, said: str) -> Check:
    return Check(name, FAILED, said)


def unchecked(name: str, said: str) -> Check:
    return Check(name, NOT_CHECKED, said)


class NotFound(ValueError):
    """What to check was not found, or not said, in plain words."""


@dataclasses.dataclass(frozen=True)
class Target:
    """The engine to check: its name, its folder, and where that was said."""

    name: str
    folder: Path
    source: str
    where: str


# ── What to check ─────────────────────────────────────────────────────────


def target(what: str, workspace: str) -> Target:
    """The engine ``what`` names: a folder, or a name a model's table of the
    project may give. A name wins over a folder that is called the same,
    unless it is written as a path."""
    tables = connectors.load_engines(workspace)
    folder = Path(what).expanduser()
    is_path = os.sep in what or what in (".", "..")
    if not is_path:
        if what in tables:
            table = tables[what]
            source = "project" if table.source == "workspace" else "user"
            return Target(what, Path(table.path), source, table.origin)
        if what == "fake":
            return Target(what, _engines.OWN_FOLDER / what, "wfpy", "wfpy's own")
        shipped = _engines._shipped().get(what)
        if what == _engines.DEFAULT and not shipped:
            _engines.Finder(workspace).find(what)  # says how to install it
        if shipped:
            # Its data file is not read: the check says each mistake of it.
            _, its_folder = _engines._its_package(what, shipped)
            where = _engines._packages_said(shipped)
            return Target(what, Path(os.path.realpath(its_folder)), "installed", where)
    if folder.is_dir():
        real = Path(os.path.realpath(folder))
        for name, table in tables.items():
            if Path(os.path.realpath(table.path)) == real:
                return Target(name, real, "project", table.origin)
        return Target(real.name, real, "project", "")
    here = _engines.engines_here({*tables, *_engines._shipped(), "fake"})
    raise NotFound(
        f"There is no engine or folder '{what}'. {here} "
        "wfpy engines list says more."
    )


def inputs_given(said: list[str]) -> dict[str, str]:
    """The files of ``--input ROLE=FILE``, by role."""
    given: dict[str, str] = {}
    for one in said:
        role, _, file = one.partition("=")
        roles = [role for role in _engines.INPUTS if role != "text"]
        if role not in roles or not file:
            raise NotFound(
                f"--input {one}: write it as ROLE=FILE, with ROLE {listed(roles, 'or')}."
            )
        if not Path(file).is_file():
            raise NotFound(f"--input {one}: there is no file {file}.")
        given[role] = file
    return given


def _the_model(engine: Engine, model: str | None, workspace: str) -> ModelTable:
    """The model to load: a ``[models.*]`` table on this engine, by its name
    or its ``model``; a model the engine lists; a folder; or, where the
    project has no table for the engine, a model of the engine's name."""
    tables = connectors.load_models(workspace)
    on_it = {
        name: table
        for name, table in tables.items()
        if table.runs_on is not None and table.runs_on.folder == engine.folder
    }
    listed_models = engine.listed_models()
    choices = [*on_it, *(name for name in listed_models if name not in on_it)]
    choices = choices or [engine.name]
    if model is None:
        if len(on_it) > 1 or (not on_it and len(choices) > 1):
            raise NotFound(f"Say which model to load: --model with one of {', '.join(choices)}.")
        model = choices[0]
    if model in on_it:
        return on_it[model]
    if model in tables and tables[model].engine != engine.name and model not in listed_models:
        raise NotFound(
            f"The model '{model}' runs on the engine '{tables[model].engine}', and this is "
            f"'{engine.name}'."
        )
    named = next((table for table in on_it.values() if table.model == model), None)
    if named is not None:
        return named
    folder = Path(model).expanduser()
    if folder.is_dir() and not listed_models and model != engine.name:
        model = str(folder.resolve())
    elif model not in choices:
        raise NotFound(
            f"The engine '{engine.name}' has no model '{model}'.\n"
            f"  Its models here: {', '.join(choices)}.\n"
            f"  To add one, write its table, with engine = {json.dumps(engine.name)}, in "
            f"{_engines._shown(connectors.file_to_write(workspace))}."
        )
    return connectors.ModelTable(name=model, engine=engine.name, model=model, runs_on=engine)


def _the_host(name: str, host: str | None, workspace: str) -> HostSpec:
    from wfpy._generation_runtime import _host_spec

    wanted = host or name
    hosts = connectors.load_hosts(workspace)
    if wanted not in hosts and wanted != "default":
        raise NotFound(f"There is no table [hosts.{wanted}] in {connectors.files_read(workspace)}.")
    return _host_spec(hosts.get(wanted) or connectors.HostTable(name="default"))


def _hosts_name(engine: str, workspace: str) -> str:
    """The host whose Python the code is tried on where no model was said:
    that of the first model on it."""
    tables = connectors.load_models(workspace)
    return next((t.host for t in tables.values() if t.engine == engine), "default")


# ── The checks ────────────────────────────────────────────────────────────


def check(
    aim: Target,
    *,
    model: str | None = None,
    host: str | None = None,
    real: bool = False,
    given: Mapping[str, str] | None = None,
    workspace: str = ".",
    tell: Callable[[str], None] = lambda line: None,
) -> Iterator[Check]:
    """Every check of the engine ``aim``, each as it ends. ``given``: a file
    of the person's for an input, in place of the one the check makes.
    ``tell`` is given a line where something takes long."""
    engine: Engine | None = None
    for one in _data_checks(aim):
        yield one
    has_code = (aim.folder / CODE_FILE).is_file()
    if one.outcome == PASSED and has_code:
        engine = _engines.read(aim.name, aim.folder, aim.source, aim.where)
    # Which model and which host: refused before anything is started.
    table = _the_model(engine, model, workspace) if engine and (real or model) else None
    its_host = table.host if table is not None else _hosts_name(aim.name, workspace)
    spec = _the_host(its_host, host, workspace)
    right = engine is not None
    if has_code:
        for one in _code_checks(aim, engine, spec):
            right = right and one.outcome != FAILED
            yield one
    else:
        right = False
        yield _no_file("code", CODE_FILE, aim, "")
    if not real:
        yield unchecked(
            "real",
            "Its model: not loaded. Add --real to load it and make a few small files with it.",
        )
        return
    if engine is None or table is None or not right:
        yield unchecked("real", "Its model: not loaded. Mend what failed above first.")
        return
    from wfpy._engine_trial import Trial

    yield from Trial(engine, table, spec, dict(given or {}), tell, workspace).checks()


def _no_file(check: str, file: str, aim: Target, write: str) -> Check:
    """One of the two files that is not there: to be written by who makes the
    engine, and in an installed one by nobody here."""
    if aim.source == "installed":
        write = _engines.lost_by_its_package(aim.name)
    return failed(check, f"There is no file {file} in {aim.folder}. {write}".rstrip())


def _data_checks(aim: Target) -> Iterator[Check]:
    path = aim.folder / DATA_FILE
    try:
        text = path.read_bytes()
    except OSError:
        write = "Write one: wfpy engines new makes a first one to change."
        yield _no_file("data", DATA_FILE, aim, write)
        return
    found = _engines.faults(text, aim.name)
    for fault in found:
        yield failed("data", str(fault))
    if not found:
        makes = _engines._data(text, aim.name)["makes"]
        said = [f"{MAKES[kind]} ({listed(m['extensions'], 'or')})" for kind, m in makes.items()]
        yield passed("data", f"{DATA_FILE} is right. The engine makes {listed(said)}.")


def _code_checks(aim: Target, engine: Engine | None, spec: HostSpec) -> Iterator[Check]:
    data: dict[str, Any] = engine.data if engine is not None else {}
    try:
        said = _probed(aim, data, spec)
    except _NoAnswer as exc:
        yield failed("code", str(exc))
        return
    if said["programs"]:
        yield failed(
            "programs",
            f"{CODE_FILE} starts a program as soon as it is read: {listed(said['programs'])}. "
            "Start it in load or in generate: wfpy also reads the file where no model is loaded.",
        )
    if said["python"]:
        yield failed("python", sentence(said["python"]))
    if said["code"]:
        code = failed("code", sentence(said["code"]))
    else:
        code = passed("code", f"{CODE_FILE} loads on Python {said['runs']}.")
    yield dataclasses.replace(code, printed=tuple(said["printed"]))
    if said["imported"]:
        names = listed(said["imported"])
        yield failed(
            "imports",
            f"{CODE_FILE} imports {names} as soon as it is read. Import {names} inside load or "
            "start: wfpy also reads the file where no model is loaded.",
        )
    answers = data.get("answers", [])
    has: dict[str, bool] = said["functions"]
    unsaid = [name for name in _engines.ANSWERS if name in has and name not in answers]
    if unsaid and engine is not None:
        yield failed(
            "functions",
            f"{CODE_FILE} has {listed(unsaid)}, and wfpy will not call {_it(unsaid)}: write "
            f"answers = {json.dumps([*answers, *unsaid])} in {DATA_FILE}, above its first table.",
        )
    wrong = [CALLS[name] for name in CALLS if has.get(name) is False]
    if wrong:
        yield failed(
            "functions",
            f"{listed([call.partition('(')[0] for call in wrong])} "
            f"{_it(wrong, 'has', 'have')} the wrong arguments. Write "
            f"{listed([f'def {call}:' for call in wrong])}",
        )
    if not (unsaid or wrong or said["code"]):
        names = listed([name for name in CALLS if name in has])
        yield passed("functions", f"It has the functions wfpy calls: {names}.")
    if engine is not None and engine.data["packages"]:
        if said["packages"]:
            yield failed("packages", sentence(said["packages"]))
        absent = [f"{one['module']} (for {one['for']})" for one in said["absent"]]
        there = [p["module"] for p in engine.data["packages"] if p not in said["absent"]]
        if there and not said["packages"]:
            yield passed("packages", f"Its Python has {listed(there)}.")
        if absent:
            yield unchecked(
                "packages",
                f"Its Python does not have {listed(absent)}. wfpy stops nothing for that: where a "
                f"model needs {_it(absent)}, your engine says so, with job.error.",
            )


class _NoAnswer(Exception):
    """The code's process gave no answer, and why."""


def _probed(aim: Target, data: Mapping[str, Any], spec: HostSpec) -> dict[str, Any]:
    """What `_engine_probe` says of the engine's code, on the host's Python;
    with ``printed``, what the code printed, and ``programs``, those it left
    running."""
    from wfpy._engine_trial import printed_lines
    from wfpy._model_host_client import HOST_FILE

    asked = {
        "folder": os.path.realpath(aim.folder),
        "host": spec.name,
        "about": {
            "name": aim.name,
            "python": data.get("python"),
            "packages": data.get("packages", []),
            "answers": data.get("answers", []),
        },
        "calls": {name: call.count(",") + 1 for name, call in CALLS.items()},
    }
    program = Path(__file__).resolve().with_name("_engine_probe.py")
    programs, late = Programs(), False
    # Files and no pipes: a program that the code starts would hold a pipe
    # open, and the answer would be waited for until that program ends.
    with (
        tempfile.TemporaryFile() as question,
        tempfile.TemporaryFile() as answer,
        tempfile.TemporaryFile() as log,
    ):
        question.write(json.dumps(asked).encode())
        question.seek(0)
        try:
            probe = _child_group.popen(
                # No bytecode of the engine is written: a check changes no file.
                [spec.python, "-I", "-B", str(program), str(HOST_FILE)],
                stdin=question,
                stdout=answer,
                stderr=log,
                env={**os.environ, **dict(spec.env), **programs.env},
            )
        except OSError as exc:
            raise _NoAnswer(
                f"The Python of the host '{spec.name}' does not start: {spec.python} "
                f"({exc.strerror or exc})."
            ) from None
        try:
            probe.wait(CODE_S)
        except subprocess.TimeoutExpired:
            late = True
        finally:
            _child_group.kill_group(probe)
            status = probe.wait()
            _child_group.ended(probe)
            left = programs.left(probe.pid)
        answer.seek(0)
        log.seek(0)
        text, printed = answer.read(), log.read().decode("utf-8", "replace").splitlines()
    if late:
        raise _NoAnswer(
            f"{CODE_FILE} was still being read after {CODE_S:g} s. Do nothing at its top but "
            "define: load the model in load."
        )
    try:
        said: dict[str, Any] = json.loads(text)
    except ValueError:
        last = ([line for line in printed if line.strip()] or [f"exit status {status}"])[-1]
        raise _NoAnswer(f"Reading {CODE_FILE} ended the Python it was read in: {last}") from None
    return {**said, "programs": left, "printed": printed_lines(printed)}


def _it(names: list[str], one: str = "it", more: str = "them") -> str:
    return one if len(names) == 1 else more


def sentence(text: str) -> str:
    text = text.strip()
    return text[:1].upper() + text[1:]


# ── Saying them ───────────────────────────────────────────────────────────


def check_lines(one: Check, making: str = "") -> list[str]:
    """A check as text: its outcome, then what it says, below a line that says
    what is being made where that is not ``making``, the last one's."""
    first, *rest = one.said.splitlines()
    head = ["", f"Making {MAKES[one.kind]}:"] if one.kind and one.kind != making else []
    if one.printed:
        rest += ["It printed:", *(f"  {_engines.printed(line)}" for line in one.printed[:PRINTED])]
        more = len(one.printed) - PRINTED
        rest += [f"  and {more} more lines: wfpy run --verbose shows them"] if more > 0 else []
    return [*head, f"{one.outcome:<12} {first}", *(f"{'':<12} {line}" for line in rest)]


@contextlib.contextmanager
def ended_by_sigterm() -> Iterator[list[int]]:
    """A SIGTERM (a CI's time limit) ends a check as a Ctrl-C does, so that
    its host is closed and its folder removed. The list then holds it."""
    came: list[int] = []

    def end(signum: int, _frame: Any) -> None:
        came.append(signum)
        raise KeyboardInterrupt

    if threading.current_thread() is not threading.main_thread():
        yield came
        return
    was = signal.signal(signal.SIGTERM, end)
    try:
        yield came
    finally:
        signal.signal(signal.SIGTERM, was)


def end_lines(found: list[Check]) -> list[str]:
    """What follows the checks: how many of each outcome, and once a model was
    used, what a writer needs to know of seeds and has to look at."""
    counts = [
        f"{sum(one.outcome == outcome for one in found)} {outcome}"
        for outcome in (PASSED, FAILED, NOT_CHECKED)
    ]
    said = [f"{', '.join(counts)}."]
    return [*said, *(f"Good to know: {note}" for note in _notes(found))]


def _notes(found: list[Check]) -> list[str]:
    return [SEEDS_SAID, UNSEEN_SAID] if any(one.kind for one in found) else []


def as_json(aim: Target, found: list[Check], real: bool) -> dict[str, Any]:
    """``wfpy engines check --json``."""
    return {
        "engine": aim.name,
        "folder": str(aim.folder),
        "real": real,
        "ok": not any(one.outcome == FAILED for one in found),
        "checks": [dataclasses.asdict(one) for one in found],
        "notes": _notes(found),
    }


__all__ = [
    "Check",
    "NotFound",
    "as_json",
    "check",
    "check_lines",
    "ended_by_sigterm",
    "end_lines",
    "inputs_given",
    "target",
]
