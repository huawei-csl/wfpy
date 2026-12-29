"""``wfpy engines check``: the test anybody runs on an engine (docs/engines.md).

Without ``--real`` nothing is loaded: ``engine.toml`` is read for every
mistake, and ``engine.py`` is loaded by the model host's own rule in a process
of its own (``_engine_probe``). With ``--real`` a model host runs the engine as
a run does, in the model's own process, and it is asked for a few small files,
a stop, something it must refuse, and a release (``_engine_trial``).

Each check is one line for a person: passed, failed with why, or not checked
with why."""

from __future__ import annotations

import dataclasses
import json
import os
import subprocess
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterator, Mapping

from wfpy import _engines, connectors
from wfpy._engine_faults import faults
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
#: What a writer compares against their own demo with, and gets wrong first.
SEEDS_SAID = (
    "An agent's options[\"seed\"] is a base. The engine is given each output's own seed, made "
    "from it, and the run's line says which. To compare with your library's own demo, use that "
    "number."
)


@dataclasses.dataclass(frozen=True)
class Check:
    """One check: its short name (for ``--json``), its outcome, its line, and
    what the engine was making (``image``, ``video``, ``audio``, or "")."""

    name: str
    outcome: str
    said: str
    kind: str = ""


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
        if shipped and what != _engines.DEFAULT:
            found = _engines._installed(what, shipped)
            return Target(what, Path(found.folder), "installed", found.where)
    if folder.is_dir():
        real = Path(os.path.realpath(folder))
        for name, table in tables.items():
            if Path(os.path.realpath(table.path)) == real:
                return Target(name, real, "project", table.origin)
        return Target(real.name, real, "project", "")
    if what == _engines.DEFAULT:
        raise NotFound(
            f"'{what}' is still a part of wfpy, with no folder of its own to check. "
            "wfpy models list --check looks at its models."
        )
    names = listed([*tables, *_engines._shipped(), "fake"])
    raise NotFound(
        f"There is no engine or folder '{what}'. The engines here are {names}: "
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
    """The model to load: a ``[models.*]`` table on this engine, or a model of
    the engine with no table."""
    tables = connectors.load_models(workspace)
    on_it = {
        name: table
        for name, table in tables.items()
        if table.runs_on is not None and table.runs_on.folder == engine.folder
    }
    if model in on_it:
        return on_it[model]
    if model in tables and "/" not in str(model):
        raise NotFound(
            f"The model '{model}' runs on the engine '{tables[str(model)].engine}', and this is "
            f"'{engine.name}'."
        )
    choices = list(on_it) or list(engine.listed_models())
    if model is None and len(choices) > 1:
        raise NotFound(f"Say which model to load: --model with one of {', '.join(choices)}.")
    if model is None and on_it:
        return next(iter(on_it.values()))
    known = engine.listed_models()
    named = model or (known[0] if known else engine.name)
    if Path(named).expanduser().is_dir():
        named = str(Path(named).expanduser().resolve())
    elif known and named not in known:
        raise NotFound(
            f"The engine '{engine.name}' has no model '{named}'. It has {', '.join(known)}."
        )
    return connectors.ModelTable(name=named, engine=engine.name, model=named, runs_on=engine)


def _the_host(name: str, host: str | None, workspace: str) -> HostSpec:
    from wfpy._generation_runtime import _host_spec

    wanted = host or name
    hosts = connectors.load_hosts(workspace)
    if wanted not in hosts and wanted != "default":
        raise NotFound(f"There is no table [hosts.{wanted}] in {connectors.files_read(workspace)}.")
    return _host_spec(hosts.get(wanted) or connectors.HostTable(name="default"))


def _hosts_name(engine: str, model: str | None, workspace: str) -> str:
    """The host whose Python the code is tried on: the model's own."""
    tables = connectors.load_models(workspace)
    if model in tables:
        return tables[str(model)].host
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
) -> Iterator[Check]:
    """Every check of the engine ``aim``, each as it ends. ``given``: a file
    for each input the check cannot make itself (``video``, ``sound``)."""
    engine: Engine | None = None
    for one in _data_checks(aim):
        yield one
    if one.outcome == PASSED:
        engine = _engines.read(aim.name, aim.folder, aim.source, aim.where)
    spec = _the_host(_hosts_name(aim.name, model, workspace), host, workspace)
    right = engine is not None
    if (aim.folder / CODE_FILE).is_file():
        for one in _code_checks(aim, engine, spec):
            right = right and one.outcome != FAILED
            yield one
    else:
        right = False
        yield failed("code", f"There is no file {CODE_FILE} in {aim.folder}.")
    if not real:
        yield unchecked(
            "real",
            "Its model: nothing was loaded. Add --real to load it and make something with it.",
        )
        return
    if engine is None or not right:
        yield unchecked("real", "Its model: mend what failed above first.")
        return
    table = _the_model(engine, model, workspace)
    if host is None and table.host != spec.name:
        spec = _the_host(table.host, None, workspace)
    from wfpy._engine_trial import Trial

    yield from Trial(engine, table, spec, dict(given or {})).checks()


def _data_checks(aim: Target) -> Iterator[Check]:
    path = aim.folder / DATA_FILE
    try:
        text = path.read_bytes()
    except OSError:
        yield failed(
            "data",
            f"There is no file {DATA_FILE} in {aim.folder}. Write one: "
            "wfpy engines new makes a first one to change.",
        )
        return
    found = faults(text, aim.name)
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
    if said["python"]:
        yield failed("python", sentence(said["python"]))
    if said["code"]:
        yield failed("code", sentence(said["code"]))
    else:
        yield passed("code", f"{CODE_FILE} loads on Python {said['runs']}.")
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
            f"{CODE_FILE}: wfpy gives other values than "
            f"{_it(wrong, 'the function takes', 'the functions take')}. Write "
            f"{listed([f'def {call}' for call in wrong])}.",
        )
    if not (unsaid or wrong or said["code"]):
        names = listed([name for name in CALLS if name in has])
        yield passed("functions", f"It has the functions wfpy calls: {names}.")
    if engine is not None and engine.data["packages"]:
        if said["packages"]:
            yield failed("packages", sentence(said["packages"]))
        else:
            names = listed([package["module"] for package in engine.data["packages"]])
            yield passed("packages", f"Its Python has {names}.")


class _NoAnswer(Exception):
    """The code's process gave no answer, and why."""


def _probed(aim: Target, data: Mapping[str, Any], spec: HostSpec) -> dict[str, Any]:
    """What `_engine_probe` says of the engine's code, on the host's Python."""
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
    try:
        done = subprocess.run(
            # No bytecode of the engine is written, so a check changes no file.
            [spec.python, "-I", "-B", str(program), str(HOST_FILE)],
            input=json.dumps(asked),
            capture_output=True,
            text=True,
            errors="replace",
            env={**os.environ, **dict(spec.env)},
            timeout=CODE_S,
        )
    except OSError as exc:
        raise _NoAnswer(
            f"The Python of the host '{spec.name}' does not start: {spec.python} "
            f"({exc.strerror or exc})."
        ) from None
    except subprocess.TimeoutExpired:
        raise _NoAnswer(
            f"{CODE_FILE} was still being read after {CODE_S:g} s. Do nothing at its top but "
            "define: load the model in load."
        ) from None
    try:
        answer: dict[str, Any] = json.loads(done.stdout)
    except ValueError:
        last = (done.stderr.strip().splitlines() or [f"exit status {done.returncode}"])[-1]
        raise _NoAnswer(f"Reading {CODE_FILE} ended the Python it was read in: {last}") from None
    return answer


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
    return [*head, f"{one.outcome:<12} {first}", *(f"{'':<12} {line}" for line in rest)]


def end_lines(found: list[Check]) -> list[str]:
    """What follows the checks: how many of each outcome, and once a model was
    used, what a writer needs to know of seeds."""
    counts = [
        f"{sum(one.outcome == outcome for one in found)} {outcome}"
        for outcome in (PASSED, FAILED, NOT_CHECKED)
    ]
    said = [f"{', '.join(counts)}."]
    return [*said, *(f"Good to know: {note}" for note in _notes(found))]


def _notes(found: list[Check]) -> list[str]:
    return [SEEDS_SAID] if any(one.kind for one in found) else []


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
    "end_lines",
    "inputs_given",
    "target",
]
