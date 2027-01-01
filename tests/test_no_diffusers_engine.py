"""A wfpy that has no ``diffusers`` engine: a package of its own brings it.

Every place that needs it says the one line of `_engines.not_installed`, which
is enough as printed, and every other engine works as before. The installation
here has no package but those a test puts in its ``site``.
"""

from __future__ import annotations

import json
import os
import re
import shlex
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

import engine_package
from wfpy import (
    File,
    Port,
    _engines,
    _secret_pairs,
    agent,
    cli,
    connect,
    connectors,
    run,
    sidecar,
    workflow,
)
from wfpy import _generation_runtime as gen
from wfpy._model_host_client import REGISTRY
from wfpy.runner import _build_workflow_graph, build_plan, execute_plan

SRC = Path(_engines.__file__).parent
INSTALL = shlex.join([sys.executable, "-m", "pip", "install"])
#: The line for a model on wfpy's own Python, and for one on another: an extra
#: of wfpy's brings the engine of its own version, and the package's name alone
#: brings the newest.
LOCAL = f"{INSTALL} 'wfpy[local]'"
ALONE = f"{INSTALL} 'wfpy[diffusers]'"
#: pip does nothing for a package that is installed, as its metadata say.
AGAIN = f"{INSTALL} --force-reinstall --no-deps wfpy-diffusers=={engine_package.VERSION}"

FLOW = """
from wfpy import File, Port, agent, connect, workflow

def painter(model):
    @agent(transport="local", model=model, prompt="a boat")
    class Painter:
        class Ports:
            In = Port[str](direction="in")
            Out = Port[File](direction="out", ext=".png")
    return Painter

Vega, Far, Hub, Plain = painter("vega"), painter("far"), painter("org/other"), painter("plain")

@workflow(inputs={"In": str}, outputs={"A": File, "B": File, "C": File})
def three():
    a, b, c = Vega(), Far(), Hub()
    for one, out in ((a, "A"), (b, "B"), (c, "C")):
        connect("In", one.In)
        connect(one.Out, out)

@workflow(inputs={"In": str}, outputs={"A": File, "B": File})
def two():
    a, b = Vega(), Far()
    connect("In", a.In)
    connect("In", b.In)
    connect(a.Out, "A")
    connect(b.Out, "B")

@workflow(inputs={"In": str}, outputs={"A": File})
def far():
    b = Far()
    connect("In", b.In)
    connect(b.Out, "A")

@workflow(inputs={"In": str}, outputs={"A": File})
def plain():
    a = Plain()
    connect("In", a.In)
    connect(a.Out, "A")
"""


@pytest.fixture(autouse=True)
def _the_engine_is_read_anew() -> Iterator[None]:
    yield
    _engines.driver.cache_clear()


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A project in an installation with no ``diffusers`` engine, on a Python
    that runs its libraries and has PyTorch."""
    monkeypatch.setattr(_engines, "LIBRARIES_FROM", (3, 10))
    monkeypatch.setattr(_engines, "_has_pytorch", lambda: True)
    (tmp_path / "site").mkdir()
    monkeypatch.setattr(_engines, "installed_paths", lambda: [str(tmp_path / "site")])
    _engines.driver.cache_clear()
    monkeypatch.delenv("WFPY_MODEL_PYTHON", raising=False)
    other = tmp_path / "other" / "bin"
    other.mkdir(parents=True)
    (other / "python").symlink_to(Path(sys.executable).resolve())
    folder = tmp_path / "project"
    (folder / ".wfpy").mkdir(parents=True)
    (folder / ".wfpy" / "connectors.toml").write_text(
        '[models.vega]\nmodel = "org/vega"\n'
        '[models.far]\nmodel = "org/far"\nhost = "gpu"\n'
        '[models.plain]\nengine = "fake"\n'
        '[models.served]\nengine = "http"\nmodel = "m"\nendpoint = "http://127.0.0.1:9/v1"\n'
        '[loras.ink]\nmodel = "org/ink"\n'
        f"[hosts.gpu]\npython = {json.dumps(str(other / 'python'))}\n"
    )
    (folder / "flow.py").write_text(FLOW)
    monkeypatch.chdir(folder)
    return folder


def _wfpy(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], *argv: str
) -> tuple[int, str, str]:
    monkeypatch.setattr(sys, "argv", ["wfpy", *argv])
    try:
        cli.main()
        status = 0
    except SystemExit as end:
        status = int(end.code or 0)
    said = capsys.readouterr()
    assert "Traceback" not in said.err
    return status, said.out, said.err


def _line(who: str, command: str) -> str:
    return f"{who}\n  To install it:\n  {command}\n"


_VEGA = "the model 'vega' needs the engine 'diffusers', which is not installed."
_ALL = (
    "the models 'vega', 'far' and 'org/other' need the engine 'diffusers', which is not installed."
)
_TWO = "the models 'vega' and 'far' need the engine 'diffusers', which is not installed."
_NONE = "the engine 'diffusers' is not installed."


@pytest.mark.parametrize(
    ("argv", "who", "command"),
    [
        ("run flow.py --workflow three -i In=x --out-dir out", _ALL, LOCAL),
        ("run flow.py --workflow three -i In=x --out-dir out --allow-missing-models", _ALL, LOCAL),
        ("run flow.py --workflow two -i In=x --out-dir out", _TWO, LOCAL),
        ("run flow.py --workflow far -i In=x --out-dir out", _VEGA.replace("vega", "far"), ALONE),
        ("models pull vega", _VEGA, LOCAL),
        ("models pull far", _VEGA.replace("vega", "far"), ALONE),
        ("models pull org/other", _VEGA.replace("vega", "org/other"), LOCAL),
        ("models pull --lora ink", _NONE, LOCAL),
        ("models pull --lora ink --host gpu", _NONE, ALONE),
        ("models search boat", _NONE, LOCAL),
        ("models search boat --host gpu", _NONE, ALONE),
        ("models search boat --engine diffusers", _NONE, LOCAL),
        ("models inspect org/other", _NONE, LOCAL),
        ("models inspect org/other --host gpu", _NONE, ALONE),
        ("engines check diffusers", _NONE, LOCAL),
    ],
)
def test_each_command_that_needs_it_says_how_to_install_it(
    project: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    argv: str,
    who: str,
    command: str,
) -> None:
    """One sentence and one command, whole, for the Python that runs wfpy: with
    the libraries where the model runs there too. No host is started, and a
    run makes no folder."""
    started: list[Any] = []
    monkeypatch.setattr(REGISTRY, "on_start", started.append)
    status, _, err = _wfpy(monkeypatch, capsys, *argv.split())
    assert (status, err) == (1, f"Error: {_line(who, command)}")
    assert not started and not (project / "out").exists()


def test_needed_says_it_once_and_of_each_agent(
    project: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    argv = ["models", "needed", "flow.py", "--workflow", "three"]
    status, out, _ = _wfpy(monkeypatch, capsys, *argv)
    assert status == 1 and out == _line(_ALL, LOCAL) + (
        "agent a: model vega not read (a run is refused)\n"
        "agent b: model far not read (a run is refused)\n"
        "agent c: model org/other not read (a run is refused)\n"
        "a run is refused before it starts: see above\n"
    )
    status, out, _ = _wfpy(monkeypatch, capsys, *argv, "--json")
    said = json.loads(out)
    assert (status, said["startsRun"], said["needed"]) == (1, False, [])
    refusals = {one["agent"]: one["refusal"] for one in said["unread"]}
    assert {who: (no["kind"], no["model"], no["command"]) for who, no in refusals.items()} == {
        "a": ("engine", "vega", LOCAL),
        "b": ("engine", "far", ALONE),
        "c": ("engine", "org/other", LOCAL),
    }
    assert refusals["a"]["reason"] == _VEGA[0].upper() + _VEGA[1:]


#: Where wfpy's own Python has no PyTorch.
FIRST = (
    "First, PyTorch, the build for your card: https://pytorch.org\n"
    f"Then, to install the engine:\n{LOCAL}"
)


def test_pytorch_comes_first_where_wfpys_python_has_none(
    project: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The libraries would bring PyPI's build. Then no command is offered,
    since one alone does not do it. The engine for a host on another Python
    brings no library, and its line is as it was."""
    monkeypatch.setattr(_engines, "_has_pytorch", lambda: False)
    first = "".join(f"  {line}\n" for line in FIRST.splitlines())
    started = ["-i", "In=x", "--out-dir", "out"]
    # Said for all where one of them needs the libraries.
    for name, who in (("three", _ALL), ("two", _TWO)):
        argv = ["run", "flow.py", "--workflow", name, *started]
        assert _wfpy(monkeypatch, capsys, *argv) == (1, "", f"Error: {who}\n{first}")
    argv = ["run", "flow.py", "--workflow", "far", *started]
    assert _wfpy(monkeypatch, capsys, *argv)[2].endswith(f"  To install it:\n  {ALONE}\n")
    argv = ["models", "needed", "flow.py", "--workflow", "three", "--json"]
    unread = json.loads(_wfpy(monkeypatch, capsys, *argv)[1])["unread"]
    refusals = [one["refusal"] for one in unread]
    assert [(one["fix"], one["command"]) for one in refusals] == [
        (FIRST, None), ("To install it:", ALONE), (FIRST, None),
    ]  # fmt: skip
    rows = json.loads(_wfpy(monkeypatch, capsys, "models", "list", "--json")[1])["models"]
    vega, far = (next(row for row in rows if row["name"] == name) for name in ("vega", "far"))
    assert (vega["install"], far["install"]) == (None, ALONE)
    assert vega["reason"] == f"{_VEGA}\n{first}".rstrip()


def test_a_newer_python_comes_first_where_wfpys_is_too_old(
    project: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """There the extra brings no library: the model runs on another Python,
    and the engine alone is installed. Each host that is to have one is named."""
    monkeypatch.setattr(_engines, "LIBRARIES_FROM", (3, 99))
    monkeypatch.setattr(_engines, "_has_pytorch", lambda: False)
    own = f"{sys.version_info[0]}.{sys.version_info[1]}"
    first = (
        f"First, a newer Python for its models: 3.99 or more, and wfpy's own is {own}. "
        "Name it in [hosts.%s] python =\n"
        f"Then, to install the engine:\n{ALONE}"
    )
    said = "".join(f"  {line}\n" for line in (first % "default").splitlines())
    argv = ["run", "flow.py", "--workflow", "three", "-i", "In=x", "--out-dir", "out"]
    assert _wfpy(monkeypatch, capsys, *argv) == (1, "", f"Error: {_ALL}\n{said}")
    for argv in (["models", "search", "boat"], ["models", "pull", "--lora", "ink"]):
        assert _wfpy(monkeypatch, capsys, *argv) == (1, "", f"Error: {_NONE}\n{said}")
    # A host on another Python is none of them.
    _, _, err = _wfpy(monkeypatch, capsys, "models", "pull", "far")
    assert err.endswith(f"  To install it:\n  {ALONE}\n")
    file = project / ".wfpy" / "connectors.toml"
    vega = 'model = "org/vega"\n'
    file.write_text(file.read_text().replace(vega, f'{vega}host = "cards"\n') + "[hosts.cards]\n")
    fault = connectors.load_models(project)["vega"].engine_fault
    assert isinstance(fault, _engines.NotInstalled)
    assert (fault.fix, fault.command) == (first % "cards", None)
    both = _engines.not_installed("org/other").also(fault)
    assert "Name it in [hosts.cards] and [hosts.default] python =" in both.fix
    assert both.command is None and both.models == ("vega", "org/other")


def test_pytorch_is_looked_for_and_not_imported(monkeypatch: pytest.MonkeyPatch) -> None:
    if "torch" in sys.modules:
        pytest.skip("another test imported it")
    with monkeypatch.context() as patched:
        patched.setattr(sys, "path", [])
        assert not _engines._has_pytorch()
    monkeypatch.syspath_prepend(str(engine_package.STUBS))
    assert _engines._has_pytorch() and "torch" not in sys.modules


def test_the_list_says_it_of_the_models_that_need_it_alone(
    project: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    status, out, _ = _wfpy(monkeypatch, capsys, "models", "list", "--json")
    rows = {row["name"]: row for row in json.loads(out)["models"]}
    assert status == 0
    assert {name: row.get("install") for name, row in rows.items()} == {
        "vega": LOCAL, "far": ALONE, "plain": None, "served": None,
    }  # fmt: skip
    assert {name for name, row in rows.items() if "engineMissing" in row} == {"vega", "far"}
    status, out, _ = _wfpy(monkeypatch, capsys, "models", "list", "--check", "--json")
    checked = json.loads(out)
    states = {row["name"]: row["state"] for row in [*checked["models"], *checked["loras"]]}
    assert status == 1
    assert {name for name, state in states.items() if state == "no-engine"} == {
        "vega", "far", "ink",
    }  # fmt: skip
    assert [(row["engine"], row["forModel"]) for row in checked["loras"]] == [("diffusers", None)]
    assert states["plain"] == "ready"
    # A person reads each line of it under its model, whole.
    for argv in (["models", "list"], ["models", "list", "--check"]):
        _, out, _ = _wfpy(monkeypatch, capsys, *argv)
        lines = [line.strip() for line in out.splitlines()]
        at = lines.index(_VEGA)
        assert lines[at + 1 : at + 3] == ["To install it:", LOCAL]
        deep = {len(line) - len(line.lstrip()) for line in out.splitlines() if "To install" in line}
        assert deep == ({50, 29} if "--check" in argv else {50}), out


def test_the_feature_and_the_list_of_engines_say_it(
    project: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The sidecar starts and says its features: of the engine, why it cannot
    be used; of an option, what every engine's is."""
    said = sidecar.features()["agentTransports"]
    assert set(said["engines"]) == {"diffusers", "fake"}
    assert said["engines"]["diffusers"]["fault"] == _line(_NONE, LOCAL).rstrip()
    options = said["transports"]["local"]["options"]
    of_every_engine = {name for name, rule in gen.OPTIONS.items() if "local" in rule.transports}
    assert set(options) == of_every_engine
    assert "values" not in options["sampler"]
    status, out, _ = _wfpy(monkeypatch, capsys, "engines", "list")
    assert status == 0 and "It cannot be used. The engine 'diffusers' is not installed." in out
    assert f"\n    {LOCAL}\n" in out
    status, _, err = _wfpy(monkeypatch, capsys, "engines", "check", "nobody")
    assert status == 1 and "'nobody'. The only engine here is fake. wfpy engines list" in err


def _install(tmp_path: Path, package: str = "", engine: str = "diffusers") -> Path:
    """The folder of an engine that ``package`` (the one of wfpy) installs."""
    value = f"{package}_pkg" if package else ""
    engine_package.metadata_in(tmp_path / "site", package, engine, value)
    folder = tmp_path / "site" / (value or "wfpy_diffusers")
    folder.mkdir()
    return folder


def test_the_check_says_each_mistake_of_an_installed_engine(
    project: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """One that is there and has mistakes is checked as a project's is, each
    with its line. And it stops nothing that is said of the others: the
    sidecar's answer has it in its place."""
    folder = _install(tmp_path)
    (folder / "engine.toml").write_text('contract = 1\nversion = 1\nnobody = "x"\n')
    (folder / "engine.py").write_text("")
    status, out, _ = _wfpy(monkeypatch, capsys, "engines", "check", "diffusers", "--json")
    said = [one["said"] for one in json.loads(out)["checks"] if one["outcome"] == "failed"]
    for line in (2, 3):
        assert any(f"engine.toml, line {line}: " in one for one in said), said
    assert status == 1
    engines = sidecar.features()["agentTransports"]["engines"]
    assert "has a mistake in its engine.toml" in engines["diffusers"]["fault"]
    assert "fault" not in engines["fake"]


def test_an_engine_installed_while_wfpy_runs_is_found(
    project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An editor's sidecar runs on, as its person runs the command it shows."""
    assert "fault" in sidecar.features()["agentTransports"]["engines"]["diffusers"]
    folder = _install(tmp_path)
    for name in ("engine.toml", "engine.py"):
        (folder / name).write_bytes((engine_package.FOLDER / name).read_bytes())
    after = sidecar.features()["agentTransports"]
    assert "fault" not in after["engines"]["diffusers"]
    assert _engines.driver().folder == os.path.realpath(folder)
    assert after["transports"]["local"]["options"]["sampler"]["values"]


@pytest.mark.parametrize("left", ["nothing", "an empty folder", "its code"])
def test_a_package_that_lost_its_files_is_to_be_installed_again(
    project: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    left: str,
) -> None:
    """It is installed, as its metadata say, and cannot be used: each place
    says so, with the command that puts the files back, and none that it is
    not installed or that its author has something to mend."""
    folder = _install(tmp_path)
    if left == "nothing":
        folder.rmdir()
    elif left == "its code":
        (folder / "engine.py").write_text("")
    _, _, err = _wfpy(monkeypatch, capsys, "models", "pull", "vega")
    fault = str(connectors.load_models(project)["vega"].engine_fault)
    feature = sidecar.features()["agentTransports"]["engines"]["diffusers"]
    for said in (err, fault, feature["fault"]):
        assert "not installed" not in said and said.lower().count("again") == 1, said
        assert f" again:\n  {AGAIN}" in said and "author" not in said, said
    status, out, err = _wfpy(monkeypatch, capsys, "engines", "check", "diffusers")
    said = re.sub(r"\n +", "\n  ", out + err)
    assert status == 1 and said.count(f" again:\n  {AGAIN}") == (2 if left[0] == "a" else 1), said
    assert "engines new" not in said and "author" not in said
    version = engine_package.VERSION
    _, out, _ = _wfpy(monkeypatch, capsys, "engines", "list")
    assert f"installed: wfpy-diffusers {version}" in out


def test_an_engine_that_wfpy_does_not_look_for_is_not_among_those_here(
    project: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A package may register one by any name."""
    _install(tmp_path, "someones")
    _install(tmp_path, "others", "hum")
    status, _, err = _wfpy(monkeypatch, capsys, "engines", "check", "nobody")
    assert status == 1 and "The engines here are fake and hum." in err


def test_every_other_engine_works(project: Path, tmp_path: Path) -> None:
    """A class of a ``local`` agent is made, whatever it asks, and a model of
    another engine runs; a firing with no check before it says the line."""
    source = str(project / "flow.py")

    def flow_of(model: str, **options: Any) -> Any:
        painter = agent(transport="local", model=model, prompt="a boat", options=options)(
            type("Painter", (), {"Ports": type("Ports", (), {
                "In": Port[str](direction="in"), "Out": Port[File](direction="out", ext=".png"),
            })})
        )  # fmt: skip

        @workflow(inputs={"In": str}, outputs={"Out": File(ext=".png")})
        def flow() -> None:
            paint = painter()
            connect("In", paint.In)
            connect(paint.Out, "Out")

        return flow

    out = run(flow_of("plain"), {"In": "x"}, out_dir=str(tmp_path / "runs"), source_path=source)
    assert Path(out["Out"][0]).is_file()
    made = flow_of("vega", sampler="euler", extra={"width": 3})._wfpy_workflow
    plan = build_plan(_build_workflow_graph(made), made)
    plan.options["source_path"] = source
    plan.wf_input_queues["In"][0].enqueue("x")
    with pytest.raises(Exception) as err:
        execute_plan(plan)
    assert _VEGA in str(err.value) and LOCAL in str(err.value)
    vega = connectors.load_models(source)["vega"]
    with pytest.raises(_engines.NotInstalled) as refused:
        _engines.engine_of(vega)
    assert refused.value is vega.engine_fault


def test_a_projects_own_engine_of_that_name_needs_no_other(project: Path) -> None:
    """A folder the project gives as ``diffusers`` is found, and replaces
    nothing that is here."""
    text = (_engines.OWN_FOLDER / "fake" / "engine.toml").read_text()
    folder = project / "engines" / "mine"
    folder.mkdir(parents=True)
    (folder / "engine.toml").write_text(text.replace('name = "fake"', 'name = "diffusers"'))
    (folder / "engine.py").write_text("def load(job): ...\ndef generate(job, model): ...\n")
    with (project / ".wfpy" / "connectors.toml").open("a") as file:
        file.write('[engines.diffusers]\npath = "engines/mine"\n')
    table = connectors.load_models(project)["vega"]
    assert table.engine_fault is None and table.runs_on is not None
    assert Path(table.runs_on.folder) == folder and not table.runs_on.replaces


def test_no_engine_in_the_place_of_the_missing_one_is_given_the_hubs_token(
    project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The hub's own pair is of wfpy's engine, never of the name: a project's
    folder called ``diffusers`` has it as little when wfpy's is not here, and
    one that another package registers is not found."""
    monkeypatch.setenv("HF_TOKEN", "hf_made_up")
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    _install(tmp_path, "someones")
    file = project / ".wfpy" / "connectors.toml"
    model = 'model = "org/vega"\n'
    file.write_text(file.read_text().replace(model, f'{model}token_env = "HF_TOKEN"\n'))
    vega = connectors.load_models(project)["vega"]
    assert isinstance(vega.engine_fault, _engines.NotInstalled) and not vega.of_the_hub
    text = (_engines.OWN_FOLDER / "fake" / "engine.toml").read_text()
    folder = project / "engines" / "mine"
    folder.mkdir(parents=True)
    (folder / "engine.toml").write_text(text + "token_env = {}\n")
    (folder / "engine.py").write_text("def load(job): ...\ndef generate(job, model): ...\n")
    with file.open("a") as more:
        more.write('[engines.diffusers]\npath = "engines/mine"\n')
    vega = connectors.load_models(project)["vega"]
    secret = _secret_pairs.token(vega, gen._host_spec(connectors.HostTable(name="default")))
    assert vega.engine_fault is None and not vega.of_the_hub
    assert secret is not None and not secret.paired and _secret_pairs.held_back(secret)


def test_the_line_knows_wfpys_own_python_by_any_of_its_names(
    project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Another name of the file in one folder is one environment; one file
    that two environments lead to is two."""
    here = tmp_path / "env" / "bin"
    here.mkdir(parents=True)
    real = Path(sys.executable).resolve()
    for name in ("python", "python3"):
        (here / name).symlink_to(real)
    monkeypatch.setattr(sys, "executable", str(here / "python"))
    said = {
        python: _engines.not_installed("vega", python=python).command
        for python in ("", str(here / "python3"), str(tmp_path / "other" / "bin" / "python"),
                       str(tmp_path / "nothing"))
    }  # fmt: skip
    assert [str(command).rsplit(" ", 1)[1] for command in said.values()] == [
        "'wfpy[local]'", "'wfpy[local]'", "'wfpy[diffusers]'", "'wfpy[diffusers]'",
    ]  # fmt: skip
    # The line for both has the libraries, whichever of the two comes first.
    vega, far = (_engines.not_installed(name, python=python) for name, python in (
        ("vega", ""), ("far", str(tmp_path / "nothing"))))  # fmt: skip
    for both, models in ((vega.also(far), ("far", "vega")), (far.also(vega), ("vega", "far"))):
        assert both.models == models and str(both.command).endswith("'wfpy[local]'")
    # A folder that a link leads to is that folder, whichever of the two is said.
    (tmp_path / "linked").symlink_to(tmp_path / "env")
    linked = str(tmp_path / "linked" / "bin" / "python3")
    assert str(_engines.not_installed("vega", python=linked).command).endswith("'wfpy[local]'")
    # The variable that moves the hosts of no table counts as their Python.
    monkeypatch.setenv("WFPY_MODEL_PYTHON", str(tmp_path / "other" / "bin" / "python"))
    fault = connectors.load_models(project)["vega"].engine_fault
    assert fault is not None and str(fault).endswith("'wfpy[diffusers]'")


def test_the_name_of_the_package_is_written_once_in_wfpys_code() -> None:
    """Another name on PyPI is one line of wfpy's code."""
    written = [
        f"{file.relative_to(SRC)}:{number}"
        for file in sorted(SRC.rglob("*.py"))
        for number, line in enumerate(file.read_text(encoding="utf-8").splitlines(), 1)
        if re.search(r"wfpy[-_]diffusers", line)
    ]
    assert len(written) == 1 and written[0].startswith("_engines.py:"), written


def test_nothing_calls_the_engine_wfpys_own() -> None:
    """It is a package of its own. `fake` is the engine that wfpy has."""
    root = SRC.parent.parent
    texts = [*SRC.rglob("*.py"), *SRC.rglob("*.md"), *(root / "docs").rglob("*.md")]
    texts += [root / "README.md", root / "CHANGELOG.md", *engine_package.FOLDER.glob("*.*")]
    # Where a comment goes on in the next line, and a text in the next literal.
    goes_on = re.compile(r'^\s*#:? |"\s*\n\s*f?"', re.M)
    own = re.compile(r"wfpy's own (engine )?`*diffusers|diffusers`*, wfpy's own")
    said = {
        str(file.relative_to(root)): found[0]
        for file in texts
        if (found := own.search(" ".join(goes_on.sub(" ", file.read_text("utf-8")).split())))
    }
    assert not said
