"""A `wfpy run` command line wfpy refuses ends with one line, `Error: ...`,
exit status 1 and no traceback (a traceback stays for a fault of wfpy's or
of the person's own code, and is printed with ``--verbose``), and leaves no
run's folder behind. ``run()`` raises what it raised before, with the same
words."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

import wfpy
import wfpy._validation_runtime as _val_runtime
from wfpy import Port, action, connect, run, task, workflow

_FLOW = """
from wfpy import Port, action, connect, task, workflow


@task
class Echo:
    class Ports:
        In = Port[str](direction="in")
        More = Port[int](direction="in")
        Out = Port[str](direction="out")

    @action(consumes={"In": 1}, produces={"Out": 1})
    def go(self, value):
        return value


@workflow(inputs={"In": str, "Other": int}, outputs={"Out": str})
def flow():
    e = Echo()
    connect("In", e.In)
    connect("Other", e.More)
    connect(e.Out, "Out")
"""

#: Two producers into one port.
_TWICE = _FLOW + """

@workflow(inputs={"In": str})
def twice():
    a, b, e = Echo(), Echo(), Echo()
    connect("In", a.In)
    connect("In", b.In)
    connect(a.Out, e.In)
    connect(b.Out, e.In)
"""

#: An input that the arguments of the run leave unread, and one that nothing
#: reads whatever they are.
_UNREAD = _FLOW + """

@workflow(inputs={"Text": str}, outputs={"Out": str})
def unread(fast: bool = False):
    if fast:
        e = Echo()
        connect("Text", e.In)
        connect(e.Out, "Out")


@workflow(inputs={"In": str, "Text": str}, outputs={"Out": str})
def never():
    e = Echo()
    connect("In", e.In)
    connect(e.Out, "Out")
"""


def _wfpy(cwd: Path, *argv: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", "from wfpy.cli import main; main()", *argv],
        capture_output=True,
        text=True,
        cwd=cwd,
        timeout=120,
    )


@pytest.fixture
def project(tmp_path: Path) -> Path:
    (tmp_path / "flow.py").write_text(_FLOW)
    done = _wfpy(tmp_path, "run", "flow.py", "-i", "In=x", "--out-dir", "out", "--run-id", "ok")
    assert done.returncode == 0, done.stderr
    (tmp_path / "a-file").write_text("")
    (tmp_path / "twice.py").write_text(_TWICE)
    (tmp_path / "unread.py").write_text(_UNREAD)
    for folder, text in _NOT_CHECKPOINTS.items():
        (tmp_path / folder).mkdir()
        (tmp_path / folder / "run.wf-checkpoint.json").write_text(text)
    return tmp_path


#: A run's folder whose checkpoint is not one whole: cut short, not JSON,
#: JSON of another kind.
_NOT_CHECKPOINTS = {
    "cut": '{\n  "version": 1,\n  "runId": "r",\n  "workflowName": "fl',
    "not-json": "not a checkpoint\n",
    "other-json": '{"runs": []}\n',
}
_NOT_WHOLE = (
    "; a run writes its checkpoint whole or not at all, so this file was cut or changed after"
)


def _folders(out: Path) -> list[str]:
    return sorted(p.name for p in out.iterdir()) if out.is_dir() else []


_CASES = {
    "an input the workflow does not have": (
        ["-i", "Typo=x"],
        "Error: workflow 'flow' has no input 'Typo'; its inputs are In, Other",
    ),
    "an input that the arguments leave unread": (
        ["{tmp}/unread.py", "--workflow", "unread", "-i", "Text=x"],
        "Error: nothing reads the input 'Text' with these arguments, though workflow 'unread' "
        "declares it; it reads no input. The connect() of 'Text' is under the \"if\" at line 27 "
        "of unread.py. Leave the input out, or change the defaults of the arguments.",
    ),
    "an input the workflow does not have, beside one that is not read": (
        ["{tmp}/unread.py", "--workflow", "unread", "-i", "Typo=x"],
        "Error: workflow 'unread' has no input 'Typo'; it reads no input with these arguments",
    ),
    "an input that nothing reads": (
        ["{tmp}/unread.py", "--workflow", "never", "-i", "In=x", "-i", "Text=x"],
        "Error: nothing reads the input 'Text', though workflow 'never' declares it; the inputs "
        "it reads are In. Leave the input out, or connect it to a node.",
    ),
    "a resume from a folder that is no stopped run's": (
        ["--resume-from", "{tmp}"],
        "Error: no run.wf-checkpoint.json at {tmp}/run.wf-checkpoint.json: only a run "
        "that failed or was stopped leaves one",
    ),
    "a resume from a folder that does not exist": (
        ["--resume-from", "{tmp}/nowhere"],
        "Error: no run.wf-checkpoint.json at {tmp}/nowhere: only a run that failed or "
        "was stopped leaves one",
    ),
    "a checkpoint cut short": (
        ["--resume-from", "{tmp}/cut"],
        "Error: {tmp}/cut/run.wf-checkpoint.json is not a whole checkpoint: it does not read "
        "as JSON (Unterminated string starting at: line 4 column 19)" + _NOT_WHOLE,
    ),
    "a checkpoint that is not JSON": (
        ["--resume-from", "{tmp}/not-json/run.wf-checkpoint.json"],
        "Error: {tmp}/not-json/run.wf-checkpoint.json is not a whole checkpoint: it does not "
        "read as JSON (Expecting value: line 1 column 1)" + _NOT_WHOLE,
    ),
    "a checkpoint that is JSON of another kind": (
        ["--resume-from", "{tmp}/other-json"],
        "Error: {tmp}/other-json/run.wf-checkpoint.json is not a whole checkpoint: it is "
        "JSON, but without 'version', 'workflowName', 'graph', 'resumable', 'plan', "
        "'context'" + _NOT_WHOLE,
    ),
    "a step past the run's journal": (
        ["--resume-from", "{tmp}/out/ok", "--at-step", "99"],
        "Error: {tmp}/out/ok has no step 99; its steps are 1 to 1",
    ),
    "a step with no run to resume": (
        ["-i", "In=x", "--at-step", "1"],
        "Error: --at-step needs --resume-from: the run whose step it is",
    ),
    "a resume given inputs": (
        ["--resume-from", "{tmp}/out/ok", "-i", "In=x"],
        "Error: --resume-from takes no --input: the run's inputs are already in its "
        "checkpoint, consumed or still queued",
    ),
    "an output folder that is a file": (
        ["-i", "In=x", "--out-dir", "{tmp}/a-file"],
        "Error: the run's folder cannot be made: [Errno 17] File exists: '{tmp}/a-file'",
    ),
    "a work folder that is a file": (
        ["-i", "In=x", "--work-dir", "{tmp}/a-file"],
        "Error: the run's work folder cannot be made: [Errno 17] File exists: '{tmp}/a-file'",
    ),
    "a chat history that is not there": (
        ["-i", "In=x", "--resume-chat-from", "{tmp}/nowhere.json"],
        "Error: --resume-chat-from: no file {tmp}/nowhere.json",
    ),
    "a context that is not there": (
        ["-i", "In=x", "--resume-context-from", "{tmp}/nowhere.json"],
        "Error: --resume-context-from: no file {tmp}/nowhere.json",
    ),
    "a connection a rule forbids": (
        ["{tmp}/twice.py", "--workflow", "twice", "-i", "In=x"],
        "Error: b.Out cannot go into e.In: a.Out is already connected to it. See lines 30 and "
        "31 of twice.py. Only one connection can go into a port. Give e an input port for "
        "each, or put a node that merges them in front of it.",
    ),
}


@pytest.mark.parametrize("verbose", [False, True], ids=["plain", "verbose"])
@pytest.mark.parametrize("case", list(_CASES))
def test_a_refused_command_line_is_one_line_and_leaves_no_run(
    project: Path, case: str, verbose: bool
) -> None:
    argv, said = _CASES[case]
    tmp = str(project)
    argv = [word.replace("{tmp}", tmp) for word in argv]
    if "--out-dir" not in argv:
        argv += ["--out-dir", "out"]
    if not argv[0].endswith(".py"):
        argv.insert(0, "flow.py")
    before = _folders(project / "out")
    done = _wfpy(project, "run", *argv, *(["--verbose"] if verbose else []))
    assert done.returncode == 1, done.stderr
    lines = [line for line in done.stderr.splitlines() if line.strip()]
    assert lines[-1] == said.replace("{tmp}", tmp), done.stderr
    if not verbose:
        assert "Traceback" not in done.stderr, done.stderr
        assert [line for line in lines if not line.startswith("wfpy.")] == [lines[-1]]
    assert _folders(project / "out") == before


@pytest.mark.skipif(not hasattr(os, "geteuid") or os.geteuid() == 0, reason="root writes anywhere")
def test_an_output_folder_that_cannot_be_written_is_refused(project: Path) -> None:
    shut = project / "shut"
    shut.mkdir()
    shut.chmod(0o555)
    try:
        done = _wfpy(project, "run", "flow.py", "-i", "In=x", "--out-dir", str(shut / "out"))
    finally:
        shut.chmod(0o755)
    assert done.returncode == 1, done.stderr
    assert "Traceback" not in done.stderr, done.stderr
    assert done.stderr.splitlines()[-1] == (
        f"Error: the run's folder cannot be made: [Errno 13] Permission denied: '{shut / 'out'}'"
    )


def test_an_input_given_no_value_is_said_and_the_run_goes_on(project: Path) -> None:
    done = _wfpy(project, "run", "flow.py", "-i", "In=x", "--out-dir", "out")
    assert done.returncode == 0, done.stderr
    assert (
        "wfpy: input 'Other' of workflow 'flow' is given no value: what it "
        "feeds gets no token from it"
    ) in done.stderr.splitlines()
    assert "'In'" not in done.stderr


@task
class _Echo:
    class Ports:
        In = Port[str](direction="in")
        Out = Port[str](direction="out")

    @action(consumes={"In": 1}, produces={"Out": 1})
    def go(self, value: str) -> str:
        return value


@workflow(inputs={"In": str}, outputs={"Out": str})
def _flow() -> None:
    e = _Echo()
    connect("In", e.In)
    connect(e.Out, "Out")


def test_run_refuses_an_input_it_does_not_have_before_it_makes_a_folder(tmp_path: Path) -> None:
    with pytest.raises(
        ValueError, match=r"^workflow '_flow' has no input 'Typo'; its inputs are In$"
    ):
        run(_flow, {"Typo": "x"}, out_dir=tmp_path / "out")
    assert _folders(tmp_path / "out") == []


@workflow(inputs={"In": str, "Text": str})
def _in_a_for(n: int = 0) -> None:
    connect("In", _Echo().In)
    for _ in range(n):
        connect(target=_Echo().In, source="Text")


def _reads_text(node: Any) -> None:
    connect("Text", node.In)


@workflow(inputs={"In": str, "Text": str})
def _by_a_helper(fast: bool = False) -> None:
    connect("In", _Echo().In)
    if fast:
        _reads_text(_Echo())


_FAST = False


@workflow(inputs={"In": str, "Text": str})
def _by_a_name_of_the_file() -> None:
    connect("In", _Echo().In)
    if _FAST:
        connect("Text", _Echo().In)


_WITH = "nothing reads the input 'Text' with these arguments, though workflow "
_UNDER = "The connect() of 'Text' is under the "


@pytest.mark.parametrize(
    ("flow", "said", "line", "do"),
    [
        (_in_a_for, _WITH, _UNDER + '"for" at line {} of test_cli_refusals.py. ',
         "Leave the input out, or change the defaults of the arguments."),
        (_by_a_helper, _WITH, "",
         "Leave the input out, connect it to a node, or change the defaults of the arguments."),
        (_by_a_name_of_the_file, _WITH.replace(" with these arguments", ""),
         _UNDER + '"if" at line {} of test_cli_refusals.py. ',
         "Leave the input out, or connect it to a node outside that block."),
    ],
    ids=["a-for", "a-helper", "no-arguments"],
)  # fmt: skip
def test_run_says_what_leaves_an_input_unread(
    tmp_path: Path, flow: Any, said: str, line: str, do: str
) -> None:
    """The line is that of the block that holds the `connect()`; what a helper
    connects is not read, and nothing is said of it."""
    block = flow.__wrapped__.__code__.co_firstlineno + 3
    with pytest.raises(ValueError) as refused:
        run(flow, {"In": "x", "Text": "y"}, out_dir=tmp_path / "out")
    assert str(refused.value) == (
        f"{said}{flow.__name__!r} declares it; the inputs it reads are In. {line.format(block)}{do}"
    )
    assert _folders(tmp_path / "out") == []


def test_run_refuses_a_resume_with_no_checkpoint_and_leaves_no_folder(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="only a run that failed"):
        run(_flow, out_dir=tmp_path / "out", resume_from=tmp_path)
    assert _folders(tmp_path / "out") == []


@pytest.mark.parametrize(
    ("text", "why"),
    [
        ('{"version": 1, "plan": {"act', "it does not read as JSON (Unterminated string"),
        ("\u00ff not json", "it does not read as JSON (Expecting value: line 1 column 1)"),
        (b"\xff\xfe{}", "it is not UTF-8 text (byte 0)"),
        ("[1, 2]", "it is JSON, but a list, not an object"),
        ('{"version": 1, "workflowName": "_flow", "graph": "g", "resumable": true, '
         '"plan": [], "context": {}}', "it is JSON, but without 'plan' as an object"),
    ],
    ids=["cut", "not-json", "not-utf-8", "a-list", "plan-not-an-object"],
)  # fmt: skip
def test_run_refuses_a_checkpoint_that_is_not_whole_and_leaves_no_folder(
    tmp_path: Path, text: str | bytes, why: str
) -> None:
    """A checkpoint cut short (a disk that filled, a copy that stopped) was
    refused with the JSON reader's bare error, naming no file, and JSON of
    another kind with an ``AttributeError``'s traceback. Each is refused in
    wfpy's words, naming the file, and no folder is made for the run."""
    stopped = tmp_path / "stopped"
    stopped.mkdir()
    checkpoint = stopped / "run.wf-checkpoint.json"
    if isinstance(text, bytes):
        checkpoint.write_bytes(text)
    else:
        checkpoint.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError) as refused:
        run(_flow, out_dir=tmp_path / "out", resume_from=stopped)
    said = str(refused.value)
    assert said.startswith(f"{checkpoint.resolve()} is not a whole checkpoint: {why}"), said
    assert said.endswith(_NOT_WHOLE), said
    assert _val_runtime.refusal(refused.value) == said
    assert _folders(tmp_path / "out") == []


def _told() -> dict[str, tuple[BaseException, bool]]:
    """Each kind of error `wfpy run` may end with, and whether it is wfpy's
    message to the person (`Error: <it>`, no traceback) or a fault of wfpy's
    or of the person's code (its traceback kept)."""
    from wfpy import _model_host_client as client
    from wfpy._engines import EngineRefused
    from wfpy._generation_runtime import InputRefused, UnknownModel
    from wfpy._http_media_runtime import Failure
    from wfpy._model_host import ERROR_CODES
    from wfpy._models_needed import ModelsMissing
    from wfpy._node_rules import NodeRuleBroken
    from wfpy._tokens import TokenNotCopied
    from wfpy._validation_runtime import FileGone, refused
    from wfpy.connectors import Refusal, SettingRefused
    from wfpy.graph import (
        SECOND_PRODUCER,
        Connection,
        ConnectionRefused,
        ControlRefused,
        WorkflowGraph,
        if_gone_message,
    )

    rows: dict[str, tuple[BaseException, bool]] = {
        "refused by run()": (refused(ValueError("no such input")), True),
        "a connectors file's setting": (SettingRefused("residency must be ..."), True),
        "a model no table defines, before the run": (Refusal("agent 'p' (P): ..."), True),
        "a model no table defines, at a firing": (UnknownModel("There is no model 'm'."), True),
        "an engine that cannot be used": (EngineRefused("The engine 'e' ...", "Add ..."), True),
        "a model not here that the run may not download, before the run": (
            ModelsMissing(
                "this run needs models that are not on this machine, and it may not "
                "download them:\n"
                "  model 'vega' (org/vega), for agent paint: not in the Hugging Face cache "
                "of host 'default'\n"
                "Fetch them first:               wfpy models pull vega\n"
                "Or let this run download them:  wfpy run flow.py --allow-model-download\n"
                "Or allow them on this machine:  download = true in [models.vega] of "
                "~/.config/wfpy/connectors.toml\n"
                "Or run without this check:      wfpy run flow.py --allow-missing-models "
                "(a firing that needs one fails as before)"
            ),
            True,
        ),
        "a host that died": (client.ModelHostDied("it died"), True),
        "a host past a bound": (client.ModelHostTimeout("past load_timeout_s"), True),
        "a host that could not start": (client.ModelHostStartError("no python"), True),
        "a host interrupted": (client.ModelHostInterrupted("interrupted"), True),
        "an http-media failure": (Failure("the server said 500"), True),
        "a generation's input with no file": (InputRefused("the file does not exist"), True),
        "a file a token names, gone": (FileGone("output 'Out' of k names ..."), True),
        "a node that breaks a rule": (NodeRuleBroken("N has ports and no action"), True),
        "a connection a rule forbids": (
            ConnectionRefused(
                *("b.Out cannot ...", WorkflowGraph("flow"), Connection("A", "Out")),
                SECOND_PRODUCER,
            ),
            True,
        ),
        "a construct that is gone": (ControlRefused(if_gone_message()), True),
        "a value that cannot be copied, on a port": (TokenNotCopied("A lock cannot go on"), True),
        "wfpy's own request to its host": (client.ModelHostError("bad-request", "?"), False),
        "a ValueError of a task": (ValueError("a task's own"), False),
        "a RuntimeError of wfpy": (RuntimeError("a bug"), False),
        "a KeyError": (KeyError("k"), False),
        "an AttributeError": (AttributeError("no such name"), False),
    }
    for code in ERROR_CODES:
        if code != "bad-request":
            rows[f"the host's {code}"] = (client.ModelHostError(code, code), True)
    return rows


_TOLD_ROWS = [
    "refused by run()",
    "a connectors file's setting",
    "a model no table defines, before the run",
    "a model no table defines, at a firing",
    "a model not here that the run may not download, before the run",
    "a host that died",
    "a host past a bound",
    "a host that could not start",
    "a host interrupted",
    "an http-media failure",
    "a generation's input with no file",
    "a file a token names, gone",
    "a node that breaks a rule",
    "a connection a rule forbids",
    "a construct that is gone",
    "a value that cannot be copied, on a port",
    "wfpy's own request to its host",
    "a ValueError of a task",
    "a RuntimeError of wfpy",
    "a KeyError",
    "an AttributeError",
    "the host's codes",
]


@pytest.mark.parametrize("row", _TOLD_ROWS)
def test_which_errors_are_wfpys_message_to_the_person(row: str) -> None:
    from wfpy._validation_runtime import told_to_the_person

    rows = _told()
    chosen = (
        {name: value for name, value in rows.items() if name.startswith("the host's ")}
        if row == "the host's codes"
        else {row: rows[row]}
    )
    assert chosen
    for name, (exc, told) in chosen.items():
        assert (told_to_the_person(exc) is not None) is told, name


_REFUSED_SETTING = """
from wfpy import File, Port, agent, connect, workflow


@agent(prompt="{in.Subject}", transport="local", model="ok")
class Paint:
    class Ports:
        Subject = Port[str](direction="in")
        Image = Port[File](direction="out", ext=".png")


@workflow(inputs={"Subject": str}, outputs={"Image": File})
def flow():
    paint = Paint()
    connect("Subject", paint.Subject)
    connect(paint.Image, "Image")
"""


def test_a_refused_setting_of_the_connectors_file_is_one_line(tmp_path: Path) -> None:
    project = tmp_path / "project"
    (project / ".wfpy").mkdir(parents=True)
    (project / ".wfpy" / "connectors.toml").write_text(
        '[models.ok]\nengine = "fake"\nresidency = "bogus"\n'
    )
    (project / "flow.py").write_text(_REFUSED_SETTING)
    done = subprocess.run(
        [sys.executable, "-c", "from wfpy.cli import main; main()", "run", "flow.py"]
        + ["-i", "Subject=a fox", "--out-dir", "out"],
        capture_output=True,
        text=True,
        cwd=project,
        env={**os.environ, "XDG_CONFIG_HOME": str(tmp_path / "config")},
        timeout=120,
    )
    assert done.returncode == 1, done.stderr
    assert "Traceback" not in done.stderr, done.stderr
    # Met by a firing: the agent, what is wrong, and then the file.
    assert done.stderr.splitlines()[-1] == (
        "Error: paint: [models.ok]: residency must be one of auto, firing, run, not 'bogus'. "
        f"The file is {project / '.wfpy' / 'connectors.toml'}"
    )


@pytest.mark.parametrize(
    ("tables", "said"),
    [
        (
            '[hosts.default]\nenv = { RES_OPTIONS = "ndots:9" }\n'
            '[models.ok]\nmodel = "org/m"\ntoken_env = "HF_TOKEN"\n',
            [
                "    The model 'ok' was not downloaded, to keep your token safe. This project "
                "changes the host 'default' (RES_OPTIONS), and your token is not sent through a "
                "host that a project changed. Only your own settings may say where your token "
                "(HF_TOKEN) goes.",
                "    Take RES_OPTIONS out of the table [hosts.default] of this project's settings, "
                "{file}.",
                "    If you want it for every project, add these two lines to {own}, with your "
                "own value (any path in full):",
                "      [hosts.default]",
                '      env = {{ RES_OPTIONS = "<your value>" }}',
                "  Then start the run again.",
            ],
        ),
        (
            '[models.ok]\nmodel = "org/m"\ntoken_env = "MINE"\n',
            [
                "    The model 'ok' was not downloaded, to keep your token safe. This project's "
                "settings ({file}) ask for your variable MINE, to send it to "
                "https://huggingface.co. Only your own settings may say where your token (MINE) "
                "goes.",
                "    If you trust this, add these two lines to {own}:",
                "      [models.ok]",
                '      token_env = "MINE"',
                "  Then start the run again.",
            ],
        ),
    ],
    ids=["a host the project changed", "a token the person did not pair"],
)
def test_where_a_secret_may_not_go_is_said_with_no_traceback(
    tmp_path: Path, tables: str, said: list[str]
) -> None:
    """``wfpy run`` ends with no host started (its ``python`` here is none),
    the value of the variable in no text; a token the person did not pair
    refuses the run before its folder is made."""
    project = tmp_path / "project"
    (project / ".wfpy").mkdir(parents=True)
    file, own = project / ".wfpy" / "connectors.toml", tmp_path / "config/wfpy/connectors.toml"
    file.write_text(tables)
    (project / "flow.py").write_text(_REFUSED_SETTING)
    done = subprocess.run(
        [sys.executable, "-c", "from wfpy.cli import main; main()", "run", "flow.py"]
        + ["-i", "Subject=a fox", "--out-dir", "out", "--allow-model-download"],
        capture_output=True,
        text=True,
        cwd=project,
        env={
            **os.environ,
            "XDG_CONFIG_HOME": str(tmp_path / "config"),
            "HF_HOME": str(tmp_path / "hf"),
            "WFPY_MODEL_PYTHON": str(tmp_path / "none"),
            "MINE": "a-made-up-secret",
        },
        timeout=120,
    )
    assert done.returncode == 1, done.stderr
    assert "Traceback" not in done.stderr and "a-made-up-secret" not in done.stdout + done.stderr
    lines = [line.format(file=file, own=own) for line in said]
    assert done.stderr.splitlines()[-len(lines) :] == lines, done.stderr
    assert not (project / "out").exists()


_FAILS = """
import os

from wfpy import Port, action, connect, task, workflow


@task
class Echo:
    class Ports:
        In = Port[str](direction="in")
        Out = Port[str](direction="out")

    @action(consumes={"In": 1}, produces={"Out": 1})
    def go(self, value):
        if os.environ.get("ECHO_FAILS"):
            raise RuntimeError("told to fail")
        return value


@workflow(inputs={"In": str}, outputs={"Out": str})
def flow():
    e = Echo()
    connect("In", e.In)
    connect(e.Out, "Out")
"""


#: A version no wfpy is: wfpy was never 0.0.0, and the local label names
#: no build (a source tree says `0+unknown`).
_NO_WFPY = "0.0.0+not.this.wfpy"


_COMPARES = """
from wfpy import Port, action, connect, guard, task, workflow


@task
class Send:
    value: object
    sent: bool = False

    class Ports:
        Out = Port[object](direction="out")

    @action(consumes={}, produces={"Out": 1})
    @guard(lambda self: not self.sent)
    def send(self):
        self.sent = True
        return self.value


@workflow(outputs={"Seen": object})
def flow():
    p = Send(value=5)
    connect(p.Out, "Seen")
    if p.Out == 5:
        pass
"""


def test_a_port_compared_is_one_line_with_the_file_s_line(tmp_path: Path) -> None:
    (tmp_path / "flow.py").write_text(_COMPARES)
    line = _COMPARES.splitlines().index("    if p.Out == 5:") + 1
    done = _wfpy(tmp_path, "run", "flow.py", "--out-dir", "out", "--run-id", "r")
    assert done.returncode == 1, done.stderr
    assert "Traceback" not in done.stderr, done.stderr
    assert done.stderr.splitlines()[-1] == (
        f"Error: p.Out is a port, not the value it sends. See line {line} of flow.py. "
        "It cannot be compared here. Let a node compare the value and send the result."
    )
    assert _folders(tmp_path / "out") == []


@pytest.mark.parametrize("by", ["another wfpy", "this wfpy"])
@pytest.mark.parametrize("at_step", [False, True], ids=["checkpoint", "at a step"])
def test_a_resume_of_another_wfpy_s_run_is_refused_in_one_line(
    tmp_path: Path, at_step: bool, by: str
) -> None:
    """The refusal of a run whose graph is not the plan's
    (`_checkpoint_runtime.graph_changed`) is wfpy's message to the person:
    one line, no traceback. A run made by another wfpy names both versions;
    one made by the running wfpy (the version the first run wrote, which is
    `wfpy.__version__` here, whatever this machine's distribution says)
    names none. No literal version: in CI the installed wfpy is the
    project's own version."""
    (tmp_path / "flow.py").write_text(_FAILS)
    env = {**os.environ, "ECHO_FAILS": "1"}
    first = subprocess.run(
        [sys.executable, "-c", "from wfpy.cli import main; main()", "run", "flow.py"]
        + ["-i", "In=x", "--out-dir", "out", "--run-id", "r"],
        capture_output=True,
        text=True,
        cwd=tmp_path,
        env=env,
        timeout=120,
    )
    assert first.returncode == 1, first.stderr
    run_dir = tmp_path / "out" / "r"
    running = json.loads((run_dir / "run.wf-checkpoint.json").read_text())["wfpyVersion"]
    assert running == wfpy.__version__ != _NO_WFPY
    written = _NO_WFPY if by == "another wfpy" else running
    if at_step:
        journal = run_dir / "run.wf-journal.jsonl"
        lines = journal.read_text().splitlines()
        record = json.loads(lines[0])
        assert record["header"]["wfpyVersion"] == running
        record["header"].update(wfpyVersion=written, graph="another")
        journal.write_text("\n".join([json.dumps(record), *lines[1:]]) + "\n")
        argv = ["--resume-from", str(run_dir), "--at-step", "0"]
    else:
        checkpoint = run_dir / "run.wf-checkpoint.json"
        doc = json.loads(checkpoint.read_text())
        doc.update(wfpyVersion=written, graph="another")
        checkpoint.write_text(json.dumps(doc))
        argv = ["--resume-from", str(run_dir)]
    done = _wfpy(tmp_path, "run", "flow.py", *argv, "--out-dir", "out")
    assert done.returncode == 1, done.stderr
    assert "Traceback" not in done.stderr, done.stderr
    lines = [line for line in done.stderr.splitlines() if line.strip()]
    assert [line for line in lines if not line.startswith("wfpy.")] == [lines[-1]], lines
    assert lines[-1].startswith(f"Error: {run_dir}"), lines[-1]
    if by == "another wfpy":
        assert f"The run was made by wfpy {_NO_WFPY}, and this is wfpy {running}, " in lines[-1]
    else:
        where = run_dir if at_step else run_dir / "run.wf-checkpoint.json"
        assert lines[-1] == (
            f"Error: {where}: the workflow's graph changed since the run (its actors, "
            "their kinds or its connections). An action's code can change before a resume; "
            "its wiring cannot."
        ), lines[-1]


_UNKNOWN_MODEL = """
from pathlib import Path

from wfpy import File, Port, action, agent, connect, task, workflow


@task
class Mark:
    class Ports:
        In = Port[str](direction="in")
        Out = Port[str](direction="out")

    @action(consumes={"In": 1}, produces={"Out": 1})
    def go(self, value):
        Path("fired").write_text(value)
        return value


@agent(prompt="{in.Subject}", transport="local", model="vega32")
class Paint:
    class Ports:
        Subject = Port[str](direction="in")
        Image = Port[File](direction="out", ext=".png")


@agent(prompt="{in.Subject}", transport="local", model="ok")
class Known:
    class Ports:
        Subject = Port[str](direction="in")
        Image = Port[File](direction="out", ext=".png")


@workflow(inputs={"Subject": str}, outputs={"Image": File})
def child():
    paint = Paint()
    connect("Subject", paint.Subject)
    connect(paint.Image, "Image")


@workflow(inputs={"Subject": str}, outputs={"Image": File, "Other": File})
def flow():
    mark, nested, known, never = Mark(), child(), Known(), Paint()
    connect("Subject", mark.In)
    connect(mark.Out, nested.Subject)
    connect(nested.Image, "Image")
    connect(mark.Out, known.Subject)
    connect(known.Image, "Other")
    assert never is not None
"""


def test_a_model_no_table_defines_is_refused_before_anything_is_made(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A run whose local agents name a model no table defines is refused by
    `run()` before anything is made: by an agent of a nested workflow and
    by one no token reaches, one line each; no firing (the task before them
    writes nothing), no run folder, no ``run-log.jsonl``. ``wfpy run``
    says it as every refusal of the person's files, ``Error: <it>`` with no
    traceback, and a library caller gets the same words in a
    ``connectors.Refusal``, a ``SettingRefused``."""
    from wfpy._validation_runtime import told_to_the_person
    from wfpy.cli import _load_module
    from wfpy.connectors import Refusal, SettingRefused

    project = tmp_path / "project"
    (project / ".wfpy").mkdir(parents=True)
    (project / ".wfpy" / "connectors.toml").write_text('[models.ok]\nengine = "fake"\n')
    (project / "flow.py").write_text(_UNKNOWN_MODEL)
    env = {**os.environ, "XDG_CONFIG_HOME": str(tmp_path / "config")}
    argv = [sys.executable, "-c", "from wfpy.cli import main; main()", "run", "flow.py"]
    argv += ["-i", "Subject=a fox", "--out-dir", "out"]
    done = subprocess.run(
        argv, capture_output=True, text=True, cwd=project, env=env, timeout=120
    )
    assert done.returncode == 1, done.stderr
    assert "Traceback" not in done.stderr, done.stderr
    lines = done.stderr.splitlines()
    whom = "Agents 'nested/paint' and 'never' use it."
    assert lines[0] == f"Error: there is no model called 'vega32'. {whom}", lines
    assert lines[1].startswith("  The models here are ok. To add this one, say which model it is")
    assert all(line.startswith("  ") for line in lines[1:]) and len(lines) == 6, lines
    assert not (project / "out").exists() and not (project / "fired").exists()
    verbose = subprocess.run(
        [*argv, "--verbose"], capture_output=True, text=True, cwd=project, env=env, timeout=120
    )
    assert verbose.returncode == 1 and "Traceback" in verbose.stderr, verbose.stderr
    assert not (project / "out").exists() and not (project / "fired").exists()

    # A library caller in the same folder, from which a file is named: the
    # same words, nothing made.
    monkeypatch.chdir(project)
    module = _load_module(str(project / "flow.py"))
    os.environ["XDG_CONFIG_HOME"] = env["XDG_CONFIG_HOME"]
    try:
        with pytest.raises(Refusal) as refused:
            run(
                module.flow,
                {"Subject": "a fox"},
                out_dir=str(project / "out"),
                source_path=str(project / "flow.py"),
            )
    finally:
        os.environ.pop("XDG_CONFIG_HOME")
    assert isinstance(refused.value, SettingRefused)
    assert told_to_the_person(refused.value) == str(refused.value)
    assert f"Error: {refused.value}" == "\n".join(lines)
    assert not (project / "out").exists()


def test_the_error_line_comes_after_what_the_run_printed(tmp_path: Path) -> None:
    """In one log of both streams (``2>&1`` into a file: stdout a block),
    ``Error: ...`` comes after what the run printed before it: here the
    agent's ``start`` line, printed before its firing failed with a refused
    setting (no ``finished`` line flushes it). Before, the error line was
    written ahead of it."""
    project = tmp_path / "project"
    (project / ".wfpy").mkdir(parents=True)
    (project / ".wfpy" / "connectors.toml").write_text(
        '[models.ok]\nengine = "fake"\nresidency = "bogus"\n'
    )
    (project / "flow.py").write_text(_REFUSED_SETTING)
    env = {**os.environ, "XDG_CONFIG_HOME": str(tmp_path / "config")}
    env.pop("PYTHONUNBUFFERED", None)
    log = tmp_path / "both.log"
    with log.open("w") as both:
        done = subprocess.run(
            [sys.executable, "-c", "from wfpy.cli import main; main()", "run", "flow.py"]
            + ["-i", "Subject=a fox", "--out-dir", "out"],
            stdout=both,
            stderr=subprocess.STDOUT,
            cwd=project,
            env=env,
            timeout=120,
        )
    text = log.read_text(errors="replace")
    assert done.returncode == 1, text
    places = [text.find("[wfpy][agent] paint (Paint) start: "), text.find("Error: ")]
    assert -1 not in places and places == sorted(places), text
