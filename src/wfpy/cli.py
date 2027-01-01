"""wfpy.cli — Command-line interface for running wfpy workflows.

Usage::

    wfpy run my_workflow.py                                # run default workflow
    wfpy run my_workflow.py --workflow DoublePipeline       # run named workflow
    wfpy run my_workflow.py --input Input=42                # provide inputs
    wfpy run my_workflow.py --out-dir ./wf-out              # output directory
    wfpy run my_workflow.py --verbose                       # detailed logging
    wfpy plan my_workflow.py --workflow DoublePipeline       # export plan JSON
"""

from __future__ import annotations

import _thread
import argparse
import ast
import contextlib
import functools
import importlib
import importlib.util
import json
import logging
import os
import shlex
import signal
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Any, Callable, Iterator, NoReturn, TypeAlias

from wfpy._agent_text import in_one_line
from wfpy._project_imports import from_source, import_from_source, put_on_the_path
from wfpy._source_bytes import lenient_text
from wfpy._stdio_runtime import (
    _POLL_S,
    LINE_WAIT_S,
    LineWriter,
    Reader,
    erase_status_line,
    flush_stderr,
    flush_stdout,
    keep_the_streams,
    last_writes,
    print_writable,
    say,
    within,
)
from wfpy._stop_runtime import RunStopped, the_process_is_the_run
from wfpy._viewer_files import ViewerFiles, is_there
from wfpy.workflow_identity import (
    detect_dynamic_workflow_identity_issues,
    format_dynamic_workflow_identity_error,
)

logger = logging.getLogger("wfpy")


def _is_file(path: Path) -> bool:
    """Whether *path* is a file, for a path wfpy may not be let to look at.

    Before Python 3.14 ``Path.is_file()`` raises ``PermissionError`` for a
    path under a directory the user cannot search. The loader looks into
    directories it has only found beside a workflow (the folders of a project
    root), and one of them closed to the user holds nothing it could import:
    that is no file, not an error.
    """

    try:
        return path.is_file()
    except OSError:
        return False


def _discover_project_root(start_dir: Path) -> Path | None:
    """The nearest ancestor that is a Python project's root, which
    ``wfpy run`` puts on the import path: a folder with a ``pyproject.toml``
    or a ``.git``. The project's root for its connectors, templates and
    instances is ``connectors.workspace_root``, which a ``.wfpy`` folder
    marks too; `_module_search_paths` adds that one beside this one."""

    current = start_dir.resolve()
    while True:
        if (current / "pyproject.toml").is_file() or (current / ".git").exists():
            return current
        if current.parent == current:
            return None
        current = current.parent


def _module_search_paths(path: Path) -> list[Path]:
    """Compute import search paths for a workflow module file."""

    paths: list[Path] = []

    module_dir = path.parent.resolve()
    paths.append(module_dir)

    package_dir = module_dir
    while (package_dir / "__init__.py").is_file():
        parent = package_dir.parent
        if parent not in paths:
            paths.append(parent)
        package_dir = parent

    from wfpy.connectors import workspace_root

    # The Python project's root (a `.wfpy` below it does not replace it), and
    # the folder that holds the project's `.wfpy`.
    for project_root in (_discover_project_root(module_dir), workspace_root(module_dir)):
        if project_root is not None and project_root not in paths:
            paths.append(project_root)

    # Workflows often import a sibling `src` package from an ancestor project
    # root. Include those roots so workflow files nested in sub-directories can
    # still resolve them.
    current = module_dir
    while True:
        if _is_file(current / "src" / "__init__.py") and current not in paths:
            paths.append(current)
        if current.parent == current:
            break
        current = current.parent

    return paths


def _path_is_within_root(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def _search_path_packages(search_paths: list[Path]) -> dict[str, list[Path]]:
    packages: dict[str, list[Path]] = {}
    for search_path in search_paths:
        try:
            entries = list(search_path.iterdir())
        except OSError:
            continue
        for entry in entries:
            # A folder the user cannot search is read as no package: looking
            # into it raised PermissionError before Python 3.14, and no
            # workflow under this search path could be loaded.
            if not _is_file(entry / "__init__.py"):
                continue
            roots = packages.setdefault(entry.name, [])
            if search_path not in roots:
                roots.append(search_path)
    return packages


def _module_origin_path(module: Any) -> Path | None:
    module_file = getattr(module, "__file__", None)
    if isinstance(module_file, str) and module_file:
        return Path(module_file).resolve()

    spec = getattr(module, "__spec__", None)
    origin = getattr(spec, "origin", None)
    if isinstance(origin, str) and origin and origin not in {"built-in", "frozen"}:
        return Path(origin).resolve()

    module_path = getattr(module, "__path__", None)
    if module_path is not None:
        for entry in module_path:
            if isinstance(entry, str) and entry:
                return Path(entry).resolve()
    return None


def _evict_conflicting_search_path_packages(search_paths: list[Path]) -> None:
    package_roots = _search_path_packages(search_paths)
    if not package_roots:
        return

    for top_level, roots in package_roots.items():
        loaded = sys.modules.get(top_level)
        if loaded is None:
            continue
        origin = _module_origin_path(loaded)
        if origin is not None and any(_path_is_within_root(origin, root) for root in roots):
            continue
        for module_name in list(sys.modules):
            if module_name == top_level or module_name.startswith(f"{top_level}."):
                sys.modules.pop(module_name, None)


def _resolve_module_name_and_package(path: Path) -> tuple[str, str | None]:
    """Resolve module import identity for a file path.

    Returns (module_name, package_name). package_name is None when the file
    does not live inside a regular package (no __init__.py chain).
    """

    package_parts: list[str] = []
    package_dir = path.parent.resolve()
    while (package_dir / "__init__.py").is_file():
        package_parts.insert(0, package_dir.name)
        package_dir = package_dir.parent

    if not package_parts:
        return "__wfpy_user_module__", None

    package_name = ".".join(package_parts)
    if path.name == "__init__.py":
        return package_name, package_name

    return f"{package_name}.{path.stem}", package_name


class SourceNotImported(Exception):
    """A workflow file Python's import refused, and wfpy's reading of
    source (`_source_bytes`) could not read either: its coding line, its
    byte order mark or its bytes. The message is Python's error."""


def _load_module(filepath: str) -> Any:
    """Dynamically load a Python module from a file path.

    Whether the file imports is Python's to say: its source is read here
    for the check of dynamic workflow names only, and a file wfpy's reading
    of source cannot read is checked from its bytes read as UTF-8
    (`_source_bytes.lenient_text`) and imported all the same. When Python
    refuses it too, `SourceNotImported` carries Python's error.

    The file, and whatever is imported from the folders put on ``sys.path``
    for it, is read from its source, never from a compiled copy
    (`_project_imports`)."""
    path = Path(filepath).resolve()
    if not path.exists():
        print(f"Error: file not found: {filepath}", file=sys.stderr)
        sys.exit(1)

    source_text, unreadable = lenient_text(path)
    issues = detect_dynamic_workflow_identity_issues(source_text)
    if issues:
        print(
            f"Error: {format_dynamic_workflow_identity_error(str(path), issues)}",
            file=sys.stderr,
        )
        sys.exit(1)

    search_paths = _module_search_paths(path)
    _evict_conflicting_search_path_packages(search_paths)
    import_from_source(search_paths)
    importlib.invalidate_caches()

    put_on_the_path(search_paths)

    module_name, package_name = _resolve_module_name_and_package(path)
    spec = from_source(importlib.util.spec_from_file_location(module_name, str(path)))
    if spec is None or spec.loader is None:
        print(f"Error: cannot load module from: {filepath}", file=sys.stderr)
        sys.exit(1)

    module = importlib.util.module_from_spec(spec)
    if package_name:
        module.__package__ = package_name

    sys.modules.pop(module_name, None)
    if module_name != "__wfpy_user_module__":
        sys.modules.pop("__wfpy_user_module__", None)

    sys.modules[module_name] = module
    # Keep backwards compatibility with any internal references to the legacy alias.
    sys.modules["__wfpy_user_module__"] = module
    try:
        spec.loader.exec_module(module)
    except SyntaxError as exc:
        if unreadable is None:
            raise
        raise SourceNotImported(f"cannot import {filepath}: {exc}") from exc
    return module


def _find_workflows(module: Any) -> dict[str, Any]:
    """Find all @workflow-decorated objects in a module."""
    from wfpy.core import WorkflowDef

    workflows: dict[str, Any] = {}
    for name in dir(module):
        obj = getattr(module, name)
        # A definition, by what it holds: an object whose `__getattr__`
        # answers every name (a `MagicMock`) is none.
        if isinstance(getattr(obj, "_wfpy_workflow", None), WorkflowDef):
            workflows[name] = obj
    return workflows


def _module_tree(module: Any) -> ast.Module | None:
    """The module's file, parsed; None when its source cannot be read. Read
    for the names it imports and its workflows' calls; a file wfpy's reading
    of source cannot read, which Python imported, is read as UTF-8
    (`_source_bytes.lenient_text`)."""
    path = getattr(module, "__file__", None)
    if not path:
        return None
    try:
        return ast.parse(lenient_text(path)[0])
    except (OSError, SyntaxError, ValueError):
        return None


def _imported_names(tree: ast.Module | None) -> set[str] | None:
    """The names the module's file `tree` binds by importing them, or None when
    its source could not be read or imports with ``*`` (which binds names
    unseen)."""
    if tree is None:
        return None
    names: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name == "*":
                    return None
                names.add(alias.asname or alias.name)
    return names


def _default_workflow(module: Any, workflows: dict[str, Any]) -> Any | None:
    """The workflow to take when none is named: the only one in the module,
    or the only one the file has of its own, or of several of its own the only
    one no other calls. A workflow it imports to use as a node (``from
    pipeline import pipeline``) is a module attribute as well, and must not
    make its own workflow ambiguous; one it builds with a factory from
    elsewhere (``pipeline = make_pipeline(3)``) is its own. Nor must a helper
    the file writes and calls in its entry workflow. A file with several
    entries is ambiguous: the run asks for ``--workflow``, where the drawing
    (`_workflow_to_draw`, `_static_plan._default_workflow`) shows the first
    entry by name."""
    distinct = {id(wf): wf for wf in workflows.values()}
    if len(distinct) == 1:
        return next(iter(distinct.values()))
    tree = _module_tree(module)
    own_named = _own_workflows(module, workflows, tree)
    own = {id(wf): wf for wf in own_named.values()}
    if len(own) == 1:
        return next(iter(own.values()))
    entries = _entries(own_named, tree)
    if len({id(wf) for wf in entries.values()}) == 1:
        return next(iter(entries.values()))
    return None


def _own_workflows(module: Any, workflows: dict[str, Any], tree: ast.Module | None) -> dict[str, Any]:
    """The workflows of `workflows` the module's file has of its own, by the
    names it gives them: not one it imports (`from pipeline import pipeline`),
    but one it builds with a factory from elsewhere."""
    imported = _imported_names(tree)
    if imported is not None:
        return {name: wf for name, wf in workflows.items() if name not in imported}
    module_name = getattr(module, "__name__", None)
    return {name: wf for name, wf in workflows.items() if getattr(wf, "__module__", None) == module_name}


def _entries(own_named: dict[str, Any], tree: ast.Module | None) -> dict[str, Any]:
    """Of the file's own workflows, by name, the ones none of the others calls
    (`_static_plan.entry_workflows`); empty when the source cannot be read."""
    if tree is None or len(own_named) < 2:
        return {}
    from wfpy._static_plan import entry_workflows

    # A workflow under two names is called when either name is.
    called = {id(own_named[name]) for name in set(own_named) - set(entry_workflows(tree, list(own_named)))}
    return {name: wf for name, wf in own_named.items() if id(wf) not in called}


def _workflow_to_draw(module: Any, workflows: dict[str, Any]) -> Any:
    """The workflow `wfpy plan` draws when none is named: the one a run takes
    (`_default_workflow`); of a file with several entries, which a run refuses
    to choose between, the first entry by name, as the drawing read from the
    source shows it (`_static_plan._default_workflow`), never a helper they
    call; else the module's first."""
    target = _default_workflow(module, workflows)
    if target is not None:
        return target
    tree = _module_tree(module)
    entries = _entries(_own_workflows(module, workflows, tree), tree)
    if entries:
        return entries[sorted(entries)[0]]
    return next(iter(workflows.values()))


def _parse_input_value(raw: str) -> Any:
    """Parse a CLI --input value of an input of no declared type
    (`_validation_runtime.read_undeclared`)."""
    from wfpy._validation_runtime import read_undeclared

    return read_undeclared(raw)


def _input_from_text(name: str, raw: str, wf_def: Any) -> Any:
    """The value of ``-i name=raw``, read by the type the workflow declares
    for the input (`_validation_runtime.read_input_text`, which says how each
    type is read). An input of no declared type is read as before
    (``_parse_input_value``). Raises ``ValueError`` naming the input and its
    type."""
    from wfpy._validation_runtime import read_input_text

    declared = (getattr(wf_def, "input_names", None) or {}).get(name)
    if declared is None:
        return _parse_input_value(raw)
    return read_input_text(
        name, raw, declared, getattr(wf_def, "name", "") or "", command_line=True
    )


def _command_line_fault(args: argparse.Namespace) -> str | None:
    """What a `wfpy run` command line asks that no run can do, in its own
    terms; None when there is nothing to refuse. What only the workflow can
    tell (an input's name, a run to resume) is `run()`'s to refuse."""
    resume_from = getattr(args, "resume_from", None)
    if getattr(args, "at_step", None) is not None and not resume_from:
        return "--at-step needs --resume-from: the run whose step it is"
    if resume_from and args.input:
        return (
            "--resume-from takes no --input: the run's inputs are already in its "
            "checkpoint, consumed or still queued"
        )
    for option in ("resume_chat_from", "resume_context_from"):
        path = getattr(args, option, None)
        if path and not Path(path).is_file():
            return f"--{option.replace('_', '-')}: no file {path}"
    return None


def cmd_run(args: argparse.Namespace) -> None:
    """Execute the 'run' sub-command."""
    from wfpy.runner import run

    # The process is the run: a reader of its output that goes (an IDE's
    # window closed, a `| head`) changes nothing of it, to the flush at exit.
    keep_the_streams()
    try:
        module = _load_module(args.file)
    except SourceNotImported as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
    except KeyboardInterrupt as exc:
        _interrupted(args, exc, f"wfpy: interrupted while importing {args.file}; nothing ran")
    except Exception as exc:
        _end_if_told(exc, getattr(args, "verbose", False))
        raise
    workflows = _find_workflows(module)

    if not workflows:
        print(f"Error: no @workflow found in {args.file}", file=sys.stderr)
        sys.exit(1)

    # Pick the workflow
    if args.workflow:
        target = workflows.get(args.workflow)
        if target is None:
            available = ", ".join(workflows.keys())
            print(
                f"Error: workflow {args.workflow!r} not found. Available: {available}",
                file=sys.stderr,
            )
            sys.exit(1)
    else:
        target = _default_workflow(module, workflows)
        if target is None:
            available = ", ".join(workflows.keys())
            print(
                f"Multiple workflows found: {available}. Use --workflow to select one.",
                file=sys.stderr,
            )
            sys.exit(1)

    # What the command line asks that no run can do, refused before anything
    # is made (`_command_line_fault`).
    fault = _command_line_fault(args)
    if fault is not None:
        print(f"Error: {fault}", file=sys.stderr)
        sys.exit(1)

    # Parse inputs
    inputs: dict[str, Any] = {}
    for inp in args.input or []:
        if "=" not in inp:
            print(f"Error: --input must be key=value, got: {inp!r}", file=sys.stderr)
            sys.exit(1)
        key, _, val = inp.partition("=")
        try:
            inputs[key] = _input_from_text(key, val, getattr(target, "_wfpy_workflow", None))
        except ValueError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            sys.exit(1)
    # Run
    if args.verbose:
        logging.basicConfig(level=logging.DEBUG, format="%(name)s: %(message)s")
    else:
        logging.basicConfig(level=logging.INFO, format="%(name)s: %(message)s")

    if getattr(args, "agent_tools", False) and getattr(args, "agent_tool_auth", None) is None:
        args.agent_tool_auth = "allow-all"

    # Auto-discover agent-tools.json from source directory when --agent-tools is used
    agent_tool_registry = getattr(args, "agent_tool_registry", None)
    if not agent_tool_registry and getattr(args, "agent_tools", False):
        candidate = Path(args.file).resolve().parent / "agent-tools.json"
        if candidate.is_file():
            agent_tool_registry = str(candidate)

    try:
        # The process is this run: a stop at once ends what it started.
        with the_process_is_the_run() as process:
            outputs = _run_from_cli(run, target, inputs, agent_tool_registry, args)
    except RunStopped as exc:
        _a_further_ctrl_c_ends_the_process()
        _interrupted(args, exc, _stopped_line(exc, args), process.viewer_files)
    except KeyboardInterrupt as exc:
        _interrupted(args, exc, "wfpy: interrupted before the run started; nothing ran")
    except Exception as exc:
        _end_if_told(exc, args.verbose)
        raise
    _print_outputs(outputs, process.viewer_files)
    _say_what_waits(process.still_waiting, traced=getattr(args, "queue_trace", True))


#: How many of the constructs that wait are said, each in a line.
_WAITING_SAID = 5


def _say_what_waits(lines: list[str], traced: bool = True) -> None:
    """Say on stderr, below the outputs that lack what did not come, each `if_`
    that a finished run left waiting (`_constructs.still_waiting`)."""
    for line in lines[:_WAITING_SAID]:
        say(line, file=sys.stderr)
    more = len(lines) - _WAITING_SAID
    if more > 0:
        names = f"names {'it' if more == 1 else 'them'} under leftovers."
        where = f" The run's run.wf-queues.json {names}"
        say(
            f"{more} more if_ still wait{'s' if more == 1 else ''}.{where if traced else ''}",
            file=sys.stderr,
        )


def _end_if_told(exc: Exception, verbose: bool) -> None:
    """End the command by ``Error: <message>`` and exit 1 where *exc* is
    wfpy's message to the person (a refusal of the command, a setting, a
    model's answer, a node that breaks a rule), with no traceback but under
    ``--verbose``. Any other error (a fault of a task, of wfpy) is the
    caller's to raise, and keeps its traceback."""
    from wfpy._model_host_client import ModelHostError
    from wfpy._validation_runtime import told_to_the_person

    said = told_to_the_person(exc)
    if said is None:
        return
    # What the run printed on stdout, a line not ended included, comes
    # before the error, in a log of both.
    flush_stdout()
    if verbose:
        traceback.print_exception(type(exc), exc, exc.__traceback__, file=sys.stderr)
        # A mistake for whoever writes the engine, not for the person.
        its_code = exc.code_said() if isinstance(exc, ModelHostError) else ""
        said += f" {its_code}" if its_code else ""
    print(f"Error: {said}", file=sys.stderr, flush=True)
    sys.exit(1)


def _print_outputs(outputs: dict[str, Any], viewer_files: ViewerFiles | None) -> None:
    """What a finished run gave: the files its viewers were given, then its
    outputs, each under a heading of its own, and no heading over nothing.
    The outputs come last: a program reads what follows their heading."""
    shown = viewer_files.said() if viewer_files is not None else []
    if viewer_files is not None and shown:
        since = " since the run was resumed" if viewer_files.since_the_resume else ""
        print(f"\n=== Files shown by viewers{since} ===")
        for viewer, file in shown:
            print_writable(f"  {viewer}: {in_one_line(file)}")
    if outputs:
        print("\n=== Workflow outputs ===")
    for port_name, values in outputs.items():
        if values is None:
            print_writable(f"  {port_name}: (no output)")
        elif isinstance(values, list) and len(values) == 1:
            print_writable(f"  {port_name}: {_output_said(values[0])}")
        else:
            print_writable(f"  {port_name}: {values}")


def _output_said(value: Any) -> str:
    """One value of an output: the path of a file as a name is said, any
    other text as it is."""
    text = str(value)
    return in_one_line(text) if is_there(text) else text


#: How long the last writes of a command have after a first stop, all
#: together, and how long each holds back the next.
_LAST_WRITES_S = 5.0
_LAST_WRITE_S = 1.0
#: The same after a stop at once, cut at the stop's end (`RunStopped.ends_by`).
_LAST_WRITES_AT_ONCE_S = 1.0
_LAST_WRITE_AT_ONCE_S = 0.4


def _interrupted(
    args: argparse.Namespace,
    exc: BaseException,
    line: str,
    viewer_files: ViewerFiles | None = None,
) -> NoReturn:
    """End `wfpy run` after a Ctrl-C as Python ends after an interrupt: by
    SIGINT, so that a shell or a `make` that runs it stops too (a shell
    goes on after a child that exited by itself, 130 or not). What a run
    that had finished gave (`_print_outputs`), its traceback with --verbose,
    then one line.

    After a first stop, through Python's own ending (`atexit` run): the
    interrupt is raised again, out of `main()`, with no traceback, and the
    interpreter ends by SIGINT once it has finalized. A run stopped at once
    does not wait for its firings' threads: the signal is sent at once.

    Neither waits for good for a reader that has stopped reading, on which
    another thread may be blocked with the stream's lock, a wait in which
    Python handles no signal: this thread makes no write of its own
    (`last_writes`), they are waited for `_LAST_WRITES_S` at most after a
    first stop, and until the stop's end after a stop at once, and another
    Ctrl-C ends the process meanwhile. Python's own ending flushes the
    streams, so it is left out where a write was not made: the signal is
    sent then. Where there is no such ending (Windows), the exit status is
    130."""
    _a_further_ctrl_c_ends_the_process()
    at_once = isinstance(exc, RunStopped) and exc.at_once
    outputs = exc.outputs if isinstance(exc, RunStopped) and exc.finished else None

    def _print_them() -> None:
        if outputs is not None:
            _print_outputs(outputs, viewer_files)
        # What stdout holds comes before the stop's line, in a log of both.
        flush_stdout()

    def _say_it() -> None:
        if getattr(args, "verbose", False):
            traceback.print_exception(type(exc), exc, exc.__traceback__, file=sys.stderr)
        print(line, file=sys.stderr, flush=True)

    now = time.monotonic()
    if at_once and os.name == "posix":
        by = now + _LAST_WRITES_AT_ONCE_S
        if isinstance(exc, RunStopped) and exc.ends_by is not None:
            by = min(by, exc.ends_by)
        last_writes(
            _print_them, _say_it, logging.shutdown, each_s=_LAST_WRITE_AT_ONCE_S, by=by
        )
        _end_by_sigint()
    if last_writes(_print_them, _say_it, each_s=_LAST_WRITE_S, by=now + _LAST_WRITES_S):
        _end_as_python_does()
    within(LINE_WAIT_S, logging.shutdown)
    _end_by_sigint()


def _a_further_ctrl_c_ends_the_process() -> None:
    """From a run's stop on: at once, by the same signal, with no traceback
    of the command's own end."""
    if os.name == "posix":
        signal.signal(signal.SIGINT, _end_at_once)


def _end_as_python_does() -> NoReturn:
    """End the command after a Ctrl-C, its line printed, as Python ends
    after an interrupt: the interrupt raised again, out of `main()`, with no
    traceback, so that the interpreter finalizes (the outputs flushed,
    `atexit` run) and ends by SIGINT; another Ctrl-C while it finalizes ends
    it at once. Where there is no such ending (Windows), the exit status is
    130."""
    if os.name != "posix":  # pragma: no cover - Windows is not tested
        sys.exit(130)
    _a_further_ctrl_c_ends_the_process()
    hook = sys.excepthook

    def _quiet(kind: type[BaseException], value: BaseException, tb: Any) -> None:
        if not issubclass(kind, KeyboardInterrupt):
            hook(kind, value, tb)

    sys.excepthook = _quiet
    raise KeyboardInterrupt from None


def _models_interrupted(
    *writes: Callable[[], object], first: Callable[[], bool] | None = None
) -> NoReturn:
    """End a `wfpy models` or `wfpy engines` command after a Ctrl-C as `wfpy
    run` ends after a first stop (`_interrupted`): *writes*, its last, made on
    threads this one waits for `_LAST_WRITES_S` at most, then the process
    ended by SIGINT, by Python's own ending, which flushes both streams, only
    where all were made and both could be flushed: a line given up before can
    hold one. Its model hosts are closed first, here: `atexit`, which closes
    them, is not reached otherwise, and a further Ctrl-C ends the process at
    once only when none is left, which a kill of wfpy could leave stopped
    (`_Interrupts`). *first* is what a command waits for before those writes,
    with a bound of its own and what a further Ctrl-C does meanwhile
    (`_Pull._hand_over_the_end`); where it was not made, nothing else is
    waited for."""
    from wfpy._model_host_client import REGISTRY

    REGISTRY.close_all()
    given = first is None or first()
    _a_further_ctrl_c_ends_the_process()
    if given:
        by = time.monotonic() + _LAST_WRITES_S
        if last_writes(*writes, flush_stdout, flush_stderr, each_s=_LAST_WRITE_S, by=by):
            _end_as_python_does()
    within(LINE_WAIT_S, logging.shutdown)
    _end_by_sigint()


#: How long the reader of a stopped pull's lines takes nothing before the
#: person is told that it does not (`_Pull._hand_over_the_end`). It has the
#: rest of `_LAST_WRITES_S` from then on.
_UNREAD_S = 2.0

#: Past the longest a kill of a host's process group takes to be sent and to
#: remove what its downloads were writing (`_model_host_client._end_group`).
_KILL_S = 5.0


class _Interrupts:
    """The Ctrl-C of a `wfpy models` or `wfpy engines` command, from here to
    the end of the process (`until`).

    The first one raises `KeyboardInterrupt`, as Python's own handler does,
    but only while the command does its work: one that comes before is raised
    as the work begins, and one that comes after it, with everything said,
    ends the process by SIGINT with nothing more to say. Raised there it
    would find nobody that expects it, and end in Python's traceback.

    No other one raises, in the middle of what stops the command (the
    cancel, the close of its model hosts, its last lines). The next one kills
    the hosts, on a thread, which ends every wait for them: with their
    process groups, what their downloads were writing removed
    (`ModelHost.kill`). One more ends the process at once, once they are gone
    (one that comes before that is kept for it), or where they are not after
    `_KILL_S`.

    Where SIGINT is not Python's own (ignored, by a script that runs the
    command in the background; a program's handler), it is left as it is."""

    def __init__(self, *, of_the_program: bool = False) -> None:
        #: The process ends with the command: no caller has its handler back.
        self._of_the_program = of_the_program and os.name == "posix"
        self._raises = False
        self._came = False
        self._killing: list[float] = []
        self._killed: list[bool] = []
        self._again: list[bool] = []
        if (
            threading.current_thread() is threading.main_thread()
            and signal.getsignal(signal.SIGINT) is signal.default_int_handler
        ):
            signal.signal(signal.SIGINT, self._first)

    @classmethod
    def of_main(cls) -> _Interrupts | None:
        """For `main`, before it reads its arguments, which takes a moment:
        the command's, where it has one and `main` is all the program does
        (the ``wfpy`` script, ``python -m``)."""
        caller = sys._getframe(2)
        if caller.f_code.co_name != "<module>" or caller.f_globals.get("__name__") != "__main__":
            return None
        return cls(of_the_program=True) if sys.argv[1:2] in (["models"], ["engines"]) else None

    def until(
        self,
        command: Callable[[], None],
        stopped: Callable[[KeyboardInterrupt], NoReturn],
    ) -> None:
        """*command*, and *stopped* with the first Ctrl-C that comes before
        it has ended, which ends the process."""
        status: SystemExit | None = None
        try:
            try:
                self._raises = True
                if self._came:
                    self._stop()
                try:
                    command()
                except SystemExit as exc:
                    status = exc
                self._raises = False
            except KeyboardInterrupt as exc:
                stopped(exc)
        finally:
            self._raises = False
            self._give_back()
        if self._came:
            _models_interrupted()
        if status is not None:
            raise status

    def _first(self, signum: int, frame: object) -> None:
        self._came = True
        if self._raises:
            self._stop()

    def _stop(self) -> NoReturn:
        signal.signal(signal.SIGINT, self._further)
        raise KeyboardInterrupt

    def _further(self, signum: int, frame: object) -> None:
        if not self._killing:
            self._killing.append(time.monotonic())
            try:
                _thread.start_new_thread(self._kill_the_hosts, ())
            except RuntimeError:  # "can't start new thread"
                self._killed.append(True)
            return
        # Before the look: the kill looks at it after it has ended.
        self._again.append(True)
        if os.name == "posix" and (
            self._killed or time.monotonic() - self._killing[0] > _KILL_S
        ):
            _end_at_once(signum, frame)

    @staticmethod
    def _hosts() -> list[Any]:
        client = sys.modules.get("wfpy._model_host_client")
        registry = getattr(client, "REGISTRY", None)
        return list(registry.hosts()) if registry is not None else []

    def _kill_the_hosts(self) -> None:
        try:
            for host in self._hosts():
                host.kill()
        finally:
            self._killed.append(True)
            if self._again:
                signal.raise_signal(signal.SIGINT)

    def _give_back(self) -> None:
        """The command is done with SIGINT. Python's own handler would raise
        in the last instants of the process, in the interpreter's end too."""
        if signal.getsignal(signal.SIGINT) not in (self._first, self._further):
            return
        if not self._of_the_program:
            signal.signal(signal.SIGINT, signal.default_int_handler)
        elif self._hosts():  # `atexit` closes them
            signal.signal(signal.SIGINT, self._further)
        else:
            signal.signal(signal.SIGINT, _end_at_once)


def _on_err(line: str) -> None:
    """*line* on stderr, where there is one: `print` takes stdout for none."""
    if sys.stderr is not None:
        print(line, file=sys.stderr, flush=True)


def _interrupts(args: argparse.Namespace) -> _Interrupts:
    """The command's, taken by `main` already or now."""
    return getattr(args, "interrupts", None) or _Interrupts()


def _end_by_sigint() -> NoReturn:
    """End the process by SIGINT now, its streams flushed by the caller: the
    default action of the signal put back."""
    if os.name != "posix":  # pragma: no cover - Windows is not tested
        os._exit(130)
    signal.signal(signal.SIGINT, signal.SIG_DFL)
    os.kill(os.getpid(), signal.SIGINT)
    # The signal ends the process as it arrives; should it not (blocked by
    # a thread's mask), the status a shell would have shown.
    time.sleep(1.0)
    os._exit(130)


def _end_at_once(signum: int, frame: object) -> None:
    signal.signal(signal.SIGINT, signal.SIG_DFL)
    os.kill(os.getpid(), signal.SIGINT)
    time.sleep(1.0)
    os._exit(130)


#: What a resume does not take of the stopped run's command: what names its
#: start (its inputs, which its checkpoint or journal holds, and its id), and
#: what the line gives itself (its workflow, its output root).
_NOT_RESUMED = frozenset({"input", "run_id", "resume_from", "at_step", "out_dir", "workflow"})
#: The options of `wfpy run` whose value is a path: the resume line gives
#: each made absolute, so that it runs from any folder.
_PATH_OPTIONS = frozenset(
    {
        "work_dir",
        "agent_tool_registry",
        "agent_tool_policy",
        "resume_chat_from",
        "elicit_socket",
        "skill_hook_policy",
        "resume_context_from",
    }
)


def _option_word(flag: str, value: object) -> str:
    """One option and its value as one word, ``--flag=value``: a value that
    begins with ``-`` (``--agent-cli-claude-args=--verbose``) is read again
    as the option's, never as an option of its own."""
    return f"{flag}={value}"


def _resume_options(args: argparse.Namespace) -> list[str]:
    """The options of the stopped run's command that its resume keeps, as
    `wfpy run` read them: every one given another value than its default,
    but those of `_NOT_RESUMED`. Read from the parser of `wfpy run`
    (`main()` puts it on the arguments); none without it."""
    parser = getattr(args, "_run_parser", None)
    if parser is None:
        return []
    words: list[str] = []
    for action in parser._actions:
        if not action.option_strings or action.dest in _NOT_RESUMED:
            continue
        value = getattr(args, action.dest, action.default)
        if value is None or value == action.default:
            continue
        longs = [s for s in action.option_strings if s.startswith("--")]
        flag = (longs or action.option_strings)[0]
        if isinstance(action, argparse.BooleanOptionalAction):
            words.append(flag if value else "--no-" + flag[2:])
        elif action.nargs == 0:
            words.append(flag)
        elif isinstance(value, list):
            words += [_option_word(flag, item) for item in value]
        elif action.dest in _PATH_OPTIONS:
            words.append(_option_word(flag, os.path.abspath(os.path.expanduser(str(value)))))
        else:
            words.append(_option_word(flag, value))
    return words


def _stopped_line(exc: RunStopped, args: argparse.Namespace) -> str:
    """The line of a run a Ctrl-C stopped: how to carry it on, a command a
    shell runs as it is printed (its paths quoted and absolute, its workflow
    named, each option and its value one word) from any folder, that
    resumes the same run: its folder beside the stopped one's
    (``--out-dir``), the stopped run's other options kept
    (`_resume_options`)."""
    run_dir = exc.run_dir
    if exc.finished:
        return f"wfpy: run {run_dir.name} had finished when it was interrupted: {run_dir}"
    command = ["wfpy", "run", os.path.abspath(args.file)]
    if getattr(args, "workflow", None):
        command.append(_option_word("--workflow", args.workflow))
    command += [_option_word("--out-dir", run_dir.parent.resolve()), *_resume_options(args)]
    from wfpy import _journal_runtime

    # How it is resumed, as its record's `resumeBy` says it: one fact, read
    # by the run where it wrote the record, so that the line and the record
    # agree, and a reader of the files alone can do as the line says
    # (`_journal_runtime.resume_by`).
    resume_by = exc.resume_by or _journal_runtime.resume_by(run_dir, exc.resumed_from_checkpoint)
    if resume_by == "checkpoint":
        command.append(_option_word("--resume-from", run_dir.resolve()))
        return f"wfpy: run {run_dir.name} stopped; resume it: {shlex.join(command)}"
    stopped = (
        f"wfpy: run {run_dir.name} stopped at once, without a checkpoint"
        if exc.at_once
        else f"wfpy: run {run_dir.name} stopped, without a checkpoint a resume takes"
    )
    if resume_by == "journal":
        # Continued from its journal, every firing that ended kept as done
        # (`runner._continue_from_journal`); `--at-step` runs it again
        # from a step instead, which the record's `resumableAtStep` names.
        command.append(_option_word("--resume-from", run_dir.resolve()))
        return (
            f"{stopped}; resume it from its journal, every firing that ended kept: "
            f"{shlex.join(command)}"
        )
    if resume_by == "resumedFromCheckpoint" and exc.resumed_from_checkpoint:
        # A run resumed from a checkpoint whose journal is not there to
        # read (no queue trace): the checkpoint it started from (the
        # record's `resumedFromCheckpoint`) is still there.
        command.append(_option_word("--resume-from", exc.resumed_from_checkpoint))
        return (
            f"{stopped}; it was resumed from a checkpoint and kept no journal; "
            f"resume from that checkpoint again: {shlex.join(command)}"
        )
    # Not continued (`resumeBy` `none`): why, and a run again at a step
    # where its journal holds its inputs (the record's `resumableAtStep`).
    why = _not_continued_why(run_dir)
    if _journal_runtime.has_inputs(run_dir):
        step = _step_said(run_dir)
        if step is None:
            step = _journal_runtime.resumable_step(run_dir)
        command.append(_option_word("--resume-from", run_dir.resolve()))
        command.append(_option_word("--at-step", step))
        return (
            f"{stopped}, and it cannot be continued ({why}); run it again from step "
            f"{step}, every firing after it run again: {shlex.join(command)}"
        )
    return f"{stopped}, and it cannot be continued ({why}): {run_dir}"


def _step_said(run_dir: Path) -> int | None:
    """The step a run's record says it is run again at (`resumableAtStep`),
    which may be before the last one: a value sent to a `loop` that is no list
    stops every step after it was sent. None where the record says none."""
    import json as _json

    try:
        record = _json.loads((run_dir / "run.wf-run.json").read_text("utf-8"))
        step = record["error"]["resumableAtStep"]
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return step if isinstance(step, int) else None


def _not_continued_why(run_dir: Path) -> str:
    """Why a run's record says ``resumeBy`` ``none``: its checkpoint's
    reasons, or that it kept no journal to continue it from."""
    import json as _json

    try:
        checkpoint = _json.loads((run_dir / "run.wf-checkpoint.json").read_text("utf-8"))
    except (OSError, ValueError):
        return "it kept no journal that a continuation reads"
    reasons = checkpoint.get("notResumable") if isinstance(checkpoint, dict) else None
    if isinstance(reasons, list) and reasons:
        return "its checkpoint holds state that cannot be saved: " + "; ".join(map(str, reasons))
    stays = checkpoint.get("stopsAgain") if isinstance(checkpoint, dict) else None
    return str(stays) if stays else "its checkpoint cannot be resumed"


def _run_from_cli(
    run: Any,
    target: Any,
    inputs: dict[str, Any],
    agent_tool_registry: str | None,
    args: argparse.Namespace,
) -> dict[str, Any]:
    outputs: dict[str, Any] = run(
        target,
        inputs=inputs or None,
        out_dir=args.out_dir,
        run_id=getattr(args, "run_id", None),
        work_dir=getattr(args, "work_dir", None),
        keep_work_dir=getattr(args, "keep_work_dir", False),
        verbose=args.verbose,
        source_path=str(Path(args.file).resolve()),
        agent_tool_auth=getattr(args, "agent_tool_auth", None),
        agent_tool_policy=getattr(args, "agent_tool_policy", None),
        agent_tool_registry=agent_tool_registry,
        agent_tool_timeout_ms=getattr(args, "agent_tool_timeout_ms", 30_000),
        agent_stream=getattr(args, "agent_stream", False),
        interactive=getattr(args, "interactive", None),
        elicit_timeout_ms=getattr(args, "elicit_timeout_ms", 600_000),
        elicit_default=getattr(args, "elicit_default", None),
        elicit_require=getattr(args, "elicit_require", False),
        resume_chat_from=getattr(args, "resume_chat_from", None),
        validate=getattr(args, "validate", None),
        queue_trace=getattr(args, "queue_trace", True),
        keep_intermediates=getattr(args, "keep_intermediates", False),
        agent_debug=getattr(args, "agent_debug", False),
        agent_cli_tools_mode=getattr(args, "agent_cli_tools_mode", None),
        agent_cli_opencode_command=getattr(args, "agent_cli_opencode_command", None),
        agent_cli_acp_command=getattr(args, "agent_cli_acp_command", None),
        agent_cli_acp_permissions=getattr(args, "agent_cli_acp_permissions", None),
        acp_connector=getattr(args, "acp_connector", None),
        acp_stuck_timeout_ms=getattr(args, "acp_stuck_timeout_ms", None),
        acp_stuck_retries=getattr(args, "acp_stuck_retries", None),
        elicit_socket=getattr(args, "elicit_socket", None),
        agent_cli_opencode_args=getattr(args, "agent_cli_opencode_args", None),
        agent_cli_opencode_agent=getattr(args, "agent_cli_opencode_agent", None),
        agent_cli_opencode_native_args=getattr(args, "agent_cli_opencode_native_args", None),
        agent_cli_claude_command=getattr(args, "agent_cli_claude_command", None),
        agent_cli_claude_args=getattr(args, "agent_cli_claude_args", None),
        agent_cli_claude_agent=getattr(args, "agent_cli_claude_agent", None),
        agent_cli_claude_native_args=getattr(args, "agent_cli_claude_native_args", None),
        agent_cli_codex_command=getattr(args, "agent_cli_codex_command", None),
        agent_cli_codex_args=getattr(args, "agent_cli_codex_args", None),
        agent_cli_codex_subcommand=getattr(args, "agent_cli_codex_subcommand", None),
        agent_cli_codex_native_args=getattr(args, "agent_cli_codex_native_args", None),
        skill_hook_auth=getattr(args, "skill_hook_auth", None),
        skill_hook_policy=getattr(args, "skill_hook_policy", None),
        context_mode=getattr(args, "context_mode", None),
        context_budget=getattr(args, "context_budget", None),
        context_summarize=getattr(args, "context_summarize", None),
        resume_context_from=getattr(args, "resume_context_from", None),
        resume_from=getattr(args, "resume_from", None),
        at_step=getattr(args, "at_step", None),
        allow_model_download=getattr(args, "allow_model_download", False),
        allow_missing_models=getattr(args, "allow_missing_models", False),
    )
    return outputs


# What `wfpy skills` takes in place of a workflow file. These act on the skills
# wfpy ships; a file is asked which skills a run of it finds.
SHIPPED_SKILLS_COMMANDS = ("install", "path", "list")


def cmd_shipped_skills(args: argparse.Namespace) -> None:
    """`wfpy skills install|path|list`: the Agent Skills this wfpy ships."""
    from wfpy.skills import SKILLS_DIR, install, install_root, print_install, shipped

    command = args.file
    if args.json:
        print(f"Error: --json goes with a workflow file, not with '{command}'", file=sys.stderr)
        sys.exit(2)
    if command != "install" and (args.scope or args.workspace or args.force):
        print(
            f"Error: --scope, --workspace and --force go with 'install', not with '{command}'",
            file=sys.stderr,
        )
        sys.exit(2)
    if command != "path" and args.skill:
        print(f"Error: a skill's name goes with 'path', not with '{command}'", file=sys.stderr)
        sys.exit(2)

    skills = shipped()
    if not skills:
        print("this wfpy ships no skills", file=sys.stderr)
        raise SystemExit(1)

    if command == "path":
        if args.skill:
            # One skill's SKILL.md, whole: a chat told to read it reads
            # nothing beside it.
            named = {skill.name: skill for skill in skills}.get(args.skill)
            if named is None:
                print(
                    f"Error: wfpy ships no skill {args.skill!r}: "
                    f"{', '.join(sorted(s.name for s in skills))}",
                    file=sys.stderr,
                )
                sys.exit(1)
            print(named.path / "SKILL.md")
            return
        print(SKILLS_DIR)
        return

    if command == "list":
        for skill in skills:
            print(f"{skill.name:<26} {skill.description[:110]}")
        return

    root = install_root(args.scope or "user", args.workspace or ".")
    results = install(root, skills, force=args.force)
    print_install(root, results)
    if any("--force" in what or "in the way" in what for _, what in results):
        raise SystemExit(1)


def cmd_connectors(args: argparse.Namespace) -> None:
    """List the ACP connectors a run from the workspace would see."""
    import json as _json

    from wfpy.connectors import (
        DEFAULT_STUCK_RETRIES,
        DEFAULT_STUCK_TIMEOUT_MS,
        connector_limits,
        describe_all,
        load_connectors,
        user_file,
        workspace_file,
        workspace_root,
    )

    root = workspace_root(args.workspace)
    rows = describe_all(load_connectors(args.workspace))
    # Tables of limits alone, for a connector no file declares.
    limits = connector_limits(args.workspace)
    if args.json:
        print(_json.dumps({"user_file": str(user_file()),
                           "workspace_file": str(workspace_file(root)) if root else None,
                           "connectors": rows,
                           "limits": [{"kind": g.kind, "name": g.name, "keys": list(g.keys),
                                       "file": g.origin} for g in limits]}, indent=1))
        return
    print(f"{'name':<10} {'available':<10} {'source':<11} {'model':<10} {'mode':<12} "
          f"{'stuck':<12} command")
    for r in rows:
        # The silence window and how many are allowed as one column: "300s x5", with a
        # default shown as the default so the table never implies it is unset.
        secs = round((r['stuck_timeout_ms'] or DEFAULT_STUCK_TIMEOUT_MS) / 1000)
        stuck = f"{secs}s x{r['stuck_retries'] or DEFAULT_STUCK_RETRIES}"
        print(f"{r['name']:<10} {'yes' if r['available'] else 'no':<10} {r['source']:<11} "
              f"{r['model'] or '-':<10} {r['mode'] or '-':<12} {stuck:<12} {r['command']}")
    for grant in limits:
        print(grant.said())
    print(f"user file: {user_file()}" + (f"  workspace file: {workspace_file(root)}" if root else ""))


def cmd_engines(args: argparse.Namespace) -> None:
    """`wfpy engines list|new|check`: what runs the models of a project's
    ``local`` agents, and the tools of whoever writes one (docs/engines.md).
    A Ctrl-C ends each as it ends a `wfpy models` command."""
    _until_a_ctrl_c(args, _engines_command, args.engines_command)


def _until_a_ctrl_c(
    args: argparse.Namespace, command: Callable[[argparse.Namespace], None], what: str
) -> None:
    """*command*, and what it printed flushed here, not by the interpreter's
    exit, so that a Ctrl-C ends that wait too: it ends the process as
    `_models_interrupted` does, with a line that says *what* was stopped."""

    def flushed() -> None:
        try:
            command(args)
        except SystemExit:
            flush_stdout()
            raise
        flush_stdout()

    def stopped(stop: KeyboardInterrupt) -> NoReturn:
        line = f"interrupted: the {what} was stopped"
        _models_interrupted(flush_stdout, lambda: _on_err(line))

    _interrupts(args).until(flushed, stopped)


def _engines_command(args: argparse.Namespace) -> None:
    import json as _json

    from wfpy import _engine_check, _engine_tools
    from wfpy.connectors import SettingRefused

    command = args.engines_command
    sigterm: list[int] = []
    try:
        if command == "list":
            found = _engine_tools.engines(args.workspace)
            if args.json:
                print(_json.dumps(_engine_tools.as_json(found), indent=1))
            else:
                print("\n".join(_engine_tools.list_said(found, args.workspace)))
            return
        if command == "new":
            print("\n".join(_engine_tools.new(args.name, args.kind, args.dir)))
            return
        given = _engine_check.inputs_given(args.input)
        aim = _engine_check.target(args.engine, args.workspace)
        checks: list[_engine_check.Check] = []
        if not args.json:
            print(f"The engine '{aim.name}': {aim.folder}", flush=True)
        with _engine_check.ended_by_sigterm() as sigterm, _lines_beside() as lines:
            for one in _engine_check.check(
                aim,
                model=args.model,
                host=args.host,
                real=args.real,
                given=given,
                workspace=args.workspace,
                tell=lambda line: _on_stderr(lines, f"{'':<12} {line}"),
            ):
                making = checks[-1].kind if checks else ""
                checks.append(one)
                if not args.json:
                    said = "\n".join(_engine_check.check_lines(one, making))
                    lines.make(functools.partial(print, said, flush=True))
    except KeyboardInterrupt:
        if sigterm:
            print("The check was ended by a SIGTERM.", file=sys.stderr)
            sys.exit(128 + sigterm[0])
        raise
    except (_engine_check.NotFound, _engine_tools.NotMade, SettingRefused) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
    if args.json:
        print(_json.dumps(_engine_check.as_json(aim, checks, args.real), indent=1))
    else:
        print("\n".join(["", *_engine_check.end_lines(checks)]))
    if any(one.outcome == _engine_check.FAILED for one in checks):
        sys.exit(1)


def cmd_models(args: argparse.Namespace) -> None:
    """`wfpy models list|pull|needed|search|inspect`: the generation models
    and their hosts. A Ctrl-C ends each as `_models_interrupted` does,
    wherever it comes, in a print to a reader that has stopped reading too."""
    if args.models_command == "pull":
        _models_pull(args)
        return
    command = {"needed": _models_needed, "search": _models_hub, "inspect": _models_hub}.get(
        args.models_command, _models_list
    )
    checks = args.models_command == "needed" or getattr(args, "check", False)
    _until_a_ctrl_c(args, command, "check" if checks else args.models_command)


def _models_list(args: argparse.Namespace) -> None:
    """`wfpy models list`: the tables a run from the workspace sees, and with
    `--check` whether each model and LoRA would load."""
    import json as _json

    from wfpy._generation_runtime import model_tables

    try:
        tables = model_tables(args.workspace)
    except ValueError as exc:
        # A table written wrong: said as every command says an error.
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
    if args.check:
        from wfpy._generation_progress import Looking
        from wfpy._models_needed import shown_row

        # Its hosts start, and their libraries are imported: a check of
        # seconds says on a terminal what it looks for, on stderr alone.
        keep_the_streams()
        looking = Looking(sys.stderr)
        try:
            for row in tables["models"]:
                looking.at("model", str(row["name"]))
                row.update(_model_check(row, args.workspace, looking))
                shown = shown_row(row)
                row.clear()
                row.update(shown)
            for row in tables["loras"]:
                looking.at("lora", str(row["name"]))
                row.update(_lora_check(row, args.workspace))
        finally:
            # Set here too: an interrupt as `close` is entered leaves no
            # thread that goes on saying it.
            looking.closed = True
            looking.close()
    # With --check, a model or a LoRA that would not load fails the command.
    checked = tables["models"] + tables["loras"]
    status = 1 if args.check and not all(row["ready"] for row in checked) else 0
    if args.json:
        print(_json.dumps(tables, indent=1))
        if status:
            sys.exit(status)
        return
    print(f"{'model':<16} {'engine':<10} {'host':<10} {'download':<9} model / file")
    for row in tables["models"]:
        revision = f" at {str(row['revision'])[:7]}" if row["revision"] else ""
        if row["engine"] == "http":
            # A server's model: its endpoint and dialect, and the name of
            # the variable of its key, never the key.
            key = f", key from {row['apiKeyEnv']}" if row["apiKeyEnv"] else ""
            print(
                f"{row['name']:<16} {'http':<10} {'-':<10} {'-':<9} {row['model']} at "
                f"{row['endpoint'] or '(the agent endpoint=)'} (api {row['api'] or 'openai'}{key})"
            )
        else:
            print(
                f"{row['name']:<16} {row['engine']:<10} {row['host']:<10} "
                f"{'yes' if row['download'] else 'no':<9} {row['model']}{revision}"
            )
        if row.get("engineMissing"):
            # With or without --check: no run can use the model.
            for line in str(row["reason"]).splitlines():
                print(f"{'':<47} {line}".rstrip())
        elif "state" in row:
            said = _CHECK_SAID[row["state"]]
            reason = str(row["reason"]).replace("\n", "\n" + " " * 48)
            print(f"{'':<47} {said}" + (f": {reason}" if reason else ""))
        from wfpy._models_needed import refusal_lines

        for line in refusal_lines(row.get("refusals") or []):
            print(f"{'':<45} {line}")
        if isinstance(row.get("unfinished"), dict):
            print(f"{'':<47} {_unfinished_said(row)}")
        for line in row.get("fix") or []:
            print(f"{'':<47} {line}")
        print(f"{'':<47} {row['file']}")
    print(f"\n{'host':<16} {'device':<10} python / file")
    for row in tables["hosts"]:
        print(f"{row['name']:<16} {row['device']:<10} {row['python'] or '(wfpy own)'}")
        print(f"{'':<27} {row['file']}")
    if not any(row["name"] == "default" for row in tables["hosts"]):
        print(f"{'default':<16} {'auto':<10} (no table: WFPY_MODEL_PYTHON, else wfpy's own)")
    if tables["loras"]:
        print(f"\n{'lora':<16} {'download':<9} model / file")
    for row in tables["loras"]:
        revision = f" at {str(row['revision'])[:7]}" if row["revision"] else ""
        weight = f", {row['weightName']}" if row["weightName"] else ""
        its = f", for the model {row['forModel']}" if row["forModel"] else ""
        print(
            f"{row['name']:<16} {'yes' if row['download'] else 'no':<9} "
            f"{row['model']}{revision}{weight}{its}"
        )
        if "state" in row:
            # A LoRA read where it is is in no cache: it is found or not.
            local = Path(str(row["model"])).is_absolute()
            said = (_FOUND_SAID if local else _CHECK_SAID)[row["state"]]
            reason = str(row["reason"] or "").replace("\n", "\n" + " " * 27)
            print(f"{'':<26} {said}" + (f": {reason}" if reason else ""))
        if isinstance(row.get("unfinished"), dict):
            print(f"{'':<26} {_unfinished_said(row)}")
        for line in row.get("fix") or []:
            print(f"{'':<26} {line}")
        print(f"{'':<26} {row['file']}")
    # A table that defines nothing here: one line each, so that a grant left
    # behind is seen; it is not checked, and leaves the status alone.
    from wfpy.connectors import Grant

    if tables["grants"]:
        print()
    for row in tables["grants"]:
        grant = Grant(
            row["kind"], row["name"], tuple(row["keys"]), row["file"], tuple(row.get("off", ()))
        )
        print(grant.said())
    if status:
        sys.exit(status)


def _models_needed(args: argparse.Namespace) -> None:
    """``wfpy models needed <workflow>.py``: the models and LoRAs the
    workflow's local generation agents name, at every depth, each checked
    as ``list --check`` checks one; exit 1 where a run would be refused for
    one, 2 where the file gives no plan (nothing on stdout then)."""
    import json as _json

    from wfpy import _models_needed
    from wfpy._generation_progress import Looking
    from wfpy._model_host_client import REGISTRY

    def no_plan(message: str) -> NoReturn:
        print(f"Error: {message}", file=sys.stderr)
        sys.exit(2)

    try:
        module = _load_module(args.file)
    except Exception as exc:  # noqa: BLE001 - said as the reason, exit 2
        no_plan(str(exc) or type(exc).__name__)
    workflows = _find_workflows(module)
    if not workflows:
        no_plan(f"no @workflow found in {args.file}")
    if args.workflow:
        target = workflows.get(args.workflow)
        if target is None:
            no_plan(f"workflow {args.workflow!r} not found. Available: {', '.join(workflows)}")
    else:
        target = _default_workflow(module, workflows)
        if target is None:
            no_plan(
                f"Multiple workflows found: {', '.join(workflows)}. Use --workflow to select one."
            )
    source = args.workspace or str(Path(args.file).resolve())
    try:
        needed = _models_needed.needed_for(target, source)
    except Exception as exc:  # noqa: BLE001 - a graph that cannot be built: exit 2
        no_plan(str(exc) or type(exc).__name__)
    needed.file = str(Path(args.file).resolve())
    if args.sizes:
        # The hub is asked as a run that may download the model asks it
        # (what its load refuses), and what each would fetch. Without
        # --sizes it is not asked, and such a model is said `refusedUnread`.
        _models_needed._look_on_the_hub(needed, every=True)
    # What wfpy's note of a look says is said without a host.
    # What it looks for is said on a terminal, as a run's check says it,
    # on stderr alone: stdout is the answer.
    keep_the_streams()
    with _lines_beside() as lines:
        looking = Looking(sys.stderr)
        try:
            left = _models_needed.look_here(needed, only_held_back=False, on_entry=looking.entry)
            if left:
                # One count of runs for the rest: its hosts are started once,
                # and end with it, before any wait for a reader of the check's
                # lines (`_models_interrupted` closes them after a Ctrl-C).
                REGISTRY.run_started()
                _models_needed.ask_hosts(
                    needed,
                    left,
                    sizes=args.sizes,
                    say_line=functools.partial(_on_stderr, lines),
                    on_entry=looking.entry,
                )
                REGISTRY.run_finished()
        finally:
            # Set here too: an interrupt as `close` is entered leaves no
            # thread that goes on saying it.
            looking.closed = True
            looking.close()
    if not args.sizes:
        _models_needed.hub_not_asked(needed)
    status = 0 if needed.starts_run() else 1
    if args.json:
        print(_json.dumps(needed.as_json(), indent=1))
        if status:
            sys.exit(status)
        return
    _needed_said(needed)
    if status:
        sys.exit(status)


def _on_stderr(writer: LineWriter, line: str) -> None:
    """A line of how far a check is, left to *writer* (`_lines_beside`)."""
    writer.put(functools.partial(say, line, file=sys.stderr, flush=True))


@contextlib.contextmanager
def _lines_beside() -> Iterator[LineWriter]:
    """The writer of what a check says of how far it is, on stderr beside
    what the command answers. It is said on the thread that reads the model's
    host, which a reader that has stopped reading would hold, and the check's
    stop with it. Every line is written before what comes after the check."""
    writer = LineWriter()
    try:
        try:
            yield writer
        except (Exception, SystemExit):
            # An error is said after them, by the main thread: behind a line
            # that is held it would wait where Python handles no Ctrl-C.
            writer.make(flush_stderr)
            raise
        writer.make(flush_stderr)
    finally:
        writer.close()


def _needed_said(needed: Any) -> None:
    """``wfpy models needed`` as lines for a person."""
    from wfpy._generation_runtime import _size
    from wfpy._models_needed import refusal_lines, refusals_of

    if not needed.entries and not needed.unread:
        print(f"{needed.workflow}: no local generation agent needs a model to fetch")
    for entry in needed.entries:
        row = entry.row
        revision = f" at {str(row['revision'])[:7]}" if row.get("revision") else ""
        agents = ", ".join(row["agents"])
        local = entry.look is None
        said = (_FOUND_SAID if local and row["kind"] == "lora" else _CHECK_SAID).get(
            str(row.get("state")), str(row.get("state"))
        )
        print(
            f"{row['kind']} {row['name']} ({row['model']}{revision}), host {row['host']}, "
            f"for {agents}: {said}" + (f": {row['reason']}" if row.get("reason") else "")
        )
        for line in refusal_lines(refusals_of(row)):
            print(f"  {line}")
        if isinstance(row.get("unfinished"), dict):
            print(f"    {_unfinished_said(row)}")
        if row.get("filesTotal") is not None:
            size = _size(row["bytesTotal"]) if row.get("bytesTotal") is not None else "size unknown"
            files = f"{row['filesTotal']} file{'s' if row['filesTotal'] != 1 else ''}"
            print(f"    the whole: {files}, {size}")
        may = row["mayDownload"]
        if not row.get("ready"):
            if may["allowed"]:
                print(f"    a run may download it ({may['by']}: {may['file']})")
            elif row["pull"]:
                print(f"    fetch it: {shlex.join(row['pull'])}")
            for line in row.get("fix") or []:
                print(f"    {line}")
    if needed.not_installed is not None:
        # Said once, as a run says it, whatever number of agents need it.
        print(needed.not_installed)
    for unread in needed.unread:
        if needed.not_installed is not None and unread["model"] in needed.not_installed.models:
            print(f"agent {unread['agent']}: model {unread['model']} not read (a run is refused)")
            continue
        refuses = " (a run is refused)" if unread.get("refusesRun") else ""
        print(f"agent {unread['agent']}: model {unread['model']} not read{refuses}: "
              f"{unread['reason']}")  # fmt: skip
    states = [_CHECK_SAID.get(str(entry.row.get("state")), "") for entry in needed.entries]
    if needed.starts_run() and any(state.startswith("not checked") for state in states):
        print("a run starts all the same: what was not checked may fail when it is used")
    elif needed.starts_run():
        print("a run starts: nothing it needs is missing, or it may download what is")
    else:
        print("a run is refused before it starts: see above")


class _PullJson:
    """The lines of ``wfpy models pull --json-lines``: one JSON object a
    line on stdout, nothing else there (``docs/model-downloads.md``)."""

    VERSION = 1

    def __init__(self, name: str, kind: str | None = None) -> None:
        self.name = name
        #: ``model`` or ``lora``; None until it was looked up.
        self.kind = kind
        self.host: str | None = None
        #: The engine that downloads it itself, in every line from ``start``.
        self.engine: dict[str, str] = {}
        #: The figures of the last event, written or not (`_Pull._watch`).
        self.last: dict[str, Any] = {}
        self.downloaded: dict[str, Any] | None = None
        #: A line found no reader: that one and those after it went nowhere.
        self.reader_gone = False
        #: The reader gone stopped the pull.
        self.stopped_it = False
        #: The pull was interrupted, or has ended, well or not: a reader
        #: found gone stops nothing more.
        self.stopping = False
        self.over = False
        #: The ``end`` line is written, or being written: there is one.
        self.ended = False
        #: What a check of files placed by hand found wrong, before a
        #: download; None where there was no check.
        self.checked: list[Any] | None = None

    def line(self, event: str, **fields: Any) -> None:
        """One line, on stdout kept (`keep_the_streams`), made by the pull's
        `LineWriter`: the first that finds its reader gone (an IDE's window
        closed, ``| head``) stops the pull as a Ctrl-C does, the download
        ended and its partial files removed, unless the pull is over; the
        lines after go to the null device. The pull says so on stderr, once
        it knows which of the two it was (`_Pull`)."""
        if self.ended:
            return
        self.ended = event == "end"
        said = {"v": self.VERSION, "event": event, "name": self.name, "kind": self.kind}
        print(json.dumps({**said, **fields, **self.engine}), flush=True)
        if self.reader_gone or not getattr(sys.stdout, "lost", False):
            return
        self.reader_gone = True
        if not self.over and not self.stopping:
            self.stopped_it = True
            # The pull waits on the main thread, which the interrupt reaches
            # from this one (its lines' writer) as a Ctrl-C would.
            signal.raise_signal(signal.SIGINT)

    def event(self, event: dict[str, Any]) -> None:
        if event.get("dryRun"):
            return  # a dry look fetches nothing: no line
        kind = event.get("event")
        if event.get("engine"):
            self.engine = {"engine": str(event["engine"])}
        fields = {k: v for k, v in event.items() if k not in ("id", "event", "lora")}
        if kind == "downloading" and "cache" in event:
            if self.checked is not None:
                return  # begun by its check
            check: dict[str, Any] = {}
            if event.get("checkOnly"):
                self.checked = []
                check = {"checkOnly": True, "bytesToCheck": event.get("bytesToCheck")}
            self.line(
                "start",
                host=self.host,
                cache=event.get("cache"),
                model=event.get("model"),
                revision=event.get("revision"),
                **check,
            )
        elif kind == "downloading":
            self.line("progress", **fields)
        elif kind == "downloaded" and event.get("checkOnly"):
            self.checked = list(event.get("restarted") or [])
        elif kind == "downloaded":
            self.downloaded = fields

    def done(self, reply: dict[str, Any]) -> None:
        fields: dict[str, Any] = {
            "downloaded": bool(reply.get("downloaded")),
            "path": reply.get("path"),
            "files": reply.get("files"),
            "bytes": reply.get("bytes"),
        }
        if reply.get("byItsEngine"):
            self.engine = {"engine": str(reply["engine"])}
            # What its engine says it fetched: wfpy counts no byte of it.
            fetched = self.downloaded or {}
            fields["bytes"] = fetched.get("bytes") if "bytesDone" in fetched else None
        if self.downloaded is not None:
            fields["seconds"] = self.downloaded.get("seconds")
            fields["bytesPerSecond"] = self.downloaded.get("bytesPerSecond")
            # Every file fetched again from its start, the progress lines'
            # and any after the last of them.
            again = self.downloaded.get("restarted") or []
            fields["restarted"] = [*(self.checked or []), *again]
            left = ("left", "leftCount")
            fields.update({key: self.downloaded[key] for key in left if key in self.downloaded})
        self.line("end", outcome="done", **fields)

    def stopped(self, kept: tuple[int, int] | None = None) -> None:
        names = ("filesDone", "filesTotal", "bytesDone", "bytesTotal")
        fields = {k: self.last.get(k) for k in names}
        # What wfpy's partial files hold on disk once the download has
        # ended (`_kept_on_disk`): the next pull goes on from it.
        fields["bytesKept"] = kept[0] if kept is not None else None
        self.line("end", outcome="stopped", **fields)

    def failed(self, code: str, message: str, facts: dict[str, Any]) -> None:
        self.line("end", outcome="failed", code=code, message=message, **facts)


def _models_hub(args: argparse.Namespace) -> None:
    """``wfpy models search`` and ``inspect``: questions to the hub, or to the
    engine ``--engine`` names, asked of a model host; an error that is the
    person's to act on (offline, no network, no such repository, a bound
    passed) is one ``Error:`` line and exit 1, a Ctrl-C ends as ``models
    pull``'s first stop does."""
    import json as _json

    from wfpy import _engine_search, _hub_models, connectors
    from wfpy._validation_runtime import told_to_the_person

    try:
        # A project may have an engine of its own in the place of wfpy's.
        engine = args.engine or connectors.DEFAULT_ENGINE
        its = _engine_search.named(engine, args.workspace, args.host)
        if args.models_command == "search" and its is not None:
            found = _engine_search.search(
                its,
                args.words,
                task=args.task,
                limit=args.limit,
                workspace=args.workspace,
                host=args.host,
            )
            said = _engine_search.search_said
        elif its is not None:
            found = _engine_search.inspect(
                its,
                args.repo,
                revision=args.revision,
                variant=args.variant,
                task=args.task,
                workspace=args.workspace,
                host=args.host,
                token_env=args.token_env,
                dtype=args.dtype or [],
            )
            said = _engine_search.inspect_said
        elif args.models_command == "search":
            found = _hub_models.search(
                args.words,
                task="text-to-image" if args.task is None else args.task,
                limit=args.limit,
                workspace=args.workspace,
                host=args.host,
            )
            said = _hub_models.search_said
        else:
            found = _hub_models.inspect(
                args.repo,
                revision=args.revision,
                variant=args.variant,
                task=args.task,
                workspace=args.workspace,
                host=args.host,
                token_env=args.token_env,
                dtype=args.dtype,
            )
            said = _hub_models.inspect_said
    except Exception as exc:
        own = isinstance(exc, (_hub_models.HubQuestionRefused, connectors.Told))
        told = str(exc) if own else told_to_the_person(exc)
        # What its host has not is said in wfpy's words too.
        own = own or getattr(exc, "code", None) == "engine-missing"
        if told is None:
            raise
        # The hub's words in it (an error of the hub's, a file's name) through
        # the one door of the hub's text to a terminal; wfpy's own, a line each,
        # and the detail of an engine's fault (`_model_host._shown`) on its own.
        first, mark, detail = told.partition("\n  Detail: ")
        lines = told.split("\n") if own else [first, *([f"  Detail: {detail}"] if mark else [])]
        said_lines = "\n".join(_hub_models.shown(line, 2000) for line in lines)
        print(f"Error: {said_lines}", file=sys.stderr)
        sys.exit(1)
    if args.json:
        print(_json.dumps(found, indent=1))
        return
    for line in said(found):
        print(line)


def _models_pull(args: argparse.Namespace) -> None:
    """``wfpy models pull``."""
    interrupts = _interrupts(args)
    pull = _Pull(args)
    try:
        interrupts.until(pull.run, pull.stopped)
    finally:
        pull.out.close()
        pull.err.close()


#: What a pull that fails raises.
_PULL_FAILS = (ValueError, RuntimeError, TimeoutError)
#: How a pull failed: its code, its message and the facts beside them.
_Failure: TypeAlias = "tuple[str, str, dict[str, Any]]"


class _Pull:
    """``wfpy models pull``: the lines a person reads, or with
    ``--json-lines`` the lines of JSON a program reads. All are written by
    a `LineWriter`, never by the thread that reads the host nor by this one,
    so that a reader that has stopped reading holds back neither the download
    nor its stop. stderr has a writer of its own: an error does not wait
    behind lines on stdout that nobody reads."""

    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.out = LineWriter()
        self.err = LineWriter()
        # Before anything is looked up: a pull stopped then has its ``end``.
        self.lines = _PullJson(args.name) if args.json_lines else None
        #: The cache and model a download names: what its stop kept is read
        #: there. Empty until one begins.
        self.where: dict[str, Any] = {}
        #: How the pull ended: the host's reply, or the failure's code, message
        #: and facts; neither until it has.
        self.reply: dict[str, Any] | None = None
        self.failure: _Failure | None = None
        self._error_said = False

    @property
    def over(self) -> bool:
        return self.reply is not None or self.failure is not None

    # The pull ----------------------------------------------------------

    def run(self) -> None:
        args, lines, status = self.args, self.lines, 0
        # Its progress is on the terminal's line; a reader of `--json-lines`
        # that goes stops the pull (`_PullJson.line`).
        keep_the_streams()
        lora = self._lora()
        try:
            if args.host and not lora:
                self.failure, status = _HOST_WITH_A_MODEL, 2
            elif args.model and not lora:
                self.failure, status = _MODEL_WITH_A_MODEL, 2
            elif args.variant and lora:
                self.failure, status = _VARIANT_WITH_A_LORA, 2
            else:
                self.reply = _pulled(args, lora, lines, self.out, self._watch)
        except _PULL_FAILS as exc:
            self.failure, status = _failure(exc), 1
        except Exception as exc:
            # A fault of wfpy's own: its traceback is for stderr, and the
            # lines have their ``end`` all the same.
            self.failure = "failed", f"{type(exc).__name__}: {exc}", {}
            if lines is not None:
                lines.over = True
                self.out.leave(self._last_line, last=True)(_LAST_WRITE_S)
            raise
        if lines is not None:
            lines.over = True
        if self.failure is not None:
            self._say_failed()
            sys.exit(status)
        self.out.make(self._last_line)
        if lines is not None and lines.reader_gone:
            self.err.make(self._say_reader_gone)

    def _lora(self) -> bool:
        lora = bool(self.args.lora) or _is_lora(self.args.name, self.args.workspace)
        if self.lines is not None:
            self.lines.kind = "lora" if lora else "model"
        return lora

    def _watch(self, event: dict[str, Any]) -> None:
        """Each event as it comes, on the thread that reads the host: what a
        stop says of the download, though its line waits for a reader."""
        begins = event.get("event") == "downloading" and "cache" in event
        if self.lines is not None and not begins and not event.get("dryRun"):
            if event.get("event") in ("downloading", "downloaded"):
                self.lines.last = event
        if event.get("event") in ("downloading", "partials") and event.get("keep"):
            # An engine that downloads itself says what a stop keeps.
            kept = (str(event["cache"]), str(event["keep"]))
            self.where.setdefault("keeps", set()).add(kept)
        if event.get("event") == "downloaded" and not event.get("dryRun"):
            self.where["ended"] = True
        if begins:
            self.where.update(
                ended=False,
                cache=event.get("cache"),
                model=event.get("model"),
                kind="lora" if event.get("lora") else None,
                weightName=event.get("weightName"),
                look=event.get("look"),
                check=event.get("checkOnly"),
                engine=event.get("engine"),
            )

    def _last_line(self) -> None:
        """What stdout has last: how the pull ended, or that it was stopped."""
        if self.reply is not None:
            _pull_ended_said(self.args, self.reply, self.lines)
        elif self.lines is None:
            erase_status_line()
            flush_stdout()
        elif self.failure is not None:
            self.lines.failed(*self.failure)
        else:
            self.lines.stopped(_kept_on_disk(self.where))

    def _say_failed(self) -> None:
        """The failure, which is said whoever has stopped reading: as the
        ``end`` of the lines of JSON, and on stderr where that has no reader,
        or where there are no such lines. The lines on stdout before it are
        waited for as long as their reader takes, as a ``print`` is."""
        last = self.out.leave(self._last_line, last=True)
        if self.lines is None:
            # In a log of both streams the error comes after them.
            last(_LAST_WRITE_S)
            self.err.make(self._say_error)
        reader = Reader(self.out, sys.stdout)
        while not last(_POLL_S):
            if reader.idle() >= _UNREAD_S and reader.holds():
                self._leave_the_error()
        if self.lines is not None and self.lines.reader_gone:
            self.err.make(self._say_error)

    def _leave_the_error(self) -> None:
        if self.failure is not None and not self._error_said:
            self.err.put(self._say_error)

    def _say_error(self) -> None:
        """Once, by stderr's writer alone."""
        if self.failure is not None and not self._error_said:
            self._error_said = True
            _on_err(f"Error: {self.failure[1]}")

    def _say_reader_gone(self) -> None:
        if self.over:
            _on_err("wfpy: the pull had ended. The reader of its last lines is gone")
        else:
            _on_err("wfpy: the pull stopped: the reader of its lines is gone")

    # Its stop ----------------------------------------------------------

    def stopped(self, stop: KeyboardInterrupt) -> NoReturn:
        """After the first Ctrl-C, or the reader of the lines of JSON gone."""
        if not self.over:
            # It had failed, and its host was being closed.
            failed = _failed_under(stop)
            self.failure = _failure(failed) if failed is not None else None
        if self.lines is None:
            _models_interrupted(
                lambda: self.out.make(self._last_line if self.reply is None else erase_status_line),
                lambda: self.err.make(self._say_error),
                lambda: self.err.make(self._say_stopped),
            )
        self.lines.stopping = True
        if self.lines.kind is None:
            self._lora()
        if self.lines.stopped_it:
            self.err.put(self._say_reader_gone)
        _models_interrupted(lambda: self.err.make(_nothing), first=self._hand_over_the_end)

    def _hand_over_the_end(self) -> bool:
        """The ``end`` of a stopped pull's lines, waited for as long as their
        reader takes anything of what is before it, however little: it is
        given up once nothing was taken for `_LAST_WRITES_S`, and whether it
        was written is what this says. After `_UNREAD_S` of them the person
        is told that nothing reads: without it the command says nothing until
        it ends. One that waits long for a slow reader says so too. A further
        Ctrl-C ends the wait, but not before `_LAST_WRITE_S` of it: two in a
        row are common, and a reader that reads has the ``end`` by then."""
        again: list[bool] = []
        if os.name == "posix":
            signal.signal(signal.SIGINT, lambda signum, frame: again.append(True))
        last = self.out.leave(self._last_line, last=True)
        reader, began = Reader(self.out, sys.stdout), time.monotonic()
        how = "had failed" if self.failure is not None else "had ended"
        how = how if self.over else "is stopped"
        unread = slow = False
        while not last(_POLL_S):
            idle, waited = reader.idle(), time.monotonic() - began
            if waited >= _LAST_WRITE_S:
                _a_further_ctrl_c_ends_the_process()
                if again:
                    return False
            if waited >= LINE_WAIT_S and reader.holds():
                self._leave_the_error()
            if idle >= _LAST_WRITES_S:
                return False
            if idle >= _UNREAD_S and reader.holds() and not unread:
                unread = True
                left = _LAST_WRITES_S - _UNREAD_S
                more = f"{left:g} more second{'s' if left != 1 else ''}"
                self._leave_said(
                    f"wfpy: nothing reads the lines of this pull. The pull {how}. wfpy waits "
                    f"{more} for a reader, then ends without sending the rest. Press Ctrl-C "
                    "again to end it now."
                )
            elif idle < _UNREAD_S and waited >= _LAST_WRITES_S and not slow:
                slow = True
                self._leave_said(
                    f"wfpy: the reader of this pull's lines is slow. The pull {how}. wfpy waits "
                    "until the last line has room. Press Ctrl-C again to end it now, without "
                    "that line."
                )
        if self.lines is not None and self.lines.reader_gone:
            self._leave_the_error()
        return True

    def _leave_said(self, line: str) -> None:
        self.err.put(lambda: _on_err(line))

    def _say_stopped(self) -> None:
        if self.failure is not None:
            line = "interrupted: the pull had failed already, and nothing of it was stopped"
        elif self.reply is not None:
            line = "interrupted: the pull had ended, and nothing of it was stopped"
        elif getattr(self.args, "discard", False):
            line = "interrupted: the command was stopped. A file it had removed stays removed"
        elif not self.where:
            line = "interrupted: the pull was stopped before its download began"
        elif self.where.get("check"):
            line = "interrupted: the check was stopped. A file it read to its end is not read again"
        elif self.where.get("ended"):
            line = (
                "interrupted: the check after the download was stopped. The download itself had "
                "ended, and a later pull checks it again"
            )
        else:
            kept = _kept_on_disk(self.where)
            line = _pull_stopped_said(kept, by_its_engine=bool(self.where.get("engine")))
        _on_err(line)


def _nothing() -> None:
    """What waits for the lines a `LineWriter` has."""


def _failure(exc: BaseException) -> _Failure:
    # What an editor opens for the person: a gated model's page, or the
    # address of a file a server keeps back (`_failure_fields`).
    parts = getattr(exc, "parts", {})
    facts = {name: parts[name] for name in ("page", "address", "file") if name in parts}
    return str(getattr(exc, "code", None) or "refused"), str(exc), facts


def _failed_under(stop: BaseException) -> BaseException | None:
    """The pull's failure on whose way out *stop* came, while its host was
    being closed: one that had left the pull itself, not one that a wait
    within it had handled."""
    from wfpy._generation_runtime import pull_lora, pull_model

    pulls = {pull.__code__ for pull in (pull_model, pull_lora, _pulled, _Pull.run)}
    exc = stop.__context__
    while exc is not None:
        left = exc.__traceback__
        if isinstance(exc, _PULL_FAILS) and left is not None and left.tb_frame.f_code in pulls:
            return exc
        exc = exc.__context__
    return None


#: ``wfpy models pull NAME --host H`` of a model.
_HOST_WITH_A_MODEL: _Failure = (
    "refused",
    "--host goes with a LoRA: a model is pulled into the cache of the "
    "host its [models.*] table names",
    {},
)
#: ``wfpy models pull NAME --model M`` of a model.
_MODEL_WITH_A_MODEL: _Failure = (
    "refused",
    "--model goes with a LoRA: it names the model the LoRA is for",
    {},
)
#: ``wfpy models pull NAME --variant V`` of a LoRA.
_VARIANT_WITH_A_LORA: _Failure = (
    "refused",
    "--variant goes with a model: a LoRA has no variant",
    {},
)


def _pulled(
    args: argparse.Namespace,
    lora: bool,
    lines: _PullJson | None,
    writer: LineWriter,
    watch: Callable[[dict[str, Any]], None],
) -> dict[str, Any]:
    """The pull itself, of a LoRA or a model, or with ``--discard`` the
    removal of what one that did not finish had kept: the host's reply."""
    from wfpy._generation_runtime import lora_host, model_of_a_lora, pull_lora, pull_model

    how: dict[str, Any] = {"workspace": args.workspace, "revision": args.revision}
    how.update({"host": args.host, "model": args.model} if lora else {"variant": args.variant})
    if lines is not None:
        of = args.model or (model_of_a_lora(args.name, args.workspace, args.host) if lora else None)
        lines.host = (
            lora_host(args.workspace, args.host, of).name
            if lora
            else _model_host_name(args.name, args.workspace)
        )
    pull = pull_lora if lora else pull_model
    if getattr(args, "discard", False):
        return pull(args.name, **how, download=False, discard=True)
    progress = lines.event if lines is not None else None
    return pull(args.name, **how, say=say, progress=progress, watch=watch, writer=writer)


def _pull_ended_said(
    args: argparse.Namespace, reply: dict[str, Any], lines: _PullJson | None
) -> None:
    """The last line of a pull, or of ``--discard``, that did what was asked."""
    name = args.name
    if getattr(args, "discard", False):
        _discarded_said(name, reply, lines)
    elif lines is not None:
        lines.done(reply)
    elif reply.get("nothingToPull"):
        print(f"{name}: the {reply['engine']} engine downloads nothing")
    elif reply.get("byItsEngine"):
        what = "downloaded" if reply.get("downloaded") else "on this machine already"
        print(f"{name}: {what}" + (f", in {reply['path']}" if reply.get("path") else ""))
    else:
        from wfpy._generation_runtime import _size

        what = "pulled" if reply.get("downloaded") else "in the cache already"
        files, size = int(reply.get("files") or 0), int(reply.get("bytes") or 0)
        said = f"{files} files, {size / (1024 * 1024):,.0f} MB"
        if reply.get("listed"):
            said = f"{files} file{'s' if files != 1 else ''}, {_size(size)}"
        print(f"{name}: {what}: {said}, in {reply.get('path')}")
    # Here, not by the interpreter's exit: a Ctrl-C ends this wait.
    flush_stdout()


def _pull_stopped_said(kept: tuple[int, int] | None, *, by_its_engine: bool) -> str:
    """The line of a pull stopped, with what its download kept on disk."""
    from wfpy._generation_runtime import _size

    in_flight, size = ",", ""
    if kept is not None and kept[0]:
        size = f"{_size(kept[0])} of {kept[1]} file{'s' if kept[1] != 1 else ''}"
        in_flight = f", with {size} in flight,"
    if by_its_engine:
        again = "A later pull starts again, or goes on from what the engine kept"
        if size:
            again = f"{size} is kept, and a later pull goes on from it"
        return f"interrupted: the download was stopped. {again}"
    return (
        "interrupted: the download was stopped. The files it completed stay in the cache"
        f"{in_flight} and a later pull goes on from them"
    )


def _kept_on_disk(where: dict[str, Any]) -> tuple[int, int] | None:
    """The bytes the partial files of a stopped download hold, and their
    count, read from the disk once the download has ended (a stop waits for
    its end): of files an engine lists from their store (``look``), of every
    other by the names its engine gave (``keeps``); None where it gave none."""
    if where.get("look") is not None:
        found = where["look"]()
        return int(found["bytesKept"]), int(found["partialsKept"])
    kept = [_kept_in(folder, pattern) for folder, pattern in sorted(where.get("keeps") or ())]
    return (sum(size for size, _ in kept), sum(n for _, n in kept)) if kept else None


def _kept_in(folder: str, pattern: str) -> tuple[int, int]:
    """The bytes and the count of the files of ``pattern`` (``*.`` and an
    ending) in ``folder`` and below it, or of the one ``pattern`` names in
    it, no link followed."""
    size = count = 0
    one = "*" not in pattern
    for root, _, names in [(folder, [], [pattern])] if one else os.walk(folder):
        for name in names:
            path = os.path.join(root, name)
            if (one or name.endswith(pattern[1:])) and not os.path.islink(path):
                try:
                    size, count = size + os.path.getsize(path), count + 1
                except OSError:
                    pass  # it went meanwhile
    return size, count


def _discarded_said(name: str, reply: dict[str, Any], lines: _PullJson | None) -> None:
    """``wfpy models pull --discard``: what was removed, or that nothing was."""
    from wfpy._generation_runtime import _size

    gone = reply.get("discarded") or {}
    partials, size = int(gone.get("partialsKept") or 0), int(gone.get("bytesKept") or 0)
    if lines is not None:
        if reply.get("byItsEngine"):
            lines.engine = {"engine": str(reply["engine"])}
        lines.line("end", outcome="discarded", partialsKept=partials, bytesKept=size)
        return
    unchecked = (
        " (whether a pull of it was in flight is not checked on Windows)"
        if os.name == "nt" and not reply.get("listed") and not reply.get("byItsEngine")
        else ""
    )
    if reply.get("byItsEngine"):
        in_files = f"{partials} file{'s' if partials != 1 else ''}"
        said = f"removed what a stopped download left: {_size(size)} in {in_files}"
        print(f"{name}: {said if gone else 'no stopped download left anything: nothing to remove'}")
        return
    if not gone:
        print(f"{name}: no download of wfpy's that did not finish: nothing to remove{unchecked}")
        return
    print(
        f"{name}: removed what the download that did not finish had kept: {_size(size)} of "
        f"{partials} file{'s' if partials != 1 else ''} in flight"
        f"{'' if reply.get('listed') else ', and its note'}{unchecked}"
    )


def _model_host_name(name: str, workspace: str) -> str | None:
    """The host a model's table names, for the ``start`` line; None where
    the name is no table (a hub id: the default host)."""
    from wfpy import connectors

    try:
        table = connectors.load_models(workspace).get(name)
    except ValueError:
        return None
    return table.host if table is not None else "default"


def _is_lora(name: str, workspace: str) -> bool:
    """Whether ``wfpy models pull NAME`` names a LoRA: a ``[loras.*]`` table
    of that name, and no ``[models.*]`` one (``--lora`` says it of any)."""
    from wfpy import connectors

    try:
        return name in connectors.load_loras(workspace) and (
            name not in connectors.load_models(workspace)
        )
    except ValueError:
        return False


#: What `wfpy models list --check` says of a model, by its state.
_CHECK_SAID = {
    "ready": "in the cache",
    "not-cached": "not in the cache",
    "refused": "in the cache, and refused",
    "no-host": "not checked: its host cannot start",
    "no-engine": "not checked: its engine cannot be used",
    "unchecked": "not checked",
    # A server's model (engine = "http"), asked for its list of models.
    "served": "served",
    "not-served": "not in the server's list of models",
    "unlisted": "the server answers, and gives no list of models",
    "unreachable": "the server cannot be reached",
    "no-key": "no key",
}

#: The states of a LoRA's folder or file (`_models_needed.lora_on_disk`).
_FOUND_SAID = {"ready": "found", "not-cached": "not found", "refused": "found, and refused"}


def _placed_checked(table: Any, workspace: str) -> dict[str, Any]:
    """The state of a model whose files were placed by hand, read for their
    hash by its host; how far that is goes to stderr."""
    import types

    from wfpy._generation_runtime import resolve
    from wfpy._model_host_client import REGISTRY, Generations
    from wfpy._models_needed import placed_checked

    try:
        host = resolve(types.SimpleNamespace(model=table.name), {"source_path": workspace}).host
    except ValueError as exc:
        return {"state": "unchecked", "ready": False, "cached": None, "reason": str(exc)}
    with _lines_beside() as lines:
        say_line = functools.partial(_on_stderr, lines)
        REGISTRY.run_started()
        try:
            return placed_checked(
                table, host, Generations(), prefix=table.name, say_line=say_line
            )
        finally:
            REGISTRY.run_finished()


def _looked_for(name: str, workspace: str, lora: Any = None) -> dict[str, Any]:
    """The state of a model that its engine finds itself, or of a LoRA for it:
    by wfpy's note, else by the engine's own look, asked of its host
    (`_engine_look`)."""
    from wfpy._engine_look import of_table
    from wfpy._engines import EngineRefused
    from wfpy._generation_runtime import look_for_a_lora
    from wfpy._model_host_client import REGISTRY, Generations

    try:
        if lora is None:
            look = of_table(name, workspace)
        else:
            look = look_for_a_lora(name, lora, workspace)[1] or of_table(name, workspace)
    except ValueError as exc:
        state = "no-engine" if isinstance(exc, EngineRefused) else "unchecked"
        return {"state": state, "ready": False, "cached": None, "reason": str(exc)}
    found = look.without_a_host()
    if found is not None:
        return found
    REGISTRY.run_started()
    try:
        return look.asked(Generations())
    finally:
        REGISTRY.run_finished()


def _model_check(row: dict[str, Any], workspace: str, looking: Any) -> dict[str, Any]:
    """Whether a model of `wfpy models list --check` would load, as its engine's
    look says it, a table being no agent. ``state`` is a key of
    ``_CHECK_SAID``; ``ready`` whether a run would load it. ``looking`` says
    which model it is at, but for a check that says its own lines."""
    from wfpy import connectors


    def said(state: str, reason: str, cached: bool | None = None) -> dict[str, Any]:
        return {"state": state, "ready": state == "ready", "cached": cached, "reason": reason}

    if row.get("engineMissing"):
        return said("no-engine", str(row["reason"]))
    if row["engine"] == "http":
        from wfpy._http_media_runtime import check_served

        try:
            state, ready, reason = check_served(row["name"], workspace)
        except connectors.Told as held:
            # Its key may not be sent there, and the server was not asked.
            return {**said("no-key", held.reason), "fix": held.fix.splitlines()}
        return {"state": state, "ready": ready, "cached": None, "reason": reason}
    from wfpy._engine_look import looks
    from wfpy._generation_runtime import nothing_to_pull, on_disk

    table = connectors.load_models(workspace).get(str(row["name"]))
    if table is None or looks(table):
        return _looked_for(str(row["name"]), workspace)
    host = connectors.load_hosts(workspace).get(str(row["host"]))
    found = on_disk(table, host or connectors.HostTable(name=str(row["host"])))
    if found is not None and found.pop("placed", 0):
        looking.entry(None)
        found.update(_placed_checked(table, workspace))
    return found or said("ready", str(nothing_to_pull(table)), True)


def _unfinished_said(row: dict[str, Any]) -> str:
    """A download that did not finish, as `wfpy models list --check` says it,
    with the commands that go on from it or remove it; none where wfpy
    downloads nothing whatever allows it, whose ``fix`` says what to do."""
    from wfpy._generation_runtime import _size

    name, unfinished = row["name"], row["unfinished"]
    sizes = f"{_size(unfinished.get('bytesHave'))} of {_size(unfinished.get('bytesTotal'))}"
    if "filesTotal" not in unfinished:
        # As an engine's own look says it, whose files wfpy does not download.
        return f"its download did not finish: {sizes} are here"
    if unfinished.get("sizesUnknown"):
        sizes += f", {unfinished['sizesUnknown']} files of a size the hub did not give"
    if unfinished.get("bytesKept"):
        partials = int(unfinished.get("partialsKept") or 0)
        sizes += (
            f", and {_size(unfinished['bytesKept'])} of {partials} file"
            f"{'s' if partials != 1 else ''} in flight, kept to go on from"
        )
    # Files an engine lists have no note of when their download began.
    began = f" begun at {unfinished['startedAt']}" if "startedAt" in unfinished else ""
    said = (
        f"the download{began} did not finish: "
        f"{unfinished.get('filesHave')} of {unfinished.get('filesTotal')} files, {sizes}"
    )
    if row.get("fix"):
        return said
    return (
        f"{said}; `wfpy models pull {name}` fetches the rest"
        + (
            f", and `wfpy models pull {name} --discard` removes what was kept"
            if unfinished.get("bytesKept")
            else ""
        )
    )


def _lora_check(row: dict[str, Any], workspace: str) -> dict[str, Any]:
    """Whether a LoRA of `wfpy models list --check` is where `wfpy models pull
    --lora` puts it, as the engine of its model says
    (``_generation_runtime.model_of_a_lora``): the states of
    ``_model_check``."""
    from wfpy import connectors
    from wfpy._generation_runtime import pull_lora
    from wfpy._models_needed import asked, lora_said

    path = Path(str(row["model"]))
    if path.is_absolute():
        return lora_said(path, row.get("weightName"))
    if row["forModel"]:
        lora = connectors.load_loras(workspace)[row["name"]]
        return _looked_for(row["forModel"], workspace, lora)
    return asked(lambda: pull_lora(row["name"], workspace=workspace, download=False))


def cmd_skills(args: argparse.Namespace) -> None:
    """Execute the 'skills' sub-command: the skills and agent presets a run
    of the file started here finds, with this environment.

    The answer is the runtime's own lookup (`_agent_skill_lookup`), so an
    editor that runs it with the command it runs workflows with, from the
    directory it runs them in, offers what the run will find. The file is
    not loaded.
    """
    import json as _json
    from types import SimpleNamespace

    from wfpy._agent_prompt_runtime import _project_top_outside_a_repository, _workflow_dir
    from wfpy._agent_skill_lookup import agent_skill_lookup

    if args.file in SHIPPED_SKILLS_COMMANDS:
        cmd_shipped_skills(args)
        return
    if args.skill:
        print("Error: a skill's name goes with 'path', not with a workflow file", file=sys.stderr)
        sys.exit(2)
    if args.scope or args.workspace or args.force:
        print(
            "Error: --scope, --workspace and --force go with 'install', not with a workflow file",
            file=sys.stderr,
        )
        sys.exit(2)
    if not Path(args.file).is_file():
        print(f"Error: no such file: {args.file}", file=sys.stderr)
        sys.exit(1)
    lookup = agent_skill_lookup(args.file)
    if args.json:
        print(_json.dumps(lookup, indent=1))
        return
    print(f"{'skill':<24} {'folder':<20} directory")
    for skill in lookup["skills"]:
        problem = f"  ({skill['problem']})" if skill["problem"] else ""
        print(f"{skill['name']:<24} {skill['folder']:<20} {skill['dir']}{problem}")
    print(f"\n{'preset':<24} {'folder':<20} file")
    for preset in lookup["presets"]:
        problem = f"  ({preset['problem']})" if preset["problem"] else ""
        print(f"{preset['name']:<24} {preset['folder']:<20} {preset['path']}{problem}")
    repository = lookup["repository"]
    if repository is None:
        # The lookup's own helpers, so the table cannot say a top the
        # lookup did not use.
        cwd = Path(lookup["cwd"])
        plan = SimpleNamespace(source_path=lookup["workflow"], work_dir=None)
        top = _project_top_outside_a_repository(_workflow_dir(plan, cwd), cwd)
        repository = f"none (the project's top: {top})"
    print(f"\nworking directory: {lookup['cwd']}  repository: {repository}")


def cmd_templates(args: argparse.Namespace) -> None:
    """Execute the 'templates' sub-command: the templates a class of a kind
    can be made from, for a workflow file (`wfpy.type_templates`), nearest first.
    The files are read, not imported, and the workflow file is not loaded."""
    import json as _json

    from wfpy.rewrite import TASK_TYPE_KINDS
    from wfpy.type_templates import lookup

    if args.kind not in TASK_TYPE_KINDS:
        print(f"Error: --kind is one of {', '.join(TASK_TYPE_KINDS)}", file=sys.stderr)
        sys.exit(2)
    where = args.file if args.file is not None else Path.cwd()
    found = lookup(args.kind, where)
    if args.json:
        print(_json.dumps(found, indent=1))
        return
    print(f"{'template':<20} {'class':<16} {'folder':<10} label")
    for template in found["templates"]:
        problem = f"  (cannot be used: {template['problem']})" if template["problem"] else ""
        shadows = f"  (hides {', '.join(template['shadows'])})" if template["shadows"] else ""
        print(
            f"{template['id']:<20} {template['className'] or '-':<16} {template['folder']:<10} "
            f"{template['label']}{shadows}{problem}"
        )
    print()
    for root in found["roots"]:
        missing = "" if root["exists"] else "  (none)"
        print(f"{root['folder']:<10} {root['path']}{missing}")


def cmd_plan(args: argparse.Namespace) -> None:
    """Execute the 'plan' sub-command — export plan JSON. A workflow wfpy
    refuses is one ``Error:`` line and exit 1, as ``wfpy run`` says it, where
    it is not drawn with the error on it (``--best-effort``)."""
    try:
        _plan(args)
    except Exception as exc:
        _end_if_told(exc, getattr(args, "verbose", False))
        raise


def _plan(args: argparse.Namespace) -> None:
    from wfpy.runner import build_plan, export_plan_json, _build_workflow_graph
    from wfpy.graph import export_graph_json
    from wfpy.partial import build_partial_graph

    try:
        module = _load_module(args.file)
    except Exception as exc:
        # A file that does not import, or does not parse, has no graph to
        # ask the runtime for. `--best-effort` draws it from the source, with
        # the error at its line; without it the error is the answer.
        if not (
            getattr(args, "format", "plan") == "graph"
            and getattr(args, "best_effort", False)
            and Path(args.file).is_file()
        ):
            if isinstance(exc, SourceNotImported):
                print(f"Error: {exc}", file=sys.stderr)
                sys.exit(1)
            raise
        if args.workflow:
            # A name the file has nowhere is no workflow of it, importable or not.
            from wfpy._static_plan import may_hold_workflow

            if not may_hold_workflow(args.file, args.workflow):
                print(f"Error: workflow {args.workflow!r} not found.", file=sys.stderr)
                sys.exit(1)
        plan_json = build_partial_graph(args.file, args.workflow, exc, imports=False)
        _write_plan_json(plan_json, args.output)
        return
    workflows = _find_workflows(module)

    # A diagram drill-down into a workflow a factory builds names that
    # workflow, which is no module attribute until the factory is called.
    factory = None
    if (
        getattr(args, "format", "plan") == "graph"
        and getattr(args, "best_effort", False)
        and args.workflow
        and args.workflow not in workflows
    ):
        factory = _find_workflow_factory(module, args.file, args.workflow)

    if not workflows and factory is None:
        print(f"Error: no @workflow found in {args.file}", file=sys.stderr)
        sys.exit(1)

    if factory is not None:
        try:
            wf_def = _elaborate_factory_for_display(factory)._wfpy_workflow
            plan_json = export_graph_json(_build_workflow_graph(wf_def))
        except Exception as exc:
            plan_json = build_partial_graph(args.file, args.workflow, exc)
        _write_plan_json(plan_json, args.output)
        return

    if args.workflow:
        target = workflows.get(args.workflow)
        if target is None:
            print(f"Error: workflow {args.workflow!r} not found.", file=sys.stderr)
            sys.exit(1)
    else:
        target = _workflow_to_draw(module, workflows)

    wf_def = target._wfpy_workflow
    if getattr(args, "format", "plan") == "graph":
        try:
            if getattr(args, "hierarchy", False):
                from wfpy._hierarchy_export import export_hierarchy

                plan_json = export_hierarchy(wf_def, str(Path(args.file).resolve()))
            else:
                graph = _build_workflow_graph(wf_def)
                plan_json = export_graph_json(graph)
        except Exception as exc:
            if not getattr(args, "best_effort", False):
                raise
            plan_json = build_partial_graph(args.file, args.workflow, exc)
    else:
        graph = _build_workflow_graph(wf_def)
        plan = build_plan(graph, wf_def)
        plan_json = export_plan_json(plan)

    _write_plan_json(plan_json, args.output)


def _write_plan_json(plan_json: Any, out_path: str | None) -> None:
    if out_path:
        Path(out_path).write_text(json.dumps(plan_json, indent=2))
        print(f"Plan written to {out_path}")
    else:
        print(json.dumps(plan_json, indent=2))


def _find_workflow_factory(module: Any, file_path: str, workflow_name: str) -> Any | None:
    """The module-level function whose body defines ``@workflow workflow_name``.

    Found in the source rather than by calling anything: only a function that
    visibly builds that workflow is a factory worth calling. A file wfpy's
    reading of source cannot read, which Python imported, is read as UTF-8
    (`_source_bytes.lenient_text`).
    """
    import ast
    import inspect

    def is_workflow_decorator(decorator: ast.expr) -> bool:
        target = decorator.func if isinstance(decorator, ast.Call) else decorator
        return (isinstance(target, ast.Name) and target.id == "workflow") or (
            isinstance(target, ast.Attribute) and target.attr == "workflow"
        )

    tree = ast.parse(lenient_text(file_path)[0])
    for fn in tree.body:
        if not isinstance(fn, ast.FunctionDef):
            continue
        for node in ast.walk(fn):
            if (
                node is not fn
                and isinstance(node, ast.FunctionDef)
                and node.name == workflow_name
                and any(is_workflow_decorator(d) for d in node.decorator_list)
            ):
                factory = getattr(module, fn.name, None)
                return factory if inspect.isfunction(factory) else None
    return None


def _elaborate_factory_for_display(factory: Any) -> Any:
    """Call a workflow factory so the workflow it returns can be drawn.

    A diagram drill-down has no arguments to give it: parameters keep their
    defaults and the rest get ``<name>`` placeholders. For ``plan --format
    graph --best-effort`` only -- a workflow built this way is for looking
    at, never for running.
    """
    import inspect

    kwargs: dict[str, Any] = {}
    for param in inspect.signature(factory).parameters.values():
        if param.kind in (param.VAR_POSITIONAL, param.VAR_KEYWORD) or param.default is not param.empty:
            continue
        if param.kind is param.POSITIONAL_ONLY:
            raise TypeError(
                f"{factory.__name__}(): positional-only parameter {param.name!r} has no default"
            )
        kwargs[param.name] = f"<{param.name}>"
    target = factory(**kwargs)
    from wfpy.core import WorkflowDef

    if not isinstance(getattr(target, "_wfpy_workflow", None), WorkflowDef):
        raise TypeError(f"{factory.__name__}() did not return a @workflow")
    return target


def main() -> None:
    """CLI entry point."""
    interrupts = _Interrupts.of_main()
    parser = argparse.ArgumentParser(
        prog="wfpy",
        description="wfpy — Pythonic agentic workflows on actor-dataflow semantics",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # ── run ──
    run_parser = subparsers.add_parser("run", help="Run a workflow")
    run_parser.add_argument("file", help="Python file containing @workflow definitions")
    run_parser.add_argument("--workflow", "-w", help="Name of the workflow to run")
    run_parser.add_argument(
        "--input",
        "-i",
        action="append",
        help="Input values as key=value (can be repeated)",
    )
    run_parser.add_argument("--out-dir", "-o", default="./wf-out", help="Base output directory")
    run_parser.add_argument("--run-id", default=None, help="Override auto-generated run ID")
    run_parser.add_argument(
        "--work-dir", default=None, help="Explicit temp working directory (not cleaned up)"
    )
    run_parser.add_argument(
        "--keep-work-dir", action="store_true", help="Keep auto-created temp dir after run"
    )
    run_parser.add_argument(
        "--agent-tool-auth",
        default=None,
        choices=["deny-all", "allow-all", "policy"],
        help="Agent tool authorization mode",
    )
    run_parser.add_argument("--agent-tools", action="store_true", help="Enable agent tool calling")
    run_parser.add_argument(
        "--agent-tool-registry",
        default=None,
        help="Path to agent-tools.json for MCP tool discovery (auto-discovered from source dir with --agent-tools)",
    )
    run_parser.add_argument(
        "--agent-tool-policy",
        default=None,
        help="Path to agent tool policy JSON file (for --agent-tool-auth=policy)",
    )
    run_parser.add_argument(
        "--agent-tool-timeout-ms",
        type=int,
        default=30_000,
        help="Timeout for agent tool execution (ms)",
    )
    run_parser.add_argument(
        "--agent-stream", action="store_true", help="Enable streaming for agent LLM calls"
    )
    run_parser.add_argument(
        "--interactive",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Allow @agent(ask_user=True) agents to prompt for input at the terminal "
        "(default: autodetect a TTY). Use --no-interactive to force headless behavior.",
    )
    run_parser.add_argument(
        "--elicit-timeout-ms",
        type=int,
        default=600_000,
        help="Max time to wait for a user's reply to an agent question (ms)",
    )
    run_parser.add_argument(
        "--elicit-default",
        default=None,
        help="In non-interactive runs, answer agent questions with this fixed text "
        "instead of degrading gracefully",
    )
    run_parser.add_argument(
        "--elicit-require",
        action="store_true",
        help="Fail the run if an agent asks the user but no answer source is available "
        "(instead of proceeding gracefully)",
    )
    run_parser.add_argument(
        "--resume-chat-from",
        default=None,
        help="Path to a prior run.wf-run.json: every stateful agent of the top "
        "workflow takes back the conversation the record holds for it. The record "
        "holds no agent of a nested workflow, and none is restored",
    )
    run_parser.add_argument(
        "--validate",
        default=None,
        choices=["off", "warn", "enforce"],
        help="Port validation mode (default: enforce)",
    )
    run_parser.add_argument(
        "--queue-trace",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Write run.wf-queues.json (default: enabled, use --no-queue-trace to disable)",
    )
    run_parser.add_argument(
        "--keep-intermediates",
        action="store_true",
        help="Copy workDir to runOutDir/work/ for debugging",
    )
    run_parser.add_argument(
        "--agent-debug",
        action="store_true",
        help="Write agent request/response artifacts to agent-debug/",
    )
    run_parser.add_argument(
        "--agent-cli-tools-mode",
        default=None,
        choices=["wfpy-none", "native"],
        help="CLI tools mode for non-http transports",
    )
    run_parser.add_argument(
        "--agent-cli-opencode-command",
        default=None,
        help="Override OpenCode CLI command/executable",
    )
    run_parser.add_argument(
        "--agent-cli-acp-command",
        default=None,
        help="The ACP agent's command line for the opencode-acp transport, e.g. "
        "'claude-agent-acp' (default: the OpenCode command's acp subcommand)",
    )
    run_parser.add_argument(
        "--acp-connector",
        default=None,
        help="The ACP connector an agent on the acp transport spawns when it names none "
        "(`wfpy connectors` lists them). Default: OpenCode, with the [connectors.opencode] "
        "table of a connectors file when one has it, else on its own configuration",
    )
    run_parser.add_argument(
        "--acp-stuck-timeout-ms",
        type=int,
        default=None,
        help="How long an ACP agent may stream nothing before the window counts as "
        "silent (default 300000). --acp-stuck-retries silent windows in a row cancel "
        "the turn, so the two together have to outlast the longest silent tool call "
        "the agent makes (a compile or a device run that streams nothing looks "
        "stuck). Overrides a connector's stuck_timeout_ms",
    )
    run_parser.add_argument(
        "--acp-stuck-retries",
        type=int,
        default=None,
        help="How many silent windows in a row an ACP turn may have before it is "
        "cancelled (default 5). Overrides a connector's stuck_retries",
    )
    run_parser.add_argument(
        "--elicit-socket",
        default=None,
        help="A Unix socket on which an IDE or a harness answers the agents' questions and "
        "permission requests, one JSON object a line (wfpy._elicitation_runtime)",
    )
    run_parser.add_argument(
        "--agent-cli-acp-permissions",
        default=None,
        choices=["allow", "reject"],
        help="What an ACP agent's permission requests get when no user answers them "
        "(an agent with ask_permissions=True puts them to the user); default allow",
    )
    run_parser.add_argument(
        "--agent-cli-opencode-args", default=None, help="Extra arguments for OpenCode CLI backend"
    )
    run_parser.add_argument(
        "--agent-cli-opencode-agent", default=None, help="OpenCode CLI agent profile name"
    )
    run_parser.add_argument(
        "--agent-cli-opencode-native-args",
        default=None,
        help="Extra native-tool arguments for OpenCode backend",
    )
    run_parser.add_argument(
        "--agent-cli-claude-command", default=None, help="Override Claude CLI command/executable"
    )
    run_parser.add_argument(
        "--agent-cli-claude-args", default=None, help="Extra arguments for Claude CLI backend"
    )
    run_parser.add_argument(
        "--agent-cli-claude-agent", default=None, help="Claude CLI agent profile name"
    )
    run_parser.add_argument(
        "--agent-cli-claude-native-args",
        default=None,
        help="Extra native-tool arguments for Claude backend",
    )
    run_parser.add_argument(
        "--agent-cli-codex-command", default=None, help="Override Codex CLI command/executable"
    )
    run_parser.add_argument(
        "--agent-cli-codex-args", default=None, help="Extra arguments for Codex CLI backend"
    )
    run_parser.add_argument(
        "--agent-cli-codex-subcommand",
        default=None,
        help="Codex CLI subcommand inserted before prompt (default: exec, the "
        "non-interactive command, unless the command or its args name it; '' for none)",
    )
    run_parser.add_argument(
        "--agent-cli-codex-native-args",
        default=None,
        help="Extra native-tool arguments for Codex backend",
    )
    run_parser.add_argument(
        "--skill-hook-auth",
        default=None,
        choices=["deny-all", "allow-all", "policy"],
        help="Skill hook authorization mode (default: policy)",
    )
    run_parser.add_argument(
        "--skill-hook-policy", default=None, help="Path to skill hook policy JSON file"
    )
    run_parser.add_argument(
        "--context-mode",
        default=None,
        choices=["off", "scoped", "full"],
        help="Shared context mode (default: scoped)",
    )
    run_parser.add_argument(
        "--context-budget", type=int, default=None, help="Shared context budget hint"
    )
    run_parser.add_argument(
        "--context-summarize",
        default=None,
        choices=["on", "off"],
        help="Shared context summarization mode",
    )
    run_parser.add_argument(
        "--resume-context-from",
        default=None,
        help="Path to prior run.wf-context.json for context restore",
    )
    run_parser.add_argument(
        "--resume-from",
        default=None,
        help="Continue a run that failed or was stopped: its run directory, or "
        "its run.wf-checkpoint.json. Every firing that ended is kept: from its "
        "checkpoint, or, where it has none (a stop at once), from its journal. "
        "Takes no --input: the run carries on with its own, and its record says "
        "them. The resumed run's folder goes in --out-dir: the line a stopped run "
        "prints names the stopped run's.",
    )
    run_parser.add_argument(
        "--at-step",
        type=int,
        default=None,
        help="With --resume-from: run that run again from this step of its queue "
        "trace (the step the IDE's stepper shows) instead of continuing it. The "
        "firings its first steps hold are replayed, not run; every other runs, "
        "with the code as it is now. 0 is the run's start.",
    )
    run_parser.add_argument(
        "--allow-model-download",
        action="store_true",
        help="Let this run download a generation agent's model that is not in its host's "
        "Hugging Face cache (safetensors only, no token unless the model's table names "
        "token_env). Without it a model must be in the cache: `wfpy models pull`, or "
        "download = true in its [models.*] table",
    )
    run_parser.add_argument(
        "--allow-missing-models",
        action="store_true",
        help="Start the run even where a model or a LoRA its generation agents name is not "
        "in its host's cache and the run may not download it (`wfpy models needed` says "
        "which): a firing that needs one fails as before. Without it such a run is refused "
        "before it starts",
    )
    run_parser.add_argument("--verbose", "-v", action="store_true", help="Verbose logging")
    # The parser goes with the arguments: the line that resumes a stopped run
    # gives the options it read (`_resume_options`).
    run_parser.set_defaults(func=cmd_run, _run_parser=run_parser)

    # ── plan ──
    plan_parser = subparsers.add_parser("plan", help="Export execution plan as JSON")
    plan_parser.add_argument("file", help="Python file containing @workflow definitions")
    plan_parser.add_argument("--workflow", "-w", help="Name of the workflow to export")
    plan_parser.add_argument("--output", "-o", help="Output file path (default: stdout)")
    plan_parser.add_argument(
        "--format",
        choices=["plan", "graph"],
        default="plan",
        help="Export format: execution plan (plan) or diagram graph IR (graph)",
    )
    plan_parser.add_argument(
        "--best-effort",
        action="store_true",
        help="Return a partial graph on errors, also for a file that does not import "
        "or parse: it is then drawn from the source (graph format only)",
    )
    plan_parser.add_argument(
        "--hierarchy",
        action="store_true",
        help="With --format graph: also export every nested workflow instance, "
        "elaborated as its parent built it, under 'hierarchy'",
    )
    plan_parser.set_defaults(func=cmd_plan)

    # ── connectors ──
    connectors_parser = subparsers.add_parser(
        "connectors", help="List the ACP connectors: discovered on the PATH, the user's, the workspace's"
    )
    connectors_parser.add_argument("--workspace", default=".", help="A path inside the workspace (default: .)")
    connectors_parser.add_argument("--json", action="store_true", help="One JSON list instead of a table")
    connectors_parser.set_defaults(func=cmd_connectors)

    # ── engines ──
    engines_parser = subparsers.add_parser(
        "engines",
        help="List the engines that run a project's models, start a new one, or check one",
    )
    engines_sub = engines_parser.add_subparsers(dest="engines_command", required=True)
    engines_list = engines_sub.add_parser(
        "list",
        help="The engines a project can use: what each makes, from what, and where it is",
    )
    engines_list.add_argument(
        "--workspace", default=".", help="A path inside the workspace (default: .)"
    )
    engines_list.add_argument(
        "--json", action="store_true", help="One JSON object instead of lines"
    )
    engines_new = engines_sub.add_parser(
        "new",
        help="Write a first engine that works, to change into yours, and say how to use it",
    )
    engines_new.add_argument("name", help="Its name, as a model's table will give it")
    engines_new.add_argument(
        "--kind",
        choices=["image", "video", "audio"],
        default="audio",
        help="What it makes (default: audio)",
    )
    engines_new.add_argument(
        "--dir", default="engines", help="The folder its own folder goes in (default: engines)"
    )
    engines_check = engines_sub.add_parser(
        "check",
        help="Test an engine: its two files, and with --real its model too",
        description="Test an engine: every mistake of its engine.toml with its line, and "
        "whether its code loads. With --real, the model is loaded and makes a few small "
        "files. wfpy downloads nothing for it. The exit status is 1 where a check failed.",
    )
    engines_check.add_argument(
        "engine",
        metavar="NAME or FOLDER",
        help="The engine: its name in this project, or its folder",
    )
    engines_check.add_argument(
        "--real", action="store_true", help="Load the model, and make a few small files with it"
    )
    engines_check.add_argument(
        "--model",
        default=None,
        help="With --real: which model, a [models.*] table or a model the engine lists",
    )
    engines_check.add_argument(
        "--host",
        default=None,
        help="The [hosts.*] table to run it on (default: the model's own)",
    )
    engines_check.add_argument(
        "--input",
        action="append",
        default=[],
        metavar="ROLE=FILE",
        help="With --real: a file of yours in place of the one the check makes, video=, sound=, "
        "reference= or mask= (can be repeated)",
    )
    engines_check.add_argument(
        "--workspace", default=".", help="A path inside the workspace (default: .)"
    )
    engines_check.add_argument(
        "--json", action="store_true", help="One JSON object instead of lines"
    )
    engines_parser.set_defaults(func=cmd_engines)

    # ── models ──
    models_parser = subparsers.add_parser(
        "models",
        help="List the generation models, their hosts and LoRAs, or download a model or a "
        "LoRA into its host's cache",
    )
    models_sub = models_parser.add_subparsers(dest="models_command", required=True)
    models_list = models_sub.add_parser(
        "list",
        help="The [models.*], [hosts.*] and [loras.*] tables a run sees, and the file of each",
    )
    models_list.add_argument(
        "--workspace", default=".", help="A path inside the workspace (default: .)"
    )
    models_list.add_argument(
        "--check",
        action="store_true",
        help="Also say whether each model and LoRA would load: in its host's cache, and safe "
        "to load (starts its host); the exit status is then 1 when one would not",
    )
    models_list.add_argument(
        "--json", action="store_true", help="One JSON object instead of tables"
    )
    models_list.set_defaults(func=cmd_models)
    models_needed = models_sub.add_parser(
        "needed",
        help="What a workflow's generation agents need that is not on this machine: each "
        "model and LoRA, checked in its host's cache",
        description="The models and LoRAs the local generation agents of a workflow name, at "
        "every depth, resolved as a run resolves them and checked as 'list --check' checks "
        "one (starts their hosts): whether each is in its host's cache, whether a run may "
        "download it, and the command that fetches it. The exit status is 1 where a run would "
        "be refused for one (docs/model-downloads.md).",
    )
    models_needed.add_argument("file", help="Python file containing @workflow definitions")
    models_needed.add_argument(
        "--workflow", default=None, help="The workflow to read (as wfpy run's --workflow)"
    )
    models_needed.add_argument(
        "--workspace",
        default=None,
        help="A path inside the workspace whose tables are read (default: the workflow's file)",
    )
    models_needed.add_argument(
        "--json", action="store_true", help="One JSON object instead of lines"
    )
    models_needed.add_argument(
        "--sizes",
        action="store_true",
        help="Also ask the hub what a model or a LoRA not in the cache would fetch (the "
        "network); without it a size never fetched is unknown",
    )
    models_needed.set_defaults(func=cmd_models)
    models_pull = models_sub.add_parser(
        "pull",
        help="Download a model or a LoRA into its host's Hugging Face cache, as a run would "
        "load it",
        description="Download a model, named as an agent's model= names it (a [models.*] "
        "table, or a hub id), into the Hugging Face cache of the host it runs on: "
        "safetensors only, for the table's variant, no token unless the table names "
        "token_env. A folder is not pulled: a run loads it where it is. A [loras.*] "
        "table's name (with no [models.*] table of that name), or any name with --lora, "
        "pulls a LoRA as options['loras'] names it: its safetensors file, into the cache of "
        "the host --host names, or else of the one host the [models.*] tables run on, or as the "
        "engine of its model does: the one --model names, or the one model that can take it.",
    )
    models_pull.add_argument(
        "name", help="A [models.*] or [loras.*] table's name, or a hub id"
    )
    models_pull.add_argument(
        "--lora", action="store_true", help="NAME is a LoRA (a [loras.*] table or a hub id)"
    )
    models_pull.add_argument(
        "--host", default=None, help="The host whose cache a LoRA goes in (a LoRA only)"
    )
    models_pull.add_argument(
        "--model",
        default=None,
        help="The model a LoRA is for (a LoRA only): it goes in the cache of that model's host, "
        "and is downloaded by that model's engine where it downloads its LoRAs itself",
    )
    models_pull.add_argument("--revision", default=None, help="The revision (default: the table's)")
    models_pull.add_argument(
        "--variant",
        default=None,
        help="The variant of the weights, such as fp16 (a model only; default: the table's)",
    )
    models_pull.add_argument(
        "--workspace", default=".", help="A path inside the workspace (default: .)"
    )
    models_pull.add_argument(
        "--discard",
        action="store_true",
        help="Download nothing: remove what a download of the model or LoRA that did not "
        "finish kept (its partial files and its note), for a download nobody will go on with",
    )
    models_pull.add_argument(
        "--json-lines",
        action="store_true",
        help="Say the download as lines of JSON on stdout (start, progress, end), for a program "
        "(docs/model-downloads.md)",
    )
    models_pull.set_defaults(func=cmd_models)
    from wfpy._hub_models import TASKS as _HUB_TASKS

    models_search = models_sub.add_parser(
        "search",
        help="List the hub's diffusers models for some words and a task, most downloaded first, "
        "each with whether wfpy's engine runs it, or the models of another engine (downloads "
        "nothing)",
        description="The Hugging Face hub's public listing of diffusers models for the words "
        "and the task, most downloaded first. Each row says its pipeline class, licence and "
        "whether it is gated, and wfpy's verdict: candidate (its pipeline is one the engine "
        "runs for the task; 'inspect' checks the rest), refused (and why), or unknown. Asked "
        "of a model host, as a run's model is; no weight is fetched, nothing is written "
        "(docs/model-downloads.md).",
    )
    models_search.add_argument("words", nargs="*", help="Words the model's name holds")
    engine_help = (
        "The engine whose models these are (default: diffusers, whose models are on the hub); "
        "'wfpy engines list' lists those of this project"
    )
    models_search.add_argument("--engine", default=None, help=engine_help)
    models_search.add_argument(
        "--task",
        default=None,
        help=f"What the agent makes: {', '.join(_HUB_TASKS)} (default: text-to-image; "
        "image-to-image and inpainting run on a text-to-image model), or a task of --engine",
    )
    models_search.add_argument(
        "--limit", type=int, default=20, help="The most rows (default: 20, at most 100)"
    )
    models_search.add_argument(
        "--workspace", default=".", help="A path inside the workspace (default: .)"
    )
    models_search.add_argument(
        "--host", default=None, help="The host that asks the hub (default: default)"
    )
    models_search.add_argument(
        "--json", action="store_true", help="One JSON object instead of lines"
    )
    models_search.set_defaults(func=cmd_models)
    models_inspect = models_sub.add_parser(
        "inspect",
        help="One hub model's facts: whether wfpy runs it, its size against this machine, its "
        "options, its card, and the [models.*] table to write (downloads nothing)",
        description="Asks the hub of one repository, by a model host, without fetching a "
        "weight: the commit to pin, the pipeline class and wfpy's verdict by the load's own "
        "checks of its model_index.json and files (safetensors only, no code of its own), "
        "licence, gated or not, its variants, what a pull would fetch, a rough verdict on "
        "this machine's memory, the options its call takes, its card (the publisher's text), "
        "and the exact [models.*] lines for .wfpy/connectors.toml. Nothing is written "
        "(docs/model-downloads.md).",
    )
    models_inspect.add_argument(
        "repo", metavar="model", help="A hub repository, org/name, or a model of --engine"
    )
    models_inspect.add_argument("--engine", default=None, help=engine_help)
    models_inspect.add_argument(
        "--revision", default=None, help="A branch, tag or commit (default: main)"
    )
    models_inspect.add_argument(
        "--variant", default=None, help="The weights' variant a load would read (fp16)"
    )
    models_inspect.add_argument(
        "--task",
        default=None,
        help="The form the verdict is for (default: the first the model runs): "
        f"{', '.join(_HUB_TASKS)}, or a task of --engine",
    )
    models_inspect.add_argument(
        "--token-env",
        default=None,
        help="A variable of the host's environment that holds a hub token, for a gated "
        "model, as a table's token_env (default: no token)",
    )
    models_inspect.add_argument(
        "--dtype",
        action="append",
        default=None,
        help="The dtype the weights are counted at and the table says (float16, bfloat16, "
        "float32), or a part's (vae=float32), as on another machine; may be given for each "
        "part (default: the dtype a load takes here)",
    )
    models_inspect.add_argument(
        "--workspace", default=".", help="A path inside the workspace (default: .)"
    )
    models_inspect.add_argument(
        "--host", default=None, help="The host that asks the hub (default: default)"
    )
    models_inspect.add_argument(
        "--json", action="store_true", help="One JSON object instead of lines"
    )
    models_inspect.set_defaults(func=cmd_models)

    # ── skills ──
    skills_parser = subparsers.add_parser(
        "skills",
        help="List the skills and agent presets a run of a workflow started here finds; "
        "or install, locate and list the skills wfpy ships",
        description="With a workflow file: the skills and agent presets a run of it started "
        "here finds. With install, path or list in its place: the Agent Skills wfpy ships "
        "for building a workflow. A file that has one of those names is written ./install.",
    )
    skills_parser.add_argument(
        "file",
        metavar="file | install | path | list",
        help="Python file containing @workflow definitions (not loaded). "
        "install: link the skills wfpy ships where a tool looks for them. "
        "path: print their directory, to use as WF_SKILLS_ROOT, or with a skill's name "
        "that skill's SKILL.md. "
        "list: say which skills wfpy ships",
    )
    skills_parser.add_argument(
        "skill",
        nargs="?",
        default=None,
        help="With path: a skill wfpy ships, whose SKILL.md is printed",
    )
    skills_parser.add_argument(
        "--json", action="store_true", help="With a file: one JSON object instead of a table"
    )
    skills_parser.add_argument(
        "--scope",
        choices=("user", "project"),
        default=None,
        help="With install: user links into ~/.claude/skills (default), "
        "project into <workspace>/.wf/skills",
    )
    skills_parser.add_argument(
        "--workspace", default=None, help="With install --scope project: the workspace (default: .)"
    )
    skills_parser.add_argument(
        "--force", action="store_true", help="With install: replace a link that points elsewhere"
    )
    skills_parser.set_defaults(func=cmd_skills)

    # ── templates ──
    templates_parser = subparsers.add_parser(
        "templates",
        help="List the templates a new class of a kind can be made from: the workspace's, "
        "the user's and wfpy's own, nearest first",
        description="The templates a new class of a kind is made from, for a workflow file: "
        ".wfpy/templates/<kind>/ at the project root, $XDG_CONFIG_HOME/wfpy/templates/<kind>/, "
        "then those wfpy ships. The nearest template of a name wins. The files are read, "
        "not imported.",
    )
    templates_parser.add_argument(
        "file",
        nargs="?",
        default=None,
        help="A workflow file, or any path in its project (default: the current directory)",
    )
    templates_parser.add_argument(
        "--kind", default="agent", help="The decorator of the class: agent (default), task, ..."
    )
    templates_parser.add_argument(
        "--json", action="store_true", help="One JSON object instead of a table"
    )
    templates_parser.set_defaults(func=cmd_templates)

    args = parser.parse_args()
    if interrupts is not None:
        args.interrupts = interrupts
    args.func(args)


if __name__ == "__main__":
    main()
