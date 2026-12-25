"""Workflow instances: a nested workflow answered by a run that already happened.

A workflow that was run and has output boundary ports leaves its outputs in
``run.wf-run.json``. Nesting it with ``child(instance="wf-out/<run>")`` hands
the parent those outputs instead of running the child again, so the node is a
source: it has nothing to wait for and emits each recorded token once.

A child with input boundary ports cannot be an instance — what it emits would
depend on what the parent sends it, and only running it again answers that.

A relative run path is the writing file's. When no run is there, it is
looked for under the roots ``WFPY_RUN_ROOTS`` names, at the same path from
the top of the file's project, then in the repository's other git
worktrees, at the same path from the top of its checkout: a file merged from
one checkout into another names runs that stayed behind, since ``wf-out/``
is not in git, and finds them there.
"""

from __future__ import annotations

import dataclasses
import json
import os
from pathlib import Path
from typing import Any

from wfpy._source_bytes import source_text as read_source_text

RUN_RECORD = "run.wf-run.json"


@dataclasses.dataclass(frozen=True)
class WorkflowInstance:
    """The recorded outputs of one run of a workflow, port → tokens."""

    run_dir: Path
    outputs: dict[str, list[Any]]
    #: The root the run was found under, when it is not the writing file's
    #: checkout (`resolve_instance_path`)
    root: Path | None = None


@dataclasses.dataclass(frozen=True)
class UnresolvedWorkflowInstance:
    """A nested instance whose run could not be read: drawn, never run.

    The parent still elaborates around it, since the node's ports are its
    workflow's, so a graph export draws the node with ``error`` on it, and an
    IDE can offer another run. A run, or the plan it executes, refuses it
    with ``exc``, the error reading the run raised.
    """

    error: str
    exc: Exception


def load_workflow_instance(wf_def: Any, path: str | Path) -> WorkflowInstance:
    """Read the run of *wf_def* at *path* (its run directory or its run record)."""

    name = wf_def.name
    if wf_def.input_names:
        raise TypeError(
            f"{name}(instance=...): an instance has no inputs, but {name} declares "
            f"{', '.join(sorted(wf_def.input_names))}. A workflow fed by its parent "
            "must run again."
        )

    record_path = Path(path).expanduser().resolve()
    if record_path.is_dir():
        record_path = record_path / RUN_RECORD
    if not record_path.is_file():
        raise FileNotFoundError(f"{name}(instance=...): no {RUN_RECORD} at {record_path}")
    try:
        record = json.loads(record_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"{name}(instance=...): cannot read {record_path}: {exc}") from exc

    if not isinstance(record, dict) or not isinstance(record.get("outputs") or {}, dict):
        raise ValueError(f"{name}(instance=...): {record_path} is not a run record")
    if record.get("error"):
        raise ValueError(f"{name}(instance=...): the run at {record_path.parent} failed")
    recorded_name = record.get("workflowName")
    if recorded_name != name:
        raise ValueError(
            f"{name}(instance=...): the run at {record_path.parent} is of "
            f"{recorded_name!r}, not {name!r}"
        )

    recorded = record.get("outputs") or {}
    outputs: dict[str, list[Any]] = {}
    for port in wf_def.output_names:
        value = recorded.get(port)
        if value is None:
            continue  # the run emitted nothing there
        outputs[port] = value if isinstance(value, list) else [value]
    return WorkflowInstance(run_dir=record_path.parent, outputs=outputs)


# ── Where a run is: beside the file, then other roots ───────────────────────

#: The variable naming roots a run may be under besides the writing file's
#: project, separated as ``PATH`` is; a relative one is the project's. Each
#: holds runs at the paths, relative to it, at which the project would.
RUN_ROOTS_VARIABLE = "WFPY_RUN_ROOTS"


def _nearest(start: Path, *markers: str) -> Path | None:
    """The nearest folder at or above *start* that holds one of *markers*."""
    start = start.resolve()
    for folder in (start, *start.parents):
        if any((folder / marker).exists() for marker in markers):
            return folder
    return None


def project_top(start: Path) -> Path | None:
    """The top of *start*'s project: the nearest folder at or above it with
    a ``.git``, a ``pyproject.toml`` or a ``.wfpy``, as `wfpy run` finds it."""
    return _nearest(start, ".git", "pyproject.toml", ".wfpy")


def checkout_top(start: Path) -> Path | None:
    """The top of *start*'s git checkout: the nearest folder with a ``.git``."""
    return _nearest(start, ".git")


def _common_dir(top: Path) -> Path | None:
    """The git directory every worktree of the checkout *top*'s repository
    shares."""
    dot_git = top / ".git"
    if dot_git.is_dir():
        return dot_git.resolve()
    try:
        text = dot_git.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    if not text.startswith("gitdir:"):
        return None
    gitdir = Path(text[len("gitdir:") :].strip())
    if not gitdir.is_absolute():
        gitdir = top / gitdir
    try:
        common = Path((gitdir / "commondir").read_text(encoding="utf-8").strip())
    except OSError:
        # The main worktree of a repository with a separate git directory,
        # or a submodule: its git directory is the repository's own.
        return gitdir.resolve()
    return (common if common.is_absolute() else gitdir / common).resolve()


def _main_worktree(common: Path) -> Path | None:
    """The main worktree of the repository whose git directory is *common*:
    ``core.worktree`` where the configuration names one (a submodule's),
    else the folder holding a git directory called ``.git``. None for a
    bare repository, and where the git directory does not say (a separate
    git directory)."""
    try:
        text = (common / "config").read_text(encoding="utf-8")
    except OSError:
        text = ""
    section, bare, worktree = "", False, ""
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line[0] in "#;":
            continue
        if line.startswith("["):
            section = line.strip("[]").strip().lower()
        elif section == "core" and "=" in line:
            key, _, value = (part.strip() for part in line.partition("="))
            if key.lower() == "bare":
                bare = value.lower() in ("true", "yes", "on", "1")
            elif key.lower() == "worktree":
                worktree = value
    if bare:
        return None
    if worktree:
        folder = Path(worktree)
        return (folder if folder.is_absolute() else common / folder).resolve()
    return common.parent if common.name == ".git" else None


def git_worktrees(top: Path) -> list[Path]:
    """Every checkout of the repository of the checkout *top*, *top* among
    them: the main worktree first, then the others by path. Read from the
    git directory, without running git; a worktree whose folder is gone is
    left out."""
    common = _common_dir(top)
    if common is None:
        return []
    main = _main_worktree(common)
    others: list[Path] = []
    try:
        entries = sorted((common / "worktrees").iterdir())
    except OSError:
        entries = []
    for entry in entries:
        try:
            dot_git = Path((entry / "gitdir").read_text(encoding="utf-8").strip())
        except OSError:
            continue
        if not dot_git.is_absolute():
            dot_git = entry / dot_git
        others.append(dot_git.parent.resolve())
    found = ([main] if main is not None else []) + sorted(others)
    return [folder for folder in found if folder.is_dir()]


def run_roots(start: Path) -> list[tuple[Path, Path]]:
    """Where else a run written in the folder *start* may be: each root with
    the folder of this checkout it stands for. First the roots
    ``WFPY_RUN_ROOTS`` names, in its order, each standing for the top of
    *start*'s project (`project_top`, else *start*); then the repository's
    other worktrees, each standing for the top of *start*'s checkout
    (`checkout_top`)."""
    start = start.resolve()
    pairs: list[tuple[Path, Path]] = []
    project = project_top(start) or start
    for entry in os.environ.get(RUN_ROOTS_VARIABLE, "").split(os.pathsep):
        if entry.strip():
            folder = Path(entry.strip()).expanduser()
            pairs.append(
                ((folder if folder.is_absolute() else project / folder).resolve(), project)
            )
    checkout = checkout_top(start)
    if checkout is not None:
        pairs += [(folder, checkout) for folder in git_worktrees(checkout)]
    roots: list[tuple[Path, Path]] = []
    for root, top in pairs:
        if root != top and all(root != seen for seen, _top in roots):
            roots.append((root, top))
    return roots


def _holds_run(path: Path) -> bool:
    return path.is_file() or (path / RUN_RECORD).is_file()


def resolve_instance_path(
    from_file: Path, run_path: Path, roots: list[tuple[Path, Path]] | None = None
) -> tuple[Path, Path | None, list[Path]]:
    """Where the run *run_path*, as *from_file* writes it, is.

    A relative path is joined to the file's folder. When no run is there,
    it is tried under each of `run_roots` (or *roots*, computed once by a
    caller resolving many), at the same path from the folder that root
    stands for; the first found is taken. Returns the path to read, the root
    it was found under (``None`` beside the file), and the paths tried in
    vain under other roots.
    """
    from_file = from_file.resolve()
    own = Path(os.path.normpath(from_file.parent / run_path))
    if _holds_run(own):
        return own, None, []
    tried: list[Path] = []
    for root, top in run_roots(from_file.parent) if roots is None else roots:
        try:
            relative = own.relative_to(top)
        except ValueError:  # a path out of that folder has no place under the root
            continue
        candidate = root / relative
        if _holds_run(candidate):
            return candidate, root, tried
        tried.append(candidate)
    return own, None, tried


# ── Discovery: the runs in a project that can be nested as an instance ──────

_SKIPPED_DIRS = {"node_modules", "__pycache__", "venv", "dist", "build", "out"}
MAX_DISCOVERED_RUNS = 500


def _declared_workflow_ports(source: Path, name: str) -> tuple[list[str], list[str]] | None:
    """The input and output ports ``@workflow(...)`` declares on *name* in *source*."""
    import ast

    try:
        tree = ast.parse(read_source_text(source))
    except (OSError, SyntaxError, ValueError):
        return None
    for node in tree.body:
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) or node.name != name:
            continue
        for decorator in node.decorator_list:
            call = decorator if isinstance(decorator, ast.Call) else None
            target = call.func if call is not None else decorator
            label = target.id if isinstance(target, ast.Name) else getattr(target, "attr", "")
            if label != "workflow":
                continue
            ports: dict[str, list[str]] = {"inputs": [], "outputs": []}
            for keyword in call.keywords if call is not None else []:
                if keyword.arg in ports and isinstance(keyword.value, ast.Dict):
                    ports[keyword.arg] = [
                        key.value
                        for key in keyword.value.keys
                        if isinstance(key, ast.Constant) and isinstance(key.value, str)
                    ]
            return ports["inputs"], ports["outputs"]
    return None


def import_module_for(target: Path, from_file: Path) -> str | None:
    """The module *from_file* imports *target* as, on the path ``wfpy run`` sets up.

    ``None`` when it is the same file, or when no root on that path holds it.
    """
    from wfpy.cli import _module_search_paths

    target = target.resolve()
    if target == from_file.resolve():
        return None
    for root in _module_search_paths(from_file):
        try:
            parts = target.with_suffix("").relative_to(root).parts
        except ValueError:
            continue
        if parts and all(part.isidentifier() for part in parts):
            return ".".join(parts)
    return None


def _scan_run_records(root: Path) -> list[Path]:
    found: list[Path] = []
    stack = [root]
    while stack and len(found) < MAX_DISCOVERED_RUNS:
        current = stack.pop()
        try:
            entries = sorted(current.iterdir())
        except OSError:
            continue
        for entry in entries:
            if entry.is_dir():
                if not entry.name.startswith(".") and entry.name not in _SKIPPED_DIRS:
                    stack.append(entry)
            elif entry.name == RUN_RECORD:
                found.append(entry)
    return found


def discover_workflow_instances(from_file: str | Path) -> list[dict[str, Any]]:
    """Every run that can be nested in *from_file* as an instance.

    A run qualifies when it finished, the workflow it ran is defined in this
    checkout, and that workflow takes no inputs. The runs of *from_file*'s
    project come first in the search, then those at the same place under
    each of `run_roots`, each offered only where `resolve_instance_path`
    finds it again (a run beside the file hides the same path elsewhere),
    and each run once. Each candidate names the workflow (``type``), the run
    as *from_file* would write it (``value``, relative to its directory: for
    a run under another root, the path the run would have in this checkout,
    which the resolution maps back), what to import (``nodeArgs.importFrom``),
    and ``root`` for a run under another root. Newest first.
    """
    from wfpy.cli import _discover_project_root

    edited = Path(from_file).resolve()
    project = _discover_project_root(edited.parent) or edited.parent
    roots = run_roots(edited.parent)
    places: list[tuple[Path, Path | None, Path | None]] = [(project, None, None)]
    for root, top in roots:
        try:
            places.append((root / project.relative_to(top), root, top))
        except ValueError:
            continue

    seen: set[Path] = set()
    candidates: list[tuple[str, dict[str, Any]]] = []
    for folder, other_root, other_top in places:
        for record_path in _scan_run_records(folder):
            run_dir = record_path.parent.resolve()
            if run_dir in seen:  # a worktree inside the project is searched twice
                continue
            seen.add(run_dir)
            found = _candidate(record_path, edited, folder, other_root, other_top, roots)
            if found is not None:
                candidates.append(found)

    candidates.sort(key=lambda item: item[0], reverse=True)
    return [candidate for _finished, candidate in candidates]


def _below(path: Path, root: Path) -> Path | None:
    """*path* relative to *root*, as found or with its links followed; None
    when neither is below it."""
    for form in (path, path.resolve()):
        try:
            return form.relative_to(root)
        except ValueError:
            continue
    return None


def _candidate(
    record_path: Path,
    edited: Path,
    folder: Path,
    root: Path | None,
    top: Path | None,
    roots: list[tuple[Path, Path]],
) -> tuple[str, dict[str, Any]] | None:
    """The run at *record_path*, found searching *folder*, as a candidate for
    *edited*, with when it finished, or None. *root* is the other root it was
    found under and *top* the folder of this checkout that root stands for;
    both None for *edited*'s own project."""
    try:
        record = json.loads(record_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(record, dict) or record.get("error"):
        return None
    name = record.get("workflowName")
    source = record.get("sourcePath")
    if not isinstance(name, str) or not isinstance(source, str) or not source:
        return None
    source_path = Path(source)
    if not source_path.is_absolute():
        source_path = Path(str(record.get("cwd") or folder)) / source_path
    run_dir = record_path.parent
    written = run_dir
    if root is not None and top is not None:
        # The workflow is the one this checkout defines, at the same place,
        # and the run is written where it would be in this checkout.
        source_below, run_below = _below(source_path, root), _below(run_dir, root)
        if source_below is None or run_below is None:
            return None
        source_path, written = top / source_below, top / run_below
        resolved, found_under, _tried = resolve_instance_path(
            edited, Path(os.path.relpath(written, edited.parent)), roots
        )
        if found_under != root or resolved.resolve() != run_dir.resolve():
            return None
    declared = _declared_workflow_ports(source_path, name)
    if declared is None:
        return None
    inputs, outputs = declared
    if inputs:
        return None

    recorded = record.get("outputs") or {}
    produced = [
        port for port in outputs if isinstance(recorded, dict) and recorded.get(port) is not None
    ]
    finished = str(record.get("finishedAt") or "")
    module = import_module_for(source_path, edited)
    description = f"{run_dir.name}  {finished[:19].replace('T', ' ')}".strip()
    candidate: dict[str, Any] = {
        "label": name,
        "description": f"{description}  in {root}" if root is not None else description,
        "detail": "outputs: " + (", ".join(produced) if produced else "none recorded"),
        "type": name,
        "value": Path(os.path.relpath(written, edited.parent)).as_posix(),
    }
    if root is not None:
        candidate["root"] = str(root)
    if module:
        candidate["nodeArgs"] = {"importFrom": module}
    return finished, candidate
