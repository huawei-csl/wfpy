"""A static view of a workflow project, read from its source and never run.

The sidecar edits one file, but what it edits is named across the project: a
task class declared in one module is instantiated by workflows in others, under
whatever name each imports it by. Three questions follow, and this module
answers them by reading the files (``ast``), so a script that only *runs*
workflows is never executed to find out:

- where a name bound in a module is defined, following ``from ... import`` and
  the re-exports of packages (``compile.sources`` re-exports ``Text`` from
  ``compile/sources/text.py``);
- which definitions of a task or workflow by that name the project has, and the
  shortest module each can be imported from;
- which workflows of the project instantiate a given class -- that class, by its
  definition, not another of the same name -- and by which instance names.

The project is the importable root of the file: the folder above its outermost
package (the folder itself for a file in no package), which is the root
``wfpy plan`` puts on ``sys.path`` to import it.
"""

from __future__ import annotations

import ast
import dataclasses
import os
import re
import warnings
from pathlib import Path
from typing import TYPE_CHECKING, Iterable, Iterator, Mapping, Sequence, cast

from wfpy._source_bytes import SourceError
from wfpy._source_bytes import source_text as read_source_text
from wfpy._source_repair import SourceFault, repair_source
from wfpy._source_text import signature_parameters
from wfpy.types import port_side, resource_names, shared_name_refusal, type_ext, type_text

if TYPE_CHECKING:
    from wfpy._connection_rules import PortOf

# Folders that hold no project source: environments, caches, build output.
_SKIP_DIRS = {
    "__pycache__",
    "node_modules",
    "site-packages",
    "venv",
    "env",
    "build",
    "dist",
}

# The decorators that make a class a node.
TASK_DECORATORS = {"task", "tool", "agent", "viewer", "streamblocks", "source"}


def project_root(file_path: str | Path) -> Path:
    """The folder above the outermost package holding ``file_path``."""
    folder = Path(file_path).resolve().parent
    while (folder / "__init__.py").is_file() and folder.parent != folder:
        folder = folder.parent
    return folder


def _decorator_name(node: ast.expr) -> str:
    target = node.func if isinstance(node, ast.Call) else node
    if isinstance(target, ast.Name):
        return target.id
    if isinstance(target, ast.Attribute):
        return target.attr
    return ""


def is_workflow_function(node: ast.AST) -> bool:
    return isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and any(
        _decorator_name(dec) == "workflow" for dec in node.decorator_list
    )


def is_task_class(node: ast.AST) -> bool:
    return isinstance(node, ast.ClassDef) and any(
        _decorator_name(dec) in TASK_DECORATORS for dec in node.decorator_list
    )


def factory_workflow(node: ast.AST) -> ast.FunctionDef | None:
    """The ``@workflow`` def a module-level function builds, if it is a factory."""
    if not isinstance(node, ast.FunctionDef) or is_workflow_function(node):
        return None
    for inner in _walk_body(node.body):
        if isinstance(inner, ast.FunctionDef) and is_workflow_function(inner):
            return inner
    return None


def _walk_body(statements: list[ast.stmt]) -> Iterator[ast.stmt]:
    """Every statement of a body, at any depth of block, functions' included."""
    for stmt in statements:
        yield stmt
        for field in ("body", "orelse", "finalbody"):
            inner = getattr(stmt, field, None)
            if isinstance(inner, list):
                yield from _walk_body([s for s in inner if isinstance(s, ast.stmt)])
        for handler in getattr(stmt, "handlers", []) or []:
            yield from _walk_body(handler.body)


def _own_statements(statements: list[ast.stmt]) -> Iterator[ast.stmt]:
    """A function's own statements at any depth of block, not those of a def
    or class inside it."""
    for stmt in statements:
        yield stmt
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        for field in ("body", "orelse", "finalbody"):
            inner = getattr(stmt, field, None)
            if isinstance(inner, list):
                yield from _own_statements([s for s in inner if isinstance(s, ast.stmt)])
        for handler in getattr(stmt, "handlers", []) or []:
            yield from _own_statements(handler.body)


@dataclasses.dataclass(frozen=True)
class Definition:
    """A top-level ``class`` / ``def`` (or assignment) of a project file."""

    file: Path
    name: str

    def key(self) -> tuple[str, str]:
        return (str(self.file), self.name)


@dataclasses.dataclass(frozen=True)
class External:
    """A name bound from a module outside the project (``wfpy``, ``os``)."""

    module: str
    name: str


class ProjectIndex:
    """Parsed files of one project, read once each."""

    def __init__(self, root: Path) -> None:
        self.root = root.resolve()
        self._trees: dict[Path, ast.Module | None] = {}
        self._texts: dict[Path, str | None] = {}
        self.errors: dict[Path, str] = {}
        self._bound: dict[tuple[Path, str, bool], Definition | External | None] = {}
        self._imports: dict[Path, list[ast.Import | ast.ImportFrom]] = {}
        self._two: dict[tuple[Path, str], bool] = {}
        self._modules: dict[Path, dict[str, Path]] = {}
        self._resolved: dict[Path, Path] = {}
        self._names_bound: dict[Path, tuple[ast.Module, frozenset[str]]] = {}
        # For a reader that only draws: a file that does not parse is read
        # from a repaired copy of its text (`_source_repair`). An op that
        # edits leaves this off, so it never acts on what a repair left out.
        self.repair_unparsed = False
        # For an edit: the warnings Python gives as it reads a file (an
        # unknown escape) are not the edit's to say.
        self.quiet = False
        # The faults of each file read from a repaired text (`repair_unparsed`).
        self.faults: dict[Path, tuple[SourceFault, ...]] = {}

    @classmethod
    def for_file(cls, file_path: str | Path) -> "ProjectIndex":
        return cls(project_root(file_path))

    # ── Files ──────────────────────────────────────────────────────────

    def _whole(self, path: Path) -> Path:
        """``path.resolve()``, asked of the disk once."""
        if path not in self._resolved:
            self._resolved[path] = path.resolve()
        return self._resolved[path]

    def files(self) -> list[Path]:
        found: list[Path] = []
        for folder, dirs, names in os.walk(self.root):
            dirs[:] = sorted(d for d in dirs if not d.startswith(".") and d not in _SKIP_DIRS)
            for name in sorted(names):
                if name.endswith(".py"):
                    found.append(Path(folder) / name)
        return found

    def text(self, path: Path) -> str | None:
        path = self._whole(path)
        if path not in self._texts:
            try:
                self._texts[path] = read_source_text(path)
            except (OSError, SourceError) as exc:
                self._texts[path] = None
                self.errors[path] = str(exc)
        return self._texts[path]

    def use_text(self, path: str | Path, text: str) -> None:
        """Read ``path`` as ``text`` and not from disk: what the caller holds
        of the file, which may not be what is saved."""
        path = Path(path).resolve()
        self._texts[path] = text
        self._trees.pop(path, None)
        for read in (self._bound, self._imports, self._two, self._modules):
            read.clear()
        self.errors.pop(path, None)

    def drawn_with(self, path: str | Path, text: str) -> "ProjectIndex":
        """An index for a reader that only draws, with ``path`` read as
        ``text``: a file this one has read is not read again, and a repaired
        copy the reader makes stays its own."""
        drawn = ProjectIndex.__new__(ProjectIndex)
        drawn.__dict__.update(self.__dict__)
        drawn._texts = dict(self._texts)
        # One that does not parse is asked again, for its repaired copy.
        drawn._trees = {file: tree for file, tree in self._trees.items() if tree is not None}
        drawn.errors = dict(self.errors)
        drawn._names_bound = dict(self._names_bound)
        drawn.faults = dict(self.faults)
        # What its files' names are bound to is its own: one of them differs.
        drawn._bound, drawn._imports, drawn._two, drawn._modules = {}, {}, {}, {}
        drawn.repair_unparsed = True
        drawn.use_text(path, text)
        return drawn

    def tree(self, path: Path) -> ast.Module | None:
        path = self._whole(path)
        if path not in self._trees:
            text = self.text(path)
            tree: ast.Module | None = None
            if text is not None:
                try:
                    if self.quiet:
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore")
                            tree = ast.parse(text, filename=str(path))
                    else:
                        tree = ast.parse(text, filename=str(path))
                except (SyntaxError, ValueError) as exc:
                    # Before 3.12 a NUL character is a `ValueError`.
                    self.errors[path] = f"{type(exc).__name__}: {exc}"
                    if self.repair_unparsed:
                        tree = self._repaired_tree(path, text)
            self._trees[path] = tree
        return self._trees[path]

    def _repaired_tree(self, path: Path, text: str) -> ast.Module | None:
        """The tree of a repaired copy of ``text``, which is then the text
        the places of that tree are read in. None when it cannot be made."""
        repaired = repair_source(text)
        if not repaired.parsed:
            return None
        try:
            tree = ast.parse(repaired.text, filename=str(path))
        except (SyntaxError, ValueError):
            return None
        self._texts[path] = repaired.text
        self.faults[path] = tuple(repaired.faults)
        return tree

    def module_name(self, path: Path) -> str | None:
        """The dotted name ``path`` is imported by from the project root."""
        try:
            relative = path.resolve().relative_to(self.root)
        except ValueError:
            return None
        parts = list(relative.with_suffix("").parts)
        if parts and parts[-1] == "__init__":
            parts = parts[:-1]
        if not parts or not all(part.isidentifier() for part in parts):
            return None
        return ".".join(parts)

    def module_file(self, dotted: str, near: Path | None = None) -> Path | None:
        """The project file of module ``dotted``: from the root, or from the
        folder of ``near`` (a script importing a sibling)."""
        parts = [part for part in dotted.split(".") if part]
        if not parts:
            return None
        bases = [self.root]
        if near is not None and near.resolve().parent != self.root:
            bases.append(near.resolve().parent)
        for base in bases:
            candidate = base.joinpath(*parts)
            if candidate.with_suffix(".py").is_file():
                return candidate.with_suffix(".py").resolve()
            if (candidate / "__init__.py").is_file():
                return (candidate / "__init__.py").resolve()
        return None

    def _import_source(self, file: Path, node: ast.ImportFrom) -> tuple[Path | None, str]:
        """The project file a ``from ... import`` reads from, and its dotted
        name (``None`` for a module outside the project)."""
        if node.level:
            base = file.resolve().parent
            for _ in range(node.level - 1):
                base = base.parent
            parts = (node.module or "").split(".") if node.module else []
            candidate = base.joinpath(*parts) if parts else base
            if parts and candidate.with_suffix(".py").is_file():
                target: Path | None = candidate.with_suffix(".py").resolve()
            elif (candidate / "__init__.py").is_file():
                target = (candidate / "__init__.py").resolve()
            else:
                target = None
            dotted = self.module_name(target) if target is not None else None
            return target, dotted or (node.module or "")
        module = node.module or ""
        return self.module_file(module, near=file), module

    def by_import(
        self, file: Path, stmt: ast.Import | ast.ImportFrom, ref: str
    ) -> tuple[Path, str] | None:
        """The project file and the name in it that ``ref``, a name or a dotted
        one, is where ``stmt``, an import of ``file``, binds its first name:
        ``tasks.Take`` after ``import tasks`` or ``from pkg import tasks``."""
        head, _, rest = ref.partition(".")
        for alias in stmt.names:
            if (alias.asname or alias.name.split(".")[0]) != head:
                continue
            if isinstance(stmt, ast.ImportFrom):
                source, dotted = self._import_source(file, stmt)
                if source is not None and not rest:
                    return source, alias.name
                module = f"{dotted}.{alias.name}"
            else:
                module = alias.name if alias.asname else head
            within, _, name = rest.rpartition(".")
            found = self.module_file(f"{module}.{within}" if within else module, near=file)
            return (found, name) if found is not None and name else None
        return None

    def defined(self, file: Path, ref: str) -> Definition | External | None:
        """What ``ref``, a name or a dotted one, is in ``file``: by the module's
        own bindings, or by an import that a function of the file writes."""
        bound = _ref_binding(self, file, ref)[0]
        if bound is not None and self.binding(self._whole(file), ref.partition(".")[0]) is not None:
            return bound
        for stmt in self._inner_imports(file):
            at = self.by_import(file, stmt, ref)
            if at is not None:
                return _past_aliases(self, self.binding(*at))
        return bound

    def modules(self, file: Path) -> dict[str, Path]:
        """The files of the project that ``file`` imports whole, by the text it
        reads each with: ``tasks`` after ``import tasks`` or ``from pkg import
        tasks``, ``pkg.tasks`` after ``import pkg.tasks``."""
        file = self._whole(file)
        if file not in self._modules:
            tree, found = self.tree(file), self._modules.setdefault(file, {})
            statements = _module_statements(tree.body if tree is not None else [])
            for stmt in (*statements, *self._inner_imports(file)):
                for alias in stmt.names if isinstance(stmt, (ast.Import, ast.ImportFrom)) else ():
                    dotted = alias.name
                    if isinstance(stmt, ast.ImportFrom):
                        source, package = self._import_source(file, stmt)
                        if source is not None and source.name != "__init__.py":
                            continue  # a name of a module, and no module
                        dotted = f"{package}.{alias.name}"
                    at = self.module_file(dotted, near=file)
                    if at is not None:
                        found[alias.asname or alias.name] = at
        return self._modules[file]

    def packaged(self, file: Path, dotted: str) -> Path | None:
        """The file of the project that ``dotted`` is where the module ``file``
        writes ``from pkg import dotted``."""
        tree, found = self.tree(file), None
        for stmt in _module_statements(tree.body if tree is not None else []):
            if isinstance(stmt, ast.ImportFrom):
                found = self.by_import(file, stmt, f"{dotted}.*") or found
        return found[0] if found is not None else None

    def imports_own(self, file: Path, name: str) -> bool:
        """Whether a ``from ... import`` of ``file`` takes ``name`` from a file of
        the project, and not from a library."""
        tree = self.tree(file)
        statements = _module_statements(tree.body if tree is not None else [])
        return any(
            self._import_source(file, stmt)[0] is not None
            for stmt in (*statements, *self._inner_imports(file))
            if isinstance(stmt, ast.ImportFrom)
            and any((alias.asname or alias.name) == name for alias in stmt.names)
        )

    def _inner_imports(self, file: Path) -> list[ast.Import | ast.ImportFrom]:
        """The imports that the functions and the classes of ``file`` write."""
        file = self._whole(file)
        if file not in self._imports:
            tree = self.tree(file)
            self._imports[file] = [
                node
                for stmt in _module_statements(tree.body if tree is not None else [])
                if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                for node in ast.walk(stmt)
                if isinstance(node, (ast.Import, ast.ImportFrom))
            ]
        return self._imports[file]

    def given_two(self, file: Path, name: str) -> bool:
        """Whether lines of module ``file`` give ``name`` more than one thing, so
        that `binding` may not say the one a run has: a function written twice, a
        class that a later line, an ``if`` or a function changes (``Take = Other``).
        One thing imported from two places (``try: from a import x``, ``except
        ImportError: from b import x``) is one."""
        file = self._whole(file)
        if (file, name) not in self._two:
            tree = self.tree(file)
            given: dict[object, bool] = {}
            for stmt in _module_statements(tree.body if tree is not None else [], True):
                defined = getattr(stmt, "name", None) == name
                found: list[object] = [stmt] if defined else []
                if isinstance(stmt, (ast.Import, ast.ImportFrom)):
                    if name in {(one.asname or one.name.split(".")[0]) for one in stmt.names}:
                        at = self.by_import(file, stmt, name)
                        found = [(at and self.binding(*at)) or ast.dump(stmt)]
                elif not isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    found = [
                        node
                        for node in ast.walk(stmt)
                        if isinstance(node, ast.Name)
                        and node.id == name
                        and not isinstance(node.ctx, ast.Load)
                    ]
                if found and not any(given.values()) and stmt in cast(ast.Module, tree).body:
                    given.clear()  # it takes the place of each line above, whatever ran
                given.update(dict.fromkeys(found, defined))
            if len(given) == 1 and "global" in (self.text(file) or ""):
                given.update(
                    (node, False)
                    for node in ast.walk(cast(ast.Module, tree))
                    if isinstance(node, ast.Global) and name in node.names
                )
            self._two[file, name] = len(given) > 1
        return self._two[file, name]

    # ── Bindings ───────────────────────────────────────────────────────

    def binding(
        self, file: Path, name: str, _seen: frozenset[tuple[str, str]] = frozenset(), runtime: bool = False
    ) -> Definition | External | None:
        """What ``name``, bound at the top level of module ``file``, is. With
        ``runtime``, only as the module runs: not by an ``if TYPE_CHECKING:``
        block's import."""
        if _seen:
            return self._read_binding(file, name, _seen, runtime)
        if (file, name, runtime) not in self._bound:
            self._bound[file, name, runtime] = self._read_binding(file, name, _seen, runtime)
        return self._bound[file, name, runtime]

    def _read_binding(
        self, file: Path, name: str, _seen: frozenset[tuple[str, str]], runtime: bool
    ) -> Definition | External | None:
        file = self._whole(file)
        key = (str(file), name)
        if key in _seen or len(_seen) > 32:
            return None
        seen = _seen | {key}
        tree = self.tree(file)
        if tree is None:
            return None
        found: Definition | External | None = None
        stars: list[ast.ImportFrom] = []
        for stmt in _module_statements(tree.body, runtime):
            if (
                isinstance(stmt, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
                and stmt.name == name
            ):
                found = Definition(file, name)
            elif isinstance(stmt, ast.ImportFrom):
                for alias in stmt.names:
                    if alias.name == "*":
                        stars.append(stmt)
                        continue
                    if (alias.asname or alias.name) != name:
                        continue
                    source, dotted = self._import_source(file, stmt)
                    if source is None:
                        found = External(dotted, alias.name)
                        continue
                    inner = self.binding(source, alias.name, seen, runtime)
                    if inner is None and source.name == "__init__.py":
                        # `from package import module`.
                        found = None
                        continue
                    found = inner
            elif isinstance(stmt, ast.Import):
                for alias in stmt.names:
                    if (alias.asname or alias.name.split(".")[0]) == name:
                        found = External(alias.name, "")
            elif isinstance(stmt, (ast.Assign, ast.AnnAssign)):
                targets = stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]
                if any(isinstance(t, ast.Name) and t.id == name for t in targets):
                    found = Definition(file, name)
        if found is None:
            for stmt in stars:
                source, _dotted = self._import_source(file, stmt)
                if source is not None:
                    found = self.binding(source, name, seen, runtime)
                    if found is not None:
                        break
        return found

    def names_bound(self, file: Path) -> frozenset[str]:
        """Every name module ``file`` may bind at its top level, by a statement
        of any form (a tuple, a ``for``, a ``with``) or by a function that
        declares it ``global``, which `binding` does not follow."""
        from wfpy._static_plan import _scope_bindings

        file = file.resolve()
        tree = self.tree(file)
        if tree is None:
            return frozenset()
        cached = self._names_bound.get(file)
        if cached is None or cached[0] is not tree:
            names = set().union(*_scope_bindings(tree.body))
            for node in ast.walk(tree):
                if isinstance(node, ast.Global):
                    names.update(node.names)
            cached = self._names_bound[file] = (tree, frozenset(names))
        return cached[1]

    def definition_node(self, definition: Definition) -> ast.stmt | None:
        tree = self.tree(definition.file)
        if tree is None:
            return None
        node: ast.stmt | None = None
        for stmt in _module_statements(tree.body):
            if (
                isinstance(stmt, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
                and stmt.name == definition.name
            ):
                node = stmt
        return node

    # ── Definitions by name ────────────────────────────────────────────

    def definitions_named(self, name: str) -> list[Definition]:
        """Every top-level task class, workflow or workflow factory named ``name``."""
        found: list[Definition] = []
        for path in self.files():
            text = self.text(path)
            if text is None or (f"class {name}" not in text and f"def {name}" not in text):
                continue
            tree = self.tree(path)
            if tree is None:
                continue
            for stmt in _module_statements(tree.body):
                if getattr(stmt, "name", None) != name:
                    continue
                if (
                    is_task_class(stmt)
                    or is_workflow_function(stmt)
                    or factory_workflow(stmt) is not None
                ):
                    definition = Definition(path.resolve(), name)
                    if definition not in found:
                        found.append(definition)
        return found

    def import_modules(self, definition: Definition) -> list[str]:
        """The modules ``definition`` can be imported from by its name: its own
        and each enclosing package that re-exports it, shortest first."""
        own = self.module_name(definition.file)
        modules: list[str] = [own] if own else []
        folder = definition.file.parent
        while folder != self.root and (folder / "__init__.py").is_file():
            init = (folder / "__init__.py").resolve()
            if init != definition.file:
                bound = self.binding(init, definition.name)
                dotted = self.module_name(init)
                if bound == definition and dotted and dotted not in modules:
                    modules.append(dotted)
            folder = folder.parent
        return sorted(modules, key=lambda dotted: (dotted.count("."), len(dotted)))

    # ── Workflows and their instances ──────────────────────────────────

    def workflows(self, path: Path) -> list[ast.FunctionDef]:
        """Every ``@workflow`` def of the file, a factory's included."""
        tree = self.tree(path)
        if tree is None:
            return []
        return [
            stmt
            for stmt in _walk_body(tree.body)
            if isinstance(stmt, ast.FunctionDef) and is_workflow_function(stmt)
        ]

    def instances_of(self, path: Path, workflow: ast.FunctionDef, target: Definition) -> list[str]:
        """The names workflow ``workflow`` of ``path`` binds instances of ``target`` to."""
        return list(dict.fromkeys(name for name, _made in self._instances(path, workflow, target)))

    def _instances(
        self, path: Path, workflow: ast.FunctionDef, target: Definition
    ) -> Iterator[tuple[str, ast.expr]]:
        """Each name `instances_of` gives, with what the line calls to make it."""
        own = list(_own_statements(workflow.body))
        local_classes = {stmt.name for stmt in own if isinstance(stmt, ast.ClassDef)}
        imports = [stmt for stmt in own if isinstance(stmt, (ast.Import, ast.ImportFrom))]
        for stmt in own:
            targets = stmt.targets if isinstance(stmt, ast.Assign) else []
            if isinstance(stmt, ast.AnnAssign):
                targets = [stmt.target]
            value = stmt.value if isinstance(stmt, (ast.Assign, ast.AnnAssign)) else None
            for name, call in _given(targets, value):
                func = call.func
                if isinstance(func, ast.Call) and not call.args and not call.keywords:
                    func = func.func  # `factory(...)()`: an instance of what the factory builds
                head = func
                while isinstance(head, ast.Attribute):
                    head = head.value
                if not isinstance(head, ast.Name) or head.id in local_classes:
                    continue
                if self._is(path, func, target, imports) and not (
                    # Another line gives the name, or the class's own, something else.
                    self.given_two(path, head.id) or self.given_two(target.file, target.name)
                ):
                    yield name, func

    def _is(
        self,
        path: Path,
        name: ast.expr,
        target: Definition,
        imports: Sequence[ast.Import | ast.ImportFrom] = (),
    ) -> bool:
        """Whether ``name``, a name or a dotted one, is ``target`` in module
        ``path``, in a function that writes ``imports``."""
        for stmt in imports:
            at = self.by_import(path, stmt, _dotted_text(name) or "")
            if at is not None:
                return _past_aliases(self, self.binding(*at)) == target
        if isinstance(name, ast.Name):
            return _past_aliases(self, self.binding(path, name.id)) == target
        dotted = isinstance(name, ast.Attribute) and name.attr == target.name
        return dotted and _ref_binding(self, path, ast.unparse(name))[0] == target

    def _leading(
        self, target: Definition, files: Sequence[Path]
    ) -> tuple[set[Definition], set[str], set[Path], set[Path]]:
        """Each name of the modules ``files`` that leads to a node of ``target``:
        its own, and that of each class, function and value whose lines read one
        of them, or a whole module of one (``getattr(tasks, kind)``), or import
        one by its text (``import_module("tasks")``); the names
        alone; those of ``files`` where a function that `instances_of` does not
        cover reads one; and those with an instance."""
        lead, words, may = {target}, {target.name}, {target.file}
        homes = {target.file}  # the files of `lead`
        used: set[Path] = set()
        texts = {path: self.text(path) or "" for path in files}
        read: dict[Path, list[_Reads]] = {}
        grown = True
        while grown:
            grown = False
            stems = {(of.parent if of.stem == "__init__" else of).stem for of in homes}
            for path, text in texts.items():
                if path not in read:
                    named_in = any(word in text for word in (*words, *stems))
                    tree = self.tree(path) if named_in else None
                    if tree is None:
                        continue
                    named = {
                        id(made)
                        for workflow in self.workflows(path)
                        for _name, made in self._instances(path, workflow, target)
                    }
                    used.update({path} if named else ())
                    filled = _filled_by(tree)
                    read[path] = [
                        _reads(stmt, named, filled) for stmt in _module_statements(tree.body)
                    ]
                for reads in read[path]:
                    own = {Definition(path, name) for name in reads.binds}
                    if own <= lead:
                        continue
                    whole = {self.modules(path).get(ref) for ref in reads.whole}
                    if (
                        not whole & homes
                        and not reads.loaded & (words | stems)
                        and not self._reads_one_of(path, reads, lead, words)
                    ):
                        continue
                    if reads.function:
                        may.add(path)
                    if not reads.workflow:
                        lead |= own
                        homes.add(path)
                        words |= reads.binds
                        grown = True
        return lead, words, may, used

    def _reads_one_of(
        self, path: Path, reads: _Reads, lead: set[Definition], words: set[str]
    ) -> bool:
        """Whether a statement that ``reads`` reads one of ``lead``."""
        dotted = [ref for ref in reads.dotted if ref.rpartition(".")[2] in words]
        if any(self.binding(path, name) in lead for name in reads.names):
            return True
        if any(_ref_binding(self, path, ref)[0] in lead for ref in dotted):
            return True
        for stmt in reads.imports:
            for ref in (*reads.names, *dotted):
                at = self.by_import(path, stmt, ref)
                if at is not None and self.binding(*at) in lead:
                    return True
        return False

    def _files_that_may(
        self, target: Definition, files: Sequence[Path]
    ) -> tuple[set[Path], set[str]]:
        """Those of ``files`` but its own where a function may have a node of
        ``target`` that `instances_of` does not name, and each name that leads
        to one (`_leading`). A file whose function, or whose class, such a file
        calls or hands on is one too where its lines have a port's word:
        ``wire(m, x)`` connects the node it is given, and so may
        ``Kit(x).join(m)`` and ``partial(wire, m)``."""
        _lead, words, may, used = self._leading(target, files)
        ports = {
            str(word)
            for port in declared_ports(self, target.file, target.name) or []
            for word in (port["attr"], *cast("list[str]", port.get("aliases") or []))
        }
        written = re.compile(rf"""\bgetattr\b|\battrgetter\b|[."'](?:{"|".join(ports)})\b""")
        for of in self._called_by(may, used) if ports else ():
            if of.file in may or not written.search(self.text(of.file) or ""):
                continue
            lines = (self.text(of.file) or "").splitlines()
            for part in self._parts_of(of):
                if written.search("\n".join(lines[part.lineno - 1 : part.end_lineno])):
                    may.add(of.file)
        return may - {target.file}, words

    def leading(self, target: Definition) -> tuple[set[Definition], dict[Definition, bool]]:
        """For an edit of a port of ``target``: each name of the project that
        leads to a node of it (`_leading`), and what the functions that may have
        one call or hand on, which it may be given to (`_called_by`)."""
        lead, _words, may, used = self._leading(target, [path.resolve() for path in self.files()])
        return lead, self._called_by(may, used)

    def _called_by(self, may: set[Path], used: set[Path]) -> dict[Definition, bool]:
        """Each function of the project that is no workflow, each class that is
        no node's and each lambda with a name, that a line of a file of ``may``
        or ``used`` (`_leading`) calls with an argument or hands on, and what
        those do in turn: whether a line of another file than its own does. A
        function that makes a workflow connects no node it is given, and the
        class is given to one by a file of ``may``."""
        found = self._called_from(may, True)
        for of, by_another in self._called_from(used - may, False).items():
            found[of] = found.get(of, False) or by_another
        return found

    def _called_from(self, files: Iterable[Path], makers: bool) -> dict[Definition, bool]:
        """`_called_by` of the lines of ``files``, the functions that make a
        workflow (``makers``) among them or not."""
        found: dict[Definition, bool] = {}
        calling = [(path, cast("ast.AST | None", self.tree(path))) for path in files]
        asked: set[tuple[Path, str]] = set()
        while calling:
            path, runs = calling.pop()
            nodes = list(ast.walk(runs)) if runs is not None else []
            # A function that is given nothing connects no node of its caller's.
            bare = {
                id(node.func)
                for node in nodes
                if isinstance(node, ast.Call) and not (node.args or node.keywords)
            }
            for node in nodes:
                ref = _dotted_text(node) if isinstance(node, (ast.Name, ast.Attribute)) else None
                if ref is None or (path, ref) in asked:
                    continue
                of = self.defined(path, ref)
                parts = self._parts_of(of) if isinstance(of, Definition) else []
                if not makers and any(factory_workflow(part) is not None for part in parts):
                    parts = []
                if id(node) in bare and any(isinstance(part, ast.FunctionDef) for part in parts):
                    continue
                asked.add((path, ref))
                if not isinstance(of, Definition) or not parts:
                    continue
                if of not in found:
                    calling += [(of.file, part) for part in parts]
                found[of] = found.get(of, False) or path != of.file
        return found

    def _parts_of(self, of: Definition) -> list[ast.stmt | ast.expr]:
        """What runs where a node is given to ``of``: a function or a class that
        is no node's and no workflow's, or what a name of the module is given
        (``wire = lambda a, x: connect(a.Out, x.In)``)."""
        node = self.definition_node(of)
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            return [] if declared_as(self, of.file, of.name) is not None else [node]
        tree = self.tree(of.file) if node is None else None
        return [
            stmt.value
            for stmt in _module_statements(tree.body if tree is not None else [])
            if isinstance(stmt, ast.Assign)
            and any(isinstance(one, ast.Name) and one.id == of.name for one in stmt.targets)
        ]

    def uses_of(self, target: Definition) -> tuple[list[dict[str, object]], list[dict[str, str]]]:
        """Each workflow of the project with an instance of ``target`` (its
        file, name and instances), and the files that could not be read. A
        file with no such workflow, where a function makes one or is given
        one, has an entry with no workflow and no instances: an edit reads
        the whole of each file."""
        used_in: list[dict[str, object]] = []
        unchecked: list[dict[str, str]] = []
        files = self.files()
        may, words = self._files_that_may(target, [path.resolve() for path in files])
        for path in files:
            text = self.text(path)
            if text is None:
                unchecked.append(
                    {"file": str(path), "message": self.errors.get(path.resolve(), "unreadable")}
                )
                continue
            if path.resolve() not in may and not any(word in text for word in words):
                continue
            tree = self.tree(path)
            if tree is None and "workflow" not in text:
                continue
            if tree is None:
                unchecked.append(
                    {
                        "file": str(path),
                        "message": self.errors.get(path.resolve(), "does not parse"),
                    }
                )
                continue
            found = len(used_in)
            for workflow in self.workflows(path):
                instances = self.instances_of(path, workflow, target)
                if instances:
                    used_in.append(
                        {
                            "file": str(path.resolve()),
                            "workflow": workflow.name,
                            "instances": instances,
                        }
                    )
            if path.resolve() in may and len(used_in) == found:
                used_in.append({"file": str(path.resolve()), "workflow": "", "instances": []})
        return used_in, unchecked


def _given(
    targets: Sequence[ast.expr], value: ast.expr | None
) -> Iterator[tuple[str, ast.Call]]:
    """The names ``targets`` binds to a call written for them in ``value``:
    ``x = Make()``, and each of ``x, y = Make(), Take()``."""
    for target in targets:
        if isinstance(target, ast.Name) and isinstance(value, ast.Call):
            yield target.id, value
        elif isinstance(target, (ast.Tuple, ast.List)) and isinstance(value, (ast.Tuple, ast.List)):
            parts = (*target.elts, *value.elts)
            if len(target.elts) == len(value.elts) and not any(
                isinstance(part, ast.Starred) for part in parts
            ):
                for one, part in zip(target.elts, value.elts):
                    yield from _given([one], part)


@dataclasses.dataclass(frozen=True)
class _Reads:
    """One statement of a module: the names it defines (not an import's), and
    those it reads, dotted ones (``tasks.Take``) by their text, and in ``whole``
    those of both of which it reads no attribute. ``loaded``: where it imports a
    module by a text, each part of its strings and the attributes it reads."""

    binds: frozenset[str]
    names: frozenset[str]
    dotted: frozenset[str]
    whole: frozenset[str]
    loaded: frozenset[str]
    imports: tuple[ast.Import | ast.ImportFrom, ...]
    function: bool
    workflow: bool


def _dotted_text(node: ast.AST) -> str | None:
    """``tasks.Take`` as it is written, None for what is no name."""
    parts: list[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    return ".".join([node.id, *reversed(parts)]) if isinstance(node, ast.Name) else None


def _head(node: ast.expr) -> str | None:
    """The name ``KINDS`` of ``KINDS["a"]`` and of ``KINDS.update``."""
    while isinstance(node, (ast.Attribute, ast.Subscript)):
        node = node.value
    return node.id if isinstance(node, ast.Name) else None


def _filled_by(tree: ast.Module) -> dict[str, set[str]]:
    """By each function of a module, the values of the module it reads, which
    a call of it may fill: ``KINDS`` for ``def register(kind): KINDS[...] =
    kind``."""
    statements = list(_module_statements(tree.body))
    values = {
        target.id
        for stmt in statements
        if isinstance(stmt, (ast.Assign, ast.AnnAssign))
        for target in (stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target])
        if isinstance(target, ast.Name)
    }
    return {
        stmt.name: values & {node.id for node in ast.walk(stmt) if isinstance(node, ast.Name)}
        for stmt in statements
        if isinstance(stmt, ast.FunctionDef)
    }


def _reads(stmt: ast.stmt, but: set[int], filled: Mapping[str, set[str]]) -> _Reads:
    """What ``stmt`` binds, or fills (``KINDS["a"] = Take``, and by ``filled``
    ``register(Take)``), and reads, less the nodes whose ``id`` is in ``but``."""
    targets = stmt.targets if isinstance(stmt, ast.Assign) else []
    if isinstance(stmt, ast.AnnAssign):
        targets = [stmt.target]
    binds = {name for target in targets if (name := _head(target)) is not None}
    if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
        called = _head(stmt.value.func)
        binds = set(filled.get(called or "", {called} if called else ()))
    if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        binds = {stmt.name}
    names: set[str] = set()
    dotted: set[str] = set()
    whole: dict[int, str] = {}
    heads: set[int] = set()
    for node in _run_in(stmt):
        if isinstance(node, ast.Attribute) and node.attr != "__dict__":
            heads.add(id(node.value))
        if isinstance(node, (ast.Name, ast.Attribute)) and isinstance(node.ctx, ast.Load):
            whole[id(node)] = _dotted_text(node) or ""
        if isinstance(node, ast.Name) and id(node) not in but:
            names.add(node.id)
        elif isinstance(node, ast.Attribute) and id(node) not in but:
            head: ast.expr = node
            while isinstance(head, ast.Attribute):
                head = head.value
            if isinstance(head, ast.Name) and isinstance(node.ctx, ast.Load):
                dotted.add(_dotted_text(node) or "")
    function = isinstance(stmt, ast.FunctionDef)
    return _Reads(
        frozenset(binds),
        frozenset(names),
        frozenset(dotted),
        frozenset(text for at, text in whole.items() if at not in heads),
        _loaded(stmt),
        tuple(node for node in ast.walk(stmt) if isinstance(node, (ast.Import, ast.ImportFrom)))
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        else (),
        function,
        isinstance(stmt, ast.FunctionDef) and is_workflow_function(stmt),
    )


def _loaded(stmt: ast.stmt) -> frozenset[str]:
    """`_Reads.loaded` of ``stmt``."""
    nodes = list(_run_in(stmt))
    attributes = {node.attr for node in nodes if isinstance(node, ast.Attribute)}
    called = attributes | {node.id for node in nodes if isinstance(node, ast.Name)}
    if not called & {"import_module", "__import__"}:
        return frozenset()
    texts = (node.value for node in nodes if isinstance(node, ast.Constant))
    return frozenset(
        attributes.union(*(re.split(r"\W+", text) for text in texts if isinstance(text, str)))
    )


def _run_in(node: ast.AST) -> Iterator[ast.AST]:
    """What is in ``node``, less the annotations."""
    for field, value in ast.iter_fields(node):
        if field in ("annotation", "returns"):
            continue
        for part in value if isinstance(value, list) else [value]:
            if isinstance(part, ast.AST):
                yield part
                yield from _run_in(part)


def _module_statements(body: list[ast.stmt], runtime: bool = False) -> Iterator[ast.stmt]:
    """The top-level statements of a module, those under a top-level ``if`` /
    ``try`` (an optional import, a ``TYPE_CHECKING`` block) included -- with
    ``runtime``, not a ``TYPE_CHECKING`` block's, which never runs."""
    for stmt in body:
        if isinstance(stmt, (ast.If, ast.Try)):
            if not (runtime and _is_type_checking(stmt)):
                yield from _module_statements(stmt.body, runtime)
            yield from _module_statements(stmt.orelse, runtime)
            if isinstance(stmt, ast.Try):
                for handler in stmt.handlers:
                    yield from _module_statements(handler.body, runtime)
                yield from _module_statements(stmt.finalbody, runtime)
            continue
        yield stmt


def _is_type_checking(stmt: ast.stmt) -> bool:
    """``if TYPE_CHECKING:`` / ``if typing.TYPE_CHECKING:``."""
    if not isinstance(stmt, ast.If):
        return False
    test = stmt.test
    return (isinstance(test, ast.Name) and test.id == "TYPE_CHECKING") or (
        isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING"
    )


# ── The sidecar's queries ──────────────────────────────────────────────


def port_uses(file_path: str, entity: str) -> dict[str, object]:
    """Where class ``entity``, declared in ``file_path``, is instantiated:
    each workflow of the project with an instance of it -- by its file, its
    name (a factory's inner ``@workflow`` by its own) and the instances'
    names. A class of the same name declared elsewhere is another class. A
    file that does not parse is told in ``unchecked``: its workflows are not
    followed.

    ``entity`` may also be a workflow of the file, or the workflow a factory
    of the file builds: its instances are the nodes whose ports are the
    workflow's own."""
    from wfpy.rewrite import RewriteError

    index = ProjectIndex.for_file(file_path)
    target = Definition(Path(file_path).resolve(), entity)
    node = index.definition_node(target)
    if node is None:
        tree = index.tree(target.file)
        for stmt in _module_statements(tree.body if tree is not None else []):
            inner = factory_workflow(stmt)
            if inner is not None and inner.name == entity and isinstance(stmt, ast.FunctionDef):
                target, node = Definition(target.file, stmt.name), stmt
                break
    if not isinstance(node, (ast.ClassDef, ast.FunctionDef)):
        raise RewriteError(
            message=f"no class or workflow '{entity}' in {Path(file_path).name}",
            diagnostic={
                "code": "definition_not_found",
                "entityType": entity,
                "file": str(file_path),
            },
        )
    used_in, unchecked = index.uses_of(target)
    return {"code": "port_uses_ok", "entity": entity, "usedIn": used_in, "unchecked": unchecked}


def _segment(text: str, node: ast.AST | None) -> str | None:
    if node is None:
        return None
    return ast.get_source_segment(text, node)


def _class_parameters(
    index: ProjectIndex, definition: Definition, node: ast.ClassDef, depth: int = 0
) -> list[dict[str, str]]:
    """A class task's parameters: its annotated fields with no default
    (``core._classify_fields``), its bases' first."""
    text = index.text(definition.file) or ""
    found: list[dict[str, str]] = []
    if depth < 8:
        for base in node.bases:
            if not isinstance(base, ast.Name):
                continue
            bound = index.binding(definition.file, base.id)
            if isinstance(bound, Definition):
                base_node = index.definition_node(bound)
                if isinstance(base_node, ast.ClassDef):
                    for entry in _class_parameters(index, bound, base_node, depth + 1):
                        if entry["name"] not in [f["name"] for f in found]:
                            found.append(entry)
    ports = {
        target.id
        for stmt in node.body
        if isinstance(stmt, ast.ClassDef) and stmt.name == "Ports"
        for inner in stmt.body
        if isinstance(inner, ast.Assign)
        for target in inner.targets
        if isinstance(target, ast.Name)
    }
    defaults = {
        target.id
        for stmt in node.body
        if isinstance(stmt, ast.Assign)
        for target in stmt.targets
        if isinstance(target, ast.Name)
    }
    for stmt in node.body:
        if not isinstance(stmt, ast.AnnAssign) or not isinstance(stmt.target, ast.Name):
            continue
        name = stmt.target.id
        found = [f for f in found if f["name"] != name]
        if stmt.value is not None or name.startswith("_") or name in ports or name in defaults:
            continue  # state: a field with a default, or private
        entry = {"name": name}
        annotation = _segment(text, stmt.annotation)
        if annotation:
            entry["type"] = annotation
        found.append(entry)
    return found


def resolve_type(file_path: str, type_name: str) -> tuple[ProjectIndex, Definition, ast.stmt]:
    """The task or workflow ``type_name`` names in ``file_path``: the one the
    module binds, else the one the project defines (one, or a refusal)."""
    from wfpy.rewrite import RewriteError

    index = ProjectIndex.for_file(file_path)
    here = Path(file_path).resolve()
    bound = index.binding(here, type_name)
    candidates: list[Definition]
    if isinstance(bound, Definition):
        candidates = [bound]
    elif isinstance(bound, External):
        raise RewriteError(
            message=f"'{type_name}' is imported from {bound.module}, outside the project: its parameters are not known here",
            diagnostic={"code": "type_not_found", "type": type_name},
        )
    else:
        candidates = index.definitions_named(type_name)
    if not candidates:
        raise RewriteError(
            message=f"no task or workflow named '{type_name}' in {here.name} or the project ({index.root})",
            diagnostic={"code": "type_not_found", "type": type_name, "root": str(index.root)},
        )
    if len(candidates) > 1:
        where = ", ".join(str(d.file.relative_to(index.root)) for d in candidates)
        raise RewriteError(
            message=f"'{type_name}' is defined more than once in the project ({where})",
            diagnostic={
                "code": "type_ambiguous",
                "type": type_name,
                "files": [str(d.file) for d in candidates],
            },
        )
    node = index.definition_node(candidates[0])
    if node is None:
        raise RewriteError(
            message=f"'{type_name}' in {candidates[0].file.name} is not a class or a function",
            diagnostic={"code": "type_not_found", "type": type_name},
        )
    return index, candidates[0], node


def type_parameters(file_path: str, type_name: str) -> dict[str, object]:
    """The parameters an instance of ``type_name`` takes: a class task's
    annotated fields with no default; a workflow's or a workflow factory's
    signature, each parameter with the source of its default when it has
    one (``defaultValue``)."""
    from wfpy.rewrite import RewriteError

    index, definition, node = resolve_type(file_path, type_name)
    text = index.text(definition.file) or ""
    if isinstance(node, ast.ClassDef):
        kind = "task"
        parameters = _class_parameters(index, definition, node)
    elif isinstance(node, ast.FunctionDef):
        kind = (
            "workflow"
            if is_workflow_function(node)
            else "factory"
            if factory_workflow(node)
            else "function"
        )
        parameters = signature_parameters(text, node)
    else:
        raise RewriteError(
            message=f"'{type_name}' is not a task or a workflow",
            diagnostic={"code": "type_not_found", "type": type_name},
        )
    return {
        "type": type_name,
        "kind": kind,
        "file": str(definition.file),
        "parameters": parameters,
    }


# ── Ports, as the source declares them ─────────────────────────────────

# wfpy's control constructs, as the runtime graph draws them
# (`_graph_export.export_graph_json`): the kind the runtime names one by, and
# its ports by name, direction, type.
_CONTROL_PORTS: dict[str, tuple[str, tuple[tuple[str, str, str], ...]]] = {
    "if_": ("if", (("cond", "in", "bool"), ("out", "out", "any"))),
    "loop": ("loop", (("iter", "in", "iterable"), ("item", "out", "any"), ("out", "out", "any"))),
}


def declared_ports(
    index: ProjectIndex, file: str | Path, ref: str
) -> list[dict[str, object]] | None:
    """The ports of what ``ref`` names in module ``file``, read from the
    source and in the order written: a task class's ``class Ports:`` (a
    base's when it has none of its own), the ``inputs`` and ``outputs`` of a
    workflow, or of the workflow a factory builds when ``ref`` is the call of
    one (``make(3)`` of ``flow = make(3)()``), a control construct's own.

    Each port is its attribute (``attr``, what ``connect(node.<attr>, ...)``
    writes), its ``name``, a ``direction`` of ``in`` or ``out`` (one the
    source leaves open is settled by name, as the runtime settles it), its
    ``type`` as written, a ``role``, the ``file`` and ``line`` it is
    declared at, and the ``ext`` it writes (``extText`` when written by a
    name). A control construct's say which one it is (``control``:
    ``if`` or ``loop``) and no place: wfpy declares them. A class's say the
    other attributes that hold the port (``aliases``: ``Input = In``),
    whether its ``name=`` is written in a way this does not follow
    (``nameUnread``), and, on the later of two ports of one side and one
    name, what the runtime refuses the class with (``sharesName``).

    ``None`` when ``ref`` is not followed to a definition the project holds:
    a class of an installed package, a call that builds no node. That is not
    "no ports": the caller knows only what the connections name."""
    bound, called = _ref_binding(index, file, ref)
    if isinstance(bound, External):
        if called or bound.module.split(".")[0] != "wfpy":
            return None
        return _control_ports(bound.name)
    if not isinstance(bound, Definition):
        return None
    node = index.definition_node(bound)
    text = index.text(bound.file) or ""
    if isinstance(node, ast.ClassDef) and not called:
        return _class_ports(index, bound, node) or []
    if isinstance(node, ast.FunctionDef):
        workflow = factory_workflow(node) if called else node
        if workflow is not None and is_workflow_function(workflow):
            return workflow_ports(text, bound.file, workflow)
    return None


def declared_as(index: ProjectIndex, file: str | Path, ref: str) -> tuple[str, Definition] | None:
    """What ``ref`` names in module ``file``, by the decorator it is written
    under, and where it is defined: ``task``, ``agent``, ``tool``, ... for a
    class, ``workflow`` for a workflow or the call of a factory of one.

    ``None`` when ``ref`` is not followed to such a definition of the
    project."""
    bound, called = _ref_binding(index, file, ref)
    if not isinstance(bound, Definition):
        return None
    node = index.definition_node(bound)
    if isinstance(node, ast.ClassDef) and not called:
        for decorator in node.decorator_list:
            if _decorator_name(decorator) in TASK_DECORATORS:
                return _decorator_name(decorator), bound
            # `from wfpy import agent as ag`: `@ag` is wfpy's agent.
            target = decorator.func if isinstance(decorator, ast.Call) else decorator
            if isinstance(target, ast.Name):
                alias = index.binding(bound.file, target.id)
                if (
                    isinstance(alias, External)
                    and alias.module == "wfpy"
                    and alias.name in TASK_DECORATORS
                ):
                    return alias.name, bound
    if isinstance(node, ast.FunctionDef):
        workflow = factory_workflow(node) if called else node
        if workflow is not None and is_workflow_function(workflow):
            return "workflow", bound
    return None


def class_named(index: ProjectIndex, file: str | Path, ref: str) -> Definition | None:
    """The class of the project that ``ref`` names in module ``file``."""
    bound, called = _ref_binding(index, file, ref)
    if called or not isinstance(bound, Definition):
        return None
    return bound if isinstance(index.definition_node(bound), ast.ClassDef) else None


def ports_told(
    index: ProjectIndex, file: str | Path, ref: str
) -> tuple[str, list[PortOf]] | None:
    """Every port of what ``ref`` names in module ``file``, as a rule of a
    connection asks of them (`_connection_rules`), and what it is: ``if`` or
    ``loop``, ``workflow``, or the decorator of a class. None where the source
    does not tell them all: what is not of the project, a class that is not
    certain (`_action_keys.class_told`), a workflow whose ``inputs=`` or
    ``outputs=`` is no dict of names written out, one written as a class."""
    from wfpy._action_keys import class_told
    from wfpy._connection_rules import PortOf, type_written

    ports = declared_ports(index, file, ref)
    if ports is None:
        return None
    if ports and "control" in ports[0]:
        return str(ports[0]["control"]), []
    of = declared_as(index, file, ref)
    if of is None:
        return None
    kind, definition = of
    node = index.definition_node(definition)
    if isinstance(node, ast.ClassDef):
        if kind == "workflow" or not reads_every_port(index, file, ref):
            return None
        if not class_told(index, definition):
            return None
    elif not isinstance(node, ast.FunctionDef) or not names_its_ports(node):
        return None
    hidden: set[str] | None = None
    if isinstance(node, ast.FunctionDef) and not is_workflow_function(node):
        # The types of a factory's workflow are read inside the factory.
        from wfpy._static_plan import _parameters, _scope_bindings

        hidden = _parameters(node.args) | _scope_bindings(node.body)[0]
    told: list[PortOf] = []
    for port in ports:
        declared = str(port.get("declared", port["direction"]))
        told.append(
            PortOf(
                attr=str(port["attr"]),
                direction=declared,
                type=type_written(index, str(port["file"]), str(port["type"]), hidden),
                name=str(port["name"]),
                # A direction written by a name (`direction=OUT`) is not read.
                either_side=not declared or (declared == "inout" and bool(port.get("stated"))),
                ext=str(port.get("ext") or ""),
            )
        )
    return kind, told


def names_its_ports(node: ast.FunctionDef | ast.ClassDef) -> bool:
    """Whether the ``inputs=`` and ``outputs=`` that ``@workflow`` is given on
    ``node``, or on the workflow a factory builds, are dicts of names written
    out."""
    if isinstance(node, ast.FunctionDef) and not is_workflow_function(node):
        node = factory_workflow(node) or node
    for decorator in node.decorator_list:
        if not isinstance(decorator, ast.Call) or _decorator_name(decorator) != "workflow":
            continue
        for keyword in decorator.keywords:
            if keyword.arg is None:
                return False
            if keyword.arg in ("inputs", "outputs") and not (
                isinstance(keyword.value, ast.Dict)
                and all(
                    isinstance(key, ast.Constant) and isinstance(key.value, str)
                    for key in keyword.value.keys
                )
            ):
                return False
    return True


def _ref_binding(
    index: ProjectIndex, file: str | Path, ref: str
) -> tuple[Definition | External | None, bool]:
    """What the name ``ref`` is written with is bound to in module ``file``,
    and whether ``ref`` is a call of it (``make(3)`` of ``flow = make(3)()``:
    what is instantiated is then what the call returns)."""
    here = index._whole(Path(file))
    try:
        written: ast.expr = ast.parse(ref.strip(), mode="eval").body
    except (SyntaxError, ValueError):
        return None, False
    called = isinstance(written, ast.Call)
    if isinstance(written, ast.Call):
        written = written.func
    parts: list[str] = []
    while isinstance(written, ast.Attribute):
        parts.append(written.attr)
        written = written.value
    if not isinstance(written, ast.Name):
        return None, called
    parts.append(written.id)
    name, module = parts[0], ".".join(reversed(parts[1:]))
    if not module:
        return _past_aliases(index, index.binding(here, name)), called
    home = _dotted_module(index, here, module)
    if home is not None:
        return index.binding(home, name), called
    # `wfpy.loop`: a name of a module the project does not hold.
    head = index.binding(here, module.split(".")[0])
    return (External(head.module, name) if isinstance(head, External) else None), called


def _past_aliases(
    index: ProjectIndex, bound: Definition | External | None
) -> Definition | External | None:
    """`bound`, or where a top-level ``alias = name`` of its module points
    (``alias = child``: a node ``alias(7)`` is a node of ``child``, as a run
    makes it), followed a few times."""
    for _ in range(8):
        if not isinstance(bound, Definition) or index.definition_node(bound) is not None:
            return bound
        tree = index.tree(bound.file)
        if tree is None:
            return bound
        value = None
        for stmt in tree.body:
            if (
                isinstance(stmt, ast.Assign)
                and len(stmt.targets) == 1
                and isinstance(stmt.targets[0], ast.Name)
                and stmt.targets[0].id == bound.name
            ):
                value = stmt.value
        if not isinstance(value, ast.Name) or value.id == bound.name:
            return bound
        bound = index.binding(bound.file, value.id)
    return bound


def workflow_ports(text: str, file: Path, fn: ast.FunctionDef) -> list[dict[str, object]]:
    """The ports ``@workflow(inputs={...}, outputs={...})`` declares on
    ``fn``: its inputs, then its outputs."""
    ports: list[dict[str, object]] = []
    for decorator in fn.decorator_list:
        if not isinstance(decorator, ast.Call) or _decorator_name(decorator) != "workflow":
            continue
        for wanted, direction in (("inputs", "in"), ("outputs", "out")):
            for keyword in decorator.keywords:
                if keyword.arg != wanted or not isinstance(keyword.value, ast.Dict):
                    continue
                for key, value in zip(keyword.value.keys, keyword.value.values):
                    if isinstance(key, ast.Constant) and isinstance(key.value, str):
                        written = _segment(text, value) or "any"
                        entry: dict[str, object] = {
                            "attr": key.value,
                            "name": key.value,
                            "direction": direction,
                            "type": type_text(written, resource_names(text)),
                            "role": "data",
                            "file": str(file),
                            "line": key.lineno,
                        }
                        # The extension of a resource type of literal
                        # arguments (`File(ext=".png")`), which the run gives
                        # the port (`core.declared_port_exts`).
                        ext = type_ext(written, resource_names(text))
                        if ext:
                            entry["ext"] = ext
                        ports.append(entry)
    return ports


def _control_ports(name: str) -> list[dict[str, object]] | None:
    if name not in _CONTROL_PORTS:
        return None
    control, ports = _CONTROL_PORTS[name]
    return [
        {
            "attr": port,
            "name": port,
            "direction": direction,
            "type": kind,
            "role": "control",
            "control": control,
        }
        for port, direction, kind in ports
    ]


def control_kind(index: ProjectIndex, file: str | Path, ref: str) -> str | None:
    """`if` or `loop` where ``ref`` names wfpy's `if_` or `loop` in ``file``,
    by whatever name it is imported (``from wfpy import if_ as branch``)."""
    bound, called = _ref_binding(index, file, ref)
    if called or not isinstance(bound, External) or bound.module.split(".")[0] != "wfpy":
        return None
    return _CONTROL_PORTS[bound.name][0] if bound.name in _CONTROL_PORTS else None


def _dotted_module(index: ProjectIndex, file: Path, dotted: str) -> Path | None:
    """The project file ``dotted`` names in ``file`` after ``import pkg.mod``,
    ``import pkg.mod as dotted`` or ``from pkg import dotted``."""
    head = dotted.split(".")[0]
    bound = index.binding(file, head)
    if bound is None:
        return index.packaged(file, dotted)
    if not isinstance(bound, External) or bound.name:
        return None
    for candidate in (dotted, bound.module + dotted[len(head) :], bound.module):
        found = index.module_file(candidate, near=file)
        if found is not None:
            return found
    return None


def _class_ports(
    index: ProjectIndex, definition: Definition, node: ast.ClassDef, depth: int = 0
) -> list[dict[str, object]] | None:
    """The ports of a class: those of its ``class Ports:``, after those of the
    ``Ports`` that one extends (``class Ports(Base.Ports):``). A class with no
    ``Ports`` has its first base's that has one, as ``getattr(cls, "Ports")``
    finds it. ``None`` when neither it nor a base has any."""
    block = next(
        (stmt for stmt in node.body if isinstance(stmt, ast.ClassDef) and stmt.name == "Ports"),
        None,
    )
    bases: list[ast.expr] = (
        list(node.bases)
        if block is None
        else [b.value for b in block.bases if isinstance(b, ast.Attribute) and b.attr == "Ports"]
    )
    inherited: list[dict[str, object]] = []
    if depth < 8:
        for base in bases:
            if not isinstance(base, ast.Name):
                continue
            bound = index.binding(definition.file, base.id)
            base_node = index.definition_node(bound) if isinstance(bound, Definition) else None
            if not isinstance(bound, Definition) or not isinstance(base_node, ast.ClassDef):
                continue
            found = _class_ports(index, bound, base_node, depth + 1)
            if found is None:
                continue
            if block is None:
                return found
            inherited.extend(entry for entry in found if entry not in inherited)
    if block is None:
        return None
    text = index.text(definition.file) or ""
    tree = index.tree(definition.file)
    ports = inherited
    own: list[dict[str, object]] = []
    for stmt in block.body:
        attrs, value = _port_targets(stmt)
        if not attrs:
            continue
        held = next(
            (p for p in own if isinstance(value, ast.Name) and value.id in _attributes(p)), None
        )
        entry = held if held is not None else _port_entry(text, definition.file, stmt)
        if entry is None:
            continue
        made: list[dict[str, object]] = []
        if held is None:
            from wfpy._agent_source import port_is_file

            # Whether the decorator reads it as a File port, from its type; None
            # when that type is not read without running the file.
            entry["isFile"] = port_is_file(text, tree, stmt)
            # The class whose `Ports` writes it, which a subclass's node shares.
            entry["owner"] = node.name
            made.append(entry)
            attrs = attrs[1:]
        if entry["bare"]:
            # `Input = In` of a `Port[T]` not called: a port of each name.
            made.extend({**entry, "attr": a, "name": a, "line": stmt.lineno} for a in attrs)
        else:
            # A second attribute of one port.
            entry["aliases"] = [*cast("list[str]", entry["aliases"]), *attrs]
        taken = {*attrs, *(port["attr"] for port in made)}
        ports = [port for port in ports if port["attr"] not in taken]
        own = [port for port in own if port["attr"] not in taken]
        ports.extend(made)
        own.extend(made)
    _note_shared_name(ports, own)
    return ports


def _attributes(port: Mapping[str, object]) -> list[str]:
    """What a connection may write after the dot for a port of `declared_ports`."""
    return [str(port["attr"]), *cast("list[str]", port.get("aliases") or [])]


def _note_shared_name(ports: list[dict[str, object]], own: list[dict[str, object]]) -> None:
    """Say on the later one that two ports of one side have one name
    (``sharesName``), the class the runtime refuses, in its words and of the
    pair it names (`types.extract_ports`). A name or a direction written in a
    way this reading does not follow is not compared."""
    named: dict[tuple[str, str], dict[str, object]] = {}
    inherited = [port for port in ports if not any(port is mine for mine in own)]
    for port in ports:
        port.pop("sharesName", None)
    for port in [*sorted(inherited, key=lambda entry: str(entry["attr"])), *own]:
        if port["nameUnread"] or not port["declared"]:
            continue
        side, name = str(port["direction"]), str(port["name"])
        first = named.setdefault((side, name), port)
        if first is not port:
            port["sharesName"] = shared_name_refusal(
                f"{first['owner']}.Ports.{first['attr']}",
                f"{port['owner']}.Ports.{port['attr']}",
                side,
                name,
                cast(int, port["line"]),
            )
            return


def reads_every_port(index: ProjectIndex, file: str | Path, ref: str) -> bool:
    """Whether `declared_ports` has every port of the class ``ref`` names:
    each statement of its ``Ports``, and of those it takes ports from, is
    one it reads. False for what is not followed to a class of the project."""
    bound, called = _ref_binding(index, file, ref)
    if called or not isinstance(bound, Definition):
        return False
    named = all(not port["nameUnread"] for port in declared_ports(index, file, ref) or [])
    return named and _read_whole(index, bound, 0)


def _read_whole(index: ProjectIndex, definition: Definition, depth: int) -> bool:
    node = index.definition_node(definition)
    if not isinstance(node, ast.ClassDef) or depth > 8:
        return False
    block = next(
        (stmt for stmt in node.body if isinstance(stmt, ast.ClassDef) and stmt.name == "Ports"),
        None,
    )
    read = True
    if block is None:
        # `Ports = Shared`: ports, by a name that is not followed.
        read = not any(
            isinstance(target, ast.Name) and target.id == "Ports"
            for stmt in node.body
            if isinstance(stmt, ast.Assign)
            for target in stmt.targets
        )
    known: set[str] = set()
    for stmt in block.body if block is not None else []:
        attrs, value = _port_targets(stmt)
        if isinstance(stmt, ast.Pass) or (
            isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant)
        ):
            continue
        aliased = isinstance(value, ast.Name) and value.id in known
        if not attrs or value is None or not (aliased or _port_call(value) is not None):
            return False
        known.update(attrs)
    for base in (block or node).bases:
        if block is not None:
            if not (isinstance(base, ast.Attribute) and base.attr == "Ports"):
                return False
            base = base.value
        if not isinstance(base, ast.Name):
            return False
        if base.id == "object":
            continue
        bound = index.binding(definition.file, base.id)
        if not isinstance(bound, Definition) or not _read_whole(index, bound, depth + 1):
            return False
    return read


def _port_targets(stmt: ast.stmt) -> tuple[list[str], ast.expr | None]:
    """The attributes a statement of a ``Ports`` block binds and what it
    binds them to: none where one is no plain name, or a private one, which
    the runtime does not take as a port (`types.extract_ports`)."""
    targets: list[ast.expr] = []
    value: ast.expr | None = None
    if isinstance(stmt, ast.Assign):
        targets, value = stmt.targets, stmt.value
    elif isinstance(stmt, ast.AnnAssign):
        targets, value = [stmt.target], stmt.value
    names = [target.id for target in targets if isinstance(target, ast.Name)]
    if value is None or len(names) != len(targets) or any(n.startswith("_") for n in names):
        return [], None
    return names, value


def _port_call(value: ast.expr) -> tuple[ast.Subscript, ast.Call | None] | None:
    """The ``Port[T]`` of a declaration, and its call where it has one."""
    call = value if isinstance(value, ast.Call) else None
    factory = call.func if call is not None else value
    if isinstance(factory, ast.Subscript) and _decorator_name(factory.value) == "Port":
        return factory, call
    return None


def _port_entry(text: str, file: Path, stmt: ast.stmt) -> dict[str, object] | None:
    """``Name = Port[T](...)`` (or the bare ``Port[T]``) as a port, of its
    first attribute; ``None`` for any other statement of a ``Ports`` block."""
    attrs, value = _port_targets(stmt)
    if not attrs or value is None:
        return None
    written = _port_call(value)
    if written is None:
        return None
    factory, call = written
    name = attrs[0]
    name_unread = False
    direction = "inout"
    stated = False
    unread = False
    ext: str | None = None
    ext_text: str | None = None
    if call is not None:
        first = call.args[0] if call.args else None
        if isinstance(first, ast.Constant) and isinstance(first.value, str):
            name = first.value
        elif first is not None:
            name_unread = not isinstance(first, ast.Constant)
        for keyword in call.keywords:
            given = keyword.value
            stated = stated or keyword.arg == "direction"
            if not isinstance(given, ast.Constant) or not isinstance(given.value, str):
                # `direction=OUT`: stated, by a name this reading does not follow.
                unread = unread or keyword.arg == "direction"
                if keyword.arg in ("name", None):
                    name_unread = not isinstance(given, ast.Constant)
                if keyword.arg == "ext":
                    ext_text = _segment(text, given) or "..."
                continue
            if keyword.arg == "name":
                name = given.value
            elif keyword.arg == "direction":
                direction = given.value
            elif keyword.arg == "ext":
                ext = given.value
    # `declared` is the direction as it is written (`inout` when it is not),
    # which the runtime's graph gives, and empty when it is written in a way
    # that is not read here; `stated` is whether it is written at all;
    # `direction` is the side it is drawn on.
    declared = "" if unread else direction
    direction = port_side(name, direction)
    entry: dict[str, object] = {
        "attr": attrs[0],
        # Its other attributes (`Input = In`, `A = B = Port[T]()`).
        "aliases": [],
        "bare": call is None,
        "name": name,
        # `name=NAME`: not followed, and `name` is then the attribute.
        "nameUnread": name_unread,
        "direction": direction,
        "declared": declared,
        "stated": stated,
        "type": type_text(_segment(text, factory.slice) or "any", resource_names(text)),
        "role": "data",
        "file": str(file),
        "line": stmt.lineno,
    }
    # The extension, which says what a generation agent makes
    # (`_agent_source.output_kind`): as written, or the text of one written
    # by a name (`ext=EXT`), which is not followed. A port's extension is
    # its declaration's, by `ext=` or by its type (`Port[File(ext=".md")]`,
    # `types.PortFactory`); two that differ are a class wfpy refuses, and
    # no extension is said for it.
    typed = type_ext(_segment(text, factory.slice) or "", resource_names(text))
    if ext and typed and ext != typed:
        ext = None
    elif not ext and ext_text is None and typed:
        ext = typed
    if ext is not None:
        entry["ext"] = ext
    if ext_text is not None:
        entry["extText"] = ext_text
    return entry
