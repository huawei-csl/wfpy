"""Templates of the classes a node is made from, and where they are found.

A template is a small Python module that holds one class:

- the first line of its docstring is the label, the second the description;
- then its imports, and exactly one class with the decorator of its kind
  (`@agent` under `agent/`), named as the class is offered;
- nothing else at the top level. Making a node from it copies the class and
  the names it imports into the workflow file, so the class has to stand
  alone. A long prompt is written inline, or put in a skill.

Three folders are searched for a kind, nearest first. The id of a template is
the stem of its file, and the nearest template of an id wins:

1. ``workspace``: ``.wfpy/templates/<kind>/`` at the project root, the folder
   with a ``pyproject.toml`` or a ``.git`` above the workflow file, where
   ``.wfpy/connectors.toml`` lives;
2. ``user``: ``$XDG_CONFIG_HOME/wfpy/templates/<kind>/``
   (``~/.config/wfpy/templates/<kind>/``), beside ``connectors.toml``;
3. ``wfpy``: the templates this wfpy ships, ``wfpy/templates/<kind>/``.

So a workspace ``agent/blank.py`` changes what a new agent is: a team sets its
house default (a connector, a model, a skill) there. The files are read with
libcst, never imported. A file that breaks a rule is listed with its
``problem`` and cannot be used.
"""

from __future__ import annotations

import dataclasses
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import libcst as cst
from libcst.metadata import MetadataWrapper, PositionProvider

from wfpy._source_bytes import SourceError
from wfpy._source_bytes import source_text as read_source_text

TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"

# The id of the template a kind is made from when none is named.
BLANK = "blank"

# The folders, nearest first.
FOLDERS = ("workspace", "user", "wfpy")


class TemplateError(ValueError):
    """A template that is not there, or that breaks a rule."""

    def __init__(self, message: str, code: str, **details: Any) -> None:
        super().__init__(message)
        self.code = code
        self.details = details


@dataclass(frozen=True)
class TemplateRoot:
    """One folder templates of a kind are looked for in."""

    folder: str
    path: Path


@dataclass(frozen=True)
class ImportedName:
    """A name a template imports: `from <module> import <name>`, or
    `import <module>` (then `name` is None)."""

    module: str
    name: str | None


@dataclass(frozen=True)
class Template:
    """One template, as its file reads."""

    id: str
    kind: str
    label: str
    description: str
    class_name: str
    folder: str
    path: Path
    shadows: tuple[str, ...] = ()
    problem: str | None = None
    imports: tuple[ImportedName, ...] = field(default=(), repr=False)

    def to_json(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "label": self.label,
            "className": self.class_name,
            "description": self.description,
            "folder": self.folder,
            "path": str(self.path),
            "shadows": list(self.shadows),
            "problem": self.problem,
        }

    def choice(self) -> dict[str, Any]:
        """The template as an IDE offers it: a choice of the "new" rows of a
        type pick, in the shape of a Dialogram wizard choice. The blank names
        no template, as a `createTaskType` without one makes it."""
        where = "" if self.folder == "wfpy" else self.folder
        return {
            "label": self.label,
            "description": " · ".join(part for part in (where, self.description) if part),
            "typeName": self.class_name,
            "args": {} if self.id == BLANK else {"template": self.id},
        }


def workspace_root(start: str | Path | None) -> Path | None:
    """The project root above `start`, as `.wfpy/connectors.toml` is found."""
    from wfpy.connectors import workspace_root as connectors_root

    return connectors_root(start)


def user_dir() -> Path:
    """``$XDG_CONFIG_HOME/wfpy/templates`` (``~/.config/wfpy/templates``)."""
    base = os.environ.get("XDG_CONFIG_HOME") or str(Path.home() / ".config")
    return Path(base) / "wfpy" / "templates"


def template_roots(kind: str, file: str | Path | None = None) -> list[TemplateRoot]:
    """The folders templates of `kind` are looked for in, nearest first.

    The workspace folder is the one of the project `file` is in (the current
    directory when no file is given), and is left out when there is no
    project root above it.
    """
    roots: list[TemplateRoot] = []
    workspace = workspace_root(file if file is not None else Path.cwd())
    if workspace is not None:
        roots.append(TemplateRoot("workspace", workspace / ".wfpy" / "templates" / kind))
    roots.append(TemplateRoot("user", user_dir() / kind))
    roots.append(TemplateRoot("wfpy", TEMPLATES_DIR / kind))
    return roots


def _docstring_lines(module: cst.Module) -> list[str] | None:
    docstring = module.get_docstring(clean=True)
    if docstring is None:
        return None
    return [line.strip() for line in docstring.splitlines()]


def _decorator_name(decorator: cst.Decorator) -> str:
    target = decorator.decorator
    if isinstance(target, cst.Call):
        target = target.func
    if isinstance(target, cst.Name):
        return target.value
    if isinstance(target, cst.Attribute):
        return target.attr.value
    return ""


def _dotted(node: cst.BaseExpression) -> str:
    if isinstance(node, cst.Name):
        return node.value
    if isinstance(node, cst.Attribute):
        return f"{_dotted(node.value)}.{node.attr.value}"
    return ""


def parse_template(text: str, kind: str) -> tuple[cst.ClassDef, list[ImportedName], list[str]]:
    """The class of a template, the names it imports, and its docstring
    lines. Raises `TemplateError` for a file that breaks a rule."""
    try:
        module = cst.parse_module(text)
    except cst.ParserSyntaxError as exc:
        raise TemplateError(f"it does not parse: {exc.message} (line {exc.raw_line})", "template_syntax") from None
    lines = _docstring_lines(module)
    if not lines or not lines[0]:
        raise TemplateError(
            "it has no docstring: its first line is the label", "template_no_docstring"
        )
    positions = MetadataWrapper(module, unsafe_skip_copy=True).resolve(PositionProvider)

    def line_of(node: cst.CSTNode) -> int:
        return positions[node].start.line

    classes: list[cst.ClassDef] = []
    imports: list[ImportedName] = []
    for index, statement in enumerate(module.body):
        if isinstance(statement, cst.ClassDef):
            if not any(_decorator_name(dec) == kind for dec in statement.decorators):
                raise TemplateError(
                    f"line {line_of(statement)}: class {statement.name.value} is not decorated @{kind}",
                    "template_shape",
                )
            classes.append(statement)
            continue
        if not isinstance(statement, cst.SimpleStatementLine):
            raise TemplateError(
                f"line {line_of(statement)}: top-level code other than imports and the class",
                "template_shape",
            )
        for small in statement.body:
            if index == 0 and isinstance(small, cst.Expr) and isinstance(small.value, cst.SimpleString):
                continue  # the docstring
            if isinstance(small, cst.ImportFrom):
                module_name = _dotted(small.module) if small.module is not None else ""
                if small.relative or not module_name or isinstance(small.names, cst.ImportStar):
                    raise TemplateError(
                        f"line {line_of(small)}: a relative or star import cannot be copied",
                        "template_import",
                    )
                if module_name == "__future__":
                    continue  # the file it is copied into decides its own
                for alias in small.names:
                    if alias.asname is not None or not isinstance(alias.name, cst.Name):
                        raise TemplateError(
                            f"line {line_of(small)}: an import with `as` cannot be copied",
                            "template_import",
                        )
                    imports.append(ImportedName(module_name, alias.name.value))
            elif isinstance(small, cst.Import):
                for alias in small.names:
                    if alias.asname is not None:
                        raise TemplateError(
                            f"line {line_of(small)}: an import with `as` cannot be copied",
                            "template_import",
                        )
                    imports.append(ImportedName(_dotted(alias.name), None))
            else:
                raise TemplateError(
                    f"line {line_of(small)}: top-level code other than imports and the class",
                    "template_shape",
                )
    if len(classes) != 1:
        raise TemplateError(
            f"it holds {len(classes)} classes decorated @{kind}, not one", "template_shape"
        )
    return classes[0], imports, lines


def read_template(path: Path, kind: str, folder: str) -> Template:
    """The template in `path`, with its `problem` when it breaks a rule."""
    template_id = path.stem
    try:
        text = read_source_text(path)
        cls, imports, lines = parse_template(text, kind)
    except (OSError, SourceError) as exc:
        return Template(template_id, kind, template_id, "", "", folder, path, problem=f"it cannot be read: {exc}")
    except TemplateError as exc:
        return Template(template_id, kind, template_id, "", "", folder, path, problem=str(exc))
    return Template(
        id=template_id,
        kind=kind,
        label=lines[0],
        description=lines[1] if len(lines) > 1 else "",
        class_name=cls.name.value,
        folder=folder,
        path=path,
        imports=tuple(imports),
    )


def _template_files(root: Path) -> list[Path]:
    if not root.is_dir():
        return []
    return sorted(
        path
        for path in root.glob("*.py")
        if path.is_file() and not path.name.startswith(("_", "."))
    )


def list_templates(kind: str, file: str | Path | None = None) -> list[Template]:
    """Every template of `kind`, the nearest of each id: the blank first,
    then by label. Each lists the folders whose template of its id it hides
    (`shadows`)."""
    found: dict[str, Template] = {}
    hidden: dict[str, list[str]] = {}
    for root in template_roots(kind, file):
        for path in _template_files(root.path):
            if path.stem in found:
                hidden.setdefault(path.stem, []).append(root.folder)
                continue
            found[path.stem] = read_template(path, kind, root.folder)
    templates = [
        dataclasses.replace(t, shadows=tuple(hidden.get(t.id, ()))) for t in found.values()
    ]
    return sorted(templates, key=lambda t: (t.id != BLANK, t.label.lower(), t.id))


def find_template(kind: str, template_id: str, file: str | Path | None = None) -> Template:
    """The template `template_id` of `kind`, the nearest one. Raises
    `TemplateError` when there is none, or when it breaks a rule."""
    templates = list_templates(kind, file)
    for template in templates:
        if template.id == template_id:
            if template.problem:
                raise TemplateError(
                    f"The {kind} template '{template_id}' ({template.path}) cannot be used: {template.problem}",
                    "template_problem",
                    template=template_id,
                    path=str(template.path),
                )
            return template
    usable = [t.id for t in templates if not t.problem]
    raise TemplateError(
        f"No {kind} template '{template_id}'"
        + (f": the templates are {', '.join(usable)}" if usable else f": there are no {kind} templates"),
        "template_not_found",
        template=template_id,
        templates=usable,
    )


def find_usable_blank(kind: str, file: str | Path | None = None) -> Template | None:
    """The nearest blank of `kind` that can be used, None when no folder
    holds one.

    A blank is the template a class is made from when none is named, so a
    workspace or user blank that breaks a rule would stop every new class of
    its kind. It does not: the next folder's blank is used, and the broken
    one is listed with its `problem` as any other template is.
    """
    for root in template_roots(kind, file):
        path = root.path / f"{BLANK}.py"
        if not path.is_file():
            continue
        template = read_template(path, kind, root.folder)
        if not template.problem:
            return template
    return None


def lookup(kind: str, file: str | Path | None = None) -> dict[str, Any]:
    """What `wfpy templates --json` prints: the folders, nearest first, and
    every template found in them."""
    return {
        "kind": kind,
        "roots": [
            {"folder": root.folder, "path": str(root.path), "exists": root.path.is_dir()}
            for root in template_roots(kind, file)
        ],
        "templates": [template.to_json() for template in list_templates(kind, file)],
    }
