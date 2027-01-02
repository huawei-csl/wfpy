"""A person's Python files, imported from their source.

Python keeps a compiled copy of each module it imports (``__pycache__``), and
takes it for the source's as long as the time of the source, in whole seconds,
and its size are the ones the copy was made of. A file saved twice within a
second with the same size (a digit changed, a name for another of its length),
and imported between the two, is the old code from then on, with no word. An
editor does that: an edit, ``wfpy plan`` to draw it, the next edit.

So wfpy reads the files of a person's project from their source each time, and
writes no compiled copy into the project. It holds for a file wfpy imports by
its path (`from_source`: the workflow's own, a validator's), and, in a process
of the ``wfpy`` command, for whatever is imported from the project's folders
(`import_from_source`), as it starts or in a firing. The standard library and
the installed packages are imported as ever, compiled. A program that calls
``run()`` imports its modules itself, and nothing here touches that.

The folders it puts on ``sys.path`` for that (`put_on_the_path`) are the
project's, and none where a package is installed (`installed_paths`).
"""

from __future__ import annotations

import os
import sys
import threading
from collections.abc import Iterable, Mapping
from importlib.machinery import (
    BYTECODE_SUFFIXES,
    EXTENSION_SUFFIXES,
    SOURCE_SUFFIXES,
    ExtensionFileLoader,
    FileFinder,
    ModuleSpec,
    PathFinder,
    SourceFileLoader,
    SourcelessFileLoader,
)
from pathlib import Path
from typing import Any

from wfpy._source_bytes import SourceError, bytes_to_import, decode_source, revision_of


class _FromSource(SourceFileLoader):
    """Python's loader of a source file, without the compiled copy: where a
    source has no time to hold one to, it reads none and writes none
    (``SourceLoader.path_stats``). The rest is Python's own, so that an error
    in the file has the traceback it always had, with no line of wfpy's.

    It keeps the bytes it read for the import, by which a drawing says which
    text of the file it shows (`revision_read`): the file may be another by
    the time the drawing is made. What the drawing reads of the file then is
    read from them too (`_source_bytes.one_text_of_each`)."""

    source_read: bytes | None = None

    def path_stats(self, path: Any) -> Mapping[str, Any]:
        raise OSError(f"{path} is read from its source")

    def get_data(self, path: str) -> bytes:
        if self.source_read is not None or path != self.path:
            return super().get_data(path)
        self.source_read = bytes_to_import(path, lambda: super(_FromSource, self).get_data(path))
        return self.source_read


def revision_read(module: Mapping[str, Any]) -> dict[str, str]:
    """The file that a module of the project was imported from, with the word
    for the text it had then (`_source_bytes.revision_of`). *module* is what the
    module holds, its ``__dict__``. Nothing for a module that wfpy did not
    import from its source (an installed library, a program's own), since what
    its file holds now may not be what was imported."""
    loader = getattr(module.get("__spec__"), "loader", None)
    if not isinstance(loader, _FromSource) or loader.source_read is None:
        return {}
    try:
        return {loader.path: revision_of(decode_source(loader.source_read, loader.path).text)}
    except SourceError:
        return {}


def from_source(spec: ModuleSpec | None) -> ModuleSpec | None:
    """The *spec* of a file imported by its path, to be read from its source.
    One of an extension module, or of a compiled file alone, is as it was."""
    if spec is not None and type(spec.loader) is SourceFileLoader:
        spec.loader = _FromSource(spec.loader.name, spec.loader.path)
    return spec


#: The folders whose modules are read from their source: those `wfpy run` puts
#: on the import path for a workflow, each with all it holds.
_folders: frozenset[Path] = frozenset()

#: What `put_on_the_path` added to `sys.path`.
_added: set[str] = set()

_find_in = FileFinder.path_hook(
    (ExtensionFileLoader, EXTENSION_SUFFIXES),
    (_FromSource, SOURCE_SUFFIXES),
    (SourcelessFileLoader, BYTECODE_SUFFIXES),
)


def import_from_source(folders: Iterable[Path]) -> None:
    """From here on in this process, import what is in *folders* from its
    source, but for the libraries installed there (a project's ``.venv``)."""
    global _folders
    _folders |= {Path(os.path.realpath(folder)) for folder in folders}
    if _finder_of not in sys.path_hooks:
        sys.path_hooks.insert(0, _finder_of)
    if _GivenByPath not in sys.meta_path and PathFinder in sys.meta_path:
        sys.meta_path.insert(sys.meta_path.index(PathFinder) + 1, _GivenByPath)
    # Python keeps the finder of each folder it has looked in: of the folder
    # `python -m wfpy.cli` was started in, before any workflow was named.
    for entry in list(sys.path_importer_cache):
        if _is_the_persons(entry):
            sys.path_importer_cache.pop(entry, None)


def put_on_the_path(folders: Iterable[Path]) -> None:
    """Import from *folders* first, in their order. One that is on
    ``sys.path`` stays where it is: whoever put it there did so."""
    for folder in reversed(list(folders)):
        if str(folder) not in sys.path:
            sys.path.insert(0, str(folder))
            _added.add(str(folder))


def installed_paths() -> list[str]:
    """Where this Python's packages are: ``sys.path``, but for the folders of
    a project that `put_on_the_path` added. What a project has beside its
    workflow is no installed package, whatever it calls itself."""
    return [entry for entry in sys.path if entry not in _added]


def _finder_of(entry: str) -> Any:
    """The path hook (`sys.path_hooks`): the finder of one folder."""
    if not _is_the_persons(entry):
        raise ImportError("not of the project", path=entry)
    return _find_in(entry)


#: The names each thread is asking the later finders for (`_GivenByPath`).
_asking = threading.local()


class _GivenByPath:
    """For a file that a finder after Python's own gives by its path, which
    asks no path hook: a project installed editable by setuptools, where the
    path does not lead to its packages, has such a finder, and it gives a
    package's ``__init__.py`` and a module of one file so. This one comes
    right after Python's own, and asks those after it, in their order.

    It finds nothing where one of those asks every finder, this one too, which
    would go round for ever, and where a program has put others in the place of
    the finders and asks them itself: Python goes on from there."""

    @classmethod
    def find_spec(cls, name: str, path: Any = None, target: Any = None) -> ModuleSpec | None:
        finders, asking = list(sys.meta_path), _asking.__dict__.setdefault("names", set())
        if cls not in finders or name in asking:
            return None
        asking.add(name)
        try:
            for finder in finders[finders.index(cls) + 1 :]:
                find = getattr(finder, "find_spec", None)
                if find is None:
                    return None  # one of the old kind, which Python asks its own way
                spec: ModuleSpec | None = find(name, path, target)
                if spec is not None:
                    file = spec.loader.path if type(spec.loader) is SourceFileLoader else None
                    if file is not None and _is_the_persons(os.path.dirname(file)):
                        return from_source(spec)
                    return spec
            return None
        finally:
            asking.discard(name)


def _is_the_persons(entry: str) -> bool:
    """Whether the folder *entry* is of the person's project: in one of its
    folders by its name or where a link leads, and a library by neither."""
    paths = {Path(os.path.abspath(entry)), Path(os.path.realpath(entry))}
    if any(_is_a_library(path) for path in paths):
        return False
    # Not one folder after another: a program that loads many workflows has many.
    return any(not _folders.isdisjoint((path, *path.parents)) for path in paths)


#: Where the standard library's modules are, which a project may hold too (a
#: Python installed in the home folder, under a repository of its own), and
#: wfpy, whose own repository has workflows (`examples`).
_LIBRARIES = {Path(os.path.realpath(os.path.dirname(file))) for file in (os.__file__, __file__)}


def _is_a_library(path: Path) -> bool:
    if not {"site-packages", "dist-packages"}.isdisjoint(path.parts):
        return True
    return any(path.is_relative_to(folder) for folder in _LIBRARIES)
