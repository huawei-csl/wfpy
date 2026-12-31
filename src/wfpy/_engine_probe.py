"""Whether an engine's code loads, asked of the model host's own Python.

``wfpy engines check`` runs this file by its path in a process of its own
(``<python> -I -B _engine_probe.py <_model_host.py>``): the question on stdin
as JSON, the answer on stdout. The code is loaded by the host file's
`FolderEngine`, so by the rule a model's process has, and none of its functions
is called: no library is imported by this file, no model loaded.

Standard library only, and nothing of wfpy: a host's Python has none."""

from __future__ import annotations

import importlib.util
import inspect
import json
import os
import sys
import types
from typing import Any


def _host_file(path: str) -> Any:
    spec = importlib.util.spec_from_file_location("wfpy_model_host", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def probe(host_file: str, asked: dict[str, Any]) -> dict[str, Any]:
    """What loading the engine says: ``python`` and ``packages`` (what the
    host's Python lacks, in the host's words, or None), ``code`` (its mistake,
    or None), ``absent`` (those of its packages that only some models need, and
    that are not there), ``functions`` (those of ``calls`` it has, each with
    whether it takes that many values) and ``imported`` (the packages loading it
    brought in)."""
    program = _host_file(host_file)
    about = asked["about"]
    host: Any = types.SimpleNamespace(name=asked["host"])
    said: dict[str, Any] = {"runs": ".".join(str(part) for part in sys.version_info[:3])}

    def refused(call: Any) -> str | None:
        try:
            call()
        except program.HostError as exc:
            return str(exc.message)
        return None

    def engine(**keys: Any) -> Any:
        made = program.FolderEngine(asked["folder"])
        made.about = {"name": about["name"], **keys}
        return made

    # Each alone, so that one missing thing does not hide the next.
    for key in ("python", "packages"):
        one = engine(**{key: about.get(key)})
        one._load_code = lambda: None
        said[key] = refused(lambda one=one: one.start(host))
    packages = about.get("packages") or []
    said["absent"] = [p for p in packages if p.get("for") and not program._found(p["module"])]
    whole = engine(answers=about.get("answers"))
    before = set(sys.modules)
    loaded: list[Any] = []
    said["code"] = refused(lambda: loaded.append(whole._load_code()))
    modules = {str(package["module"]) for package in packages}
    said["imported"] = sorted(
        name for name in modules if name in sys.modules and name not in before
    )
    said["functions"] = {}
    module = loaded[0] if loaded else sys.modules.get("wfpy_engine.engine")
    for name, count in asked["calls"].items():
        function = getattr(module, name, None)
        if callable(function):
            try:
                inspect.signature(function).bind(*[None] * count)
                said["functions"][name] = True
            except TypeError:
                said["functions"][name] = False
            except ValueError:  # a function of C, whose arguments are not said
                said["functions"][name] = True
    return said


def main() -> None:
    # What the engine's code prints goes to stderr, as in a model's process.
    answer = os.fdopen(os.dup(1), "w", encoding="utf-8")
    os.dup2(2, 1)
    asked = json.loads(sys.stdin.read())
    json.dump(probe(sys.argv[1], asked), answer)
    answer.close()


if __name__ == "__main__":
    main()
