"""What each way to install wfpy brings, from the packages as a release builds
them: ``python tests/manual/check_installs.py DIST [pip's options]``, run by the
Python to install them on. CI runs it on the oldest and the newest.

``DIST`` holds the wheel and the source of wfpy and of `engines/diffusers`:

    python -m build --outdir dist
    python -m build --outdir dist engines/diffusers

- The two are of one version, and wfpy asks for the engine of that one alone.
- Plain wfpy has no engine of a model: no file of one, and no import of
  diffusers, torch or huggingface_hub in any of its files. One is let pass: the
  host file imports torch for an engine that says it uses it.
- The package of the engine has its two files, and asks for nothing.
- Each install is made in an environment of its own, and wfpy's commands are
  run there. One that brings large libraries is only resolved (pip's
  ``--dry-run``), and each package it would bring is held to `EXTRAS`.
- What is installed is the two wheels of ``DIST``, by their paths. An index may
  have a wfpy of the same version, the last release's, and any package under
  the name of the engine: pip's own report says where it took each from, and the
  check fails where it is another place. wfpy's requirements come from an index.
"""

from __future__ import annotations

import ast
import email
import json
import os
import re
import shlex
import subprocess
import sys
import tempfile
import venv
import zipfile
from pathlib import Path
from typing import Any

#: What each extra brings beside wfpy's own requirements, on Python 3.11 and
#: newer; on 3.10 the engine alone.
LIBRARIES = {
    "diffusers", "transformers", "accelerate", "safetensors", "pillow", "peft", "sentencepiece",
    "protobuf", "ftfy",
}  # fmt: skip
EXTRAS = {
    "diffusers": (True, set()),
    "local": (True, LIBRARIES),
    "video": (False, {"imageio", "imageio-ffmpeg"}),
}
#: The imports of a model's libraries that wfpy keeps: file and name.
KEPT = {("wfpy/_model_host.py", "torch")}
NOT_WFPYS = {"diffusers", "torch", "huggingface_hub", "transformers", "accelerate"}

MODEL = '[models.vega]\nmodel = "org/vega"\n'


def of_one_name(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def the_one(dist: Path, pattern: str) -> Path:
    found = sorted(dist.glob(pattern))
    assert len(found) == 1, f"{dist} must have one {pattern}, and has {[f.name for f in found]}"
    return found[0]


def metadata(wheel: zipfile.ZipFile) -> email.message.Message:
    [name] = [n for n in wheel.namelist() if n.endswith(".dist-info/METADATA")]
    return email.message_from_bytes(wheel.read(name))


def imported(text: bytes) -> set[str]:
    """The packages a file imports: by a statement, or by a name written out."""
    found: set[str] = set()
    for node in ast.walk(ast.parse(text)):
        if isinstance(node, ast.Import):
            found |= {alias.name for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            found.add(node.module)
        elif isinstance(node, ast.Call) and node.args:
            called = node.func.attr if isinstance(node.func, ast.Attribute) else ""
            called = node.func.id if isinstance(node.func, ast.Name) else called
            first = node.args[0]
            if called in ("import_module", "__import__") and isinstance(first, ast.Constant):
                found.add(str(first.value))
    return {name.split(".")[0] for name in found}


def the_wheels(dist: Path) -> tuple[str, dict[str, Path]]:
    """Both, read and not installed: the version they are of, and each by the
    name of its package."""
    for source in ("wfpy-[0-9]*.tar.gz", "wfpy_diffusers-*.tar.gz"):
        the_one(dist, source)
    built = {
        "wfpy": the_one(dist, "wfpy-[0-9]*.whl").resolve(),
        "wfpy-diffusers": the_one(dist, "wfpy_diffusers-*.whl").resolve(),
    }
    with zipfile.ZipFile(built["wfpy"]) as wheel:
        said = metadata(wheel)
        names = wheel.namelist()
        assert not [n for n in names if "diffusers" in n], "plain wfpy has files of the engine"
        assert "wfpy/engines/fake/engine.toml" in names
        kept = {
            (name, package)
            for name in names if name.endswith(".py")
            for package in imported(wheel.read(name)) & NOT_WFPYS
        }  # fmt: skip
        assert kept == KEPT, f"wfpy imports a model's libraries: {sorted(kept - KEPT)}"
    with zipfile.ZipFile(built["wfpy-diffusers"]) as wheel:
        engine = metadata(wheel)
        code = {n for n in wheel.namelist() if ".dist-info/" not in n}
        assert code == {f"wfpy_diffusers/{n}" for n in ("__init__.py", "engine.py", "engine.toml")}
        assert wheel.read("wfpy_diffusers/__init__.py") == b""
        assert engine.get_all("Requires-Dist") is None, "the engine asks for a package"
        assert any("LICENSE" in n for n in wheel.namelist())
    version = str(said["Version"])
    assert engine["Version"] == version, f"wfpy is {version}, its engine {engine['Version']}"
    asks = [r for r in said.get_all("Requires-Dist") or [] if r.startswith("wfpy-diffusers")]
    assert len(asks) == 2 and all(f"=={version};" in one for one in asks), asks
    return version, built


class Place:
    """An environment of its own, with a project that has one model."""

    def __init__(self, folder: Path, built: dict[str, Path], pip: list[str]) -> None:
        self.python = str(folder / "env" / ("Scripts" if os.name == "nt" else "bin") / "python")
        venv.create(folder / "env", with_pip=True)
        self.project = folder / "flow"
        (self.project / ".wfpy").mkdir(parents=True)
        (self.project / ".wfpy" / "connectors.toml").write_text(MODEL)
        self.built = {name: wheel.as_uri() for name, wheel in built.items()}
        # For the engine that an extra of wfpy's asks for by its name.
        constraints = folder / "built.txt"
        constraints.write_text("".join(f"{name} @ {at}\n" for name, at in self.built.items()))
        self.pip = ["--constraint", str(constraints), *pip]
        self.env = {**os.environ, "HOME": str(folder), "XDG_CONFIG_HOME": str(folder)}
        self.env.pop("PYTHONPATH", None)

    def run(self, *argv: str, status: int = 0) -> str:
        done = subprocess.run(
            [self.python, *argv], cwd=self.project, env=self.env, capture_output=True, text=True,
            timeout=900, check=False,
        )  # fmt: skip
        said = done.stdout + done.stderr
        assert done.returncode == status, f"{shlex.join(argv)}: {done.returncode}\n{said}"
        return said

    def install(self, package: str, extra: str = "", *options: str) -> set[str]:
        """The names of the packages pip brings for the wheel of ``package``
        that was built, with its ``extra``."""
        report = self.project.parent / "report.json"
        asked = f"{package}{extra and f'[{extra}]'} @ {self.built[package]}"
        options = ("--quiet", "--report", str(report), *options)
        self.run("-m", "pip", "install", *options, *self.pip, asked)
        found: list[dict[str, Any]] = json.loads(report.read_text())["install"]
        taken = {of_one_name(one["metadata"]["name"]): one["download_info"]["url"] for one in found}
        for name in taken.keys() & self.built.keys():
            assert taken[name] == self.built[name], (
                f"pip took {name} from {taken[name]}, and not what was built, {self.built[name]}"
            )
        return set(taken)

    def would_install(self, package: str, extra: str = "") -> set[str]:
        """The same with nothing installed, and whatever is there passed over."""
        return self.install(package, extra, "--dry-run", "--ignore-installed")

    def wfpy(self, *argv: str, status: int = 0) -> str:
        return self.run("-c", "from wfpy.cli import main; main()", *argv, status=status)


def main(dist: Path, pip: list[str]) -> None:
    version, built = the_wheels(dist)
    print(f"The two packages are of {version}, and plain wfpy has no engine of a model.")
    newer = sys.version_info >= (3, 11)
    with tempfile.TemporaryDirectory(prefix="wfpy-installs-") as folder:
        place = Place(Path(folder), built, pip)
        # `pip install wfpy`, then the line it says for a model.
        assert "wfpy" in place.install("wfpy")
        plain = place.would_install("wfpy")
        said = place.wfpy("models", "pull", "vega", status=1)
        first = "First, PyTorch, the build for your card: https://pytorch.org"
        package = "'wfpy[local]'"
        if not newer:
            # No library of the extra's runs there: the model needs another Python.
            own = "{}.{}".format(*sys.version_info)
            first = f"First, a newer Python for its models: 3.11 or more, and wfpy's own is {own}. "
            first += "Name it in [hosts.default] python ="
            package = "'wfpy[diffusers]'"
        assert said == (
            "Error: the model 'vega' needs the engine 'diffusers', which is not installed.\n"
            f"  {first}\n  Then, to install the engine:\n"
            f"  {place.python} -m pip install {package}\n"
        ), said
        assert "not installed" in place.wfpy("engines", "list")
        print("wfpy: no engine but `fake`. A model says how to get one.")
        for extra, (engine, libraries) in EXTRAS.items():
            brings = place.would_install("wfpy", extra)
            missing = (libraries if newer else set()) - brings
            assert not missing, f"wfpy[{extra}] does not bring {sorted(missing)}"
            assert ("wfpy-diffusers" in brings) == engine, sorted(brings)
            if not newer or not libraries:
                more = brings - plain
                assert more == ({"wfpy-diffusers"} if engine else set()), sorted(more)
            print(f"wfpy[{extra}]: {', '.join(sorted(brings - plain)) or 'nothing more'}.")
        # The engine is found once it is there, by an install beside wfpy too.
        assert place.install("wfpy-diffusers") == {"wfpy-diffusers"}
        assert f"installed: wfpy-diffusers {version}" in place.wfpy("engines", "list")
        listed = json.loads(place.wfpy("engines", "list", "--json"))["engines"]["diffusers"]
        assert "fault" not in listed and Path(listed["folder"]).name == "wfpy_diffusers"
        said = place.wfpy("engines", "check", "diffusers", status=1)
        needs = "needs torch, diffusers" if newer else "needs Python 3.11 or newer"
        assert f"The engine 'diffusers' {needs}" in said, said
        print("wfpy-diffusers beside wfpy: found, and it says what it needs.")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    main(Path(sys.argv[1]), sys.argv[2:])
