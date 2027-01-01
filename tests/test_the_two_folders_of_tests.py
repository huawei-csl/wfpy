"""wfpy's tests and those of its diffusers engine are two folders, each on the
path of the other."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

import engine_package

FOLDERS = (engine_package.ROOT / "tests", engine_package.PROJECT / "tests")
BY_HAND = sorted(file for folder in FOLDERS for file in (folder / "manual").glob("*.py"))


def test_no_two_files_of_the_two_folders_have_one_name() -> None:
    """pytest refuses two test files of one name. Of two helpers, the one
    first on the path is imported for both, without a word."""
    here, there = ({file.name for file in folder.glob("*.py")} for folder in FOLDERS)
    assert here and there and not here & there


@pytest.mark.parametrize("file", BY_HAND, ids=lambda file: file.stem)
def test_a_check_that_is_run_by_hand_finds_what_it_imports(file: Path) -> None:
    """No job of CI runs these, which stop at their first import where a
    helper has moved."""
    read = "import runpy, sys; del sys.argv[0]; runpy.run_path(sys.argv[0], run_name='read')"
    command = [sys.executable, "-c", read, str(file), "--help"]
    done = subprocess.run(command, capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr
