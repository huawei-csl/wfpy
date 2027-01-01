"""What `slow_tests.py` says to pytest and to CI: a mistake there runs fewer
tests than it says, and no other test would notice."""

from __future__ import annotations

import subprocess
import sys

import pytest

import slow_tests

ONE, QUICK = slow_tests.SLOW[-1], "tests/test_types.py"


def _collected(*asked: str) -> list[str]:
    done = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "--collect-only", "-p", "no:cacheprovider", *asked],
        cwd=slow_tests.ROOT, capture_output=True, text=True, timeout=120,
    )  # fmt: skip
    assert done.returncode == 0, done.stdout + done.stderr
    return [line for line in done.stdout.splitlines() if "::" in line]


def test_every_name_of_the_lists_is_there() -> None:
    """A file that has another name now would be a quick one, or ask for nothing."""
    names = (*slow_tests.SLOW, *slow_tests.TESTED)
    assert [name for name in names if not (slow_tests.ROOT / name).exists()] == []
    folders = [name for name in names if (slow_tests.ROOT / name).is_dir()]
    assert all(name.endswith("/") for name in folders)


def test_the_slow_and_the_quick_tests_are_all_of_them() -> None:
    every = _collected(ONE, QUICK)
    slow, quick = _collected("-m", "slow", ONE, QUICK), _collected("-m", "not slow", ONE, QUICK)
    assert slow and all(one.startswith(ONE) for one in slow)
    assert quick and all(one.startswith(QUICK) for one in quick)
    assert slow + quick == every
    parts = [_collected("-m", "slow", "--part", f"{n}/3", ONE, QUICK) for n in (1, 2, 3)]
    assert sorted(sum(parts, [])) == sorted(slow) and len(set(sum(parts, []))) == len(slow)


@pytest.mark.parametrize(
    ("changed", "says"),
    [
        (["README.md", "src/wfpy/rewrite.py", "tests/test_types.py"], "slow=false"),
        (["README.md", "src/wfpy/runner.py"], "slow=true"),
        (["engines/diffusers/src/wfpy_diffusers/engine.py"], "slow=true"),
        ([ONE], "slow=true"),
    ],
)
def test_ci_is_told_whether_a_change_asks_for_them(changed: list[str], says: str) -> None:
    done = subprocess.run(
        [sys.executable, "-I", slow_tests.__file__],
        input="\n".join(changed) + "\n", capture_output=True, text=True, timeout=60,
    )  # fmt: skip
    assert (done.returncode, done.stdout) == (0, says + "\n"), done.stderr


def test_no_changed_file_is_no_answer() -> None:
    """A `git diff` that said nothing is a mistake, and not a change of nothing."""
    done = subprocess.run(
        [sys.executable, "-I", slow_tests.__file__], input="", capture_output=True, text=True
    )
    assert done.returncode == 1 and done.stdout == ""
