"""What a process has of a terminal, written as JSON to the file
``$WFPY_TEST_FACTS/<$WFPY_TEST_KIND or "facts">.json``: whether it leads a
session, its process group, whether its stdin is ``/dev/null``, and what
opening ``/dev/tty`` gives (``"opened"`` or the errno). Run as a script by
the stand-ins of `tests/test_tools_and_the_terminal.py`; it writes
nothing else and prints nothing."""

import json
import os
import stat
from pathlib import Path


def facts() -> dict[str, object]:
    mode = os.fstat(0)
    null = os.stat(os.devnull)
    devnull = stat.S_ISCHR(mode.st_mode) and (mode.st_rdev, mode.st_ino) == (
        null.st_rdev,
        null.st_ino,
    )
    try:
        with open("/dev/tty", "rb"):
            tty: object = "opened"
    except OSError as exc:
        tty = exc.errno
    return {
        "pid": os.getpid(),
        "ppid": os.getppid(),
        "leads_a_session": os.getsid(0) == os.getpid(),
        "pgid": os.getpgid(0),
        "stdin_devnull": devnull,
        "tty": tty,
    }


if __name__ == "__main__":
    where = Path(os.environ["WFPY_TEST_FACTS"])
    name = os.environ.get("WFPY_TEST_KIND", "facts")
    # Written beside and renamed: a reader that sees the file sees it whole.
    (where / f".{name}.part").write_text(json.dumps(facts()), encoding="utf-8")
    os.replace(where / f".{name}.part", where / f"{name}.json")
