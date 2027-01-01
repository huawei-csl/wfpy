"""``engines/diffusers/tests/manual/record_diffusers.py`` writes down what the diffusers engine
does on the stand-ins, to hold a change of it that should change nothing to
what it did. A few of its requests, so that it still runs: two recordings of
one checkout are equal, and a difference is said."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

RECORDER = Path(__file__).resolve().parent / "manual" / "record_diffusers.py"
#: One of each kind, the files of a LoRA, and one that a Ctrl-C ends.
REQUESTS = ("lora-files", "picture-options", "sound-plain", "stopped-picture", "video-two-ports")


def _recorder(*argv: str | Path) -> subprocess.CompletedProcess[str]:
    """Started with SIGINT ignored, as a job that a script put in the
    background is: one of the requests ends by a Ctrl-C."""
    ignored = ("sh", "-c", 'trap "" INT; exec "$@"', "sh")
    return subprocess.run(
        [*ignored, sys.executable, str(RECORDER), *map(str, argv)],
        capture_output=True, text=True, timeout=600,
    )  # fmt: skip


def test_two_recordings_of_one_checkout_are_equal_and_a_change_is_said(tmp_path: Path) -> None:
    for name in ("before", "after"):
        done = _recorder(
            "record", tmp_path / name, "--only", *REQUESTS, "--work", tmp_path / "work"
        )
        assert done.returncode == 0, done.stdout + done.stderr
        assert sorted(f.stem for f in (tmp_path / name).iterdir()) == list(REQUESTS)
    same = _recorder("compare", tmp_path / "before", tmp_path / "after")
    assert (same.returncode, same.stdout) == (0, "5 requests compared: all equal\n")

    file = tmp_path / "after" / "picture-options.json"
    said = json.loads(file.read_text())
    [calls] = said["library"].values()
    [call] = [call for call in calls if call["event"] == "pipe.call"]
    assert (call["steps"], call["guidance"], call["negative_prompt"]) == (6, 4.5, "fog")
    assert said["ended"] == [{"gave": {"Image": ["<work>/out/r1/Image"]}}]
    assert said["files"]["r1/work/i__Image__0.png"]["png"][1][0] == "tEXt"
    call["guidance"] = 5.0
    file.write_text(json.dumps(said))
    other = _recorder("compare", tmp_path / "before", tmp_path / "after")
    assert other.returncode == 1
    assert (
        '+    "guidance": 5.0,' in other.stdout and "5 requests compared: 1 differ" in other.stdout
    )
    left = _recorder("compare", tmp_path / "before", tmp_path / "after", "--without", "library")
    assert (left.returncode, left.stdout) == (
        0, "5 requests compared, library left out: all equal\n",
    )  # fmt: skip
