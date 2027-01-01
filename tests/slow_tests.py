"""Which test files are slow, and which files they test.

The suite takes about an hour and a half on a machine of CI, and most of it is
in the few files of `SLOW`. `python -m pytest -m "not slow"` leaves these out,
and is what a pull request runs; `python -m pytest` runs everything, as CI does
once the pull request is on main and before a release.

`conftest.py` marks the tests of these files. The list is here, and not a mark
in each file, because CI has to read it with no wfpy installed, and the files
that are tested stand beside it. A name here that is no file fails a test.

A pull request that changes a file of `SLOW`, or of `TESTED`, runs the slow
tests too. CI asks here, with the names of the changed files on standard input:

    git diff --name-only --no-renames HEAD^1 HEAD | python tests/slow_tests.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

#: Test files that take over a minute on a machine of CI.
SLOW: tuple[str, ...] = (
    "engines/diffusers/tests/test_driver_loads.py",
    "engines/diffusers/tests/test_generation_diffusers.py",
    "engines/diffusers/tests/test_generation_sound.py",
    "engines/diffusers/tests/test_hub_models.py",
    "tests/test_a_pull_without_a_reader.py",
    "tests/test_engine_door.py",
    "tests/test_engine_fetch.py",
    "tests/test_engine_look_before_a_run.py",
    "tests/test_engine_pull.py",
    "tests/test_engine_tools.py",
    "tests/test_generation_agents.py",
    "tests/test_hub_token.py",
    "tests/test_model_host_client_interrupts.py",
    "tests/test_model_residency.py",
    "tests/test_models_needed.py",
    "tests/test_run_interrupts.py",
    "tests/test_shipped_skill_claims.py",
)

#: What they test, and what they are run with. A name that ends in ``/`` is a
#: folder, with all that is in it.
TESTED: tuple[str, ...] = (
    # A run: its firings, its stop, its files, its resume, what it prints.
    "src/wfpy/_action_runtime.py",
    "src/wfpy/_agent_firing_events.py",
    "src/wfpy/_checkpoint_runtime.py",
    "src/wfpy/_child_group.py",
    "src/wfpy/_elicitation_runtime.py",
    "src/wfpy/_invoke_runtime.py",
    "src/wfpy/_journal_runtime.py",
    "src/wfpy/_run_artifacts.py",
    "src/wfpy/_run_event_stream.py",
    "src/wfpy/_run_finalization.py",
    "src/wfpy/_run_folder.py",
    "src/wfpy/_stdio_runtime.py",
    "src/wfpy/_step_external_runtime.py",
    "src/wfpy/_stop_runtime.py",
    "src/wfpy/_tokens.py",
    "src/wfpy/_validation_runtime.py",
    "src/wfpy/cli.py",
    "src/wfpy/runner.py",
    # A model: its host and workers, its engine, its files, the person's token.
    "engines/diffusers/",
    "src/wfpy/_agent_text.py",
    "src/wfpy/_engine_check.py",
    "src/wfpy/_engine_look.py",
    "src/wfpy/_engine_outputs.py",
    "src/wfpy/_engine_probe.py",
    "src/wfpy/_engine_process.py",
    "src/wfpy/_engine_samples.py",
    "src/wfpy/_engine_search.py",
    "src/wfpy/_engine_tools.py",
    "src/wfpy/_engine_trial.py",
    "src/wfpy/_engines.py",
    "src/wfpy/_failure_fields.py",
    "src/wfpy/_generation_progress.py",
    "src/wfpy/_generation_runtime.py",
    "src/wfpy/_hub_models.py",
    "src/wfpy/_listed_files.py",
    "src/wfpy/_model_host.py",
    "src/wfpy/_model_host_client.py",
    "src/wfpy/_models_needed.py",
    "src/wfpy/_ready_notes.py",
    "src/wfpy/_secret_pairs.py",
    "src/wfpy/connectors.py",
    "src/wfpy/engine_templates/",
    "src/wfpy/engines/",
    # The quick test files that the slow ones take helpers from.
    "tests/test_agent_firing_events.py",
    "tests/test_failure_fields.py",
    "tests/test_failure_lines.py",
    "tests/test_generation_progress.py",
    "tests/test_listed_files.py",
    # What the slow tests are run with.
    ".github/workflows/ci.yml",
    "conftest.py",
    "pyproject.toml",
    "tests/engine_package.py",
    "tests/fake_engine.py",
    "tests/macos_fakes/",
    "tests/slow_tests.py",
)

FILES = frozenset(ROOT / name for name in SLOW)


def that_ask(changed: list[str]) -> list[str]:
    """The ones of ``changed`` for which the slow tests are run."""
    folders = tuple(name for name in TESTED if name.endswith("/"))
    return [name for name in changed if name in {*SLOW, *TESTED} or name.startswith(folders)]


def main() -> None:
    """Say ``slow=true`` or ``slow=false``, as a step of CI gives its answer."""
    changed = sys.stdin.read().splitlines()
    if not changed:
        raise SystemExit("No changed file was given, and a pull request changes one at least.")
    asking = that_ask(changed)
    print(f"slow={'true' if asking else 'false'}")
    print(f"{len(changed)} files changed. The slow tests are run for:", file=sys.stderr)
    print("\n".join(asking) or "none of them", file=sys.stderr)


if __name__ == "__main__":
    main()
