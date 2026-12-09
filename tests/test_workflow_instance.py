"""Workflow instances: a nested workflow answered by a run that already happened."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest

from wfpy import File, Port, action, connect, guard, run, task, workflow


def _make_child(raw: Path, builds: list[str]):
    @task
    class Produce:
        _done: bool = False

        class Ports:
            Num = Port[int](direction="out")
            Doc = Port[File](direction="out")

        @action(consumes={}, produces={"Num": 1, "Doc": 1})
        @guard(lambda self: not self._done)
        def emit(self) -> dict[str, object]:
            self._done = True
            path = raw / "doc.txt"
            path.write_text("recorded")
            return {"Num": 7, "Doc": str(path)}

    @workflow(outputs={"Num": int, "Doc": File(ext=".txt")})
    def child():
        builds.append("child")
        p = Produce()
        connect(p.Num, "Num")
        connect(p.Doc, "Doc")

    return child


@task
class Collect:
    class Ports:
        In = Port[int](direction="in")
        Out = Port[int](direction="out")

    @action(consumes={"In": 1}, produces={"Out": 1})
    def go(self, x: int) -> int:
        return x * 10


def test_instance_emits_recorded_outputs_without_running_child(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    raw.mkdir()
    builds: list[str] = []
    child = _make_child(raw, builds)

    run(child, out_dir=str(tmp_path / "wf-out"), run_id="first")
    run_dir = tmp_path / "wf-out" / "first"
    assert builds == ["child"]

    @workflow(outputs={"Out": int, "Doc": File(ext=".txt")})
    def parent():
        c = child(instance=str(run_dir))
        col = Collect()
        connect(c.Num, col.In)
        connect(col.Out, "Out")
        connect(c.Doc, "Doc")

    (raw / "doc.txt").unlink()  # the instance must hand on the recorded copy
    outputs = run(parent, out_dir=str(tmp_path / "wf-out"), run_id="second")

    assert builds == ["child"]  # never rebuilt, never run
    assert outputs["Out"] == [70]  # each recorded token sent once
    assert Path(outputs["Doc"][0]).read_text() == "recorded"


def test_instance_accepts_the_run_record_itself(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    raw.mkdir()
    child = _make_child(raw, [])
    run(child, out_dir=str(tmp_path / "wf-out"), run_id="first")
    record = tmp_path / "wf-out" / "first" / "run.wf-run.json"

    @workflow(outputs={"Out": int})
    def parent():
        c = child(instance=str(record))
        col = Collect()
        connect(c.Num, col.In)
        connect(col.Out, "Out")

    assert run(parent, out_dir=str(tmp_path / "wf-out"))["Out"] == [70]


def test_instance_refuses_a_child_with_inputs(tmp_path: Path) -> None:
    @workflow(inputs={"In": int}, outputs={"Out": int})
    def fed():
        c = Collect()
        connect("In", c.In)
        connect(c.Out, "Out")

    @workflow(outputs={"Out": int})
    def parent():
        f = fed(instance=str(tmp_path))
        connect(f.Out, "Out")

    with pytest.raises(TypeError, match="an instance has no inputs"):
        run(parent, out_dir=str(tmp_path / "wf-out"))


def test_instance_refuses_a_run_of_another_workflow(tmp_path: Path) -> None:
    run_dir = tmp_path / "other"
    run_dir.mkdir()
    (run_dir / "run.wf-run.json").write_text(
        json.dumps({"workflowName": "someone_else", "outputs": {"Num": [1]}})
    )
    child = _make_child(tmp_path, [])

    @workflow(outputs={"Out": int})
    def parent():
        c = child(instance=str(run_dir))
        connect(c.Num, "Out")

    with pytest.raises(ValueError, match="is of 'someone_else'"):
        run(parent, out_dir=str(tmp_path / "wf-out"))


def test_instance_without_a_run_record(tmp_path: Path) -> None:
    child = _make_child(tmp_path, [])

    @workflow(outputs={"Out": int})
    def parent():
        c = child(instance=str(tmp_path / "missing"))
        connect(c.Num, "Out")

    with pytest.raises(FileNotFoundError, match="run.wf-run.json"):
        run(parent, out_dir=str(tmp_path / "wf-out"))


def test_instance_only_nested(tmp_path: Path) -> None:
    child = _make_child(tmp_path, [])
    with pytest.raises(TypeError, match="only meaningful nested"):
        child(instance=str(tmp_path))


# ── The IDE's side: discovering runs, writing the node, drawing it ──────────

CHILD_SOURCE = """
from __future__ import annotations

from wfpy import Port, action, connect, guard, task, workflow


@task
class Produce:
    _done: bool = False

    class Ports:
        Num = Port[int](direction="out")

    @action(consumes={}, produces={"Num": 1})
    @guard(lambda self: not self._done)
    def emit(self) -> int:
        self._done = True
        return 7


@task
class Pass:
    class Ports:
        In = Port[int](direction="in")
        Out = Port[int](direction="out")

    @action(consumes={"In": 1}, produces={"Out": 1})
    def go(self, x: int) -> int:
        return x


@workflow(outputs={"Num": int})
def child():
    p = Produce()
    connect(p.Num, "Num")


@workflow(inputs={"In": int}, outputs={"Out": int})
def fed():
    p = Pass()
    connect("In", p.In)
    connect(p.Out, "Out")
""".lstrip()

PARENT_SOURCE = '''
"""A parent that nests a past run."""
from __future__ import annotations

from wfpy import workflow


@workflow(outputs={"Out": int})
def parent():
    pass
'''.lstrip()


def _load(path: Path, name: str):
    import importlib.util
    import sys

    sys.path.insert(0, str(path.parent))
    try:
        spec = importlib.util.spec_from_file_location(name, path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path.remove(str(path.parent))


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import sys

    root = tmp_path / "proj"
    flows = root / "flows"
    flows.mkdir(parents=True)
    (root / "pyproject.toml").write_text("[project]\nname = 'proj'\n")
    child_file = flows / "child.py"
    child_file.write_text(CHILD_SOURCE)
    parent_file = flows / "parent.py"
    parent_file.write_text(PARENT_SOURCE)

    mod = _load(child_file, "child")
    run(mod.child, out_dir=str(root / "wf-out"), run_id="r1", source_path=str(child_file))
    run(mod.fed, {"In": 1}, out_dir=str(root / "wf-out"), run_id="r2", source_path=str(child_file))
    yield root, parent_file
    sys.modules.pop("child", None)
    sys.modules.pop("parent", None)


def test_discovery_offers_runs_of_workflows_without_inputs(project) -> None:
    from wfpy._workflow_instance import discover_workflow_instances

    _root, parent_file = project
    candidates = discover_workflow_instances(parent_file)

    assert [c["type"] for c in candidates] == ["child"]  # `fed` takes inputs
    (only,) = candidates
    assert only["value"] == "../wf-out/r1"
    assert only["nodeArgs"] == {"importFrom": "child"}
    assert only["detail"] == "outputs: Num"


def test_sidecar_lists_instances_and_writes_the_node(project, tmp_path, monkeypatch) -> None:
    from wfpy.graph import export_graph_json
    from wfpy.runner import _build_workflow_graph
    from wfpy.sidecar import _handle_request

    root, parent_file = project
    listed = _handle_request({"file": str(parent_file), "op": "wfpy.listWorkflowInstances"})
    assert listed.status == "ok"
    (candidate,) = listed.diagnostic["candidates"]

    created = _handle_request(
        {
            "file": str(parent_file),
            "op": "wfpy.createNode",
            "args": {
                "workflow": "parent",
                "type": candidate["type"],
                "name": "c",
                "params": {"instance": candidate["value"]},
                **candidate["nodeArgs"],
            },
        }
    )
    assert created.status == "ok", created.message
    text = parent_file.read_text()
    assert text.index("from __future__") < text.index("from child import child")
    assert 'c = child(instance="../wf-out/r1")' in text

    # The relative run resolves against the file, wherever the run starts.
    monkeypatch.chdir(tmp_path)
    parent = _load(parent_file, "parent").parent
    nodes = export_graph_json(_build_workflow_graph(parent._wfpy_workflow))["graph"]["nodes"]
    node = next(n for n in nodes if n["label"] == "c")
    assert node["meta"]["workflowInstance"] == {
        "run": str((parent_file.parent / "../wf-out/r1").resolve())
    }
    assert node["meta"]["definitionAnnotations"][0]["name"] == "instance"


# ── A run that cannot be read: drawn with why, refused by a run ─────────────


def _unreadable(tmp_path: Path, how: str) -> Path:
    """A run the instance cannot read: none there, one that failed, another
    workflow's, a record that is no object, outputs that are no ports."""
    run_dir = tmp_path / how
    records: dict[str, object] = {
        "failed": {"workflowName": "child", "error": "boom"},
        "other": {"workflowName": "someone_else", "outputs": {}},
        "not-a-record": [1, 2],
        "outputs-not-ports": {"workflowName": "child", "outputs": [7]},
    }
    if how in records:
        run_dir.mkdir()
        (run_dir / "run.wf-run.json").write_text(json.dumps(records[how]))
    return run_dir


@pytest.mark.parametrize(
    ("how", "error"),
    [
        ("missing", FileNotFoundError),
        ("failed", ValueError),
        ("other", ValueError),
        ("not-a-record", ValueError),
        ("outputs-not-ports", ValueError),
    ],
)
def test_a_run_that_cannot_be_read_is_drawn_with_why(tmp_path: Path, how: str, error) -> None:
    from wfpy._hierarchy_export import export_hierarchy

    child = _make_child(tmp_path, [])
    run_dir = _unreadable(tmp_path, how)

    @workflow(outputs={"Out": int})
    def parent():
        c = child(instance=str(run_dir))
        col = Collect()
        connect(c.Num, col.In)
        connect(col.Out, "Out")

    # The IDE's export elaborates the parent around the node, which keeps
    # its workflow's ports and says on it why it cannot run.
    exported = export_hierarchy(parent._wfpy_workflow)
    node = next(n for n in exported["graph"]["nodes"] if n["label"] == "c")
    message = node["meta"]["workflowInstance"]["error"]
    assert node["meta"]["workflowInstance"]["run"] == str(run_dir)
    assert node["meta"]["diagnostics"] == [{"severity": "error", "message": message}]
    assert {p["name"] for p in node["ports"]} == {"Num", "Doc"}
    assert exported["hierarchy"]["children"] == []

    # A run refuses it, with the error reading the run raised.
    with pytest.raises(error) as refused:
        run(parent, out_dir=str(tmp_path / "wf-out"))
    assert str(refused.value) == message


def test_the_cli_draws_a_missing_run_and_its_plan_refuses_it(project) -> None:
    import subprocess
    import sys

    root, parent_file = project
    parent_file.write_text(
        PARENT_SOURCE.replace(
            "from wfpy import workflow\n", "from child import child\nfrom wfpy import workflow\n"
        ).replace("    pass\n", "    c = child(instance='../wf-out/missing')\n")
    )

    def plan(*extra: str) -> subprocess.CompletedProcess[str]:
        command = ["plan", str(parent_file), "--workflow", "parent", *extra]
        return subprocess.run(
            [sys.executable, "-c", "from wfpy.cli import main; main()", *command],
            capture_output=True,
            text=True,
            cwd=root,
        )

    drawn = plan("--format", "graph", "--hierarchy")
    assert drawn.returncode == 0, drawn.stderr
    node = next(n for n in json.loads(drawn.stdout)["graph"]["nodes"] if n["label"] == "c")
    assert "no run.wf-run.json at" in node["meta"]["workflowInstance"]["error"]

    refused = plan()
    assert refused.returncode != 0
    assert "no run.wf-run.json at" in refused.stderr


# ── A run in another checkout: WFPY_RUN_ROOTS, the repository's worktrees ───

NESTING_SOURCE = """
from __future__ import annotations

from child import child
from wfpy import connect, workflow


@workflow(outputs={"Out": int})
def parent():
    c = child(instance=RUN)
    connect(c.Num, "Out")
""".lstrip()


def _git(cwd: Path, *args: str) -> None:
    import subprocess

    subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", *args],
        cwd=cwd,
        check=True,
        capture_output=True,
        text=True,
    )


def _sources(top: Path, run: str = "../wf-out/r1") -> Path:
    flows = top / "flows"
    flows.mkdir(parents=True)
    (flows / "child.py").write_text(CHILD_SOURCE)
    parent_file = flows / "parent.py"
    parent_file.write_text(NESTING_SOURCE.replace("RUN", repr(run)))
    return parent_file


def _run_child(top: Path, out: Path) -> None:
    import sys

    child_file = top / "flows" / "child.py"
    mod = _load(child_file, "child")
    run(mod.child, out_dir=str(out), run_id="r1", source_path=str(child_file))
    sys.modules.pop("child", None)


def _nested(parent_file: Path) -> dict[str, Any]:
    """The instance node's `workflowInstance` and `diagnostics`, as the IDE's
    export draws the parent."""
    import sys

    from wfpy.graph import export_graph_json
    from wfpy.runner import _build_workflow_graph

    sys.modules.pop("child", None)
    parent = _load(parent_file, "parent").parent
    nodes = export_graph_json(_build_workflow_graph(parent._wfpy_workflow))["graph"]["nodes"]
    node = next(n for n in nodes if n["label"] == "c")
    return {"instance": node["meta"]["workflowInstance"], **node["meta"]}


@pytest.fixture
def checkouts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """A repository of the sources in its main worktree `main`, and a second
    worktree of it, `other`; no run yet."""
    import shutil
    import sys

    if shutil.which("git") is None:
        pytest.skip("no git on PATH")
    monkeypatch.delenv("WFPY_RUN_ROOTS", raising=False)
    main = tmp_path / "main"
    _sources(main)
    _git(main, "init", "-q")
    _git(main, "add", "-A")
    _git(main, "commit", "-q", "-m", "flows")
    other = tmp_path / "other"
    _git(main, "worktree", "add", "-q", str(other))
    yield main.resolve(), other.resolve()
    sys.modules.pop("child", None)
    sys.modules.pop("parent", None)


@pytest.mark.parametrize(("ran_in", "opened_in"), [("other", "main"), ("main", "other")])
def test_a_run_in_another_worktree_is_found_there(checkouts, ran_in, opened_in) -> None:
    tops = dict(zip(("main", "other"), checkouts))
    _run_child(tops[ran_in], tops[ran_in] / "wf-out")
    parent_file = tops[opened_in] / "flows" / "parent.py"

    drawn = _nested(parent_file)
    run_dir = tops[ran_in] / "wf-out" / "r1"
    assert drawn["instance"] == {"run": str(run_dir), "root": str(tops[ran_in])}
    assert "diagnostics" not in drawn
    # `run` reaches the run from the file, as an IDE reads it; the
    # annotation keeps the path as written.
    assert (parent_file.parent / drawn["instance"]["run"] / "run.wf-run.json").is_file()
    (annotation,) = drawn["definitionAnnotations"]
    assert annotation["arguments"] == [{"name": "run", "value": '"../wf-out/r1"'}]

    parent = _load(parent_file, "parent").parent
    out = run(parent, out_dir=str(tops[opened_in] / "wf-out"), run_id="p")
    assert out["Out"] == [7]


def test_a_run_beside_the_file_comes_first(checkouts) -> None:
    main, other = checkouts
    _run_child(main, main / "wf-out")
    _run_child(other, other / "wf-out")
    assert _nested(main / "flows" / "parent.py")["instance"] == {"run": str(main / "wf-out" / "r1")}


def test_a_run_reached_through_a_linked_folder_is_named_where_it_is(tmp_path, monkeypatch) -> None:
    """The file opened as `proj/flows/parent.py`, `proj/flows` a link to
    `real/flows`: the run beside the real file, `real/wf-out/r1`, is not at
    `proj/wf-out/r1`, where the path as written puts it from the folder the
    file was opened by. `run` names it where it is."""
    import sys

    monkeypatch.delenv("WFPY_RUN_ROOTS", raising=False)
    real = tmp_path / "real"
    _sources(real)
    _run_child(real, real / "wf-out")
    proj = tmp_path / "proj"
    proj.mkdir()
    (proj / "flows").symlink_to(real / "flows", target_is_directory=True)
    parent_file = proj / "flows" / "parent.py"
    try:
        drawn = _nested(parent_file)
    finally:
        sys.modules.pop("child", None)
        sys.modules.pop("parent", None)
    assert drawn["instance"] == {"run": str((real / "wf-out" / "r1").resolve())}
    assert (parent_file.parent / drawn["instance"]["run"] / "run.wf-run.json").is_file()
    (annotation,) = drawn["definitionAnnotations"]
    assert annotation["arguments"] == [{"name": "run", "value": '"../wf-out/r1"'}]


def test_a_run_under_a_root_wfpy_run_roots_names(tmp_path, monkeypatch) -> None:
    import sys

    project = tmp_path / "proj"
    parent_file = _sources(project)
    (project / "pyproject.toml").write_text("[project]\nname = 'proj'\n")
    store = tmp_path / "store"
    _run_child(project, store / "wf-out")
    monkeypatch.setenv("WFPY_RUN_ROOTS", os.pathsep.join([str(tmp_path / "nowhere"), str(store)]))
    try:
        store = store.resolve()
        assert _nested(parent_file)["instance"] == {
            "run": str(store / "wf-out" / "r1"),
            "root": str(store),
        }
    finally:
        sys.modules.pop("child", None)
        sys.modules.pop("parent", None)


def test_a_run_found_nowhere_names_every_place_looked(checkouts) -> None:
    main, other = checkouts
    (main / "flows" / "parent.py").write_text(NESTING_SOURCE.replace("RUN", "'../wf-out/r9'"))
    drawn = _nested(main / "flows" / "parent.py")
    assert drawn["instance"]["error"] == (
        f"child(instance=...): no run.wf-run.json at {main / 'wf-out' / 'r9'}, "
        f"nor at {other / 'wf-out' / 'r9'}"
    )


def test_discovery_offers_a_run_in_another_worktree(checkouts) -> None:
    from wfpy._workflow_instance import discover_workflow_instances, resolve_instance_path

    main, other = checkouts
    _run_child(other, other / "wf-out")
    parent_file = main / "flows" / "parent.py"

    (only,) = discover_workflow_instances(parent_file)
    assert only["type"] == "child"
    assert only["value"] == "../wf-out/r1"  # where it would be in this checkout
    assert only["root"] == str(other)
    assert only["description"].endswith(f"in {other}")
    assert only["nodeArgs"] == {"importFrom": "child"}
    # What the IDE writes is found again, under the other root.
    resolved, root, _tried = resolve_instance_path(parent_file, Path(only["value"]))
    assert (resolved, root) == (other / "wf-out" / "r1", other)


def test_discovery_offers_a_run_beside_the_file_and_not_the_one_it_hides(checkouts) -> None:
    from wfpy._workflow_instance import discover_workflow_instances

    main, other = checkouts
    _run_child(main, main / "wf-out")
    _run_child(other, other / "wf-out")

    (only,) = discover_workflow_instances(main / "flows" / "parent.py")
    assert only["value"] == "../wf-out/r1"
    assert "root" not in only


def test_discovery_leaves_out_a_workflow_this_checkout_does_not_define(checkouts) -> None:
    import sys

    from wfpy._workflow_instance import discover_workflow_instances

    main, other = checkouts
    extra_file = other / "flows" / "extra.py"
    extra_file.write_text(CHILD_SOURCE.replace("def child():", "def extra():"))
    mod = _load(extra_file, "extra")
    run(mod.extra, out_dir=str(other / "wf-out"), run_id="x1", source_path=str(extra_file))
    sys.modules.pop("extra", None)

    assert discover_workflow_instances(main / "flows" / "parent.py") == []


# ── The review's cases: links, nested checkouts, bare and separate git dirs ──


def test_discovery_offers_a_run_under_a_linked_folder_of_another_worktree(checkouts) -> None:
    from wfpy._workflow_instance import discover_workflow_instances

    main, other = checkouts
    data = other.parent / "data" / "wf-out"
    data.mkdir(parents=True)
    (other / "wf-out").symlink_to(data)
    _run_child(other, other / "wf-out")

    (only,) = discover_workflow_instances(main / "flows" / "parent.py")
    assert (only["value"], only["root"]) == ("../wf-out/r1", str(other))


def test_a_named_root_mirrors_the_project_inside_an_outer_repository(tmp_path, monkeypatch) -> None:
    """A project with its own pyproject.toml and no .git, inside a repository:
    a root `WFPY_RUN_ROOTS` names holds the project's runs, not the
    repository's."""
    import shutil
    import sys

    if shutil.which("git") is None:
        pytest.skip("no git on PATH")
    outer = tmp_path / "outer"
    outer.mkdir()
    _git(outer, "init", "-q")
    project = outer / "proj"
    parent_file = _sources(project)
    (project / "pyproject.toml").write_text("[project]\nname = 'proj'\n")
    store = tmp_path / "store"
    _run_child(project, store / "wf-out")
    monkeypatch.setenv("WFPY_RUN_ROOTS", str(store))
    try:
        store = store.resolve()
        assert _nested(parent_file)["instance"] == {
            "run": str(store / "wf-out" / "r1"),
            "root": str(store),
        }
    finally:
        sys.modules.pop("child", None)
        sys.modules.pop("parent", None)


def test_a_bare_repository_is_no_checkout_to_search(tmp_path, monkeypatch) -> None:
    """`proj/.git` bare, its worktrees `proj/a` and `proj/b`: `proj` is not a
    worktree, and a run in `b` is found from `a`."""
    import shutil
    import sys

    from wfpy._workflow_instance import run_roots

    if shutil.which("git") is None:
        pytest.skip("no git on PATH")
    monkeypatch.delenv("WFPY_RUN_ROOTS", raising=False)
    source = tmp_path / "src"
    _sources(source)
    _git(source, "init", "-q")
    _git(source, "add", "-A")
    _git(source, "commit", "-q", "-m", "flows")
    proj = tmp_path / "proj"
    _git(tmp_path, "clone", "-q", "--bare", str(source), str(proj / ".git"))
    for name in ("a", "b"):
        _git(tmp_path, "--git-dir", str(proj / ".git"), "worktree", "add", "-q", str(proj / name))
    a, b = (proj / "a").resolve(), (proj / "b").resolve()
    assert run_roots(a / "flows") == [(b, a)]
    _run_child(b, b / "wf-out")
    try:
        assert _nested(a / "flows" / "parent.py")["instance"]["root"] == str(b)
    finally:
        sys.modules.pop("child", None)
        sys.modules.pop("parent", None)


def test_a_worktree_inside_the_project_is_offered_once(tmp_path, monkeypatch) -> None:
    import shutil
    import sys

    from wfpy._workflow_instance import discover_workflow_instances

    if shutil.which("git") is None:
        pytest.skip("no git on PATH")
    monkeypatch.delenv("WFPY_RUN_ROOTS", raising=False)
    main = tmp_path / "main"
    _sources(main)
    _git(main, "init", "-q")
    _git(main, "add", "-A")
    _git(main, "commit", "-q", "-m", "flows")
    feat = main / "wt" / "feat"
    _git(main, "worktree", "add", "-q", str(feat))
    _run_child(feat, feat / "wf-out")
    try:
        offered = discover_workflow_instances(main / "flows" / "parent.py")
    finally:
        sys.modules.pop("child", None)
    assert [c["value"] for c in offered] == ["../wt/feat/wf-out/r1"]


def test_a_repository_with_a_separate_git_directory_lists_its_worktrees(
    tmp_path, monkeypatch
) -> None:
    import shutil
    import sys

    if shutil.which("git") is None:
        pytest.skip("no git on PATH")
    monkeypatch.delenv("WFPY_RUN_ROOTS", raising=False)
    main = tmp_path / "main"
    _sources(main)
    _git(tmp_path, "init", "-q", "--separate-git-dir", str(tmp_path / "gitdir"), str(main))
    _git(main, "add", "-A")
    _git(main, "commit", "-q", "-m", "flows")
    other = tmp_path / "other"
    _git(main, "worktree", "add", "-q", str(other))
    _run_child(other, other / "wf-out")
    try:
        drawn = _nested(main / "flows" / "parent.py")
    finally:
        sys.modules.pop("child", None)
        sys.modules.pop("parent", None)
    assert drawn["instance"]["root"] == str(other.resolve())
