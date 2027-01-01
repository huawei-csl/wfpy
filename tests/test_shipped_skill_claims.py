"""What the shipped skills say wfpy does, run.

Each test is a sentence of one of the skills in `src/wfpy/skills`, as a small
workflow. The skills are about what fails without raising, so a wfpy that
stops behaving as written fails nothing else. A test that fails here means a
skill is wrong now: change the skill in the commit that changes the behaviour.
"""

from __future__ import annotations

import json
import operator
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import pytest

import diffusers_engine
import wfpy
from wfpy import (
    File,
    Port,
    action,
    agent,
    connect,
    guard,
    if_,
    loop,
    run,
    source,
    task,
    tool,
    workflow,
)
from wfpy._node_rules import NodeRuleBroken
from wfpy._stop_runtime import the_process_is_the_run
from wfpy.cli import _load_module
from wfpy.graph import export_graph_json
from wfpy.runner import _build_workflow_graph

driver = diffusers_engine.code


def leftovers(out_dir: Path, run_id: str) -> list[dict[str, Any]]:
    trace = json.loads((out_dir / run_id / "run.wf-queues.json").read_text(encoding="utf-8"))
    return list(trace["leftovers"])


@task
class Upper:
    """One token in, one out: the node the wiring tests put around a case."""

    tag: str

    class Ports:
        In = Port[object](direction="in")
        Out = Port[str](direction="out")

    @action(consumes={"In": 1}, produces={"Out": 1})
    def go(self, value: object) -> str:
        return f"{self.tag}:{value!r}"


# ── wfpy-actor-authoring ───────────────────────────────────────────────────


class TestFields:
    def test_a_field_with_a_default_is_state_not_a_parameter(self):
        @task
        class Prepare:
            run_mode: str
            timeout_s: int = 900

            class Ports:
                In = Port[str](direction="in")
                Out = Port[str](direction="out")

        with pytest.raises(
            TypeError, match=r"Prepare\(\) got unexpected parameter\(s\): 'timeout_s'"
        ):
            Prepare(run_mode="sim", timeout_s=5)
        with pytest.raises(TypeError, match=r"Prepare\(\) missing required parameter 'run_mode'"):
            Prepare()

    def test_a_mutable_default_is_copied_for_each_node(self, tmp_path):
        @task
        class History:
            _history: list = []

            class Ports:
                In = Port[str](direction="in")
                Out = Port[str](direction="out")

            @action(consumes={"In": 1}, produces={"Out": 1})
            def go(self, value: str) -> str:
                self._history.append(value)
                return ",".join(self._history)

        @workflow(inputs={"A": str, "B": str}, outputs={"OutA": str, "OutB": str})
        def wf() -> None:
            a, b = History(), History()
            connect("A", a.In)
            connect("B", b.In)
            connect(a.Out, "OutA")
            connect(b.Out, "OutB")

        assert run(wf, {"A": "a", "B": "b"}, out_dir=tmp_path) == {"OutA": ["a"], "OutB": ["b"]}


def _authoring() -> str:
    """The text of `wfpy-actor-authoring`, on one line."""
    skill = Path(wfpy.__file__).parent / "skills" / "wfpy-actor-authoring" / "SKILL.md"
    return " ".join(skill.read_text(encoding="utf-8").split())


@dataclass(frozen=True)
class JobSpec:
    kernel: str


class TestWhatAnActionReturns:
    def one_output(self, tmp_path: Path, returned: Any) -> Any:
        @task
        class Prepare:
            class Ports:
                Kernel = Port[str](direction="in")
                Job = Port[object](direction="out")

            @action(consumes={"Kernel": 1}, produces={"Job": 1})
            def prepare(self, kernel: str) -> Any:
                return returned(kernel)

        @workflow(inputs={"Kernel": str}, outputs={"Out": str})
        def wf() -> None:
            prepare, sink = Prepare(), Upper(tag="got")
            connect("Kernel", prepare.Kernel)
            connect(prepare.Job, sink.In)
            connect(sink.Out, "Out")

        return run(wf, {"Kernel": "k"}, out_dir=tmp_path)["Out"]

    def test_a_dict_without_the_port_fails_the_firing(self, tmp_path):
        with pytest.raises(NodeRuleBroken) as refused:
            self.one_output(tmp_path, lambda k: {"kernel": k, "name": "x"})
        said = re.sub(r"See line \d+ of \S+\.py\.", "See line 12 of flow.py.", str(refused.value))
        assert f"Error: {said}" in _authoring()

    @pytest.mark.parametrize("inferred", [False, True], ids=["action", "inferred"])
    def test_a_dict_token_goes_through_the_port_map_only(self, tmp_path, inferred):
        @task
        class MakeDict:
            class Ports:
                In = Port[str](direction="in")
                Out = Port[dict](direction="out")

            if inferred:

                def action(self, value: str) -> dict:
                    return self.made(value)

            else:

                @action(consumes={"In": 1}, produces={"Out": 1})
                def go(self, value: str) -> dict:
                    return self.made(value)

            def made(self, value: str) -> Any:
                return {"name": value} if value == "bare" else {"Out": {"name": value}}

        @workflow(inputs={"In": str}, outputs={"Out": dict})
        def wf() -> None:
            m = MakeDict()
            connect("In", m.In)
            connect(m.Out, "Out")

        action_name = "action" if inferred else "go"
        with pytest.raises(NodeRuleBroken, match=f"^m.{action_name} returned a dict with no value"):
            run(wf, {"In": "bare"}, out_dir=tmp_path / "a")
        assert run(wf, {"In": "x"}, out_dir=tmp_path / "b")["Out"] == [{"name": "x"}]

    def test_the_three_shapes_that_emit(self, tmp_path):
        assert self.one_output(tmp_path / "a", JobSpec) == ["got:JobSpec(kernel='k')"]
        assert self.one_output(tmp_path / "b", lambda k: {"Job": JobSpec(k)}) == [
            "got:JobSpec(kernel='k')"
        ]
        assert self.one_output(tmp_path / "c", lambda k: f"/x/{k}") == ["got:'/x/k'"]

    def two_outputs(self, tmp_path: Path, returned: Any) -> Any:
        @task
        class Split:
            class Ports:
                In = Port[str](direction="in")
                A = Port[str](direction="out")
                B = Port[str](direction="out")

            @action(consumes={"In": 1}, produces={"A": 1, "B": 1})
            def go(self, value: str) -> Any:
                return returned(value)

        @task
        class Join:
            class Ports:
                A = Port[str](direction="in")
                B = Port[str](direction="in")
                Out = Port[str](direction="out")

            @action(consumes={"A": 1, "B": 1}, produces={"Out": 1})
            def go(self, a: str, b: str) -> str:
                return f"{a}+{b}"

        @workflow(inputs={"In": str}, outputs={"Out": str})
        def wf() -> None:
            split, join = Split(), Join()
            connect("In", split.In)
            connect(split.A, join.A)
            connect(split.B, join.B)
            connect(join.Out, "Out")

        return run(wf, {"In": "k"}, out_dir=tmp_path)["Out"]

    def test_a_port_left_out_of_the_dict_fails_the_firing(self, tmp_path):
        assert self.two_outputs(tmp_path / "both", lambda v: {"A": v, "B": v.upper()}) == ["k+K"]
        with pytest.raises(NodeRuleBroken, match='^split.go returned no value for its port "B"'):
            self.two_outputs(tmp_path / "one", lambda v: {"A": v})

    @pytest.mark.parametrize("none", [None, {"A": "x", "B": None}, ("x", None)])
    def test_none_for_a_port_that_does_not_take_it_fails_the_firing(self, tmp_path, none):
        with pytest.raises(NodeRuleBroken, match="^split.go returned None for its port .* str. "):
            self.two_outputs(tmp_path, lambda v: none)

    @pytest.mark.parametrize("more, sent", [(2, ["a", "b"]), (5, ["a", "b", None, None, None])])
    def test_a_source_ends_by_its_guard_and_not_by_none(self, tmp_path, more, sent):
        """The run ends when the guard turns False, however often None went."""

        @task
        class Read:
            fired: int = 0

            class Ports:
                Out = Port[str | None](direction="out")

            @action(consumes={}, produces={"Out": 1})
            @guard(lambda self: self.fired < more)
            def go(self) -> str | None:
                self.fired += 1
                return dict(enumerate("ab", 1)).get(self.fired)

        @workflow(outputs={"Out": str | None})
        def wf() -> None:
            read = Read()
            connect(read.Out, "Out")

        assert run(wf, {}, out_dir=tmp_path) == {"Out": sent}
        said = "Returning `None` does not end a source: on a port that takes it, a `None` goes out"
        assert said in " ".join(_authoring().split())

    def test_none_is_a_token_on_a_port_that_takes_it(self, tmp_path):
        @task
        class Look:
            class Ports:
                In = Port[str](direction="in")
                Found = Port[str | None](direction="out")

            @action(consumes={"In": 1}, produces={"Found": 1})
            def go(self, key: str) -> str | None:
                return {"a": "1"}.get(key)

        @task
        class Say:
            class Ports:
                In = Port[str | None](direction="in")
                Out = Port[str](direction="out")

            @action(consumes={"In": 1}, produces={"Out": 1})
            def go(self, found: str | None) -> str:
                return "nothing found" if found is None else found

        @workflow(inputs={"In": str}, outputs={"Out": str})
        def wf() -> None:
            look, say = Look(), Say()
            connect("In", look.In)
            connect(look.Found, say.In)
            connect(say.Out, "Out")

        assert run(wf, {"In": "a"}, out_dir=tmp_path / "a") == {"Out": ["1"]}
        assert run(wf, {"In": "b"}, out_dir=tmp_path / "b") == {"Out": ["nothing found"]}

    def test_a_tuple_goes_by_position_and_another_value_to_every_port(self, tmp_path):
        assert self.two_outputs(tmp_path / "tuple", lambda v: (v, v.upper())) == ["k+K"]
        assert self.two_outputs(tmp_path / "plain", lambda v: v) == ["k+k"]

    def test_a_tuple_of_another_length_and_a_stray_key_fail_the_firing(self, tmp_path):
        with pytest.raises(NodeRuleBroken, match="^split.go returned 3 values for its 2 ports"):
            self.two_outputs(tmp_path / "long", lambda v: (v, v, v))
        with pytest.raises(NodeRuleBroken, match='^split.go returned a value for "C", which is no'):
            self.two_outputs(tmp_path / "keys", lambda v: {"A": v, "B": v, "C": v})

    def test_an_action_whose_code_returns_nothing_is_refused_before_the_run(self):
        with pytest.raises(NodeRuleBroken, match='^Split.go returns None for its port "A", which'):

            @task
            class Split:
                class Ports:
                    In = Port[str](direction="in")
                    A = Port[str](direction="out")
                    B = Port[str](direction="out")

                @action(consumes={"In": 1}, produces={"A": 1, "B": 1})
                def go(self, value):
                    self.seen = value

    def test_an_action_that_nothing_stops_is_refused_before_the_run(self):
        @task
        class Tick:
            n: int = 0

            class Ports:
                Out = Port[int](direction="out")

            @action(consumes={}, produces={"Out": 1})
            def go(self):
                self.n += 1
                return self.n

        @workflow(outputs={"Out": int})
        def wf() -> None:
            connect(Tick().Out, "Out")

        with pytest.raises(NodeRuleBroken, match="^Tick.go would never stop firing") as caught:
            _build_workflow_graph(wf._wfpy_workflow)
        begun = str(caught.value).split(" See line")[0]
        assert f"(`{begun} ...`)" in " ".join(_authoring().split())

    def test_a_method_named_action_without_its_return_type_sends_nothing(self, tmp_path):
        with pytest.warns(UserWarning, match="^Show.action says no return type") as warned:

            @task
            class Show:
                class Ports:
                    In = Port[str](direction="in")
                    Out = Port[str](direction="out")

                def action(self, In):
                    return In.upper()

        words = str(warned[0].message)
        assert '@action(consumes={"In": 1}, produces={"Out": 1})' in words
        assert f"(`{words.split(' A firing')[0]} ...`)" in _authoring()

        @workflow(inputs={"In": str}, outputs={"Out": str})
        def wf() -> None:
            show = Show()
            connect("In", show.In)
            connect(show.Out, "Out")

        with pytest.raises(NodeRuleBroken, match="^show.action returns a value, and sends on no"):
            run(wf, {"In": "k"}, out_dir=tmp_path)

        with pytest.raises(NodeRuleBroken, match="^Told.action returns a value, and sends on no"):

            @task
            class Told:
                class Ports:
                    In = Port[str](direction="in")
                    Out = Port[object](direction="out")

                def action(self, In):
                    return [In]

    def test_one_firing_is_one_token_so_a_count_of_produces_is_one(self):
        with pytest.raises(NodeRuleBroken, match='^Emit.go produces 2 on "Out", and a firing'):

            @task
            class Emit:
                class Ports:
                    In = Port[str](direction="in")
                    Out = Port[object](direction="out")

                @action(consumes={"In": 1}, produces={"Out": 2})
                def go(self, value: str) -> list[str]:
                    return [value, value + "2"]

    def test_an_action_writes_no_parameter(self, tmp_path):
        @task
        class Prepare:
            run_mode: str
            paths: list

            class Ports:
                In = Port[str](direction="in")
                Out = Port[str](direction="out")

            @action(consumes={"In": 1}, produces={"Out": 1})
            def run(self, value: str) -> str:
                self.paths.append(value)  # not caught: the list is the same one
                if value == "write":
                    self.run_mode = "hw"
                return ",".join(self.paths)

        @workflow(inputs={"In": str}, outputs={"Out": str})
        def wf() -> None:
            prepare = Prepare(run_mode="sim", paths=[])
            connect("In", prepare.In)
            connect(prepare.Out, "Out")

        assert run(wf, {"In": "keep"}, out_dir=tmp_path / "a") == {"Out": ["keep"]}
        with pytest.raises(NodeRuleBroken) as refused:
            run(wf, {"In": "write"}, out_dir=tmp_path / "b")
        first = str(refused.value).split(" See line")[0]
        assert first == "prepare.run changed self.run_mode, a parameter of the node."
        assert f"{first} ..." in _authoring()

        @workflow(inputs={"In": str}, outputs={"Out": str})
        def from_the_body() -> None:
            prepare = Prepare(run_mode="sim", paths=[])
            prepare.run_mode = "hw"  # not caught either
            connect("In", prepare.In)
            connect(prepare.Out, "Out")

        assert run(from_the_body, {"In": "keep"}, out_dir=tmp_path / "c") == {"Out": ["keep"]}


class TestPorts:
    def value(self, folder: Path, declared: Any, value: Any) -> Any:
        @task
        class Count:
            class Ports:
                In = Port[str](direction="in")
                Out = Port[declared](direction="out")

            @action(consumes={"In": 1}, produces={"Out": 1})
            def add(self, _value: str) -> Any:
                return value

        @workflow(inputs={"In": str}, outputs={"Out": object})
        def wf() -> None:
            count = Count()
            connect("In", count.In)
            connect(count.Out, "Out")

        return run(wf, {"In": "x"}, out_dir=folder)["Out"]

    def test_a_value_is_of_the_type_its_port_declares(self, tmp_path):
        for at, (declared, value) in enumerate(
            [(float, 4), (object, 4), (Any, "x"), (list[int], ["not looked at"])]
        ):
            assert self.value(tmp_path / str(at), declared, value) == [value]
        there = tmp_path / "there.txt"
        there.write_text("x")
        for at, path in enumerate([str(there), there, File(str(there)), "/not/there.txt"]):
            assert self.value(tmp_path / f"file{at}", File, path) is not None
        with pytest.raises(NodeRuleBroken) as refused:
            self.value(tmp_path / "text", int, "4")
        first = str(refused.value).split(" See line")[0]
        assert f"(`{first} ...`)" in _authoring()
        for declared, value in [(File, 42), (int, True), (float, True), (list[int], "x")]:
            with pytest.raises(NodeRuleBroken, match="^count.Out takes "):
                self.value(tmp_path / "wrong", declared, value)

    def test_a_python_value_given_to_run_goes_in_as_it_is(self, tmp_path):
        @workflow(inputs={"In": int}, outputs={"Out": object})
        def wf() -> None:
            connect("In", "Out")

        for at, (given, goes_in) in enumerate([([1], [1]), (2.5, 2.5), ("4", 4)]):
            assert run(wf, {"In": given}, out_dir=tmp_path / str(at)) == {"Out": [goes_in]}

    def test_a_key_names_a_port_of_the_node(self):
        @task
        class Count:
            class Ports:
                In = Port[str](direction="in")

            @action(consumes={"Inn": 1})
            def add(self, value: str) -> None:
                print(value)

        @workflow(inputs={"In": str})
        def wf() -> None:
            count = Count()
            connect("In", count.In)

        with pytest.raises(NodeRuleBroken) as refused:
            _build_workflow_graph(wf._wfpy_workflow)
        said = re.sub(r"See line \d+ of \S+\.py\.", "See line 9 of flow.py.", str(refused.value))
        assert f"(`{said}`)" in _authoring()

    def test_a_task_with_ports_and_no_action_is_refused_as_a_node(self):
        @task
        class Base:
            class Ports:
                In = Port[str](direction="in")

        @workflow(inputs={"In": str})
        def wf() -> None:
            base = Base()
            connect("In", base.In)

        with pytest.raises(NodeRuleBroken, match="^Base has ports and no action"):
            _build_workflow_graph(wf._wfpy_workflow)

    def test_a_port_with_no_direction_is_classified_by_its_name(self):
        with pytest.warns(FutureWarning) as warned:

            @task
            class Guess:
                class Ports:
                    Kernel = Port[str]()
                    Report = Port[str]()
                    Verdict = Port[str]()

        meta = Guess._wfpy_meta
        assert set(meta.input_ports) == {"Kernel", "Verdict"}
        assert set(meta.output_ports) == {"Report"}
        # Deprecated: warned of at the line that declares it, one port a line.
        said = [str(w.message) for w in warned]
        assert [text.split(":")[0] for text in said] == [
            "Guess.Ports.Kernel",
            "Guess.Ports.Report",
            "Guess.Ports.Verdict",
        ]
        assert all("wfpy 2.0 will refuse it" in text for text in said)
        assert {w.filename for w in warned} == {__file__}
        assert [w.lineno for w in warned] == sorted(w.lineno for w in warned)

    def test_a_returned_path_keeps_its_suffix_and_ext_names_one_that_has_none(self, tmp_path):
        made = tmp_path / "made"
        made.mkdir()
        seen: dict[str, list[str]] = {}

        @task
        class Writer:
            class Ports:
                In = Port[str](direction="in")
                Bare = Port[File](direction="out", ext=".md")
                Suffixed = Port[File](direction="out", ext=".md")
                NoExt = Port[File](direction="out")

            @action(consumes={"In": 1}, produces={"Bare": 1, "Suffixed": 1, "NoExt": 1})
            def go(self, text: str) -> dict[str, str]:
                for name in ("a", "b.txt", "c"):
                    (made / name).write_text(text, encoding="utf-8")
                return {
                    "Bare": str(made / "a"),
                    "Suffixed": str(made / "b.txt"),
                    "NoExt": str(made / "c"),
                }

        @task
        class Names:
            class Ports:
                A = Port[File](direction="in")
                B = Port[File](direction="in")
                C = Port[File](direction="in")
                Out = Port[str](direction="out")

            @action(consumes={"A": 1, "B": 1, "C": 1}, produces={"Out": 1})
            def go(self, a: object, b: object, c: object) -> str:
                seen["names"] = [Path(str(token)).name for token in (a, b, c)]
                return "seen"

        @workflow(inputs={"In": str}, outputs={"Out": str})
        def wf() -> None:
            writer, names = Writer(), Names()
            connect("In", writer.In)
            connect(writer.Bare, names.A)
            connect(writer.Suffixed, names.B)
            connect(writer.NoExt, names.C)
            connect(names.Out, "Out")

        run(wf, {"In": "text"}, out_dir=tmp_path / "out")
        assert seen["names"] == [
            "writer__Bare__0.md",
            "writer__Suffixed__0.txt",
            "writer__NoExt__0",
        ]

    @pytest.mark.parametrize(
        ("boundary", "name"), [(File, "flow__Report__0"), (File(ext=".md"), "flow__Report__0.md")]
    )
    def test_a_boundary_output_takes_its_suffix_from_its_own_ext_alone(
        self, tmp_path, boundary, name
    ):
        made = tmp_path / "made"
        made.mkdir()
        seen: dict[str, str] = {}

        @task
        class Writer:
            class Ports:
                In = Port[str](direction="in")
                Report = Port[File](direction="out", ext=".md")

            @action(consumes={"In": 1}, produces={"Report": 1})
            def go(self, text: str) -> str:
                (made / "report.md").write_text(text, encoding="utf-8")
                return str(made / "report.md")

        @task
        class See:
            class Ports:
                Report = Port[File](direction="in")
                Out = Port[str](direction="out")

            @action(consumes={"Report": 1}, produces={"Out": 1})
            def go(self, report: object) -> str:
                seen["name"] = Path(str(report)).name
                return "seen"

        @workflow(inputs={"Kernel": str}, outputs={"Report": boundary})
        def inner() -> None:
            writer = Writer()
            connect("Kernel", writer.In)
            connect(writer.Report, "Report")

        @workflow(inputs={"Kernel": str}, outputs={"Out": str})
        def top() -> None:
            flow, see = inner(), See()
            connect("Kernel", flow.Kernel)
            connect(flow.Report, see.Report)
            connect(see.Out, "Out")

        run(top, {"Kernel": "k"}, out_dir=tmp_path / "out")
        assert seen["name"] == name

    def test_a_file_from_outside_the_run_is_copied_under_wfpy_s_name_one_in_work_is_not(
        self, tmp_path
    ):
        """A picture of the project's `inputs/` sent on a port reaches the
        next node as wfpy's copy, its suffix kept and its name wfpy's; one the
        task wrote in the run's work folder reaches it as it is."""
        photos = tmp_path / "inputs" / "photos"
        photos.mkdir(parents=True)
        (photos / "teapot.png").write_bytes(b"a picture")
        seen: dict[str, str] = {}

        @task
        class Folder:
            class Ports:
                In = Port[str](direction="in")
                Images = Port[File](direction="out", ext=".png")
                Made = Port[File](direction="out", ext=".png")

            @action(consumes={"In": 1}, produces={"Images": 1, "Made": 1})
            def send(self, folder: str) -> dict[str, str]:
                made = Path(os.environ["WF_RUN_OUT_DIR"]) / "work" / "made"
                made.mkdir(parents=True, exist_ok=True)
                shutil.copy(Path(folder) / "teapot.png", made / "teapot.png")
                sent = Path(folder) / "teapot.png"
                return {"Images": str(sent), "Made": str(made / "teapot.png")}

        @task
        class Names:
            class Ports:
                A = Port[File](direction="in")
                B = Port[File](direction="in")
                Out = Port[str](direction="out")

            @action(consumes={"A": 1, "B": 1}, produces={"Out": 1})
            def go(self, a: object, b: object) -> str:
                seen.update(Images=str(a), Made=str(b))
                return "seen"

        @workflow(inputs={"In": str}, outputs={"Out": str})
        def wf() -> None:
            folder, names = Folder(), Names()
            connect("In", folder.In)
            connect(folder.Images, names.A)
            connect(folder.Made, names.B)
            connect(names.Out, "Out")

        run(wf, {"In": str(photos)}, out_dir=tmp_path / "out", run_id="r")
        work = tmp_path / "out" / "r" / "work"
        assert seen["Images"] == str(work / "folder__Images__0.png")
        assert seen["Made"] == str(work / "made" / "teapot.png")

    def test_a_task_finds_its_runs_folder_by_run_out_dir(self, tmp_path, monkeypatch):
        """Under `run()`, a resume of it (a run of its own, with its own
        folder) and `wfpy run`, while the run lasts; not the current folder.
        The process's variable says the same of a run alone, and is gone
        after the run."""
        from wfpy import run_out_dir

        monkeypatch.delenv("WF_RUN_OUT_DIR", raising=False)
        broken = {"on": True}

        @task
        class Where:
            class Ports:
                In = Port[str](direction="in")
                Out = Port[str](direction="out")

            @action(consumes={"In": 1}, produces={"Out": 1})
            def go(self, text: str) -> str:
                if broken["on"]:
                    raise ValueError("broken")
                assert os.environ["WF_RUN_OUT_DIR"] == str(run_out_dir())
                return str(run_out_dir())

        @workflow(inputs={"In": str}, outputs={"Out": str})
        def wf() -> None:
            where = Where()
            connect("In", where.In)
            connect(where.Out, "Out")

        out = tmp_path / "out"
        with pytest.raises(ValueError, match="broken"):
            run(wf, {"In": "x"}, out_dir=out, run_id="first")
        broken["on"] = False
        resumed = run(wf, out_dir=out, run_id="second", resume_from=str(out / "first"))
        assert resumed["Out"] == [str(out / "second")]
        assert run(wf, {"In": "x"}, out_dir=out, run_id="third")["Out"] == [str(out / "third")]
        assert "WF_RUN_OUT_DIR" not in os.environ

        source = tmp_path / "where.py"
        source.write_text(
            "from wfpy import Port, action, connect, run_out_dir, task, workflow\n\n\n"
            "@task\nclass Where:\n    class Ports:\n"
            '        In = Port[str](direction="in")\n'
            '        Out = Port[str](direction="out")\n\n'
            '    @action(consumes={"In": 1}, produces={"Out": 1})\n'
            "    def go(self, text: str) -> str:\n"
            '        return f"run={run_out_dir()}"\n\n\n'
            '@workflow(inputs={"In": str}, outputs={"Out": str})\n'
            "def wf() -> None:\n    where = Where()\n"
            '    connect("In", where.In)\n    connect(where.Out, "Out")\n'
        )
        done = subprocess.run(
            [
                sys.executable,
                "-c",
                "from wfpy.cli import main; main()",
                "run",
                str(source),
                "-i",
                "In=x",
                "--out-dir",
                str(out),
                "--run-id",
                "cli",
            ],
            capture_output=True,
            text=True,
            cwd=tmp_path,
            timeout=120,
        )
        assert done.returncode == 0, done.stderr
        assert f"Out: run={out / 'cli'}" in done.stdout

    def test_of_two_runs_at_once_in_one_process_each_task_finds_its_own_folder(self, tmp_path):
        import threading

        from wfpy import run_out_dir

        a_firing, b_seen = threading.Event(), threading.Event()
        seen: dict[str, str] = {}

        @task
        class Where:
            class Ports:
                In = Port[str](direction="in")
                Out = Port[str](direction="out")

            @action(consumes={"In": 1}, produces={"Out": 1})
            def go(self, who: str) -> str:
                if who == "a":
                    a_firing.set()
                    b_seen.wait(30)
                seen[who] = str(run_out_dir())
                if who == "b":
                    b_seen.set()
                return who

        @workflow(inputs={"In": str}, outputs={"Out": str})
        def wf() -> None:
            where = Where()
            connect("In", where.In)
            connect(where.Out, "Out")

        out = tmp_path / "out"
        first = threading.Thread(
            target=run, args=(wf, {"In": "a"}), kwargs={"out_dir": out, "run_id": "a"}
        )
        first.start()
        assert a_firing.wait(30)
        run(wf, {"In": "b"}, out_dir=out, run_id="b")
        first.join(30)
        assert seen == {"a": str(out / "a"), "b": str(out / "b")}

    def test_an_ext_given_by_the_type_is_the_same_and_two_that_differ_are_refused(self):
        @task
        class Two:
            class Ports:
                Typed = Port[File(ext=".md")](direction="out")
                Given = Port[File](direction="out", ext=".md")

        ports = Two._wfpy_meta.ports
        assert ports["Typed"].ext == ports["Given"].ext == ".md"
        with pytest.raises(TypeError, match=r"Twice\.Ports\.Out: two extensions"):

            @task
            class Twice:
                class Ports:
                    Out = Port[File(ext=".md")](direction="out", ext=".png")

    def test_a_file_is_made_from_text_not_from_a_path(self):
        with pytest.raises(AttributeError, match="startswith"):
            File(Path("/x/kernel.txt"))  # type: ignore[arg-type]
        assert str(File(str(Path("/x/kernel.txt")))) == "/x/kernel.txt"


class TestGuards:
    def route(self, tmp_path: Path, cls: type) -> Any:
        @workflow(inputs={"In": int}, outputs={"Out": str})
        def wf() -> None:
            node = cls()
            connect("In", node.In)
            connect(node.Out, "Out")

        return run(wf, {"In": 7}, out_dir=tmp_path)["Out"]

    def test_the_first_action_declared_that_can_fire_does(self, tmp_path):
        @task
        class Route:
            class Ports:
                In = Port[int](direction="in")
                Out = Port[str](direction="out")

            @action(consumes={"In": 1}, produces={"Out": 1})
            @guard(lambda self, value: True)
            def first(self, value: int) -> str:
                return "first"

            @action(consumes={"In": 1}, produces={"Out": 1})
            @guard(lambda self, value: True)
            def second(self, value: int) -> str:
                return "second"

        assert self.route(tmp_path, Route) == ["first"]

    def test_an_unguarded_action_shadows_the_guarded_one_below_it(self, tmp_path):
        @task
        class Route:
            class Ports:
                In = Port[int](direction="in")
                Out = Port[str](direction="out")

            @action(consumes={"In": 1}, produces={"Out": 1})
            def anything(self, value: int) -> str:
                return "anything"

            @action(consumes={"In": 1}, produces={"Out": 1})
            @guard(lambda self, value: value == 7)
            def seven(self, value: int) -> str:
                return "seven"

        assert self.route(tmp_path, Route) == ["anything"]

    def guarded(self, tmp_path: Path, test: Any) -> Any:
        @task
        class Gate:
            _rounds: int = 0
            _seen: list = []

            class Ports:
                In = Port[int](direction="in")
                Out = Port[str](direction="out")

            @action(consumes={"In": 1}, produces={"Out": 1})
            @guard(test)
            def passes(self, value: int) -> str:
                return "went"

        @workflow(inputs={"In": int}, outputs={"Out": str})
        def wf() -> None:
            gate = Gate()
            connect("In", gate.In)
            connect(gate.Out, "Out")

        return run(wf, {"In": 7}, out_dir=tmp_path)["Out"]

    def test_a_guard_that_raises_fails_the_run_with_its_error(self, tmp_path):
        with pytest.raises(AttributeError, match="has no attribute 'okay'"):
            self.guarded(tmp_path, lambda self, value: value.okay)

    def test_a_guard_returns_true_or_false(self, tmp_path):
        with pytest.raises(NodeRuleBroken) as refused:
            self.guarded(tmp_path / "list", lambda self, value: [value])
        first = str(refused.value).split(" See line")[0]
        assert f"(`{first} ...`)" in _authoring()
        assert self.guarded(tmp_path / "bool", lambda self, value: len([value]) > 0) == ["went"]

    def test_a_guard_changes_nothing(self, tmp_path):
        def counts(self: Any, value: int) -> bool:
            self._rounds += 1
            return True

        with pytest.raises(NodeRuleBroken) as refused:
            self.guarded(tmp_path / "field", counts)
        first = str(refused.value).split(" See line")[0]
        assert f"(`{first} ...`)" in _authoring()
        # Not caught: the list is the same one.
        assert self.guarded(tmp_path / "in", lambda self, v: self._seen.append(v) is None) == [
            "went"
        ]

    def test_a_guard_is_called_again_while_its_token_waits(self, tmp_path):
        calls: list[str] = []

        @task
        class Gate:
            _open: bool = False

            class Ports:
                Data = Port[str](direction="in")
                Key = Port[str](direction="in")
                Out = Port[str](direction="out")

            @action(consumes={"Data": 1}, produces={"Out": 1})
            @guard(lambda self, data: bool(calls.append("test")) or self._open)
            def passes(self, data: str) -> str:
                return data

            @action(consumes={"Key": 1})
            def unlock(self, key: str) -> None:
                self._open = True

        @workflow(inputs={"Data": str, "Key": str}, outputs={"Out": str})
        def wf() -> None:
            gate, late = Gate(), Upper(tag="late")
            connect("Data", gate.Data)
            connect("Key", late.In)
            connect(late.Out, gate.Key)
            connect(gate.Out, "Out")

        assert run(wf, {"Data": "d", "Key": "k"}, out_dir=tmp_path)["Out"] == ["d"]
        assert len(calls) > 1


@dataclass(frozen=True)
class Outcome:
    kernel: str
    ok: bool


class TestSchedulesAndPriorities:
    """The two nodes of the skill's section on which action fires, and what a
    schedule and a priority do not check."""

    def loop(self, tmp_path: Path, budget: int) -> Any:
        @task
        class RunKernel:
            class Ports:
                Initial = Port[str](direction="in")
                Retry = Port[str](direction="in")
                Result = Port[Outcome](direction="out")

            class Schedule:
                initial = "fresh"
                transitions = [
                    ("fresh", "from_initial", "looping"),
                    ("looping", "from_retry", "looping"),
                ]

            def _run(self, kernel: str) -> Outcome:
                return Outcome(kernel, ok=kernel.endswith("v3"))

            # The retry is declared first: the schedule decides, not the order.
            @action(consumes={"Retry": 1}, produces={"Result": 1})
            def from_retry(self, kernel: str) -> Outcome:
                return self._run(kernel)

            @action(consumes={"Initial": 1}, produces={"Result": 1})
            def from_initial(self, kernel: str) -> Outcome:
                return self._run(kernel)

        @task
        class Decide:
            budget: int
            _rounds: int = 0

            class Ports:
                Result = Port[Outcome](direction="in")
                Retry = Port[str](direction="out")
                Done = Port[str](direction="out")

            class Schedule:
                initial = "deciding"
                transitions = [
                    ("deciding", "accept", "done"),
                    ("deciding", "ask_again", "deciding"),
                    ("deciding", "give_up", "done"),
                ]

            class Priority:
                rules = [["accept", "ask_again", "give_up"]]

            # Declared from low to high: the priority decides, not the order.
            @action(consumes={"Result": 1}, produces={"Done": 1})
            def give_up(self, result: Outcome) -> str:
                return f"gave up on {result.kernel}"

            @action(consumes={"Result": 1}, produces={"Retry": 1})
            @guard(lambda self, result: self._rounds < self.budget)
            def ask_again(self, result: Outcome) -> str:
                self._rounds += 1
                return f"k:v{self._rounds + 1}"

            @action(consumes={"Result": 1}, produces={"Done": 1})
            @guard(lambda self, result: result.ok)
            def accept(self, result: Outcome) -> str:
                return f"accepted {result.kernel}"

        @workflow(inputs={"Kernel": str}, outputs={"Out": str})
        def wf() -> None:
            runner, decide = RunKernel(), Decide(budget=budget)
            connect("Kernel", runner.Initial)
            connect(runner.Result, decide.Result)
            connect(decide.Retry, runner.Retry)
            connect(decide.Done, "Out")

        return run(wf, {"Kernel": "k:v1"}, out_dir=tmp_path)["Out"]

    def test_a_loop_whose_order_is_said_by_a_schedule_and_a_priority(self, tmp_path):
        assert self.loop(tmp_path / "accepts", budget=5) == ["accepted k:v3"]
        # The action with no guard is the default: it fires when no other can.
        assert self.loop(tmp_path / "gives-up", budget=1) == ["gave up on k:v2"]

    def scheduled(self, rows: list[tuple[str, str, str]], first: str = "ready") -> type:
        @task
        class Scheduled:
            class Ports:
                In = Port[int](direction="in")
                Out = Port[str](direction="out")

            class Schedule:
                initial = first
                transitions = rows

            @action(consumes={"In": 1}, produces={"Out": 1})
            @guard(lambda self, value: value != 0)
            def go(self, value: int) -> str:
                return f"went:{value}"

            @action(consumes={"In": 1}, produces={"Out": 1})
            def other(self, value: int) -> str:
                return f"other:{value}"

        return Scheduled

    def tokens(self, cls: type, values: list[int]) -> tuple[Any, str]:
        from wfpy.runner import build_plan, execute_plan

        @workflow(inputs={"In": int}, outputs={"Out": str})
        def wf() -> None:
            node = cls()
            connect("In", node.In)
            connect(node.Out, "Out")

        definition = wf._wfpy_workflow
        plan = build_plan(_build_workflow_graph(definition), definition)
        for queue in plan.wf_input_queues["In"]:
            for value in values:
                queue.enqueue(value)
        outputs = execute_plan(plan)
        node = next(actor for actor in plan.actors if actor.name == "node")
        return outputs["Out"], node.instance._wfpy_schedule_state

    def test_an_action_in_no_transition_never_fires(self):
        cls = self.scheduled([("ready", "go", "ready")])
        # 0 is a token only `other` takes, and `other` is in no transition.
        assert self.tokens(cls, [0]) == (None, "ready")
        assert self.tokens(cls, [1, 2]) == (["went:1", "went:2"], "ready")

    def test_a_next_state_spelled_wrong_ends_the_task_without_a_word(self):
        cls = self.scheduled([("ready", "go", "raedy")])
        assert self.tokens(cls, [1, 2, 3]) == (["went:1"], "raedy")

    def test_an_initial_state_with_no_transition_is_refused(self):
        with pytest.raises(NodeRuleBroken, match='^Scheduled.Schedule starts in "nowhere", which'):
            self.scheduled([("ready", "go", "ready")], first="nowhere")

    @pytest.mark.parametrize(
        ("transitions", "message"),
        [
            ([("ready", "nope", "ready")], "Schedule references unknown action 'nope'"),
            ([("ready", "go", "a"), ("ready", "go", "b")], "Schedule has duplicate transition"),
        ],
    )
    def test_what_a_schedule_refuses_when_the_class_is_made(self, transitions, message):
        with pytest.raises(TypeError, match=message):
            self.scheduled(transitions)

    def ranked(self, order: Any) -> type:
        @task
        class Ranked:
            class Ports:
                In = Port[int](direction="in")
                Out = Port[str](direction="out")

            class Priority:
                rules = order

            @action(consumes={"In": 1}, produces={"Out": 1})
            def a(self, value: int) -> str:
                return "a"

            @action(consumes={"In": 1}, produces={"Out": 1})
            def b(self, value: int) -> str:
                return "b"

            @action(consumes={"In": 1}, produces={"Out": 1})
            def c(self, value: int) -> str:
                return "c"

        return Ranked

    def test_a_listed_action_outranks_an_unlisted_one_and_an_earlier_group_a_later(self, tmp_path):
        def fired(rules: Any, name: str) -> Any:
            cls = self.ranked(rules)

            @workflow(inputs={"In": int}, outputs={"Out": str})
            def wf() -> None:
                node = cls()
                connect("In", node.In)
                connect(node.Out, "Out")

            return run(wf, {"In": 1}, out_dir=tmp_path / name)["Out"]

        assert fired([["c"], ["b"]], "groups") == ["c"]  # `a` is declared first, and unlisted
        assert fired([["b", "c"]], "one-group") == ["b"]

    @pytest.mark.parametrize(
        ("rules", "message"),
        [
            ([["a", "zzz"]], "Priority references unknown action 'zzz'"),
            (["a", "b"], r"Priority\.rules\[0\] must be a list of action names"),
        ],
    )
    def test_what_a_priority_refuses_when_the_class_is_made(self, rules, message):
        with pytest.raises(TypeError, match=message):
            self.ranked(rules)

    def test_the_graph_carries_the_schedule_and_the_priority_of_a_node(self):
        @task
        class Decide:
            class Ports:
                In = Port[int](direction="in")
                Out = Port[str](direction="out")

            class Schedule:
                initial = "deciding"
                transitions = [("deciding", "a", "done"), ("deciding", "b", "deciding")]

            class Priority:
                rules = [["a", "b"]]

            @action(consumes={"In": 1}, produces={"Out": 1})
            def a(self, value: int) -> str:
                return "a"

            @action(consumes={"In": 1}, produces={"Out": 1})
            def b(self, value: int) -> str:
                return "b"

        @workflow(inputs={"In": int}, outputs={"Out": str})
        def wf() -> None:
            node = Decide()
            connect("In", node.In)
            connect(node.Out, "Out")

        graph = export_graph_json(_build_workflow_graph(wf._wfpy_workflow))["graph"]
        meta = next(node for node in graph["nodes"] if node["label"] == "node")["meta"]
        assert meta["schedule"] == {
            "initial": "deciding",
            "transitions": [
                {"state": "deciding", "action": "a", "nextState": "done"},
                {"state": "deciding", "action": "b", "nextState": "deciding"},
            ],
        }
        assert meta["priority"] == {"rules": [["a", "b"]]}

    def test_a_schedule_is_the_latch_of_a_node_with_no_input(self, tmp_path):
        @task
        class Once:
            class Ports:
                Out = Port[str](direction="out")

            class Schedule:
                initial = "armed"
                transitions = [("armed", "emit", "spent")]

            @action(consumes={}, produces={"Out": 1})
            def emit(self) -> str:
                return "once"

        @workflow(inputs={}, outputs={"Out": str})
        def wf() -> None:
            connect(Once().Out, "Out")

        assert run(wf, {}, out_dir=tmp_path) == {"Out": ["once"]}


class TestTheOtherDecorators:
    def test_a_tool_that_exits_non_zero_ends_the_run(self, tmp_path):
        @tool(cmd="sh", args=["-c", "exit 3"])
        class Failing:
            class Ports:
                In = Port[str](direction="in")
                Out = Port[str](direction="out")

        @workflow(inputs={"In": str}, outputs={"Out": str})
        def wf() -> None:
            failing = Failing()
            connect("In", failing.In)
            connect(failing.Out, "Out")

        with pytest.raises(RuntimeError, match="exited with code 3"):
            run(wf, {"In": "x"}, out_dir=tmp_path)

    @pytest.mark.skipif(os.name != "posix", reason="a terminal of POSIX's")
    def test_a_tool_has_no_terminal_unless_given_it(self, tmp_path):
        # `wfpy-actor-authoring`: no terminal (`/dev/tty` fails, stdin empty)
        # unless `inherit_stdio=True`; `tests/test_tools_and_the_terminal.py`
        # holds the terminal's side in a pseudo-terminal.
        look = "cat; if (exec < /dev/tty) 2>/dev/null; then echo tty; else echo none; fi"

        @tool(cmd="sh", args=["-c", look], timeout=30)
        def plain() -> None: ...

        @task
        class Look:
            class Ports:
                Out = Port[str](direction="out")

            _done: bool = False

            @guard(lambda self: not self._done)
            @action(consumes={}, produces={"Out": 1})
            def go(self) -> str:
                self._done = True
                done = plain()
                return f"{done.stdout.strip()}|{done.returncode}"

        @workflow(outputs={"Out": str})
        def wf() -> None:
            connect(Look().Out, "Out")

        assert run(wf, {}, out_dir=tmp_path) == {"Out": ["none|0"]}
        import wfpy

        skill = Path(wfpy.__file__).parent / "skills" / "wfpy-actor-authoring" / "SKILL.md"
        text = " ".join(skill.read_text(encoding="utf-8").split())
        assert "A `@tool` has no terminal (`/dev/tty` fails, stdin is empty) unless" in text

    @pytest.mark.parametrize("coerce", [False, True])
    def test_a_source_emits_a_file_object(self, tmp_path, coerce):
        kernel = tmp_path / "kernel.txt"
        kernel.write_text("body", encoding="utf-8")

        @source
        class KernelSource:
            path: File

            class Ports:
                Out = Port[File](direction="out")

        @task
        class Reader:
            class Ports:
                Kernel = Port[File](direction="in")
                Text = Port[str](direction="out")

            @action(consumes={"Kernel": 1}, produces={"Text": 1})
            def read(self, token: Any) -> str:
                assert isinstance(token, File)
                return Path(str(token) if coerce else token).read_text(encoding="utf-8")

        @workflow(inputs={}, outputs={"Out": str})
        def wf() -> None:
            head, reader = KernelSource(path=File(str(kernel))), Reader()
            connect(head.Out, reader.Kernel)
            connect(reader.Text, "Out")

        if coerce:
            assert run(wf, {}, out_dir=tmp_path / "out") == {"Out": ["body"]}
        else:
            # "..., not 'File'" from Python 3.12, "..., not File" before it.
            with pytest.raises(TypeError, match=r"os\.PathLike object.*not '?File'?"):
                run(wf, {}, out_dir=tmp_path / "out")


class TestATokenIsAValueOfItsOwn:
    def test_a_list_changed_by_one_consumer_is_read_as_sent_by_the_other(self, tmp_path):
        @task
        class Sorts:
            class Ports:
                In = Port[list](direction="in")
                Out = Port[list](direction="out")

            @action(consumes={"In": 1}, produces={"Out": 1})
            def go(self, value: list[int]) -> list[int]:
                value.sort()
                return value

        @workflow(inputs={"In": list}, outputs={"Sorted": list, "Read": str})
        def flow() -> None:
            sorts, reads = Sorts(), Upper(tag="r")
            connect("In", sorts.In)
            connect("In", reads.In)
            connect(sorts.Out, "Sorted")
            connect(reads.Out, "Read")

        given = run(flow, inputs={"In": [3, 1]}, out_dir=str(tmp_path), max_workers=1)
        assert given == {"Sorted": [[1, 3]], "Read": ["r:[3, 1]"]}

    @pytest.mark.parametrize("marker", [None, object(), Upper, date(2026, 1, 1)])
    def test_a_marker_that_cannot_change_is_the_same_object(self, tmp_path, marker):
        assert self._is_the_marker(tmp_path, marker) is True

    def test_a_marker_of_a_class_is_not_the_same_object(self, tmp_path):
        class End:
            pass

        assert self._is_the_marker(tmp_path, End()) is False

    def test_a_marker_of_a_class_is_equal_only_by_the_class_s_own_eq(self, tmp_path):
        class End:
            pass

        @dataclass(frozen=True)
        class Last:
            number: int

        assert self._is_the_marker(tmp_path / "plain", End(), operator.eq) is False
        assert self._is_the_marker(tmp_path / "dataclass", Last(3), operator.eq) is True

    def _is_the_marker(self, tmp_path: Path, marker: object, found=operator.is_) -> bool:
        @task
        class Finds:
            class Ports:
                In = Port[object](direction="in")
                Out = Port[bool](direction="out")

            @action(consumes={"In": 1}, produces={"Out": 1})
            def go(self, value: object) -> bool:
                return found(value, marker)

        @workflow(inputs={"In": object}, outputs={"Out": bool})
        def flow() -> None:
            finds = Finds()
            connect("In", finds.In)
            connect(finds.Out, "Out")

        given = run(flow, inputs={"In": marker}, out_dir=str(tmp_path), max_workers=1)
        return bool(given["Out"][0])

    def test_a_generator_stops_the_run_and_says_what_to_send(self, tmp_path):
        @workflow(inputs={"In": object}, outputs={"Out": str})
        def flow() -> None:
            reads = Upper(tag="r")
            connect("In", reads.In)
            connect(reads.Out, "Out")

        with pytest.raises(TypeError, match="Send a list of its items."):
            run(flow, inputs={"In": (n for n in [1])}, out_dir=str(tmp_path))


# ── wfpy-graph-composition ─────────────────────────────────────────────────


class TestWiring:
    @pytest.mark.parametrize("into", ["a node", "a viewer", "an output", "nested"])
    def test_a_second_producer_into_one_port_does_not_start(self, tmp_path, into):
        from wfpy import viewer

        @viewer
        class Show:
            class Ports:
                In = Port[str](direction="in")

        @workflow(inputs={"A": str, "B": str}, outputs={"Out": str})
        def wf() -> None:
            a, b, t, show = Upper(tag="a"), Upper(tag="b"), Upper(tag="t"), Show()
            connect("A", a.In)
            connect("B", b.In)
            port = {"a viewer": show.In, "an output": "Out"}.get(into, t.In)
            connect(a.Out, port)
            connect(b.Out, port)

        @workflow(inputs={"A": str, "B": str}, outputs={"Out": str})
        def outer() -> None:
            c = wf()
            connect("A", c.A)
            connect("B", c.B)
            connect(c.Out, "Out")

        port = {"a viewer": "show.In", "an output": '"Out"'}.get(into, "t.In")
        with pytest.raises(ValueError) as refused:
            run(outer if into == "nested" else wf, {"A": "x", "B": "y"}, out_dir=tmp_path / "out")
        said = str(refused.value)
        assert said.startswith(f"b.Out cannot go into {port}: a.Out is already connected to it. ")
        [first, second] = re.findall(r"See lines (\d+) and (\d+) of ", said)[0]
        lines = Path(__file__).read_text().splitlines()
        assert lines[int(first) - 1].strip() == "connect(a.Out, port)"
        assert lines[int(second) - 1].strip() == "connect(b.Out, port)"
        assert not (tmp_path / "out").exists()

    def test_the_same_connection_written_twice_is_refused(self, tmp_path):
        @workflow(inputs={"A": str}, outputs={"Out": str})
        def wf() -> None:
            a, t = Upper(tag="a"), Upper(tag="t")
            connect("A", a.In)
            connect(a.Out, t.In)
            connect(a.Out, t.In)
            connect(t.Out, "Out")

        with pytest.raises(ValueError, match="^a.Out is already connected to t.In") as refused:
            run(wf, {"A": "x"}, out_dir=tmp_path / "out")
        [first, second] = re.findall(r"See lines (\d+) and (\d+) of ", str(refused.value))[0]
        lines = Path(__file__).read_text().splitlines()
        for line in (first, second):
            assert lines[int(line) - 1].strip() == "connect(a.Out, t.In)"
        assert not (tmp_path / "out").exists()

    @pytest.mark.parametrize(
        ("source", "target", "said"),
        [
            ("b.Whole", "a.OutWhole", "The two ends are the wrong way round: "),
            ("a.Either", "b.Text", None),
            ("a.OutText", "b.Either", None),
            ('"Kernal"', "a.Text", 'See line {} of wf.py. It has "Kernel".'),
            ("a.OutText", "b.Whole", "it gives str, and b.Whole takes int"),
            ("a.OutTexts", "b.Wholes", "it gives list[str], and b.Wholes takes list[int]"),
            ("a.OutFlag", "b.Whole", "it gives bool, and b.Whole takes int"),
            ("a.OutWhole", "b.Real", None),
            ("a.OutPage", "b.Where", None),
            ("a.OutWhere", "b.Page", None),
            ("a.OutPage", "b.Text", None),
            ("a.OutWhere", "b.Text", None),
            ("a.OutText", "b.Page", "declare a.OutText as a File too"),
            ("a.OutText", "b.Anything", None),
            ("a.OutPng", "b.Json", "b.Json takes files whose name ends in .json"),
            ("a.OutReport", "b.Json", None),
            ("a.OutJson", "b.Report", "b.Report takes files whose name ends in .report.json"),
            ("a.OutPng", "b.Page", None),
            ("yes.OutText", "no.Text", "different if_ branches or loops"),
            ("one.OutText", "two.Text", "different if_ branches or loops"),
        ],
    )
    def test_a_connection_joins_two_ports_that_go_together(self, tmp_path, source, target, said):
        kinds = {
            **{"Text": "str", "Texts": "list[str]", "Wholes": "list[int]", "Whole": "int"},
            **{"Real": "float", "Flag": "bool", "Page": "File", "Where": "Path"},
            **{"Anything": "object", "Png": 'File(ext=".png")', "Json": 'File(ext=".json")'},
            "Report": 'File(ext=".report.json")',
        }
        ports = "".join(
            f"        {name} = Port[{kind}](direction='in')\n"
            f"        Out{name} = Port[{kind}](direction='out')\n"
            for name, kind in kinds.items()
        )
        path = tmp_path / "wf.py"
        path.write_text(
            "from pathlib import Path\n"
            "from wfpy import File, Port, action, connect, if_, loop, task, workflow\n\n\n"
            f"@task\nclass Any:\n    class Ports:\n{ports}"
            "        Either = Port[str](direction='inout')\n\n"
            "    @action(consumes={'Text': 1}, produces={'OutText': 1})\n"
            "    def go(self, value):\n        return value\n\n\n"
            "@workflow(inputs={'Kernel': str})\ndef wf():\n"
            "    a, b, i, x, y = Any(), Any(), if_(True), loop([1]), loop([2])\n"
            "    with i.then:\n        yes = Any()\n    with i.else_:\n        no = Any()\n"
            "    with x:\n        one = Any()\n    with y:\n        two = Any()\n"
            f"    connect({source}, {target})\n",
            encoding="utf-8",
        )
        module = _load_module(str(path))
        if said is None:
            _build_workflow_graph(module.wf._wfpy_workflow)
            return
        with pytest.raises(ValueError) as refused:
            run(module.wf, out_dir=tmp_path / "out")
        line = len(path.read_text(encoding="utf-8").splitlines())
        assert said.format(line) in str(refused.value)
        assert f"See line {line} of wf.py." in str(refused.value)
        assert not (tmp_path / "out").exists()

    def test_a_viewer_with_two_input_ports_shows_what_comes_on_either(self, tmp_path):
        from wfpy import viewer

        @viewer
        class Show:
            class Ports:
                One = Port[str](direction="in")
                Two = Port[str](direction="in")

        @workflow(inputs={"A": str, "B": str}, outputs={})
        def wf() -> None:
            a, b, show = Upper(tag="a"), Upper(tag="b"), Show()
            connect("A", a.In)
            connect("B", b.In)
            connect(a.Out, show.One)
            connect(b.Out, show.Two)

        run(wf, {"A": "x", "B": "y"}, out_dir=tmp_path, run_id="both")
        assert leftovers(tmp_path, "both") == []
        # And with a token on one of them alone.
        run(wf, {"A": "x"}, out_dir=tmp_path, run_id="one")
        assert leftovers(tmp_path, "one") == []

    @staticmethod
    def branches(folder: Path, value: bool) -> Any:
        """The skill's own two branches, as a workflow, and one that has it
        inside."""
        text = (Path(wfpy.__file__).parent / "skills/wfpy-graph-composition/SKILL.md").read_text()
        [body] = [b for b in re.findall(r"```python\n(.*?)```", text, re.S) if ".from_then)" in b]
        named = "".join(
            f"@task\nclass {name}:\n    class Ports:\n"
            '        In = Port[str](direction="in")\n        Out = Port[str](direction="out")\n\n'
            f"    def action(self, x: str) -> str:\n        return '{name}:' + x\n\n\n"
            for name in ("Yes", "No")
        )
        ports = '@workflow(inputs={"In": str}, outputs={"Out": str})\n'
        path = folder / "branches.py"
        path.write_text(
            "from wfpy import Port, action, connect, if_, task, workflow\n\n"
            f"value = {value}\n\n\n{named}{ports}def flow():\n"
            + "".join(f"    {line}\n" if line else "\n" for line in body.splitlines())
            + f"\n\n{ports}def outer():\n    c = flow()\n"
            '    connect("In", c.In)\n    connect(c.Out, "Out")\n'
        )
        return _load_module(str(path))

    @pytest.mark.parametrize("name", ["flow", "outer"])
    @pytest.mark.parametrize("value, said", [(True, "Yes:x"), (False, "No:x")])
    def test_an_if_gives_the_result_of_either_branch(self, tmp_path, name, value, said):
        module = self.branches(tmp_path, value)
        assert run(getattr(module, name), {"In": "x"}, out_dir=tmp_path) == {"Out": [said]}

    @staticmethod
    def over(limit: int) -> Any:
        @task
        class Over:
            class Ports:
                In = Port[int](direction="in")
                Out = Port[bool](direction="out")

            def action(self, x: int) -> bool:
                return x > limit

        return Over()

    def test_one_condition_lets_one_value_of_each_connection_through(self, tmp_path):
        @workflow(outputs={"Then": object, "Other": object, "Result": object})
        def wf() -> None:
            items, one = loop([30, 4, 50]), loop([30])
            go = self.over(10)
            connect(one.item, go.In)
            c, d = if_(go.Out), if_(True)
            with c.then:
                yes = Upper(tag="a")
                connect(items.item, yes.In)
                connect(yes.Out, c.from_then)
            with c.else_:
                no = Upper(tag="b")
                connect(items.item, no.In)
                connect(no.Out, "Other")
            connect(c.result, "Result")
            with d.then:
                each = Upper(tag="c")
                connect(items.item, each.In)
                connect(each.Out, "Then")

        outputs = run(wf, out_dir=tmp_path, run_id="one")
        # A written choice holds for the whole run.
        assert [len(outputs[port] or []) for port in ("Result", "Other", "Then")] == [1, 0, 3]
        assert leftovers(tmp_path, "one") == [
            {"queueId": "items.item-->yes.In", "count": 2, "waitsAt": "c"},
            {"queueId": "items.item-->no.In", "count": 2, "waitsAt": "c"},
        ]

    def test_a_node_that_sends_on_one_side_only_waits_at_an_if(self, tmp_path):
        @task
        class Sort:
            class Ports:
                In = Port[int](direction="in")
                IsGood = Port[bool](direction="out")
                Good = Port[int](direction="out")
                Bad = Port[int](direction="out")

            @action(consumes={"In": 1}, produces={"IsGood": 1, "Good": 1})
            @guard(lambda self, x: x > 10)
            def good(self, x: int) -> tuple[bool, int]:
                return True, x

            @action(consumes={"In": 1}, produces={"IsGood": 1, "Bad": 1})
            @guard(lambda self, x: x <= 10)
            def bad(self, x: int) -> tuple[bool, int]:
                return False, x

        def into(if_too: bool) -> Any:
            @workflow(outputs={"Yes": int, "No": int})
            def wf() -> None:
                items, s = loop([30, 4, 50]), Sort()
                connect(items.item, s.In)
                if not if_too:
                    connect(s.Good, "Yes")
                    connect(s.Bad, "No")
                    return
                c = if_(s.IsGood)
                connect(s.Good, c.from_then)
                connect(s.Bad, c.from_else)
                connect(c.result, "Yes")

            return wf

        assert run(into(False), out_dir=tmp_path) == {"Yes": [30, 50], "No": [4]}
        assert run(into(True), out_dir=tmp_path, run_id="if")["Yes"] == [30]
        assert leftovers(tmp_path, "if") == [
            {"queueId": "s.IsGood-->c.cond", "count": 2, "waitsFor": ["s.Bad-->c.from_else"]},
            {"queueId": "s.Good-->c.from_then", "count": 1, "waitsAt": "c"},
        ]

    @pytest.mark.parametrize("says_so", [False, True])
    def test_a_branch_that_gives_nothing_leaves_its_place_to_its_next_value(
        self, tmp_path, says_so
    ):
        @task
        class Under:
            """A number under 60, and for any other `None`, or nothing at all."""

            class Ports:
                In = Port[int](direction="in")
                Out = Port[int | None](direction="out")

            @action(consumes={"In": 1}, produces={"Out": 1})
            @guard(lambda self, x: x < 60)
            def under(self, x: int) -> int:
                return x

            @action(consumes={"In": 1}, produces={"Out": 1} if says_so else None)
            @guard(lambda self, x: x >= 60)
            def over(self, x: int) -> None:
                return None

        @workflow(outputs={"Out": object})
        def wf() -> None:
            items, go = loop([90, 4, 50, 5]), self.over(10)
            connect(items.item, go.In)
            c = if_(go.Out)
            with c.then:
                under = Under()
                connect(items.item, under.In)
                connect(under.Out, c.from_then)
            connect(items.item, c.from_else)
            connect(c.result, "Out")

        with the_process_is_the_run() as process:
            given = run(wf, out_dir=tmp_path, run_id="one")["Out"]
        # 50 stands beside the condition of 90.
        assert given == ([None, 4, 50, 5] if says_so else [50, 4])
        said = 'The if_ "c" still waits: its then branch gave 1 value too few. '
        assert [line[: len(said)] for line in process.still_waiting] == ([] if says_so else [said])

    @pytest.mark.parametrize("inside", [True, False])
    def test_a_node_between_two_of_a_branch_is_made_in_it(self, tmp_path, inside):
        @workflow(outputs={"Out": str})
        def wf() -> None:
            items = loop(["x"])
            go = loop([True])
            c = if_(go.item)
            with c.then:
                first = Upper(tag="a")
                connect(items.item, first.In)
                if inside:
                    middle = Upper(tag="b")
            if not inside:
                middle = Upper(tag="b")
            connect(first.Out, middle.In)
            with c.then:
                last = Upper(tag="c")
                connect(middle.Out, last.In)
            connect(last.Out, "Out")

        with the_process_is_the_run() as process:
            given = run(wf, out_dir=tmp_path, run_id="one")["Out"]
        assert (given is not None and len(given) == 1) if inside else given is None
        waits = [e["waitsFor"] for e in leftovers(tmp_path, "one") if "waitsFor" in e]
        assert waits == ([] if inside else [["middle.Out-->last.In"]])
        said = 'The if_ "c" still waits: no value came from middle.Out for 1 condition. '
        assert [line[: len(said)] for line in process.still_waiting] == ([] if inside else [said])

    def test_a_loop_gives_every_item_at_once_and_a_node_counts_the_work(self, tmp_path):
        fired: list[str] = []

        @task
        class Work:
            name: str

            class Ports:
                In = Port[int](direction="in")
                Out = Port[int](direction="out")

            def action(self, x: int) -> int:
                fired.append(f"{self.name}{x}")
                return x

        @task
        class Count:
            of: int
            seen: int = 0

            class Ports:
                In = Port[int](direction="in")
                Out = Port[str](direction="out")

            @action(consumes={"In": 1})
            @guard(lambda self, x: self.seen + 1 < self.of)
            def count(self, x: int) -> None:
                self.seen += 1

            @action(consumes={"In": 1}, produces={"Out": 1})
            @guard(lambda self, x: self.seen + 1 == self.of)
            def last(self, x: int) -> str:
                return "done"

        @workflow(outputs={"Out": str})
        def wf() -> None:
            items = loop([1, 2, 3])
            with items:
                a, b = Work(name="a"), Work(name="b")
                connect(items.item, a.In)
                connect(a.Out, b.In)
            count = Count(of=3)
            connect(b.Out, count.In)
            connect(count.Out, "Out")

        assert run(wf, out_dir=tmp_path, max_workers=1) == {"Out": ["done"]}
        # The first of the two has its third item before the last has one.
        assert fired == ["a1", "a2", "a3", "b1", "b2", "b3"]

    def test_a_value_from_outside_a_loop_is_used_once(self, tmp_path):
        @task
        class Both:
            class Ports:
                Item = Port[int](direction="in")
                Word = Port[str](direction="in")
                Out = Port[str](direction="out")

            def action(self, item: int, word: str) -> str:
                return f"{word}{item}"

        @workflow(inputs={"Word": str}, outputs={"Out": str})
        def wf() -> None:
            items = loop([1, 2])
            with items:
                both = Both()
                connect(items.item, both.Item)
                connect("Word", both.Word)
                connect(both.Out, "Out")

        assert run(wf, {"Word": "w"}, out_dir=tmp_path) == {"Out": ["w1"]}

    @pytest.mark.parametrize("made", ["if", "loop"])
    def test_there_is_no_out(self, tmp_path, made):
        @workflow(outputs={"Out": object})
        def wf() -> None:
            c = if_(True) if made == "if" else loop([1])
            connect(c.out, "Out")

        with pytest.raises(ValueError, match="c.out does not exist: an? (if_|loop) does not say"):
            run(wf, out_dir=tmp_path)

    def test_a_sub_workflow_s_leftovers_are_named_by_its_path(self, tmp_path):
        @task
        class Two:
            class Ports:
                A = Port[str](direction="in")
                B = Port[str](direction="in")
                Out = Port[str](direction="out")

            @action(consumes={"A": 1, "B": 1}, produces={"Out": 1})
            def both(self, a: str, b: str) -> str:
                return a + b

        @workflow(inputs={"X": str}, outputs={"Out": str})
        def stuck() -> None:
            copy, two = Upper(tag="c"), Two()
            connect("X", copy.In)
            connect(copy.Out, two.A)  # B is never fed
            connect(two.Out, "Out")

        @workflow(inputs={"X": str}, outputs={"Out": str})
        def middle() -> None:
            first, inner = Upper(tag="f"), stuck()
            connect("X", first.In)
            connect(first.Out, inner.X)
            connect(inner.Out, "Out")

        @workflow(inputs={"X": str}, outputs={"Out": str})
        def top() -> None:
            child = middle()
            connect("X", child.X)
            connect(child.Out, "Out")

        assert run(top, {"X": "a"}, out_dir=tmp_path, run_id="nested") == {"Out": None}
        assert leftovers(tmp_path, "nested") == [
            {
                "queueId": "child/inner:copy.Out-->two.A",
                "count": 1,
                "instancePath": ["child", "inner"],
            }
        ]
        # The path is the one the journal names the instance's nodes by.
        journal = (tmp_path / "nested" / "run.wf-journal.jsonl").read_text().splitlines()
        assert "child/inner/copy" in {json.loads(line).get("actor") for line in journal}

    def test_a_sub_workflow_fires_only_with_a_token_on_every_input(self, tmp_path):
        @task
        class Prompts:
            _sent: int = 0

            class Ports:
                Out = Port[str](direction="out")

            @action(consumes={}, produces={"Out": 1})
            @guard(lambda self: self._sent < 4)
            def emit(self) -> str:
                self._sent += 1
                return f"p{self._sent}"

        @task
        class Paint:
            _batch: int = 0

            class Ports:
                Prompt = Port[str](direction="in")
                Batch = Port[int](direction="in")
                Out = Port[str](direction="out")

            @action(consumes={"Prompt": 1, "Batch": 1}, produces={"Out": 1})
            def first(self, prompt: str, batch: int) -> str:
                self._batch = batch
                return f"{prompt}x{batch}"

            @action(consumes={"Prompt": 1}, produces={"Out": 1})
            @guard(lambda self, prompt: self._batch > 0)
            def more(self, prompt: str) -> str:
                return f"{prompt}x{self._batch}"

        @workflow(inputs={"Prompt": str, "Batch": int}, outputs={"Out": str})
        def painter() -> None:
            p = Paint()
            connect("Prompt", p.Prompt)
            connect("Batch", p.Batch)
            connect(p.Out, "Out")

        @workflow(inputs={"Batch": int}, outputs={"Out": str})
        def nested() -> None:
            prompts, paint = Prompts(), painter()
            connect(prompts.Out, paint.Prompt)
            connect("Batch", paint.Batch)
            connect(paint.Out, "Out")

        @workflow(inputs={"Batch": int}, outputs={"Out": str})
        def flat() -> None:
            prompts, paint = Prompts(), Paint()
            connect(prompts.Out, paint.Prompt)
            connect("Batch", paint.Batch)
            connect(paint.Out, "Out")

        assert run(nested, {"Batch": 2}, out_dir=tmp_path, run_id="nested") == {"Out": ["p1x2"]}
        assert leftovers(tmp_path, "nested") == [
            {"queueId": "prompts.Out-->paint.Prompt", "count": 3}
        ]
        assert run(flat, {"Batch": 2}, out_dir=tmp_path, run_id="flat") == {
            "Out": ["p1x2", "p2x2", "p3x2", "p4x2"]
        }
        assert leftovers(tmp_path, "flat") == []

    def test_an_unconnected_boundary_input_is_not_waited_for(self, tmp_path):
        @task
        class Three:
            _sent: int = 0

            class Ports:
                Out = Port[int](direction="out")

            @action(consumes={}, produces={"Out": 1})
            @guard(lambda self: self._sent < 3)
            def emit(self) -> int:
                self._sent += 1
                return self._sent

        @task
        class Pass:
            class Ports:
                In = Port[int](direction="in")
                Out = Port[int](direction="out")

            @action(consumes={"In": 1}, produces={"Out": 1})
            def go(self, value: int) -> int:
                return value

        @workflow(inputs={"A": int, "B": int}, outputs={"Out": int})
        def child() -> None:
            p = Pass()
            connect("A", p.In)
            connect(p.Out, "Out")

        @workflow(inputs={}, outputs={"Out": int})
        def parent() -> None:
            t, c = Three(), child()
            connect(t.Out, c.A)
            connect(c.Out, "Out")

        assert run(parent, {}, out_dir=tmp_path) == {"Out": [1, 2, 3]}
        # The skill says so, and no longer that every input must hold one.
        import wfpy

        skill = Path(wfpy.__file__).parent / "skills" / "wfpy-graph-composition" / "SKILL.md"
        text = " ".join(skill.read_text(encoding="utf-8").split())
        assert "fires only when every connected boundary input holds a token" in text
        assert "its outputs stream out as its nodes make them, before the child is done" in text

    def test_a_node_belongs_to_the_graph_of_the_body_that_makes_it(self, tmp_path):
        @workflow(outputs={"Out": str})
        def child(held=None) -> None:
            connect(held["node"].Out, "Out")

        @workflow(inputs={"A": str}, outputs={"Out": str, "Branch": str})
        def parent() -> None:
            a = Upper(tag="a")
            connect("A", a.In)
            c = child({"node": a})
            connect(c.Out, "Out")
            each = loop(["x"])
            with each:
                b = Upper(tag="b")
                connect(a.Out, b.In)  # a body of the same graph
            connect(b.Out, "Branch")

        with pytest.raises(TypeError, match=r"a\.Out is a port of a node of parent's graph"):
            run(parent, {"A": "x"}, out_dir=tmp_path)

    def test_a_node_made_on_a_helper_thread_needs_the_body_s_context(self, tmp_path):
        import contextvars
        import time
        from concurrent.futures import ThreadPoolExecutor

        @task
        class SlowUpper:
            # Made slowly: three threads are inside the making at once.
            tag: str

            class Ports:
                In = Port[str](direction="in")
                Out = Port[str](direction="out")

            def __init__(self, tag: str) -> None:
                self.tag = tag
                time.sleep(0.3)

            @action(consumes={"In": 1}, produces={"Out": 1})
            def go(self, In: str) -> str:
                return In.upper()

        def flow(copied: bool):
            @workflow(inputs={"A": str}, outputs={"Out": str})
            def wf() -> None:
                with ThreadPoolExecutor(3) as pool:
                    if copied:
                        made = [
                            pool.submit(contextvars.copy_context().run, SlowUpper, tag=t)
                            for t in "abc"
                        ]
                    else:
                        made = [pool.submit(SlowUpper, tag=t) for t in "abc"]
                    a, b, c = [each.result() for each in made]
                connect("A", a.In)
                connect(a.Out, b.In)
                connect(b.Out, c.In)
                connect(c.Out, "Out")

            return wf

        with pytest.raises(TypeError, match="on a thread the body started"):
            run(flow(False), {"A": "x"}, out_dir=tmp_path, run_id="plain")
        out = run(flow(True), {"A": "x"}, out_dir=tmp_path, run_id="copied")
        assert out == {"Out": ["X"]}
        import wfpy

        skill = Path(wfpy.__file__).parent / "skills" / "wfpy-graph-composition" / "SKILL.md"
        text = " ".join(skill.read_text(encoding="utf-8").split())
        assert "`pool.submit(contextvars.copy_context().run, Node, ...)`" in text

    def test_a_sub_workflow_s_outputs_stream_out_before_it_is_done(self, tmp_path):
        import threading

        released, consumed = threading.Event(), threading.Event()

        @task
        class Fast:
            class Ports:
                In = Port[int](direction="in")
                Out = Port[int](direction="out")

            @action(consumes={"In": 1}, produces={"Out": 1})
            def go(self, value: int) -> int:
                return value + 1

        @task
        class Slow:
            class Ports:
                In = Port[int](direction="in")
                Out = Port[int](direction="out")

            @action(consumes={"In": 1}, produces={"Out": 1})
            def go(self, value: int) -> int:
                # Released only once the parent's consumer has fired, or
                # after the wait below gave up.
                released.wait(timeout=60)
                return value

        @task
        class Consumer:
            class Ports:
                In = Port[int](direction="in")
                Out = Port[int](direction="out")

            @action(consumes={"In": 1}, produces={"Out": 1})
            def go(self, value: int) -> int:
                consumed.set()
                return value

        @workflow(inputs={"In": int}, outputs={"Fast": int, "Slow": int})
        def child() -> None:
            f, s = Fast(), Slow()
            connect("In", f.In)
            connect("In", s.In)
            connect(f.Out, "Fast")
            connect(s.Out, "Slow")

        @workflow(inputs={"In": int}, outputs={"Out": int})
        def parent() -> None:
            c, k = child(), Consumer()
            connect("In", c.In)
            connect(c.Fast, k.In)
            connect(k.Out, "Out")

        result: dict[str, Any] = {}
        thread = threading.Thread(
            target=lambda: result.update(run(parent, {"In": 1}, out_dir=tmp_path))
        )
        thread.start()
        try:
            assert consumed.wait(timeout=30)
        finally:
            released.set()
            thread.join(timeout=60)
        assert result == {"Out": [2]}

    def test_a_run_in_which_nothing_fired_writes_a_trace_of_no_step(self, tmp_path):
        @workflow(inputs={"In": str}, outputs={"Out": str})
        def wf() -> None:
            node = Upper(tag="a")
            connect("In", node.In)
            connect(node.Out, "Out")

        assert run(wf, {}, out_dir=tmp_path, run_id="nothing") == {"Out": None}
        assert (tmp_path / "nothing" / "run.wf-run.json").is_file()
        trace = json.loads((tmp_path / "nothing" / "run.wf-queues.json").read_text())
        assert (trace["stepCount"], trace["steps"], trace["leftovers"]) == (0, [], [])

    @pytest.mark.parametrize("where", ["loop", "if", "nested"])
    def test_what_fires_inside_a_nested_workflow_alone_is_no_step(self, tmp_path, where):
        @task
        class Fails:
            class Ports:
                In = Port[str](direction="in")

            @action(consumes={"In": 1})
            def go(self, value: str) -> None:
                raise RuntimeError("on purpose")

        def pair(value: Any) -> None:
            upper, second = Upper(tag="a"), Fails()
            connect(value, upper.In)
            connect(upper.Out, second.In)

        @workflow(inputs={"In": int})
        def child() -> None:
            pair("In")

        @workflow(inputs={"In": int})
        def wf() -> None:
            if where == "loop":
                items = loop([1])
                with items:
                    pair(items.item)
            elif where == "if":
                c = if_(True)
                with c.then:
                    pair("In")
            else:
                c = child()
                connect("In", c.In)

        inputs = {} if where == "loop" else {"In": 1}
        with pytest.raises(RuntimeError, match="on purpose"):
            run(wf, inputs, out_dir=tmp_path, run_id="one", max_workers=1)
        trace = json.loads((tmp_path / "one" / "run.wf-queues.json").read_text())
        steps = [step["actorInstanceName"] for step in trace["steps"]]
        made = {"loop": ["items", "upper"], "if": ["c", "upper"], "nested": []}[where]
        assert (trace["stepCount"], steps) == (len(made), made)
        assert [left["count"] for left in trace["leftovers"]] == [1]
        lines = (tmp_path / "one" / "run.wf-journal.jsonl").read_text().splitlines()[1:]
        fired = [json.loads(line)["actor"].split("/")[-1] for line in lines]
        assert fired == (made or ["upper"])

    def test_a_task_that_consumes_nothing_does_not_stop(self, tmp_path):
        fired = 0

        @task
        class Tick:
            class Ports:
                Out = Port[str](direction="out")

            @action(consumes={}, produces={"Out": 1})
            def go(self) -> str:
                nonlocal fired
                fired += 1
                if fired > 20:
                    raise RuntimeError("still firing")
                return "tick"

        @workflow(inputs={}, outputs={"Out": str})
        def wf() -> None:
            connect(Tick().Out, "Out")

        with pytest.raises(RuntimeError, match="still firing"):
            run(wf, {}, out_dir=tmp_path)

    def test_the_graph_lists_the_boundary_ports_beside_the_nodes(self):
        @workflow(inputs={"Kernel": str}, outputs={"Out": str})
        def inner() -> None:
            node = Upper(tag="a")
            connect("Kernel", node.In)
            connect(node.Out, "Out")

        @workflow(inputs={"Kernel": str}, outputs={"Out": str})
        def top() -> None:
            flow = inner()
            connect("Kernel", flow.Kernel)
            connect(flow.Out, "Out")

        def kinds(wf: Any) -> list[tuple[str, str]]:
            graph = export_graph_json(_build_workflow_graph(wf._wfpy_workflow))["graph"]
            return sorted((node["kind"], node["label"]) for node in graph["nodes"])

        assert kinds(top) == [("wf-input", "Kernel"), ("wf-output", "Out"), ("workflow", "flow")]
        assert kinds(inner) == [("internal", "node"), ("wf-input", "Kernel"), ("wf-output", "Out")]


ADVANCED = Path(__file__).resolve().parents[1] / "examples" / "advanced"


@pytest.fixture(scope="module")
def data_shaped(tmp_path_factory):
    """`examples/advanced/03_data_shaped_workflow.py`, run once."""
    out = tmp_path_factory.mktemp("stages")
    module = _load_module(str(ADVANCED / "03_data_shaped_workflow.py"))
    outputs = run(module.counted, out_dir=out, run_id="parent")
    return outputs, out / "parent"


class TestStagesThatAPlanCounts:
    def test_one_worker_per_input_file(self, data_shaped):
        outputs, _ = data_shaped
        files = sorted(p.stem for p in (ADVANCED / "data" / "notes").glob("*.txt"))
        assert outputs["Nodes"] == [[*(f"count_{name}" for name in files), "join"]]

    def test_the_traces_of_the_parent_and_the_child(self, data_shaped):
        _, parent = data_shaped
        fired = {s["actorInstanceName"] for s in
                 json.loads((parent / "run.wf-queues.json").read_text())["steps"]}
        assert "execute" in fired

        [child] = list((parent / "work").glob("execute__Run__*/child"))
        workers = {a["instanceName"] for a in
                   json.loads((child / "run.wf-run.json").read_text())["actors"]}
        child_fired = {s["actorInstanceName"] for s in
                       json.loads((child / "run.wf-queues.json").read_text())["steps"]}
        counters = {name for name in workers if name.startswith("count_")}
        assert counters and counters <= child_fired

    def test_max_workers_bounds_the_nodes_that_fire_at_once(self, tmp_path):
        import threading
        import time

        lock = threading.Lock()
        running = [0]
        most = [0]

        @task
        class Slow:
            class Ports:
                In = Port[str](direction="in")
                Out = Port[str](direction="out")

            @action(consumes={"In": 1}, produces={"Out": 1})
            def go(self, value: str) -> str:
                with lock:
                    running[0] += 1
                    most[0] = max(most[0], running[0])
                time.sleep(0.05)
                with lock:
                    running[0] -= 1
                return value

        @workflow(inputs={"In": str}, outputs={"A": str, "B": str, "C": str}, max_workers=1)
        def wf() -> None:
            a, b, c = Slow(), Slow(), Slow()
            for node, port in ((a, "A"), (b, "B"), (c, "C")):
                connect("In", node.In)
                connect(node.Out, port)

        assert run(wf, {"In": "x"}, out_dir=tmp_path) == {"A": ["x"], "B": ["x"], "C": ["x"]}
        assert most[0] == 1


class TestTheNodesOfTheGraph:
    def test_listed_as_made_and_named_by_the_statement_that_makes_them(self, tmp_path):
        @workflow(inputs={"In": str}, outputs={"A": str, "B": str, "C": str})
        def wf() -> None:
            last = None
            painter = Upper(tag="p")
            q = painter
            head = Upper(tag="h")
            last = head
            head = Upper(tag="n")
            connect("In", q.In)
            connect(painter.Out, last.In)
            connect(last.Out, head.In)
            connect(q.Out, "A")
            connect(last.Out, "B")
            connect(head.Out, "C")
            del last  # the node is the second's still: its name is `last` no more

        nodes = export_graph_json(_build_workflow_graph(wf._wfpy_workflow))["graph"]["nodes"]
        assert [n["label"] for n in nodes if n["kind"] not in ("wf-input", "wf-output")] == [
            "painter",
            "upper_1",
            "head",
        ]
        run(wf, {"In": "x"}, out_dir=tmp_path, run_id="names")
        trace = json.loads((tmp_path / "names" / "run.wf-queues.json").read_text())
        assert {s["actorInstanceName"] for s in trace["steps"]} == {"painter", "upper_1", "head"}


# ── wfpy-agent-nodes, on the mock transport ────────────────────────────────


class TestAgents:
    def test_an_agent_fires_only_with_a_token_on_every_input(self, tmp_path):
        @agent(prompt="Repair.", transport="mock", mock_outputs={"Patched": "NOT A PATCH"})
        class Repair:
            class Ports:
                Initial = Port[str](direction="in")
                Retry = Port[str](direction="in")
                Patched = Port[str](direction="out")

        @workflow(inputs={"A": str, "B": str}, outputs={"Out": str})
        def wf() -> None:
            repair = Repair()
            connect("A", repair.Initial)
            connect("B", repair.Retry)
            connect(repair.Patched, "Out")

        assert run(wf, {"A": "a"}, out_dir=tmp_path / "one") == {"Out": None}
        assert run(wf, {"A": "a", "B": "b"}, out_dir=tmp_path / "both") == {"Out": ["NOT A PATCH"]}

    def test_editor_sends_a_revision_to_the_same_writer_input(self, tmp_path):
        example = Path(__file__).resolve().parents[1] / "examples/17_writer_critic.py"
        module = _load_module(str(example))
        brief = "Write a haiku about feedback."
        result = run(
            module.writer_critic, {"Brief": brief}, out_dir=tmp_path,
            run_id="revision", agent_debug=True,
        )
        assert result["Final"] == [module.HAIKU]

        debug = tmp_path / "revision" / "agent-debug"
        requests = sorted(debug.glob("writer__request__*.json"))
        assert len(requests) == 2
        inputs = []
        for request in requests:
            payload = json.loads(request.read_text())["payload"]
            inputs.append(json.loads(payload)["inputs"]["In"])
        assert inputs[0] == brief
        assert brief in inputs[1]
        assert module.HAIKU in inputs[1]
        assert "Make it sharper without breaking the brief." in inputs[1]
        assert leftovers(tmp_path, "revision") == []

    def test_a_mock_port_left_out_looks_like_an_answer(self, tmp_path):
        @agent(prompt="Summarize.", transport="mock")
        class Summarizer:
            class Ports:
                In = Port[str](direction="in")
                Summary = Port[str](direction="out")
                Score = Port[int](direction="out")

        @workflow(inputs={"In": str}, outputs={"Summary": str, "Score": int})
        def wf() -> None:
            summarizer = Summarizer()
            connect("In", summarizer.In)
            connect(summarizer.Summary, "Summary")
            connect(summarizer.Score, "Score")

        assert run(wf, {"In": "x"}, out_dir=tmp_path) == {"Summary": ["mock:Summary"], "Score": [0]}

    def test_an_empty_reply_is_a_token_like_any_other(self, tmp_path):
        @agent(prompt="Candidate.", transport="mock", mock_outputs={"Candidate": ""})
        class Empty:
            class Ports:
                In = Port[str](direction="in")
                Candidate = Port[str](direction="out")

        @workflow(inputs={"In": str}, outputs={"Out": str})
        def wf() -> None:
            empty = Empty()
            connect("In", empty.In)
            connect(empty.Candidate, "Out")

        assert run(wf, {"In": "x"}, out_dir=tmp_path) == {"Out": [""]}

    def test_fireable_without_input_bounds_an_agent_that_has_an_input_port(self, tmp_path):
        @agent(
            prompt="Tick.", transport="mock", fireable_without_input=2, mock_outputs={"Out": "tick"}
        )
        class Ticker:
            class Ports:
                In = Port[str](direction="in")
                Out = Port[str](direction="out")

        @workflow(inputs={"In": str}, outputs={"Out": str})
        def wf() -> None:
            ticker = Ticker()
            connect("In", ticker.In)
            connect(ticker.Out, "Out")

        assert run(wf, {}, out_dir=tmp_path / "none") == {"Out": ["tick", "tick"]}
        assert run(wf, {"In": "x"}, out_dir=tmp_path / "one") == {"Out": ["tick"] * 3}

    @pytest.fixture
    def firings(self, monkeypatch: pytest.MonkeyPatch) -> list[str]:
        """The firings of the agents of a run, which fails when one does not stop."""
        import wfpy.runner

        invoke = wfpy.runner._invoke_agent
        seen: list[str] = []

        def counted(agent_spec: Any, payload_text: str, verbose: bool, **kwargs: Any) -> Any:
            seen.append(payload_text)
            assert len(seen) <= 20, "an agent did not stop firing"
            return invoke(agent_spec, payload_text, verbose, **kwargs)

        monkeypatch.setattr(wfpy.runner, "_invoke_agent", counted)
        return seen

    @pytest.mark.parametrize(("given", "times"), [({}, 1), ({"fireable_without_input": 3}, 3)])
    def test_an_agent_with_no_input_port_fires_once_or_as_often_as_it_says(
        self, given, times, tmp_path, firings
    ):
        @agent(prompt="Propose.", transport="mock", mock_outputs={"Candidate": "k"}, **given)
        class Propose:
            class Ports:
                Candidate = Port[str](direction="out")

        @workflow(inputs={}, outputs={"Out": str})
        def wf() -> None:
            connect(Propose().Candidate, "Out")

        assert run(wf, {}, out_dir=tmp_path) == {"Out": ["k"] * times}
        assert len(firings) == times

    def test_an_agent_with_no_input_port_cannot_say_zero_and_one_with_a_port_can(self):
        message = r"^Propose: fireable_without_input=0 on an agent with no input port\."
        with pytest.raises(TypeError, match=message):

            @agent(prompt="Propose.", transport="mock", fireable_without_input=0)
            class Propose:
                class Ports:
                    Candidate = Port[str](direction="out")

        @agent(prompt="Answer.", transport="mock", fireable_without_input=0)
        class Answer:
            class Ports:
                In = Port[str](direction="in")
                Out = Port[str](direction="out")

        assert Answer._wfpy_meta.agent_spec.fireable_without_input == 0

    def test_that_firing_is_for_the_run_not_for_each_token_around_it(self, tmp_path, firings):
        @agent(prompt="Tick.", transport="mock", mock_outputs={"Out": "tick"})
        class Ticker:
            class Ports:
                Out = Port[str](direction="out")

        @task
        class Three:
            _sent: int = 0

            class Ports:
                Out = Port[int](direction="out")

            @action(consumes={}, produces={"Out": 1})
            @guard(lambda self: self._sent < 3)
            def emit(self) -> int:
                self._sent += 1
                return self._sent

        @task
        class Join:
            class Ports:
                Number = Port[int](direction="in")
                Word = Port[str](direction="in")
                Out = Port[str](direction="out")

            @action(consumes={"Number": 1, "Word": 1}, produces={"Out": 1})
            def join(self, number: int, word: str) -> str:
                return f"{number}:{word}"

        @workflow(inputs={"Number": int}, outputs={"Out": str})
        def inner() -> None:
            ticker, join = Ticker(), Join()
            connect("Number", join.Number)
            connect(ticker.Out, join.Word)
            connect(join.Out, "Out")

        @workflow(inputs={}, outputs={"Out": str})
        def outer() -> None:
            three, child = Three(), inner()
            connect(three.Out, child.Number)
            connect(child.Out, "Out")

        assert run(outer, {}, out_dir=tmp_path, max_workers=1) == {"Out": ["1:tick"]}
        assert len(firings) == 1

    def test_nor_for_each_item_of_a_loop_body(self, tmp_path, firings):
        @agent(prompt="Tick.", transport="mock", mock_outputs={"Out": "tick"})
        class Ticker:
            class Ports:
                Out = Port[str](direction="out")

        @task
        class Join:
            class Ports:
                Number = Port[int](direction="in")
                Word = Port[str](direction="in")
                Out = Port[str](direction="out")

            @action(consumes={"Number": 1, "Word": 1}, produces={"Out": 1})
            def join(self, number: int, word: str) -> str:
                return f"{number}:{word}"

        @workflow(inputs={}, outputs={"Out": str})
        def wf() -> None:
            items = loop([1, 2, 3])
            with items:
                ticker, join = Ticker(), Join()
                connect(items.item, join.Number)
                connect(ticker.Out, join.Word)
                connect(join.Out, "Out")

        assert run(wf, {}, out_dir=tmp_path, max_workers=1) == {"Out": ["1:tick"]}
        assert len(firings) == 1

    def with_skill(self, tmp_path: Path, name: str) -> Any:
        @agent(prompt="Do it.", transport="mock", skill=name, mock_outputs={"Out": "x"})
        class Skilled:
            class Ports:
                In = Port[str](direction="in")
                Out = Port[str](direction="out")

        @workflow(inputs={"In": str}, outputs={"Out": str})
        def wf() -> None:
            skilled = Skilled()
            connect("In", skilled.In)
            connect(skilled.Out, "Out")

        return wf

    def test_a_skill_that_is_not_found_fails_when_the_agent_fires(self, tmp_path, monkeypatch):
        monkeypatch.setenv("WF_SKILLS_ROOT", str(tmp_path / "skills"))
        wf = self.with_skill(tmp_path, "nowhere")  # the graph builds
        with pytest.raises(
            FileNotFoundError, match=r"Skill 'nowhere' was not found\. Searched roots: "
        ):
            run(wf, {"In": "x"}, out_dir=tmp_path / "out")

    def test_a_skill_name_is_one_folder_name(self, tmp_path):
        with pytest.raises(ValueError, match="Skill name must not include path separators"):
            run(self.with_skill(tmp_path, "parent/child"), {"In": "x"}, out_dir=tmp_path / "out")

    def test_a_reference_to_a_file_of_the_skill_is_made_absolute(self, tmp_path):
        from wfpy._agent_prompt_runtime import _rewrite_skill_body_paths

        skill = tmp_path / "demo"
        (skill / "references").mkdir(parents=True)
        (skill / "references" / "notes.md").write_text("notes", encoding="utf-8")
        body = (
            "Read [the notes](references/notes.md), `references/notes.md`, then `scripts/gone.sh`."
        )

        notes = skill.resolve() / "references" / "notes.md"
        assert _rewrite_skill_body_paths(body, skill) == (
            f"Read [the notes]({notes}), `{notes}`, then `scripts/gone.sh`."
        )


class Items:
    """Stands in for a model over a CLI transport: what each firing's prompt
    held, and a reply that names the item."""

    def __init__(self) -> None:
        self.prompts: list[str] = []

    def __call__(self, _spec: Any, payload_text: str, _verbose: bool, **kwargs: Any) -> Any:
        self.prompts.append(kwargs["effective_prompt"])
        item = json.loads(payload_text)["inputs"]["In"]
        reply = f"class of {item}"
        return reply, [
            {"role": "user", "content": payload_text},
            {"role": "assistant", "content": reply},
        ], None, {}


def items_through(agent_class: Any, out_dir: Path, items: list[str], **run_kw: Any) -> Any:
    """Each of *items* through one node of *agent_class*, one firing each."""

    @task
    class Feed:
        _sent: int = 0

        class Ports:
            Out = Port[str](direction="out")

        @action(produces={"Out": 1})
        @guard(lambda self: self._sent < len(items))
        def emit(self) -> str:
            self._sent += 1
            return items[self._sent - 1]

    @workflow(outputs={"Out": object})
    def wf() -> None:
        feed, node = Feed(), agent_class()
        connect(feed.Out, node.In)
        connect(node.Out, "Out")

    return run(wf, {}, out_dir=out_dir, run_id="r", max_workers=1, **run_kw)


def classifier(**kw: Any) -> Any:
    @agent(prompt="Classify the sentiment of the ticket.", use_skill=False, **kw)
    class Classify:
        class Ports:
            In = Port[str](direction="in")
            Out = Port[str](direction="out")

    return Classify


FAKE_ACP_AGENT = Path(__file__).resolve().parent / "fake_acp_agent.py"


def over_a_fake_connector(out_dir: Path, load: str) -> list[dict[str, Any]]:
    """Two firings of a stateful agent over the connector of
    `fake_acp_agent.py`, which offers `session/load` as *load* says; what the
    connector was sent, in order."""
    pytest.importorskip("acp")
    import shlex

    log = out_dir / "connector.jsonl"
    command = shlex.join([sys.executable, str(FAKE_ACP_AGENT), str(log), *([load] if load else [])])

    @agent(prompt="Answer.", transport="acp", use_skill=False)
    class Writer:
        class Ports:
            In = Port[str](direction="in")
            Out = Port[str](direction="out")

    result = items_through(Writer, out_dir, ["item 1", "item 2"], agent_debug=True,
                           agent_cli_acp_command=command)
    assert result == {"Out": ["reply 1", "reply 2"]}
    return [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]


class TestAnAgentKeepsItsConversation:
    def test_the_writer_is_sent_its_own_draft_again(self, tmp_path, monkeypatch):
        from wfpy import runner

        real = runner._invoke_agent
        writer_history: list[list[str]] = []

        def spy(spec: Any, payload_text: str, verbose: bool, **kwargs: Any) -> Any:
            if spec.prompt.startswith("Write what"):
                writer_history.append(
                    [m["content"] for m in kwargs.get("prior_history") or []]
                )
            return real(spec, payload_text, verbose, **kwargs)

        monkeypatch.setattr(runner, "_invoke_agent", spy)
        example = Path(__file__).resolve().parents[1] / "examples/17_writer_critic.py"
        module = _load_module(str(example))
        run(module.writer_critic, {"Brief": "Write a haiku."}, out_dir=tmp_path)

        assert len(writer_history) == 2
        assert writer_history[0] == []
        sent = [json.loads(content) for content in writer_history[1]]
        assert {"outputs": {"Out": module.HAIKU}} in sent

    def test_an_agent_is_stateful_by_default(self):
        assert classifier()._wfpy_meta.agent_spec.stateful is True
        assert classifier()._wfpy_meta.agent_spec.context_budget == 50

    def test_each_firing_is_sent_the_earlier_ones_newest_first_kept(self, tmp_path, monkeypatch):
        sent: list[list[str]] = []

        def model(_spec: Any, payload_text: str, _verbose: bool, **kwargs: Any) -> Any:
            sent.append([m["content"] for m in kwargs.get("prior_history") or []])
            item = json.loads(payload_text)["inputs"]["In"]
            return f"re {item}", [{"role": "user", "content": item},
                                  {"role": "assistant", "content": f"re {item}"}], None, {}

        monkeypatch.setattr("wfpy.runner._invoke_agent", model)
        items_through(classifier(context_budget=2), tmp_path, ["a", "b", "c"])

        assert sent == [[], ["a", "re a"], ["b", "re b"]]

    def test_over_a_cli_transport_the_conversation_is_text_in_the_prompt(
        self, tmp_path, monkeypatch
    ):
        model = Items()
        monkeypatch.setattr("wfpy._invoke_runtime._invoke_agent_claude_cli", model)
        items_through(classifier(transport="claude-cli"), tmp_path,
                      ["ticket one", "ticket two", "ticket three"])

        assert "Conversation history:" not in model.prompts[0]
        history = model.prompts[2].split("Conversation history:", 1)[1]
        assert "ticket one" in history and "class of ticket one" in history
        assert "ticket two" in history

    def test_stateful_false_sends_no_earlier_ticket(self, tmp_path, monkeypatch):
        model = Items()
        monkeypatch.setattr("wfpy._invoke_runtime._invoke_agent_codex_cli", model)
        items_through(classifier(transport="codex-cli", stateful=False), tmp_path,
                      ["ticket one", "ticket two", "ticket three"])

        assert all("Conversation history:" not in prompt for prompt in model.prompts)
        assert "ticket one" not in model.prompts[2]

    def test_an_acp_agent_resumes_its_session_where_the_connector_loads_it(self, tmp_path):
        first, second = over_a_fake_connector(tmp_path, "ok")
        assert second["session"] == first["session"]
        assert "Conversation history:" not in second["prompt"]

    @pytest.mark.parametrize("load", ["", "fail"])
    def test_else_a_new_session_is_sent_the_conversation(self, tmp_path, load):
        first, second = over_a_fake_connector(tmp_path, load)
        assert second["session"] != first["session"]
        history = second["prompt"].split("Conversation history:", 1)[1]
        assert "item 1" in history and "reply 1" in history

    def test_agent_debug_writes_what_each_firing_added(self, tmp_path):
        @agent(prompt="Summarize.", transport="mock", mock_outputs={"Out": "short"})
        class Summary:
            class Ports:
                In = Port[str](direction="in")
                Out = Port[str](direction="out")

        items_through(Summary, tmp_path, ["one", "two"], agent_debug=True)

        debug = tmp_path / "r" / "agent-debug"
        for n, item in enumerate(["one", "two"]):
            added = json.loads((debug / f"node__chat_history__{n}.json").read_text())
            assert [m["role"] for m in added] == ["user", "assistant"]
            assert json.loads(added[0]["content"])["inputs"]["In"] == item

    @pytest.mark.parametrize(("load", "resumed"), [("ok", True), ("", False)])
    def test_the_response_says_whether_the_session_was_resumed(self, tmp_path, load, resumed):
        over_a_fake_connector(tmp_path, load)
        debug = tmp_path / "r" / "agent-debug"
        first, second = (json.loads((debug / f"node__response_raw__{n}.json").read_text())
                         for n in (0, 1))
        assert "acpSessionResumed" not in first  # it had no session to resume
        assert second["acpSessionResumed"] is resumed
        assert (second["agentSession"]["id"] == first["agentSession"]["id"]) is resumed


class TestWhatReachesTheConnector:
    def test_a_file_input_is_its_path_and_the_start_of_its_text(self, tmp_path):
        from wfpy.runner import AGENT_FILE_INPUT_MAX_CHARS

        @agent(prompt="Read it.", transport="mock", mock_outputs={"Out": "read"})
        class Reader:
            class Ports:
                In = Port[File](direction="in")
                Out = Port[str](direction="out")

        @workflow(inputs={"In": File}, outputs={"Out": str})
        def wf() -> None:
            reader = Reader()
            connect("In", reader.In)
            connect(reader.Out, "Out")

        big = tmp_path / "big.txt"
        big.write_text("x" * (AGENT_FILE_INPUT_MAX_CHARS + 10), encoding="utf-8")
        run(wf, {"In": str(big)}, out_dir=tmp_path, run_id="r", agent_debug=True)

        debug = tmp_path / "r" / "agent-debug"
        request = json.loads((debug / "reader__request__0.json").read_text())
        file_input = json.loads(request["payload"])["fileInputs"]["In"]
        assert Path(file_input["path"]).read_bytes() == big.read_bytes()
        assert file_input["content"] == "x" * AGENT_FILE_INPUT_MAX_CHARS
        assert file_input["truncated"] is True

    def test_a_binary_file_input_is_its_path_and_no_text(self, tmp_path):
        @agent(prompt="Look at it.", transport="mock", mock_outputs={"Out": "seen"})
        class Viewer:
            class Ports:
                In = Port[File](direction="in")
                Out = Port[str](direction="out")

        @workflow(inputs={"In": File}, outputs={"Out": str})
        def wf() -> None:
            viewer = Viewer()
            connect("In", viewer.In)
            connect(viewer.Out, "Out")

        image = tmp_path / "plot.png"
        image.write_bytes(b"\x89PNG\r\n\x1a\n" + bytes(range(256)) * 64)
        run(wf, {"In": str(image)}, out_dir=tmp_path, run_id="r", agent_debug=True)

        debug = tmp_path / "r" / "agent-debug"
        request = json.loads((debug / "viewer__request__0.json").read_text())
        file_input = json.loads(request["payload"])["fileInputs"]["In"]
        assert "content" not in file_input
        assert file_input["binary"] is True
        assert file_input["mediaType"] == "image/png"
        assert file_input["sizeBytes"] == image.stat().st_size
        assert Path(file_input["path"]).read_bytes() == image.read_bytes()

    @pytest.mark.parametrize(
        ("mode", "told_to_use_no_tool"), [("wfpy-none", True), ("native", False)]
    )
    def test_a_binary_file_input_is_read_only_with_native_tools(
        self, tmp_path, mode, told_to_use_no_tool
    ):
        """Under the default `wfpy-none` a CLI agent is given no content and
        is told to use no tool; `native` leaves the tools to it, and asks
        nothing of it about the file."""
        stand_in = tmp_path / "claude.py"
        stand_in.write_text(
            "import json, sys\n"
            "from pathlib import Path\n"
            "Path(sys.argv[1]).write_text(sys.argv[-1], encoding='utf-8')\n"
            "print(json.dumps({'outputs': {'Out': 'seen'}}))\n",
            encoding="utf-8",
        )
        prompt_file = tmp_path / "prompt.txt"

        @agent(
            prompt="Look at it.",
            transport="claude-cli",
            use_skill=False,
            stateful=False,
            cli_tools_mode=mode,
        )
        class Viewer:
            class Ports:
                In = Port[File](direction="in")
                Out = Port[str](direction="out")

        @workflow(inputs={"In": File}, outputs={"Out": str})
        def wf() -> None:
            viewer = Viewer()
            connect("In", viewer.In)
            connect(viewer.Out, "Out")

        image = tmp_path / "plot.png"
        image.write_bytes(b"\x89PNG\r\n\x1a\n" + bytes(range(256)) * 64)
        command = shlex.join([sys.executable, str(stand_in), str(prompt_file)])
        result = run(
            wf, {"In": str(image)}, out_dir=tmp_path, run_id="r", agent_cli_claude_command=command
        )

        assert result["Out"] == ["seen"]
        prompt = prompt_file.read_text(encoding="utf-8")
        payload = prompt.split("Runtime payload (strict JSON):\n", 1)[1]
        file_input = json.JSONDecoder().raw_decode(payload)[0]["fileInputs"]["In"]
        assert "content" not in file_input
        assert Path(file_input["path"]).read_bytes() == image.read_bytes()
        assert ("Do not use external tools" in prompt) is told_to_use_no_tool
        # wfpy's own instruction, which the workflow's prompt has to override.
        assert "Use only the JSON payload" in prompt

    def test_a_binary_file_wfpy_does_not_recognise_is_read_as_text(self, tmp_path):
        @agent(prompt="Look at it.", transport="mock", mock_outputs={"Out": "seen"})
        class Reader:
            class Ports:
                In = Port[File](direction="in")
                Out = Port[str](direction="out")

        @workflow(inputs={"In": File}, outputs={"Out": str})
        def wf() -> None:
            reader = Reader()
            connect("In", reader.In)
            connect(reader.Out, "Out")

        def newc(name: bytes, data: bytes, mode: int) -> bytes:
            fields = [1, mode, 0, 0, 1, 0, len(data), 0, 0, 0, 0, len(name) + 1, 0]
            head = b"070701" + b"".join(b"%08X" % field for field in fields) + name + b"\x00"
            pad = b"\x00" * (-len(head) % 4)
            return head + pad + data + b"\x00" * (-len(data) % 4)

        # A cpio archive of one text file: ASCII headers and NUL padding.
        archive = tmp_path / "notes.cpio"
        data = newc(b"notes.txt", b"plain notes\n", 0o100644) + newc(b"TRAILER!!!", b"", 0)
        archive.write_bytes(data)
        run(wf, {"In": str(archive)}, out_dir=tmp_path, run_id="r", agent_debug=True)

        debug = tmp_path / "r" / "agent-debug"
        request = json.loads((debug / "reader__request__0.json").read_text())
        file_input = json.loads(request["payload"])["fileInputs"]["In"]
        assert "binary" not in file_input
        assert file_input["content"] == data.decode()

    def test_the_request_names_the_skill_and_the_instructions_sent(self, tmp_path, monkeypatch):
        skill = tmp_path / "skills" / "tone"
        skill.mkdir(parents=True)
        (skill / "SKILL.md").write_text(
            "---\nname: tone\ndescription: Keep a calm tone in every reply.\n---\n\n"
            "Answer calmly, in one sentence.\n",
            encoding="utf-8",
        )
        monkeypatch.setenv("WF_SKILLS_ROOT", str(tmp_path / "skills"))

        @agent(prompt="Reply.", transport="mock", skill="tone", mock_outputs={"Out": "ok"})
        class Replier:
            class Ports:
                In = Port[str](direction="in")
                Out = Port[str](direction="out")

        @workflow(inputs={"In": str}, outputs={"Out": str})
        def wf() -> None:
            replier = Replier()
            connect("In", replier.In)
            connect(replier.Out, "Out")

        run(wf, {"In": "hello"}, out_dir=tmp_path / "out", run_id="r", agent_debug=True)

        request = json.loads(
            (tmp_path / "out" / "r" / "agent-debug" / "replier__request__0.json").read_text()
        )
        spec = request["agentSpec"]
        assert Path(spec["skillDebug"]["skillFolder"]).resolve() == skill.resolve()
        assert "Answer calmly, in one sentence." in spec["effectivePromptWithRuntime"]


@pytest.mark.skipif(sys.platform == "win32", reason="the fake opencode is a shell script")
class TestAnAgentThatNamesNoConnector:
    """`opencode` on the PATH is the fake connector, and answers with the
    OPENCODE_CONFIG_CONTENT it was started with: where wfpy tells OpenCode
    the model, and `<unset>` when it tells it none."""

    @pytest.fixture()
    def config(self, tmp_path, monkeypatch):
        pytest.importorskip("acp")
        import os
        import shlex

        from wfpy import connectors

        bin_dir = tmp_path / "bin"
        bin_dir.mkdir()
        agent_line = shlex.join([sys.executable, str(FAKE_ACP_AGENT), str(tmp_path / "log.jsonl"),
                                 "--echo-env", "OPENCODE_CONFIG_CONTENT"])
        (bin_dir / "opencode").write_text(f'#!/bin/sh\nshift\nexec {agent_line} "$@"\n')
        (bin_dir / "opencode").chmod(0o755)
        monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}")
        monkeypatch.delenv("OPENCODE_CONFIG_CONTENT", raising=False)
        monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
        (tmp_path / "config" / "wfpy").mkdir(parents=True)
        # The workflow is defined here, in wfpy's own project: no workspace file.
        monkeypatch.setattr(connectors, "workspace_file", lambda root: None)
        return tmp_path / "config" / "wfpy" / "connectors.toml"

    @staticmethod
    def answer(out_dir: Path) -> Any:
        @agent(prompt="Answer.", transport="acp", use_skill=False, stateful=False)
        class Answer:
            class Ports:
                In = Port[str](direction="in")
                Out = Port[str](direction="out")

        return items_through(Answer, out_dir, ["question"])["Out"]

    def test_the_opencode_table_of_a_connectors_file_gives_its_model(self, tmp_path, config):
        config.write_text('[connectors.opencode]\nmodel = "local/from-the-file"\n')
        assert self.answer(tmp_path / "out") == ['{"model": "local/from-the-file"}']

    def test_without_it_opencode_runs_on_its_own_default(self, tmp_path, config):
        assert self.answer(tmp_path / "out") == ["<unset>"]


class TestAnHttpAgentSaysAnEmptyOrCutReply:
    """A server that answers as a thinking model whose reasoning used every
    token does: no text, the finish reason `length`."""

    @staticmethod
    def server(content: str, finish: str) -> Any:
        import threading
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args: Any) -> None:
                pass

            def do_POST(self) -> None:  # noqa: N802 - http.server's name
                self.rfile.read(int(self.headers["Content-Length"]))
                data = json.dumps({
                    "choices": [{"message": {"role": "assistant", "content": content,
                                             "reasoning_content": "Hmm."},
                                 "finish_reason": finish}],
                    "usage": {"completion_tokens": 4096},
                }).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        return server

    @pytest.mark.parametrize(("content", "finish"), [("", "length"), ("half a", "length"),
                                                     ("", "stop")])
    def test_the_firing_prints_a_warning_and_gives_what_it_gave(
        self, tmp_path, monkeypatch, capsys, content, finish
    ):
        pytest.importorskip("httpx")
        monkeypatch.setenv("HOME", str(tmp_path / "home"))
        monkeypatch.setenv("OPENAI_API_KEY", "sk-stand-in-not-a-key")
        server = self.server(content, finish)
        try:
            @agent(prompt="Answer.", transport="http", provider="openai", model="m",
                   endpoint=f"http://127.0.0.1:{server.server_address[1]}/v1/chat/completions",
                   use_skill=False)
            class Answer:
                class Ports:
                    In = Port[str](direction="in")
                    Out = Port[str](direction="out")

            assert items_through(Answer, tmp_path / "out", ["question"])["Out"] == [content]
        finally:
            server.shutdown()
            server.server_close()
        (line,) = [x for x in capsys.readouterr().out.splitlines() if "warning:" in x]
        assert line.startswith("[wfpy][agent] ") and " (Answer) warning: the reply " in line
        assert ("cut at the token limit" in line) is (finish == "length")
        # Whose limit it was: the server's, as wfpy's request sets none.
        assert ("the limit is the server's" in line) is (finish == "length")


class Verdict:
    """What a judge says, as a class of the person's own."""


class TestAReplyIsOfTheTypesOfThePorts:
    """The section of the same name of wfpy-agent-nodes."""

    @staticmethod
    def through(port_type: Any, out_dir: Path, **how: Any) -> Any:
        @agent(prompt="Count.", use_skill=False, **(how or {"transport": "http", "model": "m"}))
        class Count:
            class Ports:
                In = Port[str](direction="in")
                Out = Port[port_type](direction="out")

        return items_through(Count, out_dir, ["question"])["Out"]

    @staticmethod
    def answers(monkeypatch, *texts: str) -> list[str]:
        """A model that answers with *texts* in turn, and what it is asked."""
        asked: list[str] = []

        def model(_spec: Any, payload: str, _verbose: bool, **_options: Any) -> Any:
            asked.append(payload)
            return texts[min(len(asked), len(texts)) - 1], [], None, {}

        monkeypatch.setattr("wfpy.runner._invoke_agent", model)
        return asked

    def test_a_plain_reply_is_read_by_the_type(self, tmp_path, monkeypatch):
        asked = self.answers(monkeypatch, "42")
        assert self.through(int, tmp_path) == [42]
        assert len(asked) == 1

    def test_the_model_is_told_and_asked_again_twice_then_the_firing_fails(
        self, tmp_path, monkeypatch
    ):
        asked = self.answers(monkeypatch, "about 42", "42")
        assert self.through(int, tmp_path / "mended") == [42]
        assert '"Out" takes int, and your reply gave it the text "about 42"' in asked[1]

        asked = self.answers(monkeypatch, "about 42")
        with pytest.raises(NodeRuleBroken, match="Out takes int, and the agent gave it the text"):
            self.through(int, tmp_path / "never")
        assert len(asked) == 3

    def test_a_port_of_a_persons_own_class_is_refused_before_the_run(self, tmp_path, monkeypatch):
        asked = self.answers(monkeypatch, "guilty")
        with pytest.raises(NodeRuleBroken, match="no agent's reply can be.*Declare dict"):
            self.through(Verdict, tmp_path)
        assert not asked

    def test_a_mocks_value_is_of_its_ports_type(self, tmp_path):
        with pytest.raises(NodeRuleBroken, match="takes int, and mock_outputs gives it the text"):
            self.through(int, tmp_path, transport="mock", mock_outputs={"Out": "many"})


class TestEveryOutputPortIsFilledAtEachFiring:
    """The paragraphs of the same words of wfpy-agent-nodes."""

    @staticmethod
    def through(out_dir: Path, **ports: Any) -> Any:
        @agent(prompt="Count.", use_skill=False, transport="http", model="m")
        class Count:
            Ports = type(
                "Ports",
                (),
                {
                    "In": Port[str](direction="in"),
                    **{name: Port[of](direction="out") for name, of in ports.items()},
                },
            )

        return items_through(Count, out_dir, ["question"])["Out"]

    answers = staticmethod(TestAReplyIsOfTheTypesOfThePorts.answers)

    def test_a_reply_that_leaves_out_a_port_nothing_reads_is_sent_back_then_fails(
        self, tmp_path, monkeypatch
    ):
        asked = self.answers(
            monkeypatch, '{"outputs": {"Out": 1}}', '{"outputs": {"Out": 1, "Why": "x"}}'
        )
        assert self.through(tmp_path / "mended", Out=int, Why=str) == [1]
        assert len(asked) == 2
        asked = self.answers(monkeypatch, '{"outputs": {"Out": 1}}')
        with pytest.raises(NodeRuleBroken, match="^node.Why has no value in the agent's reply"):
            self.through(tmp_path / "never", Out=int, Why=str)
        assert len(asked) == 3

    def test_a_null_is_sent_back_unless_the_port_takes_none(self, tmp_path, monkeypatch):
        asked = self.answers(monkeypatch, '{"outputs": {"Out": null}}')
        with pytest.raises(NodeRuleBroken, match="^node.Out takes int, and the agent gave it null"):
            self.through(tmp_path / "int", Out=int)
        assert len(asked) == 3
        for of in (int | None, Any, object):
            asked = self.answers(monkeypatch, '{"outputs": {"Out": null}}')
            assert self.through(tmp_path / str(len(asked)) / repr(of), Out=of) == [None]

    def test_an_empty_text_on_a_file_port_is_an_empty_file(self, tmp_path, monkeypatch):
        self.answers(monkeypatch, '{"outputs": {"Out": "", "Why": "x"}}')
        (made,) = self.through(tmp_path, Out=File, Why=str)
        assert Path(str(made)).read_bytes() == b""

    @pytest.mark.parametrize(
        ("member", "said"),
        [
            ('    @action(consumes={"In": 1}, produces={"Out": 1})\n    def go(self, x):\n'
             "        return x\n", "Count.go is an @action, and an agent runs no action"),
            ("    @guard(lambda self: True)\n    def ready(self):\n        pass\n",
             "Count.ready has a @guard, and an agent asks no guard"),
            ("    def action(self, x):\n        return x\n",
             "Count.action is an action by its name, and an agent runs no action"),
            ('    class Schedule:\n        initial = "go"\n        transitions = []\n',
             "Count.Schedule orders actions, and an agent has none"),
            ("    class Priority:\n        order = []\n",
             "Count.Priority orders actions, and an agent has none"),
        ],
    )  # fmt: skip
    def test_an_agent_runs_no_action(self, tmp_path, member, said):
        path = tmp_path / "count.py"
        path.write_text(
            "from wfpy import Port, action, agent, guard\n\n\n"
            '@agent(prompt="Count.", transport="mock")\n'
            "class Count:\n"
            "    class Ports:\n"
            '        In = Port[str](direction="in")\n'
            '        Out = Port[str](direction="out")\n\n' + member,
            encoding="utf-8",
        )
        with pytest.raises(NodeRuleBroken) as refused:
            _load_module(str(path))
        assert str(refused.value).startswith(f"{said}. See line ")
        assert "a @task" in str(refused.value), "the work goes in a task"


# ── wfpy-workflow-builder ──────────────────────────────────────────────────


class TestTheProjectLayout:
    @pytest.fixture()
    def project(self, tmp_path, monkeypatch):
        """`src/workflows/flow.py` importing `src/tasks/step.py`, as the layout
        has it. The folder names are this test's own: what a load puts in
        `sys.modules` stays there for the tests that follow."""
        src = tmp_path / "src"
        (src / "skl_tasks").mkdir(parents=True)
        (src / "skl_workflows").mkdir()
        (src / "skl_tasks" / "step.py").write_text("VALUE = 'step'\n", encoding="utf-8")
        (src / "skl_workflows" / "flow.py").write_text(
            "from skl_tasks.step import VALUE\n", encoding="utf-8"
        )
        (src / "top.py").write_text("from skl_tasks.step import VALUE\n", encoding="utf-8")
        monkeypatch.setattr(sys, "path", list(sys.path))
        yield src
        for name in [n for n in sys.modules if n.split(".")[0] in {"skl_tasks", "skl_workflows"}]:
            sys.modules.pop(name, None)
        sys.modules.pop("__wfpy_user_module__", None)

    def test_a_top_level_file_loads_with_no_package(self, project):
        assert _load_module(str(project / "top.py")).VALUE == "step"

    def test_a_file_below_src_loads_only_from_a_package(self, project):
        with pytest.raises(ModuleNotFoundError, match="No module named 'skl_tasks'"):
            _load_module(str(project / "skl_workflows" / "flow.py"))

        (project / "skl_workflows" / "__init__.py").write_text("", encoding="utf-8")
        assert _load_module(str(project / "skl_workflows" / "flow.py")).VALUE == "step"

    def test_a_file_the_command_loads_is_not_main(self, project):
        """So `main()` and the `__main__` block of a workflow file do not run
        under `wfpy run`, which is how the IDE starts one."""
        (project / "flow.py").write_text(
            "RAN_MAIN = False\nif __name__ == '__main__':\n    RAN_MAIN = True\n", encoding="utf-8"
        )
        module = _load_module(str(project / "flow.py"))
        assert module.__name__ == "__wfpy_user_module__"
        assert module.RAN_MAIN is False


class TestTheRunRecord:
    def test_it_says_where_the_run_started_and_under_which_root(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)

        @workflow(inputs={"In": str}, outputs={"Out": str})
        def wf() -> None:
            upper = Upper(tag="t")
            connect("In", upper.In)
            connect(upper.Out, "Out")

        run(wf, {"In": "x"}, out_dir=tmp_path / "runs", run_id="r")

        record = json.loads((tmp_path / "runs" / "r" / "run.wf-run.json").read_text())
        assert Path(record["cwd"]) == tmp_path
        assert Path(record["baseOutDir"]).resolve() == (tmp_path / "runs").resolve()


# ── wfpy-generation-models, on the stand-in hub ────────────────────────────


@pytest.fixture(scope="module")
def stub_python(tmp_path_factory):
    """An interpreter with the stand-in libraries, for a model host."""
    from test_generation_diffusers import _venv

    return _venv(tmp_path_factory.mktemp("stub-venv") / "venv", stubs=True)


class TestGenerationModels:
    """Each sentence of `wfpy-generation-models` that says what wfpy does,
    on the stand-in hub and the stand-in libraries' host
    (`engines/diffusers/tests/model_host_stubs`), as `test_hub_models.py` beside
    them runs them."""

    @pytest.fixture(autouse=True)
    def _a_machine_of_its_own(self, tmp_path, monkeypatch):
        """The user's connectors file of this test, and no host left after
        it."""
        from wfpy._model_host_client import REGISTRY

        monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
        monkeypatch.delenv("WFPY_MODEL_PYTHON", raising=False)
        started: list[Any] = []
        REGISTRY.on_start.append(started.append)
        try:
            yield
        finally:
            REGISTRY.on_start.remove(started.append)
        left = [host for host in started if host.running()]
        for host in left:
            host.kill()
        assert not left, "a model host outlived its test"

    def test_search_and_inspect_say_what_to_install_where_the_engine_is_not(
        self, tmp_path, monkeypatch, capsys
    ):
        """They end with `Error: the engine 'diffusers' is not installed.`, and
        the lines after it say what to install, in order."""
        from test_hub_models import _hub
        from wfpy import _engines

        monkeypatch.setattr(_engines, "installed_paths", lambda: [])
        monkeypatch.setattr(_engines, "_has_pytorch", lambda: False)
        monkeypatch.setattr(_engines, "LIBRARIES_FROM", (3, 10))
        _engines.driver.cache_clear()
        for asked in (["search", "vega"], ["inspect", "org/vega"]):
            status, out, err = _hub(
                monkeypatch, capsys, *asked, "--workspace", str(tmp_path), "--json"
            )
            assert (status, out) == (1, "")
            error, first, then, command = err.splitlines()
            assert error == "Error: the engine 'diffusers' is not installed."
            assert "First, PyTorch" in first and "Then, to install the engine:" in then
            assert command.strip().startswith(sys.executable) and "-m pip install" in command

    def test_search_drops_code_of_its_own_and_lists_text_to_image_models_for_a_form(
        self, tmp_path, stub_python, monkeypatch, capsys
    ):
        """`refused`: wfpy will not load it. For `image-to-image` the search lists
        text-to-image models, and `class` is the pipeline the form makes."""
        from test_hub_models import _hub, _image, _workspace

        _image(tmp_path, "org/vega", 900)
        _image(tmp_path, "org/vega-own", 90, code="pipeline.py", cls=["pipeline", "MyPipeline"])
        workspace = _workspace(tmp_path, stub_python)
        status, found, _ = _hub(
            monkeypatch, capsys, "search", "vega", "--task", "image-to-image",
            "--workspace", workspace, "--json",
        )  # fmt: skip
        assert status == 0
        rows = {row["model"]: row for row in found["models"]}
        assert rows["org/vega"]["listedAs"] == "text-to-image"
        assert rows["org/vega"]["class"] == "StableDiffusionXLImg2ImgPipeline"
        assert rows["org/vega-own"]["verdict"] == "refused"

    def test_inspect_fetches_no_weight_pins_the_commit_and_takes_fp16(
        self, tmp_path, stub_python, monkeypatch, capsys
    ):
        """It fetches no weight; `revision` pins the commit `inspect` read;
        `--variant fp16` is chosen where the repository has one; a variant it
        has not is an `Error:` line."""
        from test_generation_diffusers import COMMIT
        from test_hub_models import _hub, _image, _nothing_in_the_cache, _video, _workspace

        _image(tmp_path, "org/vega", 9)
        _video(tmp_path, "org/clip", 9)
        workspace = _workspace(tmp_path, stub_python)
        status, found, _ = _hub(
            monkeypatch, capsys, "inspect", "org/vega", "--workspace", workspace, "--json"
        )
        assert status == 0 and found["revision"] == COMMIT
        assert f'revision = "{COMMIT}"\nvariant = "fp16"\n' in found["table"]["lines"]
        # The weights, the memory and the fetch said are the variant's.
        assert found["variant"] == "fp16"
        unet = found["weights"]["components"]["unet"]["files"]
        assert unet == ["diffusion_pytorch_model.fp16.safetensors"]
        _nothing_in_the_cache(tmp_path)
        status, out, err = _hub(
            monkeypatch, capsys, "inspect", "org/clip", "--variant", "fp16", "--workspace",
            workspace,
        )  # fmt: skip
        assert (status, out) == (1, "") and err.startswith("Error: ")

    def test_the_memory_says_whether_it_is_from_the_headers_or_rough(
        self, tmp_path, stub_python, monkeypatch, capsys
    ):
        """`memory.from` is `headers` when counted from the weights' tensors, or
        `sizes`: then `memory.rough` is true and `memory.roughWhy` says why.
        `memory.reason` says what the weights take, against the host's room."""
        from test_generation_diffusers import _project
        from test_hub_models import _hub, _image, _workspace

        _image(tmp_path, "org/vega", 9)
        for env, said in (({}, "headers"), ({"WFPY_STUB_HEADERS": "down"}, "sizes")):
            workspace = _workspace(tmp_path, stub_python, **env)
            _, found, _ = _hub(
                monkeypatch, capsys, "inspect", "org/vega", "--workspace", workspace, "--json"
            )
            memory = found["memory"]
            assert memory["from"] == said and memory["rough"] is (said == "sizes")
            assert bool(memory.get("roughWhy")) is (said == "sizes")
        # `memory.reason`, which the chat gives for each model, says what the
        # weights take; its verdict counts the host's headroom_mb and memory_mb.
        workspace = _workspace(tmp_path, stub_python)
        _, found, _ = _hub(
            monkeypatch, capsys, "inspect", "org/vega", "--workspace", workspace, "--json"
        )
        memory = found["memory"]
        assert memory["verdict"] == "fits"
        assert memory["reason"].startswith("the weights take about "), memory["reason"]
        room_mb = (memory["memoryBytes"] - memory["needBytes"]) // 2**20
        for host in (f"headroom_mb = {room_mb + 1}", "memory_mb = 1"):
            workspace = str(Path(_project(tmp_path, stub_python, "", host=host)).parent)
            _, found, _ = _hub(
                monkeypatch, capsys, "inspect", "org/vega", "--workspace", workspace, "--json"
            )
            assert found["memory"]["verdict"] != "fits", (host, found["memory"])

    def test_download_true_in_a_projects_file_is_refused(self, tmp_path, stub_python):
        """Never add `download = true`. In a project's file it is refused."""
        from test_generation_diffusers import _project
        from wfpy import connectors

        source = _project(
            tmp_path, stub_python, '[models.vega]\nmodel = "org/vega"\ndownload = true\n'
        )
        with pytest.raises(connectors.SettingRefused, match="download"):
            connectors.load_models(Path(source).parent)

    def test_a_hub_id_as_model_is_unpinned(self, tmp_path, stub_python, monkeypatch, capsys):
        """A hub id in `model=` is loaded from `main` at each run, unpinned."""
        from test_generation_diffusers import _cli
        from test_hub_models import _image, _workspace

        _image(tmp_path, "org/vega", 9)
        workspace = Path(_workspace(tmp_path, stub_python))
        flow = workspace / "paint.py"
        flow.write_text(
            "from wfpy import File, Port, agent, connect, workflow\n\n\n"
            '@agent(transport="local", model="org/vega")\n'
            "class Paint:\n    class Ports:\n"
            '        Prompt = Port[str](direction="in")\n'
            '        Picture = Port[File](direction="out", ext=".png")\n\n\n'
            '@workflow(inputs={"Prompt": str}, outputs={"Picture": File})\n'
            "def paint() -> None:\n    p = Paint()\n"
            '    connect("Prompt", p.Prompt)\n    connect(p.Picture, "Picture")\n'
        )
        assert _cli(monkeypatch, "models", "needed", str(flow), "--json") == 1
        (row,) = json.loads(capsys.readouterr().out)["needed"]
        assert (row["model"], row["revision"]) == ("org/vega", None)

    def test_an_option_the_call_does_not_take_is_refused_at_each_firing(
        self, tmp_path, stub_python, monkeypatch, capsys
    ):
        """A key in `options.notTaken` fails every firing with `bad-options`,
        after the model has loaded."""
        from test_generation_diffusers import _flow, _illustrator, _project, _run
        from test_hub_models import _hub, _image, _workspace
        from wfpy._model_host_client import ModelHostError

        _image(tmp_path, "org/plain", 9, cls="StubPipelineWithoutNegative")
        workspace = _workspace(tmp_path, stub_python)
        _, found, _ = _hub(
            monkeypatch, capsys, "inspect", "org/plain", "--workspace", workspace, "--json"
        )
        assert "negative_prompt" in found["options"]["notTaken"]
        source = _project(tmp_path, stub_python, '[models.plain]\nmodel = "org/plain"\n')
        maker = _illustrator("plain", options={"negative_prompt": "blurry"})
        with pytest.raises(ModelHostError) as err:
            _run(_flow(maker), tmp_path, source, allow_model_download=True)
        assert err.value.code == "bad-options"
        assert "StubPipelineWithoutNegative takes no negative_prompt" in str(err.value)

    def test_models_needed_exits_1_and_prints_the_pull(
        self, tmp_path, stub_python, monkeypatch, capsys
    ):
        """`models needed` says `not in the cache` with its size and prints the
        command that fetches it; it exits 1."""
        from test_generation_diffusers import _cli
        from test_hub_models import PAINT_FLOW, _image, _workspace

        _image(tmp_path, "org/vega", 9)
        workspace = Path(_workspace(tmp_path, stub_python))
        tables = workspace / ".wfpy" / "connectors.toml"
        tables.write_text(tables.read_text() + '[models.vega]\nmodel = "org/vega"\n')
        (workspace / "paint.py").write_text(PAINT_FLOW)
        status = _cli(monkeypatch, "models", "needed", str(workspace / "paint.py"), "--sizes")
        out = capsys.readouterr().out
        assert status == 1
        assert "not in the cache" in out and "fetch it: wfpy models pull vega" in out

    def test_a_download_has_no_limit_on_its_length_and_a_stalled_pull_goes_on(
        self, tmp_path, stub_python, monkeypatch, capsys
    ):
        """A download has no limit on its length: it is stopped only when
        nothing of it arrives for the host's `download_stall_s`, and a pull
        that stops keeps what it fetched, and the same command goes on."""
        from test_generation_diffusers import _cli, _project, _publish

        _publish(tmp_path, "org/vega")
        tables = '[models.vega]\nmodel = "org/vega"\nvariant = "fp16"\n'
        # Longer than load_timeout_s and download_stall_s together: it ends whole.
        source = _project(
            tmp_path,
            stub_python,
            tables,
            host="load_timeout_s = 1\ndownload_stall_s = 2",
            WFPY_STUB_DOWNLOAD_S=0.8,
        )
        monkeypatch.chdir(Path(source).parent)
        started = time.monotonic()
        assert _cli(monkeypatch, "models", "pull", "vega") == 0, capsys.readouterr().err
        assert time.monotonic() - started > 1 + 2
        capsys.readouterr()
        # Another model, whose hub sends nothing after its first piece:
        # stopped at download_stall_s, what it fetched kept.
        _publish(tmp_path, "org/vega2")
        gate = tmp_path / "gate"
        gate.mkdir()
        tables = '[models.vega2]\nmodel = "org/vega2"\nvariant = "fp16"\n'
        source = _project(
            tmp_path,
            stub_python,
            tables,
            host="download_stall_s = 2",
            WFPY_STUB_GATE=str(gate),
            WFPY_STUB_GATED="download-piece",
        )
        assert _cli(monkeypatch, "models", "pull", "vega2") == 1
        assert "received nothing for download_stall_s = 2 s" in capsys.readouterr().err
        assert _cli(monkeypatch, "models", "list", "--check", "--json") == 1
        (row,) = json.loads(capsys.readouterr().out)["models"]
        assert row["unfinished"]["bytesKept"] > 0, row
        (gate / "download-piece.open").touch()
        assert _cli(monkeypatch, "models", "pull", "vega2") == 0
        assert "kept from the last download" in capsys.readouterr().out
        assert _cli(monkeypatch, "models", "list", "--check", "--json") == 0

    def test_no_token_is_sent_unless_token_env_names_it(
        self, tmp_path, stub_python, monkeypatch, capsys
    ):
        """wfpy sends no token unless a variable is named this way: the hub's
        own login and `HF_TOKEN` alone are not read."""
        from test_generation_diffusers import _log
        from test_hub_models import _hub, _image, _workspace

        _image(tmp_path, "org/vega", 9, gated=True)
        workspace = _workspace(
            tmp_path, stub_python, persons=monkeypatch,
            HF_TOKEN="hf_stand_in", WFPY_STUB_TOKEN="hf_stand_in",
        )  # fmt: skip
        _, found, _ = _hub(
            monkeypatch, capsys, "inspect", "org/vega", "--workspace", workspace, "--json"
        )
        assert found["access"] == "refused" and len(found["accessSteps"]) == 4
        _, found, _ = _hub(
            monkeypatch, capsys, "inspect", "org/vega", "--token-env", "HF_TOKEN",
            "--workspace", workspace, "--json",
        )  # fmt: skip
        assert found["access"] == "granted"
        tokens = [e["token"] for e in _log(tmp_path) if e["event"] == "hub.file"]
        assert False in tokens and "hf_stand_in" in tokens

    def test_inpainting_needs_each_image_input_named_by_its_role(self):
        """Inpainting: two image inputs, each named with its role in
        `options["roles"]`."""
        with pytest.raises(TypeError, match="role"):

            @agent(prompt="a red door", transport="local", model="m")
            class Repaint:
                class Ports:
                    Picture = Port[File](direction="in", ext=".png")
                    Mask = Port[File](direction="in", ext=".png")
                    Image = Port[File](direction="out", ext=".png")

        @agent(
            prompt="a red door",
            transport="local",
            model="m",
            options={"roles": {"Picture": "reference", "Mask": "mask"}},
        )
        class Repainted:
            class Ports:
                Picture = Port[File](direction="in", ext=".png")
                Mask = Port[File](direction="in", ext=".png")
                Image = Port[File](direction="out", ext=".png")

    def test_inspect_says_the_device_the_licence_the_option_forms_and_each_size_written(
        self, tmp_path, stub_python, monkeypatch, capsys
    ):
        """`machine.device`; `licenseName` and `licenseLink` where the card's
        metadata names the licence; `options.forms`, each taken option's type,
        bounds and `written`; every byte count with its written form, the key
        with `Said` added."""
        from test_hub_models import _hub, _image, _listed, _workspace
        from wfpy._generation_runtime import _size

        _image(tmp_path, "org/vega", 9)
        _listed(
            tmp_path, "org/vega", downloads=9, pipeline_tag="text-to-image",
            cardData={"license": "other", "license_name": "vega-community",
                      "license_link": "https://example.org/vega-licence"},
        )  # fmt: skip
        workspace = _workspace(tmp_path, stub_python)
        status, found, _ = _hub(
            monkeypatch, capsys, "inspect", "org/vega", "--workspace", workspace, "--json"
        )
        assert status == 0 and found["machine"]["device"] == "cuda:0"
        assert (found["license"], found["licenseName"]) == ("other", "vega-community")
        assert found["licenseLink"] == "https://example.org/vega-licence"
        forms = found["options"]["forms"]
        assert set(forms) == set(found["options"]["taken"]) | set(found["options"]["own"])
        assert forms["steps"]["type"] == "int" and forms["steps"]["min"] == 1
        assert all(form["written"] for form in forms.values())
        assert found["fetch"]["bytesSaid"] == _size(found["fetch"]["bytes"])
        assert found["memory"]["weightsBytesSaid"] == _size(found["memory"]["weightsBytes"])

    def test_the_seed_is_derived_from_the_option_the_place_and_the_firing(self):
        """wfpy derives each firing's seed from `seed` (0 when it is left out),
        the agent's place in the graph and the firing's number: the same
        seeds at every run, each firing its own; another value gives others;
        a validator that fails fires again with a new seed."""
        from wfpy._generation_runtime import firing_seed

        first = firing_seed(0, "illustrate", 0, 0, "Image")
        assert first == firing_seed(0, "illustrate", 0, 0, "Image")
        assert first != firing_seed(0, "illustrate", 1, 0, "Image")
        assert first != firing_seed(1, "illustrate", 0, 0, "Image")
        assert first != firing_seed(0, "illustrate", 0, 1, "Image")
        assert first != firing_seed(0, "other/illustrate", 0, 0, "Image")
        source = Path(wfpy.__file__).with_name("_generation_runtime.py").read_text()
        assert 'base = int(options.get("seed", 0))' in source

    def test_a_generation_agents_timeout_and_its_refused_fields(self):
        """`timeout_ms` bounds one generation, 600,000 ms for an image and
        3,600,000 ms for a video when it is left out; `mock_outputs`,
        `connector` and `skill` refuse the class; `fireable_without_input`
        works as on any agent."""

        def made(ext: str = ".png", **kwargs: Any) -> Any:
            @agent(prompt="a lighthouse", transport="local", model="m", **kwargs)
            class Paint:
                class Ports:
                    Image = Port[File](direction="out", ext=ext)

            return Paint

        assert made()._wfpy_meta.agent_spec.timeout_ms == 600_000
        assert made(".mp4")._wfpy_meta.agent_spec.timeout_ms == 3_600_000
        assert made(timeout_ms=1_800_000)._wfpy_meta.agent_spec.timeout_ms == 1_800_000
        assert made(fireable_without_input=2)._wfpy_meta.agent_spec.fireable_without_input == 2
        for refused in ({"mock_outputs": {"Image": "x"}}, {"connector": "claude"},
                        {"skill": "s"}):  # fmt: skip
            with pytest.raises(TypeError):
                made(**refused)

    def test_the_skills_agent_and_workflow_plan_and_name_their_model(
        self, tmp_path, stub_python, monkeypatch, capsys
    ):
        """The agent and the workflow of the skill, as written there, in the
        layout it gives: the workflow plans and `models needed` names the
        table."""
        from test_generation_diffusers import _cli
        from test_hub_models import _image, _workspace

        text = (Path(wfpy.__file__).parent / "skills" / "wfpy-generation-models" / "SKILL.md")
        blocks = re.findall(r"```python\n(.*?)```", text.read_text(), re.S)
        agent_code = next(b for b in blocks if "class Illustrate" in b)
        flow_code = next(b for b in blocks if "@workflow" in b)
        _image(tmp_path, "org/vega", 9)
        workspace = Path(_workspace(tmp_path, stub_python))
        tables = workspace / ".wfpy" / "connectors.toml"
        tables.write_text(tables.read_text() + '[models.segmind-vega]\nmodel = "org/vega"\n')
        (workspace / "src" / "agents").mkdir(parents=True)
        (workspace / "src" / "agents" / "illustrate.py").write_text(agent_code)
        (workspace / "src" / "illustrate.py").write_text(flow_code)
        flow = str(workspace / "src" / "illustrate.py")
        assert _cli(monkeypatch, "plan", flow, "--format", "graph") == 0
        graph = json.loads(capsys.readouterr().out)

        def agents_of(value):
            if isinstance(value, dict):
                if isinstance(value.get("agent"), dict) and "model" in value["agent"]:
                    yield value["agent"]
                for item in value.values():
                    yield from agents_of(item)
            elif isinstance(value, list):
                for item in value:
                    yield from agents_of(item)

        assert [a["model"] for a in agents_of(graph)] == ["segmind-vega"]
        assert _cli(monkeypatch, "models", "needed", flow, "--json") == 1
        (row,) = json.loads(capsys.readouterr().out)["needed"]
        assert (row["name"], row["model"]) == ("segmind-vega", "org/vega")

    def test_search_rows_most_downloaded_first_unknown_without_a_class_and_gated(
        self, tmp_path, stub_python, monkeypatch, capsys
    ):
        """`unknown`: the listing names no class. Rows come most downloaded
        first. `gated` true means the hub asks an account to accept the
        model's conditions."""
        from test_generation_diffusers import _publish
        from test_hub_models import _hub, _image, _listed, _workspace

        _image(tmp_path, "org/vega-a", 50)
        _image(tmp_path, "org/vega-b", 900)
        _publish(tmp_path, "org/vega-gated", gated=True)
        _listed(tmp_path, "org/vega-gated", downloads=10, pipeline_tag="text-to-image",
                tags=["diffusers"])  # fmt: skip
        _image(tmp_path, "org/vega-plain", 5)
        _listed(tmp_path, "org/vega-plain", downloads=5, pipeline_tag="text-to-image",
                tags=["diffusers"], config=None)  # fmt: skip
        workspace = _workspace(tmp_path, stub_python)
        _, found, _ = _hub(
            monkeypatch, capsys, "search", "vega", "--workspace", workspace, "--json"
        )
        rows = found["models"]
        assert [r["model"] for r in rows] == [
            "org/vega-b", "org/vega-a", "org/vega-gated", "org/vega-plain",
        ]  # fmt: skip
        by = {r["model"]: r for r in rows}
        assert by["org/vega-plain"]["verdict"] == "unknown"
        assert by["org/vega-gated"]["gated"] is True and by["org/vega-a"]["gated"] is False

    def test_inspect_says_refusals_in_the_loads_words_and_unknown_for_what_it_could_not_read(
        self, tmp_path, stub_python, monkeypatch, capsys
    ):
        """`refused` in the words a load would say, with no `table`; `unknown`
        for a gated model's files without access; `fetch.bytes` null where
        the hub could not say; `existing`; the card `"by": "publisher"`."""
        from test_generation_diffusers import COMMIT, _publish
        from test_hub_models import _hub, _image, _workspace

        _image(tmp_path, "org/vega", 9)
        (tmp_path / "hub" / "org--odd" / "files").mkdir(parents=True)
        (tmp_path / "hub" / "org--odd" / "files" / "README.md").write_text("odd\n")
        (tmp_path / "hub" / "org--odd" / "commit").write_text(COMMIT)
        _publish(tmp_path, "org/shut", gated=True)
        workspace = _workspace(
            tmp_path, stub_python,
            WFPY_STUB_NO_SIZE="unet/diffusion_pytorch_model.fp16.safetensors",
        )  # fmt: skip
        _, odd, _ = _hub(
            monkeypatch, capsys, "inspect", "org/odd", "--workspace", workspace, "--json"
        )
        folder = tmp_path / "empty"
        folder.mkdir()
        with pytest.raises(driver.Refused) as load:
            driver._model_index(str(folder), "org/odd", "the repository")
        assert (odd["verdict"], odd["table"]) == ("refused", None)
        assert odd["reason"].split(": ")[:2] == load.value.message.split(": ")[:2]
        _, shut, _ = _hub(
            monkeypatch, capsys, "inspect", "org/shut", "--workspace", workspace, "--json"
        )
        assert (shut["verdict"], shut["access"]) == ("unknown", "refused")
        tables = Path(workspace) / ".wfpy" / "connectors.toml"
        tables.write_text(tables.read_text() + '[models.mine]\nmodel = "org/vega"\n')
        _, vega, _ = _hub(
            monkeypatch, capsys, "inspect", "org/vega", "--workspace", workspace, "--json"
        )
        assert vega["fetch"]["bytes"] is None and vega["existing"] == ["mine"]
        assert vega["card"]["by"] == "publisher"

    def test_inspect_adds_offload_and_token_env_and_nothing_else(self):
        """`inspect` adds `offload = "model"` where the weights fit only in the
        machine's memory, and `token_env` for a gated model inspected with
        a token."""
        from test_hub_models import GIB, _reply, _spec
        from wfpy import _hub_models

        memory = _hub_models._memory(_reply("cuda:0", 12 * GIB, 20 * GIB), _spec())
        assert memory["verdict"] == "fits-with-offload"
        lines = _hub_models._table("m", "org/m", "a" * 40, "fp16", True, "HF_TOKEN")
        assert lines == (
            '[models.m]\nmodel = "org/m"\nrevision = "' + "a" * 40 + '"\nvariant = "fp16"\n'
            'offload = "model"\ntoken_env = "HF_TOKEN"\n'
        )

    def test_a_token_table_is_given_for_a_variable_no_projects_file_may_name(
        self, tmp_path, stub_python, monkeypatch, capsys
    ):
        """`tokenTable` is the person's to add: `inspect` gives it where
        `--token-env` named a variable other than `HF_TOKEN`, which no
        project's file may name; its `file` is their own settings."""
        from test_generation_diffusers import _cli
        from test_hub_models import _hub, _image, _workspace

        _image(tmp_path, "org/vega", 9, gated=True)
        tokens = {"WFPY_STUB_TOKEN": "t", "MY_TOKEN": "t", "HF_TOKEN": "t"}
        workspace = _workspace(tmp_path, stub_python, persons=monkeypatch, **tokens)
        for name in ("MY_TOKEN", "HF_TOKEN"):
            _, found, _ = _hub(
                monkeypatch, capsys, "inspect", "org/vega", "--token-env", name,
                "--workspace", workspace, "--json",
            )  # fmt: skip
            assert ("tokenTable" in found) is (name == "MY_TOKEN")
            if name == "MY_TOKEN":
                assert "token_env" not in found["table"]["lines"]
                asked = found["tokenTable"]
                assert asked["file"] == str(tmp_path / "config" / "wfpy" / "connectors.toml")
                assert asked["lines"] == '[models.vega]\ntoken_env = "MY_TOKEN"\n'
        project = Path(workspace) / ".wfpy" / "connectors.toml"
        table = found["table"]["lines"].replace("HF_TOKEN", "MY_TOKEN")
        project.write_text(project.read_text() + table)
        assert _cli(monkeypatch, "models", "pull", "vega", "--workspace", workspace) == 1
        assert "Only your own settings may say" in capsys.readouterr().err

    def test_the_output_ports_extension_is_the_format_and_image_to_image_takes_a_reference(
        self,
    ):
        """`.png`, `.jpg`, `.webp` for an image; `.mp4` or `.gif` for a video.
        Image to image: one `File` input with an image extension is the
        reference; `strength` is from 0 to 1."""
        for ext in (".png", ".jpg", ".webp", ".mp4", ".gif"):

            @agent(prompt="a lighthouse", transport="local", model="m")
            class Paint:
                class Ports:
                    Image = Port[File](direction="out", ext=ext)

        with pytest.raises(TypeError):

            @agent(prompt="a lighthouse", transport="local", model="m")
            class Wrong:
                class Ports:
                    Image = Port[File](direction="out", ext=".txt")

        def changed(strength: float) -> Any:
            @agent(prompt="{in.Subject}", transport="local", model="m",
                   options={"strength": strength})  # fmt: skip
            class Change:
                class Ports:
                    Subject = Port[str](direction="in")
                    Picture = Port[File](direction="in", ext=".png")
                    Image = Port[File](direction="out", ext=".png")

            return Change

        changed(0.0), changed(1.0)
        for strength in (-0.1, 1.5):
            with pytest.raises(TypeError, match="strength"):
                changed(strength)

    def test_stable_audio_open_runs_and_its_gate_is_said_with_what_to_do(
        self, tmp_path, stub_python, monkeypatch, capsys
    ):
        """A sound from a text, `text-to-audio`: Stable Audio Open runs; it is
        gated, and what wfpy says of a gated model names its page, the
        licence and `token_env`."""
        from test_generation_diffusers import COMMIT
        from test_generation_sound import _audio_pipeline
        from test_hub_models import _hub, _listed, _workspace

        for model, gated in (("org/sound", False), ("org/sound-gated", True)):
            repo = tmp_path / "hub" / model.replace("/", "--")
            _audio_pipeline(repo / "files")
            (repo / "commit").write_text(COMMIT)
            if gated:
                (repo / "gated").write_text("")
            _listed(tmp_path, model, downloads=1, pipeline_tag="text-to-audio",
                    tags=["diffusers"])  # fmt: skip
        workspace = _workspace(tmp_path, stub_python)
        _, open_one, _ = _hub(
            monkeypatch, capsys, "inspect", "org/sound", "--workspace", workspace, "--json"
        )
        assert (open_one["kind"], open_one["verdict"]) == ("audio", "runs")
        _, gated_one, _ = _hub(
            monkeypatch, capsys, "inspect", "org/sound-gated", "--workspace", workspace, "--json"
        )
        assert gated_one["access"] == "refused"
        assert "Open https://huggingface.co/org/sound-gated while signed in, and accept the " \
            "licence." in gated_one["reason"]
        assert "--token-env HF_TOKEN" in gated_one["reason"]

    def test_a_text_to_video_model_whose_configs_allow_it_gives_both_tasks_on_one_load(
        self, tmp_path, stub_python, monkeypatch, capsys
    ):
        """Where `inspect --task image-to-video` says `runs` and the form's
        class is not the repository's `pipeline`, one table gives both tasks
        and the two agents share one loaded model; a search for
        `image-to-video` lists only what the hub files under that task, and
        a search row that depends on the configs is `unknown`."""
        import test_generation_diffusers as gd
        from test_hub_models import _hub, _video, _workspace

        _video(tmp_path, "org/ti2v", 9, cls="WanPipeline", **gd.WAN_TI2V)
        _video(tmp_path, "org/listed", 5, cls="WanPipeline", tag="image-to-video")
        workspace = _workspace(tmp_path, stub_python)
        status, found, _ = _hub(
            monkeypatch, capsys, "inspect", "org/ti2v", "--task", "image-to-video",
            "--workspace", workspace, "--json",
        )  # fmt: skip
        assert status == 0 and found["verdict"] == "runs"
        assert found["pipeline"] == "WanPipeline"
        assert found["forms"]["image-to-video"]["class"] == "WanImageToVideoPipeline"
        status, listed, _ = _hub(
            monkeypatch, capsys, "search", "--task", "image-to-video", "--workspace",
            workspace, "--json",
        )  # fmt: skip
        assert status == 0
        assert [(r["model"], r["verdict"]) for r in listed["models"]] == [
            ("org/listed", "unknown")
        ]
        gd.test_a_text_to_video_and_an_image_to_video_agent_of_one_table_share_one_load(
            tmp_path / "run", stub_python
        )

    def test_a_part_at_another_dtype_is_written_only_where_parts_with_dtype_names_it(
        self, tmp_path, stub_python, monkeypatch, capsys
    ):
        """`dtype = { vae = "float32" }` only for a part `partsWithDtype` names;
        another part is refused before the load; `inspect --dtype` counts the
        weights at those dtypes and writes the line."""
        import test_generation_diffusers as gd
        from test_hub_models import _hub, _image, _video, _workspace

        _video(tmp_path, "org/ti2v", 9, cls="WanPipeline", **gd.WAN_TI2V)
        _image(tmp_path, "org/vega", 9)
        workspace = _workspace(tmp_path, stub_python)
        status, found, _ = _hub(
            monkeypatch, capsys, "inspect", "org/ti2v", "--dtype", "float16", "--dtype",
            "vae=float32", "--workspace", workspace, "--json",
        )  # fmt: skip
        assert status == 0 and found["partsWithDtype"] == ["vae"]
        assert 'dtype = { default = "float16", vae = "float32" }' in found["table"]["lines"]
        status, vega, _ = _hub(
            monkeypatch, capsys, "inspect", "org/vega", "--workspace", workspace, "--json"
        )
        assert status == 0 and vega["partsWithDtype"] == []
        gd.test_a_part_at_a_dtype_of_its_own_is_loaded_where_the_pipeline_casts_to_it(
            tmp_path / "load", stub_python
        )

    def test_a_cards_flow_shift_is_written_only_where_options_shift_takes_it(
        self, tmp_path, stub_python, monkeypatch, capsys
    ):
        """`options.shift.verdict` `takes` (Wan) with its key and its own value,
        `refused` elsewhere (SDXL); `options.forms.frames.rule` says Wan's
        counts."""
        import test_generation_diffusers as gd
        from test_hub_models import _hub, _image, _video, _workspace

        _video(tmp_path, "org/ti2v", 9, cls="WanPipeline", **gd.WAN_TI2V)
        _image(tmp_path, "org/vega", 9)
        workspace = _workspace(tmp_path, stub_python)
        found = {}
        for model in ("org/ti2v", "org/vega"):
            status, found[model], _ = _hub(
                monkeypatch, capsys, "inspect", model, "--workspace", workspace, "--json"
            )
            assert status == 0
        wan, vega = found["org/ti2v"]["options"], found["org/vega"]["options"]
        assert (wan["shift"]["verdict"], wan["shift"]["default"]) == ("takes", 5.0)
        assert "4 times a whole number plus one" in wan["forms"]["frames"]["rule"]
        assert vega["shift"]["verdict"] == "refused"
        gd.test_a_shift_its_scheduler_does_not_read_is_refused_and_the_model_kept(
            tmp_path / "refused", stub_python, "EulerDiscreteScheduler", {}, 2.0,
            "StableDiffusionXLPipeline takes no shift",
        )  # fmt: skip

    def test_an_mp4_needs_the_video_extra(self, tmp_path, stub_python):
        """`.mp4` needs `wfpy[video]`: without it a firing is refused before
        its first step, naming the extra."""
        from test_generation_diffusers import (
            _events,
            _stub_host,
            _venv,
            _video_generate,
            _video_load,
            _video_pipeline,
        )
        from wfpy._model_host_client import ModelHostError

        no_video = _venv(tmp_path / "no-video" / "venv", stubs=True, video=False)
        folder = _video_pipeline(tmp_path / "models" / "v")
        with _stub_host(tmp_path, no_video) as host:
            host.request(_video_load(folder), timeout=60)
            with pytest.raises(ModelHostError) as missing:
                host.request(_video_generate(tmp_path, folder, {"steps": 1}), timeout=60)
        assert missing.value.code == "engine-missing"
        assert "install wfpy[video] in it" in str(missing.value)
        assert _events(tmp_path, "pipe.call") == []

    def test_every_options_example_is_a_value_its_own_bounds_take(self):
        """`options.forms` gives each option an example its bounds take: each
        is taken by the decorator, on an agent of a kind the option is for."""
        from wfpy import _generation_runtime as gen
        from wfpy import _hub_models

        schema = gen.agent_transports()["transports"]["local"]["options"]
        forms = _hub_models.option_forms(sorted(schema))
        assert set(forms) == set(schema)
        for option, form in forms.items():
            ext = {"image": ".png", "video": ".mp4", "audio": ".wav"}[form["kinds"][0]]
            example = form["example"]
            if option == "roles":
                ports = {"Picture": ".png", "Mask": ".png"}
            elif form.get("needsRole"):
                ports = {"Picture": ".png"}
            else:
                ports = {}
            namespace = {name: Port[File](direction="in", ext=e) for name, e in ports.items()}
            namespace["Subject"] = Port[str](direction="in")
            namespace["Out"] = Port[File](direction="out", ext=ext)
            made = type("Ports", (), namespace)
            agent(prompt="{in.Subject}", transport="local", model="m",
                  options={option: example})(type(f"A_{option}", (), {"Ports": made}))  # fmt: skip
            assert form["written"].endswith(
                repr(example) if isinstance(example, bool) else json.dumps(example)
            )
        assert 0 <= forms["strength"]["example"] <= 1

    def test_a_validator_that_fails_fires_the_generation_again_with_a_new_seed(
        self, tmp_path, monkeypatch, capfd
    ):
        """A validator of kind `cmd` that fails fires the generation again
        with a new seed."""
        import test_generation_agents as agents
        from wfpy import _generation_runtime as gen

        source = agents._project(tmp_path)
        validators = [{"cmd": sys.executable, "args": ["-c", agents._REJECT_ATTEMPT_0, "{file}"],
                       "max_repair_attempts": 2}]  # fmt: skip
        flow = agents._flow(agents._illustrator(output_validators=validators))
        out = agents._run(flow, tmp_path, source)
        facts = agents._png_facts(out["Image"][0])
        assert facts["attempt"] == 1
        assert facts["seed"] == gen.firing_seed(0, "i", 0, 1, "Image")
        assert facts["seed"] != gen.firing_seed(0, "i", 0, 0, "Image")

    # ── How wfpy runs the model ─────────────────────────────────────────

    def test_the_model_loads_at_its_first_firing_once_for_two_agents_on_one_table(
        self, tmp_path, capfd
    ):
        """The model loads at its first firing, never at `wfpy plan`; under
        `auto` later firings pay no load. Agents whose tables give the same
        model at the same settings share one loaded model."""
        import test_generation_agents as agents
        from wfpy._model_host_client import REGISTRY
        from wfpy.runner import build_plan

        source = agents._project(
            tmp_path,
            '[models.shared]\nengine = "fake"\nmodel = "m"\n'
            '[models.twin]\nengine = "fake"\nmodel = "m"\n',
        )  # fmt: skip
        First = agents._illustrator(model="shared")
        Second = agents._illustrator(model="twin", prompt="{in.Subject}, ink")
        Subjects = agents._subjects("a fox", "a hare", "an owl")
        Nothing = agents._subjects()

        @workflow(outputs={"A": File, "B": File})
        def flow():
            s, a, b = Subjects(), First(), Second()
            connect(s.Out, a.Subject)
            connect(s.Out, b.Subject)
            connect(a.Image, "A")
            connect(b.Image, "B")

        @workflow(outputs={"Image": File})
        def idle():
            s, i = Nothing(), First()
            connect(s.Out, i.Subject)
            connect(i.Image, "Image")

        hosts: list[Any] = []
        REGISTRY.on_start.append(hosts.append)
        try:
            build_plan(_build_workflow_graph(flow._wfpy_workflow))  # what `wfpy plan` builds
            assert hosts == []
            assert agents._run(idle, tmp_path, source, "idle") == {"Image": None}
            assert hosts == []  # an agent that never fires loads nothing
            out = agents._run(flow, tmp_path, source, "both")
        finally:
            REGISTRY.on_start.remove(hosts.append)
        assert {port: len(files) for port, files in out.items()} == {"A": 3, "B": 3}
        assert len(re.findall(r"loaded (shared|twin) in", capfd.readouterr().out)) == 1
        assert len(hosts) == 1 and not hosts[0].running()  # ended with the run

    def test_a_firing_fills_its_prompt_and_puts_one_file_of_its_own_seed_on_each_port(
        self, tmp_path
    ):
        """The prompt is the template, its placeholders filled; where it names
        no text input, or there is none, the text inputs that the negative
        prompt does not name follow in port order, joined by commas. Each
        output port gets one file, of a seed of its own, in the run's folder;
        the token on the port is its path."""
        import test_generation_agents as agents

        source = agents._project(tmp_path)

        @agent(prompt="{in.Subject}, watercolor", transport="local", model="fake:test")
        class Pair:
            class Ports:
                Subject = Port[str](direction="in")
                Left = Port[File](direction="out", ext=".png")
                Right = Port[File](direction="out", ext=".png")

        Subjects = agents._subjects("a fox")

        @workflow(outputs={"Left": File, "Right": File})
        def flow():
            s, p = Subjects(), Pair()
            connect(s.Out, p.Subject)
            connect(p.Left, "Left")
            connect(p.Right, "Right")

        out = agents._run(flow, tmp_path, source, "pair")
        (left,), (right,) = out["Left"], out["Right"]
        facts = [agents._png_facts(path) for path in (left, right)]
        assert [f["prompt"] for f in facts] == ["a fox, watercolor"] * 2
        assert facts[0]["seed"] != facts[1]["seed"]
        run_folder = (tmp_path / "out" / "pair").resolve()
        for path in (left, right):
            assert Path(path).is_file() and Path(path).resolve().is_relative_to(run_folder)
        untemplated = agents._untemplated_flow(agents._untemplated(prompt=""))
        out = agents._run(untemplated, tmp_path, source, "untemplated")
        assert agents._prompts(out) == ["a hill 1, a fox 1", "a hill 2, a fox 2"]
        # A template that names no input: the inputs after it, but those the
        # negative prompt names.
        styled = agents._untemplated(prompt="watercolor", options={"negative_prompt": "{in.Place}"})
        out = agents._run(agents._untemplated_flow(styled), tmp_path, source, "styled")
        assert agents._prompts(out) == ["watercolor, a fox 1", "watercolor, a fox 2"]

    def test_residency_says_what_follows_a_load_and_auto_releases_the_least_recent(
        self, tmp_path, capsys
    ):
        """`auto` keeps a model loaded while it fits, and a load that does not
        fit releases the idle model used least recently: two that do not fit
        run by turns, each turn a load again. `firing` releases it after each
        generation; `run` keeps it and refuses a load that does not fit beside
        it."""
        import test_model_residency as residency
        from wfpy._model_host_client import ModelHostError

        load, generate = residency._load, residency._generate
        with residency._host("lru", memory_mb=1400) as host:  # room for two
            for key in ("a", "b"):
                host.request(load(key), timeout=30)
            host.request(generate(tmp_path, "b", "b1"), timeout=30)
            host.request(generate(tmp_path, "a", "a1"), timeout=30)  # b: least recent
            reply = host.request(load("c"), timeout=30)
            assert [made["name"] for made in reply["madeRoom"]] == ["b"]
            assert host.request(load("a"), timeout=30)["loadMs"] == 0
        with residency._host("each", memory_mb=4000) as host:
            host.request(load("a", residency="firing"), timeout=30)
            done = host.request(generate(tmp_path, "a", "a1"), timeout=30)
            assert done["releasedAfter"]["name"] == "a"
        with residency._host("kept", memory_mb=1000) as host:
            host.request(load("a", residency="run"), timeout=30)
            host.request(generate(tmp_path, "a", "a1"), timeout=30)
            with pytest.raises(ModelHostError) as refused:
                host.request(load("b"), timeout=30)
            assert refused.value.code == "no-memory"
        # Through a run: two that do not fit take turns, each a load again.
        source = residency._project(tmp_path, residency._tables(1000, "auto"))
        out = run(
            residency._two_models(2), out_dir=str(tmp_path / "out"), run_id="r",
            source_path=source,
        )  # fmt: skip
        assert {port: len(files) for port, files in out.items()} == {"A": 2, "B": 2}
        text = capsys.readouterr().out
        assert re.search(r"released (a|b) to make room for (a|b)", text), text
        assert re.search(r"loaded (a|b) again in [\d.]+ s", text), text

    def test_a_model_not_here_refuses_the_run_and_one_allowed_is_downloaded(
        self, tmp_path, stub_python
    ):
        """A model not on the machine refuses the run before it starts, with
        the command that fetches it; a run downloads one only where the person
        allowed it."""
        from test_generation_diffusers import _flow, _illustrator, _project, _publish, _run
        from wfpy._models_needed import ModelsMissing

        _publish(tmp_path, "org/vega")
        source = _project(tmp_path, stub_python, '[models.vega]\nmodel = "org/vega"\n')
        flow = _flow(_illustrator("vega"))
        with pytest.raises(ModelsMissing) as refused:
            _run(flow, tmp_path, source)
        assert "Download it now:           wfpy models pull vega" in str(refused.value)
        assert not (tmp_path / "out").exists()
        out = _run(flow, tmp_path, source, allow_model_download=True)
        assert Path(out["Image"][0]).is_file()

    def test_the_first_ctrl_c_cancels_the_generation_and_a_resume_fires_it_alike(
        self, tmp_path, monkeypatch, capsys
    ):
        """The first Ctrl-C cancels the generation in flight, and its ports get
        no token; the run resumed fires it again whole, with the same prompt
        and seeds."""
        import threading

        import test_generation_agents as agents
        from wfpy import _generation_runtime as gen
        from wfpy import _stop_runtime
        from wfpy._model_host_client import REGISTRY

        tables = tmp_path / "project" / ".wfpy" / "connectors.toml"
        source = agents._project(tmp_path, '[models.slow]\nengine = "fake"\nstep_ms = 50\n')
        made: list[Any] = []
        first_init = _stop_runtime.StopRequest.__init__

        def recorded(request):
            first_init(request)
            made.append(request)

        monkeypatch.setattr(_stop_runtime.StopRequest, "__init__", recorded)
        hosts: list[Any] = []

        def ctrl_c():
            deadline = time.monotonic() + 60
            while not hosts and time.monotonic() < deadline:
                time.sleep(0.01)
            hosts[0].wait_for_event("started", 1, timeout=60)
            made[-1].request()  # what the Ctrl-C's handler does

        flow = agents._flow(agents._illustrator(model="slow", options={"steps": 2000}))
        REGISTRY.on_start.append(hosts.append)
        pressing = threading.Thread(target=ctrl_c, daemon=True)
        pressing.start()
        try:
            with pytest.raises(wfpy.RunStopped):
                agents._run(flow, tmp_path, source, "stopped")
        finally:
            REGISTRY.on_start.remove(hosts.append)
        pressing.join(30)
        assert "i stopped on fire #0 by the run's stop (Ctrl-C)" in capsys.readouterr().out
        assert not list((tmp_path / "out" / "stopped").rglob("*.png"))
        stopped = tmp_path / "out" / "stopped"
        record = json.loads((stopped / "run.wf-run.json").read_text())
        assert not record.get("outputs"), record.get("outputs")
        steps = json.loads((stopped / "run.wf-queues.json").read_text())["steps"]
        assert not [step for step in steps if step["actorInstanceName"] == "i"]
        tables.write_text('[models.slow]\nengine = "fake"\nstep_ms = 1\n')
        out = agents._run(
            flow, tmp_path, source, "resumed", resume_from=str(tmp_path / "out" / "stopped")
        )
        facts = agents._png_facts(out["Image"][0])
        assert facts["prompt"] == "a fox, watercolor"
        assert facts["seed"] == gen.firing_seed(0, "i", 0, 0, "Image")

    def test_each_wait_has_a_limit_named_in_its_error(self, tmp_path):
        """`timeout_ms` for a generation, `load_timeout_s` for a load,
        `wait_timeout_s` for a busy model or for room (and `download_stall_s`
        for a download that receives nothing, in
        `test_a_download_has_no_limit_on_its_length_and_a_stalled_pull_goes_on`)."""
        import test_generation_agents as agents
        from wfpy._model_host_client import ModelHostTimeout

        # Each limit alone: a model's process starts within the load's, and a
        # machine at work takes longer than half a second for it.
        source = agents._project(tmp_path, '[models.slow]\nengine = "fake"\nstep_ms = 100\n')
        slow = agents._illustrator(model="slow", timeout_ms=300, options={"steps": 10_000})
        with pytest.raises(ModelHostTimeout, match="timeout_ms = 300"):
            agents._run(agents._flow(slow), tmp_path, source, "slow")
        agents._project(
            tmp_path,
            '[hosts.default]\nload_timeout_s = 0.5\n'
            '[models.heavy]\nengine = "fake"\nload_ms = 30000\n',
        )
        heavy = agents._illustrator(model="heavy", timeout_ms=60_000)
        with pytest.raises(ModelHostTimeout, match="load_timeout_s = 0.5 s"):
            agents._run(agents._flow(heavy), tmp_path, source, "heavy")
        # Two firings of one model at once: the second waits for it.
        Path(source).parent.joinpath(".wfpy", "connectors.toml").write_text(
            '[hosts.default]\nwait_timeout_s = 0.5\n'
            '[models.busy]\nengine = "fake"\nstep_ms = 100\n'
        )  # fmt: skip
        Busy = agents._illustrator(model="busy", options={"steps": 30})
        Subjects = agents._subjects("a fox")

        @workflow(outputs={"A": File, "B": File})
        def both():
            s, a, b = Subjects(), Busy(), Busy()
            connect(s.Out, a.Subject)
            connect(s.Out, b.Subject)
            connect(a.Image, "A")
            connect(b.Image, "B")

        with pytest.raises(ModelHostTimeout, match="waited longer than wait_timeout_s = 0.5 s"):
            agents._run(both, tmp_path, source, "busy")

    def test_skills_path_of_a_name_is_its_file(self, monkeypatch, capsys):
        """`wfpy skills path <name>` prints the path of that skill's file."""
        from wfpy.cli import main

        monkeypatch.setattr(sys, "argv", ["wfpy", "skills", "path", "wfpy-generation-models"])
        main()
        path = Path(capsys.readouterr().out.strip())
        assert path.name == "SKILL.md" and path.parent.name == "wfpy-generation-models"


# ── wfpy-engine-authoring, on engines of a few lines ───────────────────────


class TestEngineAuthoring:
    """Each sentence of `wfpy-engine-authoring` that says what wfpy does, on
    the small engine of `tests/test_engine_tools.py`."""

    @pytest.fixture(autouse=True)
    def project(self, tmp_path, monkeypatch):
        """An empty project, none of this machine's settings, no host left."""
        from wfpy._model_host_client import REGISTRY

        monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
        monkeypatch.setenv("HOME", str(tmp_path / "home"))
        monkeypatch.delenv("WFPY_MODEL_PYTHON", raising=False)
        folder = tmp_path / "project"
        (folder / ".wfpy").mkdir(parents=True)
        monkeypatch.chdir(folder)
        yield folder
        assert not REGISTRY.hosts()

    @staticmethod
    def _run(project, options="{}", fails=False) -> dict[str, Any]:
        """A workflow of one agent with two outputs, on the project's model
        `m`, by `wfpy run`: what it said, and the files it left."""
        (project / "flow.py").write_text(
            "from wfpy import File, Port, agent, connect, workflow\n\n"
            f"@agent(transport='local', model='m', options={options})\n"
            "class Maker:\n    class Ports:\n"
            "        Text = Port[str](direction='in')\n"
            "        A = Port[File](direction='out', ext='.wav')\n"
            "        B = Port[File](direction='out', ext='.wav')\n\n"
            "@workflow(inputs={'Text': str}, outputs={'A': File, 'B': File})\n"
            "def flow():\n    maker = Maker()\n    connect('Text', maker.Text)\n"
            "    connect(maker.A, 'A')\n    connect(maker.B, 'B')\n",
            encoding="utf-8",
        )
        done = subprocess.run(
            [sys.executable, "-m", "wfpy.cli", "run", "flow.py", "-i", "Text=a b"],
            capture_output=True,
            text=True,
            timeout=120,
            env={**os.environ, "PYTHONPATH": os.pathsep.join(
                [str(Path(wfpy.__file__).parents[1]), os.environ.get("PYTHONPATH", "")])},
        )  # fmt: skip
        said = done.stdout + done.stderr
        assert (done.returncode != 0) is fails, said
        return {"said": said, "files": sorted((project / "wf-out").rglob("*"))}

    def test_new_writes_an_engine_that_works_and_no_settings_file(self, project, capsys):
        """It writes `engines/NAME`, prints two tables, and never writes
        `.wfpy/connectors.toml`."""
        from test_engine_tools import _wfpy

        status, said = _wfpy(capsys, "engines", "new", "first", "--kind", "audio")
        assert status == 0 and "[engines.first]" in said and "[models.first]" in said
        assert {p.name for p in (project / "engines" / "first").iterdir()} >= {
            "engine.toml",
            "engine.py",
        }
        assert not (project / ".wfpy" / "connectors.toml").exists()

    def test_check_loads_no_model_says_each_mistake_with_its_line_and_exits_1(
        self, project, capsys
    ):
        from test_engine_tools import CODE, DATA, _engine, _wfpy

        loads = CODE.replace("return {}", "open('loaded', 'w'); return {}")
        _engine(project, loads, DATA)
        assert _wfpy(capsys, "engines", "check", "mine")[0] == 0
        assert not list(project.rglob("loaded"))
        broken = DATA.replace(".wav", ".aac").replace("max = 50", "max = 0")
        _engine(project, loads, broken)
        status, said = _wfpy(capsys, "engines", "check", "mine")
        assert status == 1
        assert "engine.toml, line 4: " in said and "engine.toml, line 7: " in said

    def test_an_option_that_is_not_listed_is_refused_before_the_run(self, project):
        from test_engine_tools import _engine

        _engine(project)
        ran = self._run(project, "{'guidance': 3.0}", fails=True)
        assert "guidance" in ran["said"] and "Nothing was downloaded or loaded" in ran["said"]

    def test_the_seed_is_the_outputs_own_and_not_the_agents(self, project):
        """wfpy makes one for each output from the agent's number, the same
        ones again for the same firing, and the run's line says them."""
        from test_engine_tools import CODE, _engine

        note = "        job.note(f\"got {output['seed']}\")\n        size ="
        _engine(project, CODE.replace("        size =", note))
        seen = []
        for _ in range(2):
            said = self._run(project, "{'seed': 42}")["said"]
            got = re.findall(r"got (\d+)", said)
            assert len(got) == 2 and got[0] != got[1] and "42" not in got
            assert re.findall(r"seed (\d+)", said) == got
            seen.append(got)
        assert seen[0] == seen[1]

    def test_a_file_written_elsewhere_is_left_and_one_not_written_fails(self, project):
        from test_engine_tools import CODE, WRITES, _engine

        _engine(project, CODE.replace(WRITES, "        open(output['path'] + '.x', 'w')\n"))
        ran = self._run(project, fails=True)
        assert "wrote no file for output 'A'" in ran["said"]
        assert [p.suffix for p in ran["files"]].count(".x") == 2
        assert not [p for p in ran["files"] if p.suffix == ".wav"]

    def test_except_exception_catches_the_stop(self):
        from wfpy._model_host import Cancelled, _EngineJob

        assert issubclass(Cancelled, Exception) and _EngineJob.Cancelled is Cancelled

    @pytest.mark.parametrize("holds", [False, True])
    def test_a_model_is_counted_as_what_the_engine_says_or_as_nothing(
        self, project, capsys, monkeypatch, holds
    ):
        from test_engine_tools import CODE, _checks, _engine
        from wfpy import _engine_trial

        monkeypatch.setattr(_engine_trial, "on_the_card", lambda pid: None)
        said = "job.holds(weights_mb=700); return {}"
        _engine(project, CODE.replace("return {}", said) if holds else CODE)
        checks = _checks(capsys, "--real")["checks"]
        memory = next(one["said"] for one in checks if one["name"] == "memory")
        assert ("counts 700 MB" if holds else "the engine reported none") in memory

    @pytest.mark.parametrize("at_top", [True, False])
    @pytest.mark.parametrize("listed", [True, False])
    def test_a_package_that_is_missing_is_said_with_its_line_where_it_is_listed(
        self, project, listed, at_top
    ):
        from test_engine_tools import CODE, DATA, _engine

        packages = '[[packages]]\nmodule = "no_such"\npip = "no-such"\n' if listed else ""
        code = CODE.replace("return {}", "import no_such")
        _engine(project, "import no_such\n" + CODE if at_top else code, DATA + packages)
        said = self._run(project, fails=True)["said"]
        assert ("-m pip install no-such" in said) is listed
        assert ("No module named 'no_such'" in said) is not listed

    def test_the_top_of_the_file_is_run_where_no_model_is_loaded(self, project, capsys):
        """And `check` fails on a listed package imported there."""
        from test_engine_tools import CODE, DATA, _checks, _engine, _said

        code = f"import wave\nopen({str(project / 'read')!r}, 'w')\n" + CODE.replace(
            "return {}", f"open({str(project / 'loaded')!r}, 'w')"
        )
        listed = '[[packages]]\nmodule = "wave"\nsay = "It is a part of Python."\n'
        _engine(project, code, DATA + listed)
        assert "engine.py imports wave as soon as it is read" in _said(_checks(capsys), "failed")
        assert (project / "read").exists() and not (project / "loaded").exists()

    @pytest.mark.parametrize(
        ("raises", "kept"),
        [("job.error('bad-input', 'The text is no good.')", True), ("KeyError('x')", False)],
    )
    def test_a_refusal_keeps_the_model_and_an_exception_does_not(
        self, project, capsys, raises, kept
    ):
        from test_engine_tools import CODE, _checks, _engine

        bad = f"    if not request['prompt']:\n        raise {raises}\n    outputs, steps"
        _engine(project, CODE.replace("    outputs, steps", bad))
        checks = _checks(capsys, "--real")["checks"]
        refusal = next(one for one in checks if one["name"] == "refusal")
        assert refusal["outcome"] == ("passed" if kept else "failed")
        says = "The text is no good." if kept else "the model had to load again"
        assert says in refusal["said"]

    def test_a_file_beside_it_is_imported_with_a_dot_and_no_path_is_set(self, project, monkeypatch):
        from test_engine_tools import CODE, _engine

        (project / "elsewhere").mkdir()
        (project / "elsewhere" / "far.py").write_text("")
        monkeypatch.setenv("PYTHONPATH", str(project / "elsewhere"))
        code = CODE.replace("return {}", "\n    ".join([
            "from . import beside", "found = []", "for name in ('beside', 'far'):",
            "    try:", "        __import__(name); found.append(name)",
            "    except ImportError: pass", "job.note(f'{beside.WORD} {found}')", "return {}",
        ]))  # fmt: skip
        _engine(project, code)
        (project / "engines" / "mine" / "beside.py").write_text("WORD = 'beside is here:'\n")
        assert "beside is here: []" in self._run(project)["said"]

    def test_the_check_with_a_model_makes_about_ten_files(self, project, capsys, monkeypatch):
        """The number the person is told, without those of the stop."""
        from test_engine_tools import _checks, _engine
        from wfpy import _engine_trial

        made: list[int] = []
        whole = _engine_trial.Trial._make

        def make(self, **how):
            if not how.get("stop"):
                made.append(len(how.get("seeds", (1,))))
            return whole(self, **how)

        monkeypatch.setattr(_engine_trial.Trial, "_make", make)
        _engine(project)
        assert _checks(capsys, "--real")["ok"]
        assert 5 <= sum(made) <= 12, made
