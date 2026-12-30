"""A node whose ports have names of their own fires and delivers.

`A = Port[File](direction="in", name="Doc")` is `node.A` in the class and
`Doc` in the graph. Every kind of node takes its tokens from the queues of
`Doc`, whatever the class calls the attribute; a word a person writes for a
port (`{in.Doc}`, a validator's `ports`, `mock_outputs`) may be either.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from wfpy import run
from wfpy._graph_export import export_graph_json
from wfpy.cli import _find_workflows, _load_module, main
from wfpy.runner import _build_workflow_graph

NODES = """
from wfpy import File, Port, action, agent, connect, streamblocks, task, tool, viewer, workflow


@agent(transport="mock", prompt="say it"MOCKED)
class Asked:
    class Ports:
        PORTS


@tool(cmd="cp", args=["{in.IN}", "{out.OUT}"])
class Copied:
    class Ports:
        PORTS


@workflow(inputs={"Given": File}, outputs={"Said": File, "Copy": File})
def WHERE():
    a = Asked()
    c = Copied()
    connect("Given", a.A)
    connect("Given", c.A)
    connect(a.B, "Said")
    connect(c.B, "Copy")
"""

NESTED = """

@workflow(inputs={"Given": File}, outputs={"Said": File, "Copy": File})
def flow():
    c = child()
    connect("Given", c.Given)
    connect(c.Said, "Said")
    connect(c.Copy, "Copy")
"""

NAMED = {
    "the input": ('A = Port[File](direction="in", name="Doc")', 'B = Port[File](direction="out")'),
    "the output": (
        'A = Port[File](direction="in")',
        'B = Port[File](direction="out", name="Kept")',
    ),
    "both": (
        'A = Port[File](direction="in", name="Doc")',
        'B = Port[File](direction="out", name="Kept")',
    ),
    "both, crossed": (
        'A = Port[File](direction="in", name="B")',
        'B = Port[File](direction="out", name="A")',
    ),
    "with a space and a slash": (
        'A = Port[File](direction="in", name="the doc")',
        'B = Port[File](direction="out", name="kept/doc")',
    ),
}


def _flow(folder: Path, text: str, name: str = "flow") -> Any:
    path = folder / "named.py"
    path.write_text(text, encoding="utf-8")
    return _find_workflows(_load_module(str(path)))[name]


def _leftovers(out: Path) -> list[Any]:
    (trace,) = out.rglob("run.wf-queues.json")
    return list(json.loads(trace.read_text(encoding="utf-8"))["leftovers"])


def _nodes(ports: tuple[str, str], words: tuple[str, str], mocked: str, nested: bool) -> str:
    text = NODES.replace("PORTS", "\n        ".join(ports))
    text = text.replace("{in.IN}", f"{{in.{words[0]}}}").replace("{out.OUT}", f"{{out.{words[1]}}}")
    text = text.replace("MOCKED", mocked).replace("WHERE", "child" if nested else "flow")
    return text + (NESTED if nested else "")


@pytest.mark.parametrize("nested", [False, True], ids=["", "in a nested workflow"])
@pytest.mark.parametrize("ports", NAMED.values(), ids=NAMED.keys())
def test_an_agent_and_a_tool_fire_on_ports_with_names(
    tmp_path: Path, ports: tuple[str, str], nested: bool
) -> None:
    """The words of the tool's command are the attributes here."""
    given = tmp_path / "given.txt"
    given.write_text("text", encoding="utf-8")
    flow = _flow(tmp_path, _nodes(ports, ("A", "B"), ', mock_outputs={"B": "said"}', nested))

    out = run(flow, {"Given": str(given)}, out_dir=tmp_path / "out")

    assert {port: [Path(str(v)).read_text() for v in values] for port, values in out.items()} == {
        "Said": ["said"],
        "Copy": ["text"],
    }
    assert _leftovers(tmp_path / "out") == []


def test_a_port_is_said_by_its_name_too(tmp_path: Path) -> None:
    given = tmp_path / "given.txt"
    given.write_text("text", encoding="utf-8")
    text = _nodes(NAMED["both"], ("Doc", "Kept"), ', mock_outputs={"Kept": "said"}', False)

    out = run(_flow(tmp_path, text), {"Given": str(given)}, out_dir=tmp_path / "out")

    assert [Path(str(out[port][0])).read_text() for port in ("Said", "Copy")] == ["said", "text"]


def test_a_word_that_is_a_name_and_an_attribute_is_the_name(tmp_path: Path) -> None:
    """And a second attribute of a port is a word for it."""
    mocked = {"A": "for A", "B": "for B", "Aside": "for C"}
    flow = _flow(
        tmp_path,
        """
from wfpy import Port, agent, connect, workflow


@agent(transport="mock", prompt="x", mock_outputs=MOCKED)
class Crossed:
    class Ports:
        In = Port[str](direction="in")
        A = Port[str](direction="out", name="B")
        B = Port[str](direction="out", name="A")
        Also = Aside = Port[str](direction="out")


@workflow(inputs={"Given": str}, outputs={"A": str, "B": str, "C": str})
def flow():
    c = Crossed()
    connect(c.Also, "C")
    connect("Given", c.In)
    connect(c.A, "B")
    connect(c.B, "A")
""".replace("MOCKED", repr(mocked)),
    )
    out = run(flow, {"Given": "x"}, out_dir=tmp_path / "out")
    assert out == {"A": ["for A"], "B": ["for B"], "C": ["for C"]}


TWO = """
from wfpy import File, Port, agent, connect, workflow


@agent(prompt="say both", output_validators=[
    {"cmd": "sh", "args": ["-c", "cat {file} >> LOG"], "ports": ["A"]}
])
class Asked:
    class Ports:
        In = Port[str](direction="in", name="Text")
        A = Port[File](direction="out", name="First")
        B = Port[str](direction="out", name="Second")


@workflow(inputs={"Given": str}, outputs={"One": File, "Two": str})
def flow():
    a = Asked()
    connect("Given", a.In)
    connect(a.A, "One")
    connect(a.B, "Two")
"""


@pytest.mark.parametrize("keys", [("First", "Second"), ("A", "B"), ("A", "Second")])
def test_a_reply_names_a_port_by_its_name_or_its_attribute(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, keys: tuple[str, str]
) -> None:
    """What a model is told is the name. A prompt that asks for the
    attribute, as one written for an earlier wfpy, is answered too."""
    asked: list[Any] = []

    def reply(_spec: Any, payload: str, _verbose: bool, **request: Any) -> Any:
        asked.append((json.loads(payload)["inputs"], list(request["output_ports"])))
        text = json.dumps({"outputs": {keys[0]: "one", keys[1]: "two"}})
        return text, [{"role": "assistant", "content": text}], None, {}

    monkeypatch.setattr("wfpy.runner._invoke_agent", reply)
    log = tmp_path / "checked.txt"
    flow = _flow(tmp_path, TWO.replace("LOG", str(log)))

    out = run(flow, {"Given": "x"}, out_dir=tmp_path / "out")

    assert asked == [({"Text": "x"}, ["First", "Second"])]
    assert Path(str(out["One"][0])).read_text() == "one"
    assert out["Two"] == ["two"]
    assert log.read_text() == "one"


COMPARED = """
import sys
from wfpy import File, Port, agent, connect, workflow

SAY = "import sys; open(sys.argv[1], 'a').write(' '.join(open(p).read() for p in sys.argv[2:]))"
WORDS = ["{input_Doc}", "{input_A}", "{input_Also}", "{input_B}", "{input_C}"]
CHECK = {"cmd": sys.executable, "args": ["-c", SAY, LOG, *WORDS]}


@agent(transport="mock", prompt="x", mock_outputs={"Out": "said"}, output_validators=[CHECK])
class Asked:
    class Ports:
        A = Also = Port[File](direction="in", name="Doc")
        B = Port[File](direction="in", name="C")
        C = Port[File](direction="in", name="B")
        Out = Port[File](direction="out")


@workflow(inputs={"One": File, "Two": File, "Three": File}, outputs={"Said": File})
def flow():
    a = Asked()
    connect("One", a.A)
    connect("Two", a.B)
    connect("Three", a.C)
    connect(a.Out, "Said")
"""


def test_a_validator_reads_an_input_by_its_name_or_its_attribute(tmp_path: Path) -> None:
    """A word that is one input's name and another's attribute is the name."""
    given = {}
    for port in ("One", "Two", "Three"):
        given[port] = str(tmp_path / f"{port}.txt")
        Path(given[port]).write_text(port, encoding="utf-8")
    log = tmp_path / "checked.txt"
    flow = _flow(tmp_path, COMPARED.replace("LOG", repr(str(log))))

    run(flow, given, out_dir=tmp_path / "out")

    assert log.read_text() == "One One One Three Two"


SHOWN = """
from wfpy import File, Port, action, connect, task, viewer, workflow


@task
class Written:
    class Ports:
        In = Port[str](direction="in")
        Out = Port[File](direction="out", ext=".txt")

    @action(consumes={"In": 1}, produces={"Out": 1})
    def go(self, path: str) -> str:
        return path


@viewer
class Named:
    class Ports:
        In = Port[File](direction="in", name="Picture")


@viewer
class Plain:
    class Ports:
        In = Port[File](direction="in")


@workflow(inputs={"Given": str})
def flow():
    w = Written()
    named = Named()
    plain = Plain()
    connect("Given", w.In)
    connect(w.Out, named.In)
    connect(w.Out, plain.In)
"""


def test_a_viewer_s_file_is_said_at_the_end_whatever_its_port_is_named(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A path given as text is a file by the type of the viewer's port."""
    given = tmp_path / "given.txt"
    given.write_text("text", encoding="utf-8")
    path = tmp_path / "named.py"
    path.write_text(SHOWN, encoding="utf-8")
    argv = ["wfpy", "run", str(path), f"--input=Given={given}", f"--out-dir={tmp_path / 'out'}"]
    monkeypatch.setattr("sys.argv", argv)

    main()

    shown = capsys.readouterr().out.split("=== Files shown by viewers ===")[1]
    lines = dict(line.strip().split(": ", 1) for line in shown.splitlines() if ": " in line)
    assert set(lines) == {"named", "plain"} and lines["named"] == lines["plain"]
    assert Path(lines["named"]).read_text() == "text"


def test_a_design_that_is_not_run_is_handed_on(tmp_path: Path) -> None:
    network = tmp_path / "network.py"
    network.write_text("", encoding="utf-8")
    flow = _flow(
        tmp_path,
        f"""
from wfpy import File, Port, connect, streamblocks, workflow


@streamblocks(facade="instance", run=False, network={str(network)!r})
class Design:
    class Ports:
        In = Port[str](direction="in", name="Again")
        Out = Port[File](direction="out", name="Network")


@workflow(inputs={{"Go": str}}, outputs={{"R": File}})
def flow():
    d = Design()
    connect("Go", d.In)
    connect(d.Out, "R")
""",
    )
    out = run(flow, {"Go": "x"}, out_dir=tmp_path / "out")
    assert len(out["R"]) == 1
    assert _leftovers(tmp_path / "out") == []


def test_a_node_given_for_a_port_is_told_the_words_that_run(tmp_path: Path) -> None:
    text = _nodes(NAMED["both"], ("Doc", "Kept"), "", False)
    flow = _flow(tmp_path, text.replace("connect(a.B, ", "connect(a, "))
    with pytest.raises(TypeError, match=r"name an output port \(a\.B\)"):
        run(flow, {"Given": "x"}, out_dir=tmp_path / "out")


@pytest.mark.parametrize(
    ("written", "said"),
    [
        ('@viewer(inputs=["In"])', ["Picture"]),
        ('@viewer(inputs=["Picture", "Notes"], viewType="x")', ["Picture", "Notes"]),
        ('@viewer(inputs=["Other"])', ["Other"]),
        ("@viewer", []),
    ],
    ids=["attribute", "names", "no port", "none"],
)
def test_a_viewer_s_inputs_are_said_as_the_graph_names_them(
    tmp_path: Path, written: str, said: list[str]
) -> None:
    """An editor looks for the port `<node>_port_<name>`."""
    path = tmp_path / "shown.py"
    text = SHOWN.replace("@viewer\nclass Named:", f"{written}\nclass Named:")
    path.write_text(
        text.replace(
            'name="Picture")\n', 'name="Picture")\n        Notes = Port[str](direction="in")\n'
        ),
        encoding="utf-8",
    )
    flow = _find_workflows(_load_module(str(path)))["flow"]
    nodes = export_graph_json(_build_workflow_graph(flow._wfpy_workflow))["graph"]["nodes"]
    (node,) = [n for n in nodes if [port["name"] for port in n["ports"]] == ["Picture", "Notes"]]
    (viewer,) = [a for a in node["meta"]["definitionAnnotations"] if a["name"] == "viewer"]
    found = [json.loads(a["value"]) for a in viewer["arguments"] if a["name"] == "inputs"]
    assert found == [said]
