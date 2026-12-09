"""14 — An agent writes a file, and a viewer opens it.

A port typed `File` carries a file, not text. The reply of the agent is
written into the `work/` folder of the run (here with the `.html` extension
the port asks for), and the token is the path of that file. The workflow
output `Out` is a copy of the page in the folder of the run, named after the
port. A `@viewer` node consumes such a token and names the command that
shows it. `workflow.glsp.openHtmlPreview` is the HTML preview of wfpy-ide.
In the IDE, the Viewers list holds `preview` once a run has made the report,
and a double-click opens it. A run from the command line records the request
and opens nothing.

`transport="mock"` keeps it offline with a canned page. For a real report,
give `Report` a model, for example
`transport="acp", connector="opencode", model="ollama/qwen4:latest"`.

Run it::

    wfpy run examples/14_html_report.py --input "In=wfpy: dataflow workflows of tasks and agents"
    python examples/14_html_report.py

Expected output, the path of the page, `Out.html` in the folder of the run::

    {'Out': ['.../wf-out/<run>/Out.html']}

Next: 15_report_pipeline.py — a larger graph to lay out.
"""

from wfpy import File, Port, agent, connect, run, viewer, workflow

PAGE = (
    "<!DOCTYPE html>\n"
    "<html lang=\"en\"><head><meta charset=\"utf-8\"><title>wfpy</title></head>\n"
    "<body style=\"font-family: Georgia, serif; max-width: 40rem; margin: 3rem auto\">\n"
    "<h1>wfpy</h1>\n"
    "<p>Python workflows in which tasks and agents exchange tokens through typed ports.</p>\n"
    "<ul><li>Tasks are plain Python.</li><li>Agents are actors.</li>"
    "<li>Every run is recorded.</li></ul>\n"
    "</body></html>\n"
)


@agent(
    prompt=(
        "Write a small HTML page about the input: a title, a one-sentence "
        "summary and three bullet points, with inline CSS and no scripts."
    ),
    transport="mock", mock_outputs={"Out": PAGE}, stateful=False,
)
class Report:
    class Ports:
        In = Port[str](direction="in")
        Out = Port[File](direction="out", ext=".html")


@viewer(action_name="command", inputs=["In"], command="workflow.glsp.openHtmlPreview")
class Preview:
    class Ports:
        In = Port[File](direction="in")


@workflow(inputs={"In": str}, outputs={"Out": File(ext=".html")})
def html_report() -> None:
    report = Report()
    preview = Preview()
    connect("In", report.In)
    connect(report.Out, preview.In)
    connect(report.Out, "Out")


if __name__ == "__main__":
    print(run(html_report, inputs={"In": "wfpy: dataflow workflows of tasks and agents"}))
