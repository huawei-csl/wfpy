"""What wfpy and its diffusers engine do on the stand-ins, written down, so
that a change of the engine that should change nothing can be held to it.

    python engines/diffusers/tests/manual/record_diffusers.py record BEFORE
    (the change)
    python engines/diffusers/tests/manual/record_diffusers.py record AFTER
    python engines/diffusers/tests/manual/record_diffusers.py compare BEFORE AFTER

It needs wfpy's development install and nothing else: no diffusers, no
PyTorch, no GPU, no network, no model. The libraries are the stand-ins of
``engines/diffusers/tests/model_host_stubs``, which write down each call the engine makes. Each
recording works in a temporary folder of its own, with a home of its own, and
reads nothing of the person's.

``record`` makes the folder and writes one JSON file in it for each request: a
workflow run, or a few on one model host, as a person's project makes them, or
the commands and the editor's feature. A file holds

- ``asked``: each line wfpy wrote to its model host;
- ``hosts``: each event and each answer of the host, in its order;
- ``library``: each call that the engine made of the libraries, by process;
- ``events``: the run's events, as an editor gets them;
- ``lines``: what was printed, on standard output and on standard error;
- ``ended``: what each run gave or how it failed, with the failure's fields;
- ``records``: each run's ``run.wf-run.json``;
- ``files``: each picture, video and sound written, by its bytes and its text.

Times and rates, the numbers of processes, the folder's own path and names drawn
at random are written as ``<ms>``, ``<process 1>``, ``<work>`` and ``<id 1>``,
and the frames of a traceback as ``<frames>``: they are of the machine, or of
the place of a line in a file. What wfpy says of something since it
takes long is left out for the same reason: the line of a stage past its first
second (the stages are in ``events``), that of a process that took a second to
start, how far a download is (its end is in ``hosts``) and each time a process
with nothing loaded gives PyTorch's cache back. Nothing else is.

``compare`` says each request whose file differs, with the difference, and ends
with 1 where one does. ``--without asked`` leaves a part out: the shape of
wfpy's requests to its host is wfpy's own, and a change of it is no change of
what comes back. ``list`` names the requests.

pytest does not collect it; ``engines/diffusers/tests/test_record_diffusers.py`` runs a few of
its requests twice."""

from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import difflib
import hashlib
import json
import os
import re
import signal
import struct
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

TESTS = Path(__file__).resolve().parent.parent
REPOSITORY = TESTS.parents[2]
PARTS = ("asked", "hosts", "library", "events", "lines", "ended", "records", "files")
#: The interpreters a request can ask for, each with the stand-ins it lacks
#: (the arguments of ``test_generation_diffusers._venv``).
PYTHONS: dict[str, dict[str, bool]] = {
    "whole": {},
    "no-peft": {"peft": False},
    "no-video": {"video": False},
    "no-sentencepiece": {"sentencepiece": False},
    "no-torchsde": {"torchsde": False},
    "bare": {"stubs": False},
}
#: The most one request may take.
REQUEST_S = 600


# ── One request's project and runs ──────────────────────────────────────


class Place:
    """The project of one request, and what its runs gave."""

    def __init__(self, work: Path, pythons: dict[str, str]) -> None:
        import test_generation_diffusers as of_pictures
        import test_generation_sound as of_sounds

        self.t, self.s = of_pictures, of_sounds
        self.work, self.pythons = work, pythons
        self.source = ""
        self.ended: list[Any] = []
        self.runs = 0

    def project(
        self, models: str, *, python: str = "whole", host: str = "", download: bool = False,
        user: str = "", **env: Any,
    ) -> None:  # fmt: skip
        """Its ``[models.*]`` tables, on a host of ``python``; ``user`` is
        added to the person's own connectors file."""
        self.source = self.t._project(
            self.work, self.pythons[python], models, host=host, download=download, **env
        )
        if user:
            file = self.work / "config" / "wfpy" / "connectors.toml"
            file.write_text(file.read_text() + user)
        os.chdir(Path(self.source).parent)

    def picture(self, name: str = "street", width: int = 64, height: int = 64) -> str:
        path: str = self.t._picture(self.work, name, width, height)
        return path

    def run(self, flow: Any, inputs: dict[str, Any] | None = None, **options: Any) -> None:
        """One run, and how it ended; the next one is a run of its own."""
        import wfpy
        from wfpy._failure_fields import fields_of

        self.runs += 1
        try:
            out = wfpy.run(
                flow, inputs, out_dir=str(self.work / "out"), run_id=f"r{self.runs}",
                source_path=self.source, **options,
            )  # fmt: skip
        except KeyboardInterrupt as exc:
            self.ended.append({"stopped": type(exc).__name__})
        except Exception as exc:  # noqa: BLE001 - written down, whatever it is
            self.ended.append(
                {"error": type(exc).__name__, "said": str(exc), "fields": fields_of(exc)}
            )
        else:
            self.ended.append({"gave": out})

    @contextlib.contextmanager
    def one_host(self) -> Iterator[None]:
        """The runs inside share their host, and the models it holds: as the
        firings of one run do, one after another."""
        from wfpy._model_host_client import REGISTRY

        token = object()
        REGISTRY.run_started(token)
        try:
            yield
        finally:
            REGISTRY.run_finished(token)

    def wfpy(self, *argv: str) -> None:
        """One command, in the project's folder."""
        from wfpy import cli

        before, sys.argv = sys.argv, ["wfpy", *argv]
        try:
            status = cli.main()
        except SystemExit as exc:
            status = exc.code
        finally:
            sys.argv = before
        self.ended.append({"command": list(argv), "status": status or 0})

    def settled(self) -> None:
        """No note of wfpy's that a model is here, and no file of a model so
        young that wfpy would note nothing of it: whether the look after a pull
        is noted is a matter of milliseconds."""
        for note in (self.work / "home" / ".cache" / "wfpy" / "ready").glob("*"):
            note.unlink()
        files = [f for at in ("hf", "models") for f in (self.work / at).rglob("*") if f.is_file()]
        newest = max((f.stat().st_ctime for f in files), default=0.0)
        _until(lambda: time.time() - newest > 0.1)

    @contextlib.contextmanager
    def stopped_at_a_step(self) -> Iterator[dict[str, Any]]:
        """A Ctrl-C while the pipeline is in a step, which ends once the host
        has the cancel; gives the settings of the host's table."""
        gate = self.work / "gate"
        gate.mkdir()

        def interrupt() -> None:
            _until(lambda: (gate / "step.reached").exists())
            os.kill(os.getpid(), signal.SIGINT)
            _until(lambda: any('"cancel"' in line for line in TAP.asked))
            time.sleep(1.5)  # the host hands it to the model's process
            (gate / "step.open").write_text("")

        waiting = threading.Thread(target=interrupt, daemon=True)
        waiting.start()
        yield {"WFPY_STUB_GATE": gate, "WFPY_STUB_GATED": "step"}
        waiting.join(REQUEST_S)


def _until(ready: Callable[[], bool]) -> None:
    deadline = time.monotonic() + REQUEST_S
    while not ready() and time.monotonic() < deadline:
        time.sleep(0.02)


class _Tap:
    """What passes between wfpy and its hosts, and the runs' events."""

    def __init__(self) -> None:
        self.asked: list[str] = []
        self.hosts: list[str] = []
        self.events: list[dict[str, Any]] = []

    def fit(self) -> None:
        from wfpy import _generation_progress, _generation_runtime
        from wfpy._model_host_client import ModelHost
        from wfpy._run_event_stream import RunEventStream

        for module in (_generation_progress, _generation_runtime):
            for said_after in ("SAID_AFTER_S", "PROGRESS_LINE_S"):
                if hasattr(module, said_after):
                    setattr(module, said_after, float("inf"))
        client: Any = ModelHost
        write, read = client._write, client._on_stdout

        def _write(host: Any, data: bytes, *args: Any, **kwargs: Any) -> Any:
            self.asked.append(data.decode("utf-8"))
            return write(host, data, *args, **kwargs)

        def _on_stdout(host: Any, raw: bytes, cut: bool) -> Any:
            self.hosts.append(raw.decode("utf-8", "replace"))
            return read(host, raw, cut)

        client._write, client._on_stdout = _write, _on_stdout
        stream: Any = RunEventStream
        stream.publish = lambda _, event: self.events.append(dict(event))


TAP = _Tap()


# ── The requests ────────────────────────────────────────────────────────


REQUESTS: dict[str, Callable[[Place], None]] = {}


def request(name: str) -> Callable[[Callable[[Place], None]], Callable[[Place], None]]:
    def add(function: Callable[[Place], None]) -> Callable[[Place], None]:
        assert name not in REQUESTS, name
        REQUESTS[name] = function
        return function

    return add


SMALL = {"steps": 2, "size": "64x64"}
SHORT = {"steps": 1, "frames": 9, "size": "64x64"}


def _painted(
    name: str,
    options: dict[str, Any] | None = None,
    *,
    table: str = "",
    layout: dict[str, Any] | None = None,
    config: dict[str, Any] | None = None,
    python: str = "whole",
    host: str = "",
    **env: Any,
) -> None:
    """A picture of a text. ``config`` is its scheduler's."""

    def run(p: Place) -> None:
        models = p.t._folder_model(p.work, table=table, **(layout or {}))
        if config is not None:
            file = p.work / "models" / "m" / "scheduler" / "scheduler_config.json"
            file.write_text(json.dumps(config))
        p.project(models, python=python, host=host, **env)
        p.run(p.t._flow(p.t._illustrator(options={**SMALL, **(options or {})})))

    request(f"picture-{name}")(run)


def _kept(name: str, refused: dict[str, Any], **project: Any) -> None:
    """A picture that is refused, then one on the model it left loaded."""

    def run(p: Place) -> None:
        layout = project.pop("layout", {})
        p.project(p.t._folder_model(p.work, **layout), **project)
        with p.one_host():
            p.run(p.t._flow(p.t._illustrator(options={**SMALL, **refused})))
            p.run(p.t._flow(p.t._illustrator(options=SMALL)))

    request(f"picture-{name}")(run)


_painted("plain")
_painted(
    "options",
    {"steps": 6, "guidance": 4.5, "size": "96x64", "seed": 7, "negative_prompt": "fog"},
)
_painted("negative-prompt-unused", {"guidance": 1.0, "negative_prompt": "fog"})
_painted(
    "negative-prompt-never-used",
    {"guidance": 7.0, "negative_prompt": "fog"},
    WFPY_STUB_TIME_COND_PROJ_DIM=256,
)
_painted("extra", {"extra": {"guidance_rescale": 0.7}})
_painted("cpu", host='device = "cpu"')
_painted("mps", WFPY_STUB_CUDA=0, WFPY_STUB_MPS=1)
_painted("second-card", host='device = "cuda:1"', WFPY_STUB_CUDA_COUNT=2)
_painted("threads", host="threads = 3")
_painted("bfloat16", table='dtype = "bfloat16"')
_painted("float32", table='dtype = "float32"')
_painted("vae-tiling", table="vae_tiling = true")
for _offload in ("model", "sequential", "group"):
    _painted(f"offload-{_offload}", table=f'offload = "{_offload}"')
_painted("offload-on-the-cpu", table='offload = "model"', host='device = "cpu"')
for _sampler in (
    "euler", "euler-a", "heun", "dpm++-2m", "dpm++-2m-karras", "dpm++-2m-sde",
    "dpm++-2m-sde-karras", "unipc", "ddim", "lcm",
):  # fmt: skip
    _painted(
        f"sampler-{_sampler}",
        {"sampler": _sampler},
        config={"timestep_spacing": "leading", "steps_offset": 1, "use_karras_sigmas": True},
    )
_painted("sampler-that-is-none", {"sampler": "eulr"})
_painted(
    "sampler-of-another-model",
    {"sampler": "euler"},
    layout={"extra": {"scheduler": ["diffusers", "LCMScheduler"]}},
)
_painted(
    "sampler-of-a-flow-model",
    {"sampler": "euler"},
    layout={"extra": {"scheduler": ["diffusers", "FlowMatchEulerDiscreteScheduler"]}},
    config={"shift": 3.0},
)
_painted(
    "shift",
    {"shift": 6},
    layout={"extra": {"scheduler": ["diffusers", "FlowMatchEulerDiscreteScheduler"]}},
    config={"shift": 3.0},
)
_painted("shift-of-another-model", {"shift": 2.0})
_painted("extra-of-the-engine", {"extra": {"num_images_per_prompt": 2, "num_frames": 3}})
_painted("not-its-options", {"extra": {"no_such_argument": 1}})
_painted("no-room", host="memory_mb = 1000", layout={"unet_mb": 1500})
_painted(
    "past-the-budget",
    {"size": "192x192"},
    host="memory_mb = 1000",
    WFPY_STUB_WEIGHTS_MB=502,
    WFPY_STUB_CALL_MB=100,
)
_painted("out-of-memory-as-it-loads", WFPY_STUB_OOM="load", WFPY_STUB_WEIGHTS_MB=900)
_painted("out-of-memory", WFPY_STUB_OOM="generate", WFPY_STUB_WEIGHTS_MB=900)
_painted("no-libraries", python="bare")
_painted("weights-that-are-pickled", layout={"unet": "bin"})
_painted("weights-that-are-missing", layout={"unet": "gguf"})
_painted("released-after-its-firing", table='residency = "firing"')
_painted("a-library-that-prints", WFPY_STUB_NOISE=1)

_kept("size-it-cannot-make", {"size": "100x60"})
_kept(
    "size-the-pipeline-refuses",
    {"size": "100x60"},
    layout={"cls": "StubPipelineWithoutFactor"},
)


@request("picture-of-whole-weights")
def _whole_weights(p: Place) -> None:
    """A table that names no variant."""
    folder = p.t._pipeline(p.work / "models" / "m")
    p.project(f"[models.m]\nmodel = {json.dumps(str(folder))}\n")
    p.run(p.t._flow(p.t._illustrator(options=SMALL)))


@request("picture-that-is-blank")
def _blank(p: Place) -> None:
    """A model whose numbers overflow at one subject, then at another."""
    from wfpy import File, connect, workflow

    paint = p.t._illustrator(options=SMALL)

    @workflow(outputs={"Image": File})
    def whale() -> None:
        s, i = p.t._subjects("a whale")(), paint()
        connect(s.Out, i.Subject)
        connect(i.Image, "Image")

    p.project(p.t._folder_model(p.work), WFPY_STUB_NONFINITE="lighthouse")
    with p.one_host():
        p.run(p.t._flow(paint))
        p.run(whale)


for _fails in ("error", "value", "oom"):

    @request(f"picture-whose-decode-fails-{_fails}")
    def _decode_fails(p: Place, fails: str = _fails) -> None:
        p.project(
            p.t._folder_model(p.work), WFPY_STUB_WEIGHTS_MB=900, WFPY_STUB_CALL_MB=10,
            WFPY_STUB_DECODE_MB=10, WFPY_STUB_DECODE_FAILS=fails,
            WFPY_STUB_DECODE_FAILS_ABOVE=64 * 64,
        )  # fmt: skip
        with p.one_host():
            p.run(p.t._flow(p.t._illustrator(options={**SMALL, "size": "512x512"})))
            p.run(p.t._flow(p.t._illustrator(options=SMALL)))


@request("picture-of-each-extension")
def _extensions(p: Place) -> None:
    """Three ports of one call, each with its seed and the kind of its file."""
    from wfpy import File, Port, agent, connect, workflow

    ports = {name: Port[File](direction="out", ext=ext) for name, ext in
             (("Png", ".png"), ("Jpg", ".jpg"), ("Webp", ".webp"))}  # fmt: skip
    made = type("Triptych", (), {"Ports": type("Ports", (), ports)})
    paint = agent(prompt="a lighthouse", transport="local", model="m", options=SMALL)(made)

    @workflow(outputs={name: File for name in ports})
    def flow() -> None:
        t = paint()
        for name in ports:
            connect(getattr(t, name), name)

    p.project(p.t._folder_model(p.work))
    p.run(flow)


def _of_a_picture(p: Place, maker: Any, roles: tuple[str, ...]) -> Any:
    from wfpy import File, connect, workflow

    @workflow(inputs={role: File for role in roles}, outputs={"Image": File})
    def flow() -> None:
        r = maker()
        for role in roles:
            connect(role, getattr(r, role))
        connect(r.Image, "Image")

    return flow


@request("picture-from-a-picture")
def _image_to_image(p: Place) -> None:
    p.project(p.t._folder_model(p.work))
    given = {"Reference": p.picture(width=100, height=70)}
    with p.one_host():
        for options in ({"strength": 0.5, "steps": 10, "size": "64x48"}, {"steps": 10}):
            p.run(_of_a_picture(p, p.t._restyle(options), ("Reference",)), given)


@request("picture-from-a-picture-and-a-mask")
def _inpainting(p: Place) -> None:
    p.project(p.t._folder_model(p.work))
    given = {"Reference": p.picture(width=100, height=70), "Mask": p.picture("mask", 100, 70)}
    options = {"strength": 0.5, "steps": 10, "roles": {"Reference": "reference", "Mask": "mask"}}
    p.run(_of_a_picture(p, p.t._inpaint(options), ("Reference", "Mask")), given)


@request("picture-from-a-picture-that-is-refused")
def _references_refused(p: Place) -> None:
    """No step left by its strength, a size it cannot make, a grey picture of
    an unknown white, a file that is no picture; then one on the model kept."""
    p.project(p.t._folder_model(p.work))
    street = p.picture()
    grey = p.t._tiff(p.work / "pictures" / "wide.tif", "F", 0.5)
    text = p.work / "pictures" / "text.png"
    text.write_text("no picture")
    with p.one_host():
        for options, given in (
            ({"steps": 4, "strength": 0.1}, street),
            ({"steps": 10, "size": "100x60"}, street),
            ({"steps": 10}, grey),
            ({"steps": 10}, str(text)),
            ({"steps": 10}, street),
        ):
            p.run(_of_a_picture(p, p.t._restyle(options), ("Reference",)), {"Reference": given})


@request("pictures-one-from-another")
def _chained(p: Place) -> None:
    """Two agents of one model, the second from the first's picture: one load,
    and two forms of it."""
    p.project(p.t._folder_model(p.work))
    p.run(_chain(p, p.t._illustrator(options=SMALL), p.t._restyle({"steps": 10})))


def _chain(p: Place, first: Any, second: Any) -> Any:
    from wfpy import File, connect, workflow

    @workflow(outputs={"Image": File, "Other": File})
    def flow() -> None:
        s, i, r = p.t._subjects("a lighthouse")(), first(), second()
        connect(s.Out, i.Subject)
        connect(i.Image, r.Reference)
        connect(i.Image, "Image")
        connect(r.Image, "Other")

    return flow


for _memory in ("", "memory_mb = 700"):

    @request("pictures-of-two-models" + ("-one-at-a-time" if _memory else ""))
    def _two_models(p: Place, memory: str = _memory) -> None:
        """The second from the first's picture; with no room for both, the
        first model is released for the second."""
        from wfpy import File, Port, agent

        @agent(prompt="at dusk", transport="local", model="n", options={"steps": 10})
        class Restyle:
            class Ports:
                Reference = Port[File](direction="in", ext=".png")
                Image = Port[File](direction="out", ext=".png")

        models = p.t._folder_model(p.work, unet_mb=400) + p.t._folder_model(
            p.work, "n", unet_mb=400
        )
        p.project(models, host=memory, WFPY_STUB_WEIGHTS_MB=402)
        p.run(_chain(p, p.t._illustrator(options=SMALL), Restyle))


# Its LoRAs ---------------------------------------------------------------


def _styled(name: str, *loras: dict[str, Any], python: str = "whole", **env: Any) -> None:
    """A picture with the LoRAs, each a file made so; then one without, and
    one with them again, on the same model."""

    def run(p: Place) -> None:
        models = p.t._folder_model(p.work, unet_mb=40)
        for number, made in enumerate(loras):
            file = p.t._lora(p.work / "loras" / f"{number}.safetensors", **made)
            models += p.t._lora_table(f"style{number}", file)
        p.project(models, python=python, **env)
        names = {f"style{number}": 0.75 + number / 4 for number in range(len(loras))}
        with p.one_host():
            for weights in (names, {}, names):
                options = {**SMALL, **({"loras": weights} if weights else {})}
                p.run(p.t._flow(p.t._illustrator(options=options)))

    request(f"lora-{name}")(run)


_styled("one", {})
_styled("two", {}, {"first": 16, "layers": 8})
_styled("of-another-shape", {"features": 320})
_styled("of-another-kind", {"prefix": "lora_transformer_"})
_styled("of-another-model", {"first": 100})
_styled("that-fits-in-part", {"first": 56})
_styled("one-that-fits-then-one-that-does-not", {}, {"first": 100})
_styled("with-no-peft", {}, python="no-peft")
_styled("with-no-room", {"layers": 200}, host="memory_mb = 100", WFPY_STUB_WEIGHTS_MB=60)


@request("lora-files")
def _lora_files(p: Place) -> None:
    """A folder of one file, a folder of several with a name and without, a
    link to a file, one file under two names, and one that is not there."""
    loras = p.work / "loras"
    one = p.t._lora(loras / "one" / "style.safetensors")
    p.t._lora(loras / "several" / "a.safetensors")
    p.t._lora(loras / "several" / "b.safetensors")
    link = loras / "linked.safetensors"
    link.symlink_to(one)
    tables = {
        "folder": (one.parent, ""),
        "named": (loras / "several", 'weight_name = "b.safetensors"'),
        "several": (loras / "several", ""),
        "linked": (link, ""),
        "file": (one, ""),
        "gone": (loras / "gone.safetensors", ""),
    }
    text = "".join(p.t._lora_table(name, *table) for name, table in tables.items())
    p.project(p.t._folder_model(p.work) + text)
    with p.one_host():
        for names in (
            ["folder"], ["named"], ["linked"], ["file", "linked"], ["several"], ["gone"],
            ["file", "named"],
        ):  # fmt: skip
            options = {**SMALL, "loras": {name: 1.0 for name in names}}
            p.run(p.t._flow(p.t._illustrator(options=options)), allow_missing_models=True)


@request("lora-of-two-agents")
def _lora_of_two(p: Place) -> None:
    """Two agents of one model name one file by two names, at two weights."""
    file = p.t._lora(p.work / "loras" / "style.safetensors")
    tables = p.t._lora_table("style", file) + p.t._lora_table("same", file.parent)
    p.project(p.t._folder_model(p.work) + tables)
    first = p.t._illustrator(options={**SMALL, "loras": {"style": 1}})
    p.run(_chain(p, first, p.t._restyle({"steps": 10, "loras": {"same": 0.5}})))


for _case, _leave in (("fetched", "[loras.style]\ndownload = true\n"), ("with-no-leave", "")):

    @request(f"lora-of-the-hub-{_case}")
    def _hub_lora(p: Place, leave: str = _leave) -> None:
        """Then a run without the leave, from the cache; and the commands."""
        p.t._publish_lora(p.work, "org/style")
        table = '[loras.style]\nmodel = "org/style"\n'
        p.project(p.t._folder_model(p.work) + table, user=leave)
        flow = p.t._flow(p.t._illustrator(options={**SMALL, "loras": {"style": 1}}))
        p.run(flow)
        p.run(flow, allow_missing_models=True)
        p.wfpy("models", "list", "--check", "--json")
        p.wfpy("models", "pull", "--lora", "style")
        p.project(p.t._folder_model(p.work) + table)
        p.run(flow)


@request("lora-of-the-hub-of-several-files")
def _hub_lora_of_several(p: Place) -> None:
    """One is named, then none is."""
    p.t._publish_lora(p.work, "org/two")
    files = p.work / "hub" / "org--two" / "files"
    p.t._lora(files / "b.safetensors")
    tables = (
        '[loras.named]\nmodel = "org/two"\nweight_name = "b.safetensors"\n'
        '[loras.open]\nmodel = "org/two"\n'
    )
    grants = "[loras.named]\ndownload = true\n[loras.open]\ndownload = true\n"
    p.project(p.t._folder_model(p.work) + tables, user=grants)
    with p.one_host():
        for name in ("named", "open", "named"):
            flow = p.t._flow(p.t._illustrator(options={**SMALL, "loras": {name: 1}}))
            p.run(flow, allow_missing_models=True)
    p.wfpy("models", "pull", "--lora", "open")


@request("lora-of-the-hub-with-no-file")
def _hub_lora_of_none(p: Place) -> None:
    """What its repository has is no LoRA's file: fetched, and still not here."""
    p.t._publish_lora(p.work, "org/none")
    (p.work / "hub" / "org--none" / "files" / "pytorch_lora_weights.safetensors").unlink()
    tables = '[loras.none]\nmodel = "org/none"\n'
    p.project(p.t._folder_model(p.work) + tables, user="[loras.none]\ndownload = true\n")
    flow = p.t._flow(p.t._illustrator(options={**SMALL, "loras": {"none": 1}}))
    p.run(flow)
    p.run(flow, allow_missing_models=True)
    p.wfpy("models", "pull", "--lora", "none")


# Where a model is ----------------------------------------------------------


for _case, _layout, _leave in (
    ("fetched", {}, True),
    ("with-no-leave", {}, False),
    ("gated", {"gated": True}, True),
    ("with-code", {"code": "pipeline.py"}, True),
    ("pickled", {"unet": "bin"}, True),
):

    @request(f"model-of-the-hub-{_case}")
    def _hub_model(p: Place, layout: Any = _layout, leave: bool = _leave) -> None:
        """A run, one that lets a missing model pass, then one from the cache."""
        p.t._publish(p.work, "org/m", **layout)
        p.project('[models.m]\nmodel = "org/m"\nvariant = "fp16"\n', download=leave)
        flow = p.t._flow(p.t._illustrator(options=SMALL))
        p.run(flow)
        p.run(flow, allow_missing_models=True)


for _case, _table, _env in (
    ("offload-on-the-cpu", 'offload = "model"\n', {"host": 'device = "cpu"'}),
    ("with-no-cuda", "", {"host": 'device = "cuda"', "WFPY_STUB_CUDA": 0}),
):

    @request(f"model-of-the-hub-{_case}")
    def _hub_model_refused(p: Place, table: str = _table, env: Any = _env) -> None:
        """One that its host cannot run, and that the run may download."""
        p.t._publish(p.work, "org/m")
        p.project(f'[models.m]\nmodel = "org/m"\nvariant = "fp16"\n{table}', download=True, **env)
        p.run(p.t._flow(p.t._illustrator(options=SMALL)))


@request("model-in-a-folder-that-is-none")
def _no_folder(p: Place) -> None:
    empty = p.work / "models" / "empty"
    empty.mkdir(parents=True)
    tables = f"[models.m]\nmodel = {json.dumps(str(empty))}\n"
    p.project(tables)
    p.run(p.t._flow(p.t._illustrator(options=SMALL)), allow_missing_models=True)


# Videos --------------------------------------------------------------------


def _filmed(
    name: str,
    options: dict[str, Any] | None = None,
    *,
    exts: tuple[str, ...] = (".mp4",),
    layout: dict[str, Any] | None = None,
    table: str = "",
    python: str = "whole",
    again: dict[str, Any] | None = None,
    reference: bool = False,
    **env: Any,
) -> None:
    """A video of a text, or of a picture too; ``again`` are the options of a
    second one, on the model the first left loaded."""

    def run(p: Place) -> None:
        from wfpy import File, Port, agent, connect, workflow

        named = {k: getattr(p.t, v) if isinstance(v, str) and v.startswith("WAN_") else v
                 for k, v in (layout or {}).items()}  # fmt: skip
        named = {**named.pop("configs", {}), **named}
        p.project(p.t._video_model(p.work, table=table, **named), python=python, **env)

        def flow(asked: dict[str, Any]) -> Any:
            if not reference:
                return p.t._video_flow(p.t._director(exts=exts, options=asked), exts)
            ports = {"First": Port[File](direction="in", ext=".png"),
                     "Video": Port[File](direction="out", ext=exts[0])}  # fmt: skip
            made = type("Move", (), {"Ports": type("Ports", (), ports)})
            move = agent(prompt="slow pan", transport="local", model="v", options=asked)(made)

            @workflow(inputs={"First": File}, outputs={"Video": File})
            def film() -> None:
                m = move()
                connect("First", m.First)
                connect(m.Video, "Video")

            return film

        given = {"First": p.picture(width=96, height=64)} if reference else None
        with p.one_host():
            for asked in ({**SHORT, **(options or {})}, again):
                if asked is not None:
                    p.run(flow(asked), given, allow_missing_models=True)

    request(f"video-{name}")(run)


_filmed("plain")
_filmed("options", {"steps": 3, "guidance": 5.0, "fps": 12, "seed": 9, "negative_prompt": "blur"})
_filmed("two-ports", {"steps": 2}, exts=(".mp4", ".gif"))
_filmed("negative-prompt-unused", {"guidance": 1.0, "negative_prompt": "blur"})
_filmed("extra-of-the-engine", {"extra": {"num_videos_per_prompt": 2}})
_filmed("frames-it-does-not-make", {"frames": 10}, again={**SHORT, "frames": 5})
_filmed("size-it-cannot-make", {"size": "100x60"}, exts=(".gif",), again=SHORT)
_filmed("not-tiled", {"vae_tiling": False})
_filmed("not-tiled-out-of-memory", {"vae_tiling": False}, again=SHORT,
        WFPY_STUB_UNTILED_DECODE="oom")  # fmt: skip
_filmed("vae-that-cannot-tile", layout={"cls": "StubVideoPipelineWithoutTiling"},
        table="vae_tiling = true", again={**SHORT, "vae_tiling": True})  # fmt: skip
for _cls in ("WanPipeline", "LTXPipeline", "LTX2Pipeline", "SanaVideoPipeline",
             "HunyuanVideo15Pipeline"):  # fmt: skip
    _filmed(f"of-{_cls}", layout={"cls": _cls}, again={**SHORT, "frames": 10, "fps": 12})
_filmed("of-StableVideoDiffusionPipeline", layout={"cls": "StableVideoDiffusionPipeline"})
_filmed("shift", {"shift": 8.0}, exts=(".gif", ".gif"),
        layout={"cls": "WanPipeline", "configs": "WAN_T2V"}, again=SHORT)  # fmt: skip
_filmed("a-part-at-its-own-dtype", layout={"cls": "WanPipeline", "configs": "WAN_T2V"},
        table='dtype = { default = "float16", vae = "float32" }')  # fmt: skip
_filmed("a-part-that-takes-none", table='dtype = { default = "float16", vae = "float32" }')
_filmed("from-a-picture", layout={"cls": "CogVideoXImageToVideoPipeline"}, reference=True)
_filmed("from-a-picture-by-a-model-of-text", layout={"cls": "WanPipeline", "configs": "WAN_TI2V"},
        reference=True, again=SHORT)  # fmt: skip
_filmed("from-a-picture-it-does-not-take", layout={"cls": "WanPipeline", "configs": "WAN_T2V"},
        reference=True)  # fmt: skip
_filmed("with-no-ffmpeg", python="no-video")
_filmed("gif-with-no-ffmpeg", exts=(".gif",), python="no-video")
_filmed("still", {"fps": 8}, exts=(".gif",), again={**SHORT, "fps": 120}, WFPY_STUB_STILL_VIDEO=1)
_filmed("blank", WFPY_STUB_NONFINITE="waves", again=SHORT)
_filmed("with-no-sentencepiece", python="no-sentencepiece")
for _fails in ("before", "step", "step-value", "decode", "decode-value"):
    _filmed(f"that-fails-{_fails}", {"steps": 3, "frames": 17}, again=SHORT,
            WFPY_STUB_VIDEO_FAILS=_fails, WFPY_STUB_VIDEO_FAILS_ABOVE=9)  # fmt: skip


# Sounds --------------------------------------------------------------------


def _heard(
    name: str,
    options: dict[str, Any] | None = None,
    *,
    exts: tuple[str, ...] = (".wav",),
    python: str = "whole",
    again: dict[str, Any] | None = None,
    layout: dict[str, Any] | None = None,
    **env: Any,
) -> None:
    def run(p: Place) -> None:
        settings = {"IMAGEIO_FFMPEG_EXE": p.s.FFMPEG, **env}
        p.project(p.s._audio_model(p.work, **(layout or {})), python=python, **settings)
        with p.one_host():
            for asked in ({"steps": 2, "seconds": 0.5, **(options or {})}, again):
                if asked is not None:
                    flow = p.s._sound_flow(p.s._sound_agent(exts=exts, options=asked), exts)
                    p.run(flow, allow_missing_models=True)

    request(f"sound-{name}")(run)


_QUIET = {"steps": 1, "seconds": 0.25}
_heard("plain")
_heard("options", {"guidance": 6.5, "seed": 40, "negative_prompt": "Low quality."})
_heard("of-each-extension", exts=(".wav", ".flac", ".mp3", ".ogg"))
_heard("with-no-ffmpeg", exts=(".mp3",), python="no-video", again=_QUIET, IMAGEIO_FFMPEG_EXE="")
_heard("as-long-as-it-makes", {"seconds": 47.5})
_heard("longer-than-it-makes", {"seconds": 60}, again=_QUIET)
_heard("silent", WFPY_STUB_SOUND="silence", again=_QUIET)
_heard("that-is-no-number", WFPY_STUB_SOUND="nan", again=_QUIET)
_heard("out-of-memory", WFPY_STUB_OOM="generate", again=_QUIET)
_heard("negative-prompt-unused", {"guidance": 1.0, "negative_prompt": "Low quality."})
_heard("with-no-torchsde", python="no-torchsde")


# What an agent asks of the wrong model, and a stop ---------------------------


@request("agents-of-the-wrong-model")
def _wrong_model(p: Place) -> None:
    """Each kind of agent on a model of each other kind."""
    models = p.t._folder_model(p.work) + p.t._video_model(p.work) + p.s._audio_model(p.work)
    p.project(models)
    for model in ("v", "sao"):
        p.run(p.t._flow(p.t._illustrator(model, options=SMALL)), allow_missing_models=True)
    for model in ("m", "sao"):
        p.run(p.t._video_flow(p.t._director(model, options=SHORT)), allow_missing_models=True)
    for model in ("m", "v"):
        flow = p.s._sound_flow(p.s._sound_agent(model, options=_QUIET))
        p.run(flow, allow_missing_models=True)


@request("stopped-picture")
def _stopped_picture(p: Place) -> None:
    with p.stopped_at_a_step() as settings:
        p.project(p.t._folder_model(p.work), **settings)
        with p.one_host():
            p.run(p.t._flow(p.t._illustrator(options={**SMALL, "steps": 50})))
            p.run(p.t._flow(p.t._illustrator(options=SMALL)))


@request("stopped-video")
def _stopped_video(p: Place) -> None:
    exts = (".mp4", ".gif")
    with p.stopped_at_a_step() as settings:
        p.project(p.t._video_model(p.work), **settings)
        with p.one_host():
            for steps in (50, 1):
                options = {**SHORT, "steps": steps}
                p.run(p.t._video_flow(p.t._director(exts=exts, options=options), exts))


@request("stopped-sound")
def _stopped_sound(p: Place) -> None:
    with p.stopped_at_a_step() as settings:
        p.project(p.s._audio_model(p.work), **settings)
        with p.one_host():
            for steps in (50, 1):
                options = {"steps": steps, "seconds": 0.5}
                p.run(p.s._sound_flow(p.s._sound_agent(options=options)))


# The commands, and what an editor is told ------------------------------------


@request("commands-on-the-models")
def _commands(p: Place) -> None:
    """``models list --check``, ``needed``, ``pull``, ``search`` and
    ``inspect`` of a model of each place, as text and as JSON."""
    p.t._publish(p.work, "org/m")
    folder = p.t._folder_model(p.work, "here")
    p.project(f'[models.m]\nmodel = "org/m"\nvariant = "fp16"\n{folder}')
    flow = Path(p.source)
    flow.write_text(
        p.s.SOUND_FLOW.replace("sao", "m")
        .replace(".wav", ".png")
        .replace('options={"seconds": 2}', 'options={"steps": 2}')
    )
    for argv in (
        ["models", "list"], ["models", "list", "--check"], ["models", "needed", str(flow)],
        ["models", "needed", str(flow), "--json", "--sizes"], ["models", "pull", "m"],
        ["models", "list", "--check", "--json"], ["models", "needed", str(flow), "--json"],
        ["models", "pull", "--discard", "m"], ["models", "search", "m"],
        ["models", "search", "m", "--json"], ["models", "inspect", "org/m"],
        ["models", "inspect", "org/m", "--json"],
    ):  # fmt: skip
        p.settled()
        p.wfpy(*argv)


@request("commands-on-the-engines")
def _engines_said(p: Place) -> None:
    """``engines list``, and ``engines check`` of an engine that ``engines
    new`` wrote."""
    p.project("")
    for argv in (
        ["engines", "list"], ["engines", "list", "--json"], ["engines", "new", "tones"],
        ["engines", "check", "tones"], ["engines", "check", "tones", "--json"],
        ["engines", "check", "diffusers"], ["engines", "check", "diffusers", "--json"],
    ):  # fmt: skip
        p.wfpy(*argv)


@request("settings-that-are-refused")
def _settings(p: Place) -> None:
    """A value no table of a model takes, in a table that defines one and in
    one that only limits it; and one the command line does not."""
    folder = json.dumps(str(p.t._pipeline(p.work / "models" / "m")))
    for key in (
        'dtype = "half"', 'dtype = { vae = "half" }', 'dtype = { "a b" = "float16" }',
        "dtype = 16", 'offload = "disk"', "vae_tiling = 1", 'colour = "red"',
    ):  # fmt: skip
        for table in (f"[models.m]\nmodel = {folder}\n{key}\n", f"[models.m]\n{key}\n"):
            p.project(table)
            p.run(p.t._flow(p.t._illustrator(options=SMALL)))
    p.project("")
    for dtype in ("half", "auto", "vae=half", "a b=float16"):
        p.wfpy("models", "inspect", "org/m", "--dtype", dtype)


@request("arguments-the-engine-sets")
def _owned(p: Place) -> None:
    """Each argument of a pipeline's call that ``extra`` may not give, asked
    by an agent of each kind."""
    names = (
        "prompt negative_prompt width height num_inference_steps guidance_scale strength image "
        "mask_image num_images_per_prompt generator output_type return_dict "
        "callback_on_step_end callback_on_step_end_tensor_inputs callback callback_steps "
        "num_frames frames frame_rate num_videos_per_prompt num_waveforms_per_prompt "
        "audio_end_in_s audio_length_in_s audio_duration_s audio_duration duration eta"
    )
    options = {"extra": dict.fromkeys(names.split(), 1)}
    p.project(p.t._folder_model(p.work))
    p.run(p.t._flow(p.t._illustrator(options=options)))
    p.run(p.t._video_flow(p.t._director("m", options=options)))
    p.run(p.s._sound_flow(p.s._sound_agent("m", options=options)))


@request("feature-of-the-sidecar")
def _feature(p: Place) -> None:
    from wfpy import sidecar

    p.ended.append(sidecar.features()["agentTransports"])


@request("classes-that-are-refused")
def _refused_classes(p: Place) -> None:
    """What ``@agent`` says of options no engine takes, as the class is made."""
    for ext, options in (
        (".png", {"steps": 0}), (".png", {"frames": 3}), (".png", {"seconds": 2}),
        (".png", {"no": 1}), (".png", {"extra": {"width": 3}}), (".mp4", {"sampler": "euler"}),
        (".mp4", {"loras": {"a": 1}}), (".wav", {"size": "64x64"}), (".png", {"size": "9x"}),
        (".png", {"loras": {"a": 9}}), (".png", {"shift": 0}), (".wav", {"seconds": 601}),
    ):  # fmt: skip
        try:
            p.t._director(exts=(ext,), options=options)
        except Exception as exc:  # noqa: BLE001 - written down
            p.ended.append({"refused": f"{type(exc).__name__}: {exc}"})
        else:
            p.ended.append({"taken": options})


# ── What is written down ────────────────────────────────────────────────


_TIMES = {
    "agoS",
    "idleS",
    "ms",
    "at",
    "startedAt",
    "finishedAt",
    "lookedAt",
    "bytesPerSecond",
    "secondsLeft",
}
_PROCESSES = {"pid", "hostPid", "workerPid"}
_HEX = re.compile(r"(?<![0-9a-zA-Z])[0-9a-f]{16,64}(?![0-9a-zA-Z])")
#: A time in a line. The length of a sound (``1.5 s, 44100 Hz``) is none.
_TOOK = re.compile(r"\b\d[\d.,]*( ?)(ms|s)\b(?!, \d+ Hz)")
_RATE = re.compile(r"\b[\d.,]+ [KMG]?B/s")
_DRAWN = re.compile(r"/(tmp|wfpy-hub-)[a-z0-9_]{8}(?=/|$)")
_STAMP = re.compile(r"\d{4}-\d\d-\d\d[T ]\d\d:\d\d:\d\d(?:[.,]\d+)?(?:[+-]\d\d:\d\d|Z)?")
#: Said of a process that took a second or more.
_SLOW_START = re.compile(r": started the process of \S+ in <s>$")
_FRAMES = re.compile(r"(Traceback \(most recent call last\):\n)(?:[ \t].*\n|\n)+")


class _Same:
    """The one way a value is written: without what is of the machine."""

    def __init__(self, work: Path) -> None:
        places = {
            str(work): "<work>",
            str(work.parent): "<recording>",
            str(REPOSITORY): "<repository>",
        }
        self.places = sorted(places.items(), key=lambda pair: -len(pair[0]))
        self.numbers: dict[str, dict[str, str]] = {"process": {}, "id": {}}

    def number(self, kind: str, value: str) -> str:
        known = self.numbers[kind]
        return known.setdefault(value, f"<{kind} {len(known) + 1}>")

    def text(self, said: str) -> str:
        for path, name in self.places:
            said = said.replace(path, name)
        said = _FRAMES.sub(r"\1<frames>\n", said)
        said = _STAMP.sub("<time>", said)
        said = _HEX.sub(lambda found: self.number("id", found[0]), said)
        said = re.sub(r"\bpid[ =](\d+)", lambda f: self.number("process", f[1]), said)
        said = _DRAWN.sub(r"/\1<drawn>", _RATE.sub("<rate>", said))
        return _TOOK.sub(r"<\2>", said)

    def value(self, value: Any, key: str = "") -> Any:
        if isinstance(value, dict):
            # An event's `seconds` is how long something took; a sound's is
            # its length.
            if "seconds" in value and ("event" in value or "type" in value):
                value = {**value, "seconds": "<s>"}
            return {self.text(str(k)): self.value(v, str(k)) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [self.value(v, key) for v in value]
        if isinstance(value, str):
            return "<time>" if key in _TIMES else self.text(value)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            if key in _PROCESSES:
                return self.number("process", str(value))
            if key == "line":
                return "<line>"
            if key in _TIMES or key.endswith("Ms"):
                return "<ms>"
        return value

    def file(self, path: Path) -> dict[str, Any]:
        """A file by what is in it: a PNG by its chunks, whose text has the
        folder's path and whose sums are of that text, any other by its bytes
        with the path taken out."""
        data = path.read_bytes()
        if data[:8] == b"\x89PNG\r\n\x1a\n":
            chunks: list[Any] = []
            at = 8
            while at < len(data):
                (length,) = struct.unpack(">I", data[at : at + 4])
                kind, body = data[at + 4 : at + 8].decode(), data[at + 8 : at + 8 + length]
                shown = self.text(body.decode("latin-1")) if kind == "tEXt" else _sum(body)
                chunks.append([kind, shown])
                at += 12 + length
            return {"png": chunks}
        for place, name in self.places:
            data = data.replace(place.encode(), name.encode())
        return {"bytes": len(data), "sha256": _sum(data)}


def _sum(data: bytes) -> str:
    return "sha256:" + hashlib.sha256(data).hexdigest()[:12]


def _written(work: Path, said: dict[str, Any], out: str, err: str) -> dict[str, Any]:
    same = _Same(work)
    log = work / "stub.jsonl"
    calls = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
    library: dict[str, list[Any]] = {}
    for call in calls:
        if call["event"] == "torch.cuda.empty_cache" and not call["reserved_mb"]:
            continue
        process = same.number("process", str(call.pop("pid", "")))
        library.setdefault(process, []).append(same.value(call))
    runs = sorted((work / "out").glob("r*/run.wf-run.json"))
    made = sorted(f for f in (work / "out").rglob("*") if f.is_file() and not f.is_symlink()
                  and f.suffix in _MEDIA)  # fmt: skip
    hosts = [json.loads(line) for line in said["hosts"]]
    return {
        "asked": [same.value(json.loads(line)) for line in said["asked"]],
        "hosts": [same.value(line) for line in hosts if line.get("event") != "downloading"],
        "library": library,
        "events": [
            same.value(event)
            for event in said["events"]
            if event["type"] != "agent.generation.downloading"
        ],
        "lines": {
            "out": [line for line in same.text(out).splitlines() if not _SLOW_START.search(line)],
            "err": same.text(err).splitlines(),
        },
        "ended": same.value(said["ended"]),
        "records": {run.parent.name: same.value(json.loads(run.read_text())) for run in runs},
        "files": {str(f.relative_to(work / "out")): same.file(f) for f in made},
    }


_MEDIA = (".png", ".jpg", ".jpeg", ".webp", ".mp4", ".gif", ".wav", ".flac", ".mp3", ".ogg")


# ── The recording ───────────────────────────────────────────────────────


def _here(name: str, work: Path, pythons: dict[str, str]) -> None:
    """One request, in a process of its own."""
    # A recorder that a script puts in the background ignores SIGINT, and so
    # would this process, which one request sends a Ctrl-C.
    signal.signal(signal.SIGINT, signal.default_int_handler)
    sys.path[:0] = [str(TESTS), str(REPOSITORY / "tests")]
    place = Place(work, pythons)
    TAP.fit()
    os.chdir(work / "at")
    try:
        REQUESTS[name](place)
    finally:
        said = {"asked": TAP.asked, "hosts": TAP.hosts, "events": TAP.events,
                "ended": place.ended}  # fmt: skip
        (work / "said.json").write_text(json.dumps(said, default=str))


def _record_one(
    name: str, work: Path, pythons: dict[str, str], path: list[str], folder: Path
) -> str:
    for made in (work, work / "at", work / "home", work / "tmp"):
        made.mkdir()
    of_ours = ("WFPY_", "WF_", "HF_", "HUGGINGFACE_", "XDG_", "PYTEST_")
    env = {k: v for k, v in os.environ.items() if not k.startswith(of_ours)}
    env.update(
        HOME=str(work / "home"), XDG_CONFIG_HOME=str(work / "config"), TMPDIR=str(work / "tmp"),
        PYTHONPATH=os.pathsep.join(path), PYTHONUNBUFFERED="1", COLUMNS="100",
    )  # fmt: skip
    out, err = work / "out.txt", work / "err.txt"
    with open(out, "w") as says, open(err, "w") as warns:
        status = subprocess.run(
            [sys.executable, __file__, "_here", name, str(work), json.dumps(pythons)],
            env=env, stdin=subprocess.DEVNULL, stdout=says, stderr=warns, timeout=REQUEST_S,
        ).returncode  # fmt: skip
    if not (work / "said.json").exists():
        return f"{name}: not recorded, status {status}\n{err.read_text()[-2000:]}"
    said = json.loads((work / "said.json").read_text())
    found = {"status": status, **_written(work, said, out.read_text(), err.read_text())}
    text = json.dumps(found, indent=1, ensure_ascii=False)
    (folder / f"{name}.json").write_text(text + "\n", encoding="utf-8")
    return "" if status == 0 else f"{name}: ended with status {status}"


def _named(words: list[str]) -> list[str]:
    return [name for name in REQUESTS if not words or any(word in name for word in words)]


@contextlib.contextmanager
def _root(kept: Path | None) -> Iterator[Path]:
    """Where the projects of the requests are made. Its name is of one
    length, so that a path in a file takes as many bytes each time."""
    if kept is None:
        with tempfile.TemporaryDirectory(prefix="wfpy-record-") as made:
            yield Path(os.path.realpath(made))
    else:
        kept.mkdir(exist_ok=True)
        yield Path(os.path.realpath(tempfile.mkdtemp(prefix="wfpy-record-", dir=kept)))


def record(folder: Path, words: list[str], jobs: int, kept: Path | None) -> int:
    folder.mkdir()
    sys.path[:0] = [str(TESTS), str(REPOSITORY / "tests")]
    import engine_package
    from test_generation_diffusers import _venv

    names, faults = _named(words), []
    with _root(kept) as root:
        (root / "pythons").mkdir()
        pythons = {
            name: _venv(root / "pythons" / name, **{"stubs": True, **lacks})
            for name, lacks in PYTHONS.items()
        }
        path = [*engine_package.paths_with(root / "site"), str(REPOSITORY / "src")]
        with concurrent.futures.ThreadPoolExecutor(jobs) as pool:
            ran = {
                pool.submit(_record_one, name, root / f"{number:03}", pythons, path, folder): name
                for number, name in enumerate(names)
            }
            for done in concurrent.futures.as_completed(ran):
                try:
                    fault = done.result()
                except Exception as exc:  # noqa: BLE001 - said, and the others go on
                    fault = f"{ran[done]}: {type(exc).__name__}: {exc}"
                if fault:
                    faults.append(fault)
    print(f"{len(names)} requests, {len(list(folder.glob('*.json')))} recorded in {folder}")
    for fault in faults:
        print(fault)
    return 1 if faults else 0


def differences(before: Path, after: Path, without: list[str]) -> dict[str, list[str]]:
    """Each request whose file differs, with the lines of the difference."""
    found: dict[str, list[str]] = {}
    for name in sorted({f.stem for folder in (before, after) for f in folder.glob("*.json")}):
        sides = []
        for folder in (before, after):
            file = folder / f"{name}.json"
            said = json.loads(file.read_text(encoding="utf-8")) if file.exists() else None
            sides.append(said and {k: v for k, v in said.items() if k not in without})
        if sides[0] == sides[1]:
            continue
        if None in sides:
            found[name] = [f"it is in {before if sides[1] is None else after} alone"]
            continue
        lines = [json.dumps(s, indent=1, ensure_ascii=False).splitlines() for s in sides]
        found[name] = list(difflib.unified_diff(*lines, "before", "after", lineterm="", n=2))
    return found


def compare(before: Path, after: Path, without: list[str], most: int) -> int:
    count = len(list(before.glob("*.json")))
    if not count:
        print(f"{before} holds no recording")
        return 1
    found = differences(before, after, without)
    for name, lines in found.items():
        print(f"── {name}")
        print("\n".join(line[:400] for line in lines[:most]))
        if len(lines) > most:
            print(f"({len(lines) - most} more lines)")
    left = f", {' and '.join(without)} left out" if without else ""
    print(f"{count} requests compared{left}: " + (f"{len(found)} differ" if found else "all equal"))
    return 1 if found else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").partition("\n\n")[0])
    does = parser.add_subparsers(dest="does", required=True)
    records = does.add_parser("record", help="write a recording into a new folder")
    records.add_argument("folder", type=Path)
    records.add_argument("--only", nargs="*", default=[], metavar="WORD")
    records.add_argument("--jobs", type=int, default=4, help="requests at a time")
    records.add_argument(
        "--work", type=Path, help="keep each request's project and runs in a folder made here"
    )
    compares = does.add_parser("compare", help="say what differs between two recordings")
    compares.add_argument("before", type=Path)
    compares.add_argument("after", type=Path)
    compares.add_argument("--without", nargs="*", default=[], choices=PARTS)
    compares.add_argument("--lines", type=int, default=40, help="of each difference")
    does.add_parser("list", help="name the requests")
    here = does.add_parser("_here")
    for name in ("name", "work", "pythons"):
        here.add_argument(name)
    args = parser.parse_args()
    if args.does == "record":
        return record(args.folder.resolve(), args.only, args.jobs, args.work)
    if args.does == "compare":
        return compare(args.before, args.after, args.without, args.lines)
    if args.does == "_here":
        _here(args.name, Path(args.work), json.loads(args.pythons))
        return 0
    print("\n".join(REQUESTS))
    return 0


if __name__ == "__main__":
    sys.exit(main())
