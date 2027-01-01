"""What wfpy does around every engine, in the process that runs it: the
memory of a load and of a generation that failed given back, a generation's
figure, PyTorch out of memory said in one code, and the pattern of an
engine's unfinished downloads.

The engine here is a few lines, and its PyTorch a count of megabytes, with a
cache as the real one keeps: no process, no library, no network.
"""

from __future__ import annotations

import io
import json
import os
import signal
import subprocess
import sys
import threading
import types
import weakref
from pathlib import Path
from typing import Any, Callable, Iterator

import pytest

from wfpy import _model_host as host_program
from wfpy import _model_host_client as client

MIB = 1024 * 1024


class OutOfMemoryError(RuntimeError):
    """As PyTorch's, a subclass of RuntimeError."""


class _Tensor:
    pass


class _Torch(types.SimpleNamespace):
    """A PyTorch that counts: a tensor's memory goes to the cache when the
    last reference to it goes, a new one takes the cache first, and
    ``empty_cache`` gives the cache back. In megabytes; asked in bytes."""

    def __init__(self, total: int = 10_000) -> None:
        self.allocated = self.reserved = self.top = self.top_reserved = 0
        self.total = total
        #: What another program has of the device.
        self.elsewhere = 0
        self.emptied: list[int] = []
        both = {"empty_cache": self._empty}
        super().__init__(
            OutOfMemoryError=OutOfMemoryError,
            cuda=types.SimpleNamespace(
                reset_peak_memory_stats=self._reset,
                memory_allocated=lambda device: self.allocated * MIB,
                memory_reserved=lambda device: self.reserved * MIB,
                max_memory_allocated=lambda device: self.top * MIB,
                max_memory_reserved=lambda device: self.top_reserved * MIB,
                mem_get_info=lambda device: (
                    (self.total - self.reserved - self.elsewhere) * MIB,
                    self.total * MIB,
                ),
                **both,
            ),
            mps=types.SimpleNamespace(
                driver_allocated_memory=lambda: self.reserved * MIB,
                current_allocated_memory=lambda: self.allocated * MIB,
                **both,
            ),
        )

    def tensor(self, mb: int) -> _Tensor:
        made = _Tensor()
        self.allocated += mb
        self.reserved = max(self.reserved, self.allocated)
        self.top = max(self.top, self.allocated)
        self.top_reserved = max(self.top_reserved, self.reserved)
        weakref.finalize(made, self._freed, mb)
        return made

    def _freed(self, mb: int) -> None:
        self.allocated -= mb

    def _reset(self, device: str) -> None:
        self.top, self.top_reserved = self.allocated, self.reserved

    def _empty(self) -> None:
        self.reserved = self.allocated
        self.emptied.append(self.reserved)


class _Small(host_program.Engine):
    """An engine whose load and generation are the test's functions."""

    name = "small"

    def __init__(self, torch: _Torch, device: str) -> None:
        self._torch = torch
        self.device = device
        self.loads: Callable[[], Any] = lambda: None
        self.generates: Callable[[Callable[[int, int], None]], None] = lambda on_step: None

    def torch(self) -> Any:
        return self._torch

    def room_device(self, host: Any) -> tuple[Any, str]:
        return self._torch, self.device

    def load(self, request: dict[str, Any], job: Any) -> Any:
        self.loads()
        weights = self._torch.tensor(500)
        return types.SimpleNamespace(
            weights=weights, device=self.device, device_weights_mb=500, call_mb=None, kind="image"
        )

    def generate(self, model: Any, request: Any, cancel: Any, on_step: Any) -> dict[str, Any]:
        self.generates(on_step)
        return {"outputs": []}


class _Bench:
    """A worker's requests, run in the test: each reply as it is sent."""

    def __init__(self, device: str, **settings: Any) -> None:
        self.torch = _Torch()
        self.engine = _Small(self.torch, device)
        self.out = io.StringIO()
        self.host = host_program._WorkerHost(self.out)
        self.host.context_mb = 0
        for name, value in settings.items():
            setattr(self.host, name, value)

    def ask(self, op: str, **request: Any) -> dict[str, Any]:
        asked = host_program.Request(1, op)
        host_program._worker_run(
            self.host, self.engine, {1: asked}, op, 1, {"request": {"name": "m", **request}}
        )
        return dict(json.loads(self.out.getvalue().splitlines()[-1]))


def _raise(torch: _Torch, how: str) -> None:
    """Raise ``how`` with 300 MB in the frame that raises, and in an error's
    it was raised in."""
    held = torch.tensor(300)
    if how == "refused":
        raise host_program.HostError("unsupported-pipeline", "no such class")
    if how == "refused in a handler":
        try:
            raise KeyError("part")
        except KeyError as exc:
            raise host_program.HostError("failed", "no part") from exc
    if how == "cancelled":
        raise host_program.Cancelled()
    if how == "out of memory":
        raise OutOfMemoryError("CUDA out of memory")
    raise OSError(f"disk full, {held}")


WAYS = ["refused", "refused in a handler", "cancelled", "out of memory", "any other error"]


@pytest.mark.parametrize("device", ["cuda:0", "mps"])
@pytest.mark.parametrize("how", WAYS)
def test_a_load_that_failed_gives_its_memory_back(device: str, how: str) -> None:
    """Whatever the refusal: before it was said by out of memory and by the
    library's own errors only."""
    bench = _Bench(device)
    bench.engine.loads = lambda: _raise(bench.torch, how)
    code = bench.ask("load")["error"]["code"]
    assert code == {
        "refused": "unsupported-pipeline",
        "cancelled": "cancelled",
        "out of memory": "out-of-memory",
    }.get(how, "failed")
    assert (bench.torch.allocated, bench.torch.reserved) == (0, 0)


@pytest.mark.parametrize("how", WAYS)
def test_a_generation_that_failed_leaves_the_next_ones_figure_its_own(how: str) -> None:
    """On a Mac the figure is what the driver holds more than before the
    call: a cache left by a generation that made nothing would leave the next
    one, which takes the same blocks, a figure of nothing, and the run would
    say that two models fit where they do not."""
    bench = _Bench("mps")
    bench.ask("load")
    bench.engine.generates = lambda on_step: _raise(bench.torch, how)
    assert not bench.ask("generate")["ok"]
    assert bench.torch.reserved == bench.torch.allocated == 500
    bench.engine.generates = lambda on_step: bench.torch.tensor(300) and None
    reply = bench.ask("generate")
    assert (reply["peakMb"], reply["figures"]["callMb"]) == (800, 300)


@pytest.mark.parametrize("settings, given", [({}, False), ({"memory_mb": 5000}, True)])
def test_on_cuda_a_failed_generation_gives_its_cache_back_as_any_other_does(
    settings: dict[str, Any], given: bool
) -> None:
    """Under ``memory_mb`` after every generation, else kept for the next."""
    bench = _Bench("cuda:0", **settings)
    bench.ask("load")
    bench.engine.generates = lambda on_step: _raise(bench.torch, "refused")
    bench.ask("generate")
    assert bench.torch.reserved == (500 if given else 800)


def test_a_device_that_answers_no_more_does_not_hide_why_a_generation_failed() -> None:
    bench = _Bench("cuda:0")
    bench.ask("load")

    def generates(on_step: Any) -> None:
        bench.torch.cuda.mem_get_info = None
        raise host_program.HostError("failed", "the writer went")

    bench.engine.generates = generates
    assert bench.ask("generate")["error"]["message"] == "the writer went"


def test_a_failed_generation_past_the_budget_leaves_the_next_one_within_it() -> None:
    """What it held past ``headroom_mb`` goes back, or the next generation,
    small, would be said to be past it too."""
    bench = _Bench("cuda:0", headroom_mb=9300)
    bench.ask("load")
    bench.engine.generates = lambda on_step: _raise(bench.torch, "refused")
    bench.ask("generate")
    bench.engine.generates = lambda on_step: bench.torch.tensor(100) and None
    assert "overBudget" not in bench.ask("generate")


@pytest.mark.parametrize("device", ["cuda:0", "mps"])
def test_a_refused_picture_leaves_no_figure(device: str) -> None:
    """The figure is the largest generation that gave its outputs: one
    refused for what it made (``blank-output``) is not one, as for a video."""
    bench = _Bench(device)
    bench.ask("load")

    def blank(on_step: Any) -> None:
        big = bench.torch.tensor(900)
        raise host_program.HostError("blank-output", f"one colour {big}")

    bench.engine.generates = blank
    assert bench.ask("generate")["error"]["code"] == "blank-output"
    bench.engine.generates = lambda on_step: bench.torch.tensor(300) and None
    assert bench.ask("generate")["figures"]["callMb"] == 300


def test_the_budget_is_read_once_the_outputs_are_written() -> None:
    """The free memory held to ``headroom_mb`` is the device's when the
    engine is done, its files written: a program that ended meanwhile has
    given its memory back by then."""
    bench = _Bench("cuda:0", headroom_mb=5000)
    bench.ask("load")

    def generates(on_step: Any) -> None:
        bench.torch.elsewhere = 6000
        on_step(1, 1)
        bench.torch.elsewhere = 0  # while the files are written

    bench.engine.generates = generates
    assert "overBudget" not in bench.ask("generate")

    def taken_meanwhile(on_step: Any) -> None:
        on_step(1, 1)
        bench.torch.elsewhere = 6000

    bench.engine.generates = taken_meanwhile
    assert bench.ask("generate")["overBudget"]["setting"] == "headroom_mb"


def test_out_of_memory_that_no_function_of_the_engine_raised_keeps_the_model() -> None:
    """It says nothing of the model, which stays loaded; in the words of one
    that an engine's `generate` raised (`FolderEngine._said`)."""
    bench = _Bench("cuda:0")
    bench.ask("load")

    def generates(on_step: Any) -> None:
        raise OutOfMemoryError("CUDA out of memory")

    bench.engine.generates = generates
    error = bench.ask("generate")["error"]
    assert error["code"] == "out-of-memory"
    assert "ran out of memory generating with 'm': CUDA out of memory" in error["message"]
    assert "untrusted" not in error


def test_a_load_out_of_memory_is_never_told_to_ask_for_less() -> None:
    """A size is an agent's, and the model is as large at any."""
    bench = _Bench("cuda:0")

    def loads() -> None:
        raise OutOfMemoryError("CUDA out of memory")

    bench.engine.loads = loads
    said = bench.ask("load")["error"]["message"]
    assert "ran out of memory loading 'm': CUDA out of memory. " in said
    assert said.endswith("Give the host more memory."), said


def test_weights_loaded_during_a_generation_are_not_in_its_figure() -> None:
    """A new LoRA's: they are the model's from then on."""
    bench = _Bench("cuda:0")
    bench.ask("load")
    kept = []

    def generates(on_step: Any) -> None:
        kept.append(bench.torch.tensor(200))
        bench.host.model.device_weights_mb += 200
        bench.host.measure_from_now()
        bench.torch.tensor(300)

    bench.engine.generates = generates
    reply = bench.ask("generate")
    assert (reply["peakMb"], reply["figures"]["callMb"]) == (1000, 300)


# ── The device of a room, and the hub's engine ───────────────────────────


def test_a_device_the_engine_cannot_use_leaves_the_room_without_figures() -> None:
    """The load itself says what is wrong with the device: the room, read
    for an estimate or after a failed load, does not raise in its place."""
    engine = _Small(_Torch(), "")
    host: Any = types.SimpleNamespace(name="h", device="gpu")
    with pytest.raises(host_program.HostError):
        host_program._torch_device(engine.torch(), host)
    assert host_program.Engine.room_device(engine, host) == (None, "")


def test_the_room_of_an_estimate_is_not_taken_from_an_engine_without_a_device() -> None:
    """Whichever of the run's models is looked at first: one whose engine has
    no PyTorch says no device, and the next one is asked."""
    asked: list[str] = []

    def worker(name: str, **says: Any) -> Any:
        def call(op: str, *_: Any, **__: Any) -> dict[str, Any]:
            asked.append(name)
            return says

        return types.SimpleNamespace(call=call, cuda="", note=lambda said: None)

    here: Any = types.SimpleNamespace(
        _estimate_box={}, _estimate_lock=threading.Lock(),
        _device_figures=lambda own: (30_000, 32_000, 0) if own is not None else None,
    )  # fmt: skip
    plain = worker("plain", free=None, device="")
    card = worker("card", free=30_000, device="cuda:0", contextMb=300, contextFrom="nvml")
    for one in (plain, card, plain):
        host_program.Host.estimate_device(here, one)
    assert here._estimate_box == {"figures": (30_000, 32_000, 0), "device": "cuda:0"}
    assert asked == ["plain", "card"]
    # A device that gives no figures is one: it is asked once.
    here._estimate_box = {}
    for one in (worker("cpu", free=None, device="cpu"), card):
        host_program.Host.estimate_device(here, one)
    assert here._estimate_box == {"figures": None, "device": "cpu"}


# ── The pattern of an engine's unfinished downloads ──────────────────────

#: Every pattern that is not taken: one that could name a whole file.
REFUSED = [
    "*", "*.*", "*incomplete", "incomplete", "*.tar.part", "*.inc*", "../*.incomplete",
    "*.incomplete\n", "*.safetensors", "*.bin", "*.pt", "*.pth", "*.ckpt", "*.gguf", "*.onnx",
    "*.json", "*.txt", "*.model", "*.msgpack", "*.SafeTensors",
]  # fmt: skip


@pytest.fixture
def held(tmp_path: Path) -> Iterator[tuple[Path, Any]]:
    """A folder of files that a process holds open."""
    folder = tmp_path / "cache"
    folder.mkdir()
    ends = ["incomplete", "part", "tar.part", "json", "SafeTensors", "safetensors", "bin", "pt"]
    ends += ["pth", "ckpt", "gguf", "onnx", "txt", "model", "msgpack"]
    paths = [folder / f"a.{end}" for end in ends]
    for path in paths:
        path.write_bytes(b"x")
    code = "import sys; f = [open(p) for p in sys.argv[1:]]; print(1, flush=True); sys.stdin.read()"
    proc = subprocess.Popen(
        [sys.executable, "-c", code, *map(str, paths)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        start_new_session=True,
    )
    try:
        assert proc.stdout is not None and proc.stdout.readline()
        yield folder, proc
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.communicate()


@pytest.mark.skipif(not os.path.isdir("/proc/self/fd"), reason="open files are read from /proc")
@pytest.mark.parametrize("by", ["host", "wfpy"])
@pytest.mark.parametrize("pattern", ["*.part", *REFUSED])
def test_a_kill_removes_the_files_of_an_ending_and_of_no_model(
    held: tuple[Path, Any], by: str, pattern: str
) -> None:
    folder, proc = held
    before = {path.name for path in folder.iterdir()}
    where = host_program.PartialFiles(str(folder), pattern)
    if by == "host":
        host_program._stop_download(proc, 5.0, where)
    else:
        client._end_group(proc.pid, "vega", [tuple(where)])
    assert proc.wait(timeout=30) == -signal.SIGKILL
    gone = before - {path.name for path in folder.iterdir()}
    assert gone == ({"a.part", "a.tar.part"} if pattern == "*.part" else set())


def test_the_host_downloads_with_the_workers_pattern(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The kill removes by the pattern the engine gave, which its answer was
    held to (`_held_partials`)."""
    ran = []
    monkeypatch.setattr(
        host_program, "_run_download", lambda request, job, partials, *a, **k: ran.append(partials)
    )
    host = host_program.Host(io.StringIO())
    job = host_program.Job(host, host_program.Request(1, "m"))
    for engine, pattern in (("small", "*.part"), ("diffusers", host_program.HUB_PARTIALS)):
        worker: Any = types.SimpleNamespace(engine=engine)
        fields = {"ask": "download", "cache": "/c", "partials": pattern}
        assert host.answer_ask(fields, job, worker, None) == {"ok": True}
        assert ran.pop() == ("/c", pattern)
