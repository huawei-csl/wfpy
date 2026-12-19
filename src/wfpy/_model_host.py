"""The model host: a process that keeps generation models loaded for wfpy.

wfpy starts this file by its path, ``<python> -I <this file>``, with the
interpreter a ``[hosts.<name>]`` table names (``_model_host_client``). It is
not imported by wfpy and imports nothing of wfpy: the interpreter that runs it
is usually another environment, one with the PyTorch build for the machine's
GPU, in which wfpy is not installed. Running the file of the wfpy that starts
it keeps both ends of the protocol at one version. It holds itself to the
standard library and to the syntax of Python 3.10, wfpy's oldest: the fake
engine runs on wfpy's own interpreter. An engine imports what it needs (torch,
diffusers) when it is first used.

The protocol is one JSON object per line: requests on stdin, replies and
events on stdout. Every request has an ``id`` (an integer or a string) and
every reply carries the ``id`` it answers and ``ok``. Requests may overlap:
the main thread reads them, and each ``load``, ``generate`` and ``release``
runs on a thread of its own, so that a ``cancel`` is read while a generation
runs. The host answers each request at once, with its reply or an event, so
that wfpy can tell a host that works from one that does not answer.

==========  ===============================================================
request     what the host does
==========  ===============================================================
hello       checks the protocol version; answers ``python``, ``pid``
load        loads the model of ``key`` unless it is loaded; event
            ``loading`` when it loads (or waits for another's load of the
            key); answers ``loadMs``
generate    takes the model's lock and a slot of the device, generates,
            writes each output file; events ``waiting``, ``started``,
            ``step``; answers ``outputs``, ``waitMs``, ``inferenceMs``
cancel      marks request ``target``: it ends with ``cancelled`` at the end
            of its current step
release     drops the model of ``key``
==========  ===============================================================

An error is ``{"id": ..., "ok": false, "error": {"code": ..., "message":
...}}``, the codes those of ``ERROR_CODES``. A message the host cannot read
gets the error ``bad-request`` and the host goes on; a line that the end of
stdin cut short is not run. No image or video crosses the pipe: a request
names the files to read and to write, on the same file system. An engine
writes each file at the path it is given, with the port's extension, which an
image library reads to choose the format; wfpy removes the file of a
generation that does not succeed, whole or in part.

Standard output is the protocol's and nothing else's. At its start the host
keeps the descriptor of stdout for the protocol and points descriptor 1 at
stderr: whatever a library prints goes to stderr, which wfpy logs, and can
never break a line of the protocol.

Every line the host writes starts with the ``id`` it is of, and is at most
``MAX_LINE_BYTES`` long: an error's message is cut to its start and its end,
and a reply that would be longer is replaced by an error that says so. wfpy
reads no line past its own limit, four times as long, and fails the request
a line's start names.

The host ends when wfpy is gone, generation or not, by three watches:

- when its stdin ends (wfpy closed it, or wfpy's process ended);
- when its parent process, read at its start, is no longer its parent;
- when wfpy's process, whose id wfpy gives it in ``WFPY_MODEL_HOST_PARENT``,
  no longer exists (POSIX only, and in wfpy's pid namespace only).

The second and third are looked at once at the start, before any request is
read, and then every ``PARENT_POLL_S``. They are for a wfpy killed while a
process it forked (``multiprocessing`` forks on Linux up to Python 3.13)
holds the write end of the host's stdin, which then never ends. The parent is
the process that started the host: wfpy, or a wrapper the table names as its
interpreter, which the second does not see past and the third does. The
third also sees a wfpy that died before the host read its parent, whose
parent was by then another process already.

A process id means something only in its pid namespace. wfpy gives its own
namespace with its id (``WFPY_MODEL_HOST_PID_NS``), and the host watches the
id only when it can tell that it is in the same one: both know theirs and
they are equal, or neither has one (a system with no pid namespaces). A host
started in a namespace of its own, by a sandbox that unshares pids
(``bwrap --unshare-pid``, firejail, nsjail, ``apptainer --pid``), does not
see wfpy's process at that id; it says once on its stderr that it does not
watch it, and the other two watches are what is left. On Windows, which wfpy
does not test, a parent's id does not change when it exits, and asking
whether a process exists with ``os.kill(pid, 0)`` ends it, so only the first
holds there; Windows has no fork.
"""

from __future__ import annotations

import collections
import hashlib
import json
import os
import struct
import sys
import threading
import time
import traceback
import zlib
from typing import IO, Any, Callable

PROTOCOL = 1

#: The error codes of a reply (docs/proposals/generation-agents.md, The protocol).
ERROR_CODES = (
    "bad-request",
    "bad-options",
    "engine-missing",
    "device-unsupported",
    "unsupported-pipeline",
    "not-cached",
    "download-failed",
    "unsafe-model",
    "no-memory",
    "out-of-memory",
    "bad-input",
    "cancelled",
    "failed",
)

IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".webp")
VIDEO_EXTS = (".mp4", ".gif")

#: How long a fake step or load told to block (a negative time) blocks: long
#: past any test's limit, and still an end, so a host nobody stops ends too.
_BLOCK_CAP_S = 600.0
#: How often a request waiting for a model or a device looks at its cancel.
_POLL_S = 0.2
#: How often the host looks at its parent process and at wfpy's: a host whose
#: wfpy is gone ends within this time, even when stdin does not end.
PARENT_POLL_S = 1.0
#: The variable in which wfpy gives the host its own process id.
PARENT_ENV = "WFPY_MODEL_HOST_PARENT"
#: The variable in which wfpy gives the host its pid namespace (``_pid_namespace``).
PID_NS_ENV = "WFPY_MODEL_HOST_PID_NS"
#: The longest line the host writes, a quarter of what wfpy reads
#: (``_model_host_client.STDOUT_LINE_BYTES``): no reply of the host's own is
#: lost to that limit.
MAX_LINE_BYTES = 1 << 18
#: An error's message longer than this keeps its start and its end.
MAX_ERROR_CHARS = 4000
#: The cancels of ids the host has not seen (yet) that it keeps: a cancel can
#: be read before the request it names, but one of an id that never comes, or
#: has ended, is kept no longer than this many cancels.
_EARLY_CANCELS = 256
#: The most pixels the fake engine writes to one file, frames counted: two
#: thousand by two thousand, which a test never needs, and a mistyped size
#: would otherwise ask of the memory.
_FAKE_MAX_PIXELS = 2048 * 2048


class HostError(Exception):
    """A failure with one of ``ERROR_CODES``, said to wfpy as it is."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


class Cancelled(Exception):
    """Raised at the end of a step of a request that was cancelled."""


class Request:
    """A ``generate`` in progress: what a ``cancel`` marks."""

    def __init__(self, rid: Any, label: str) -> None:
        self.id = rid
        self.label = label
        self.cancelled = threading.Event()


class Loaded:
    """A loaded model and the lock that lets one call at a time use it: a
    diffusers pipeline keeps per-call state in its scheduler, and two calls on
    one pipeline fail."""

    def __init__(self, key: str, engine: Engine, model: Any, load_ms: int) -> None:
        self.key = key
        self.engine = engine
        self.model = model
        self.load_ms = load_ms
        self.call_lock = threading.Lock()
        self.holder = ""


class Engine:
    """What loads a model and generates with it."""

    name = ""

    def load(self, request: dict[str, Any]) -> Any:
        raise NotImplementedError

    def generate(
        self,
        model: Any,
        request: dict[str, Any],
        cancel: Request,
        on_step: Callable[[int, int], None],
    ) -> dict[str, Any]:
        raise NotImplementedError

    def release(self, model: Any) -> None:
        return None


# ── The fake engine ──────────────────────────────────────────────────────


class FakeModel:
    def __init__(self, model: str, settings: dict[str, Any]) -> None:
        self.model = model
        self.settings = settings


class FakeEngine(Engine):
    """Writes a PNG, or an animated GIF, whose colours come from the seed.

    It loads nothing and needs nothing beyond the standard library, so wfpy's
    tests run the whole process path (the protocol, a cancel, the death of a
    host, the seeds) on every Python of CI. It writes ``.png`` and ``.gif``
    files only. Its table's keys make it slow, fail or die on cue:
    ``load_ms`` and ``step_ms`` (a negative time blocks), ``decode_ms`` (the
    time after the last step, which a cancel does not end, as a pipeline's
    decode), ``release_ms``, ``fail`` with ``fail_at``, ``crash_at_step``,
    ``ignore_cancel``, ``stdout_noise``.
    """

    name = "fake"

    def load(self, request: dict[str, Any]) -> Any:
        settings = dict(request.get("settings") or {})
        if settings.get("fail") and settings.get("fail_at") == "load":
            raise HostError(str(settings["fail"]), _told_to_fail(settings))
        _block(int(settings.get("load_ms", 0)), None, ignore_cancel=True)
        return FakeModel(str(request.get("model", "")), settings)

    def generate(
        self,
        model: Any,
        request: dict[str, Any],
        cancel: Request,
        on_step: Callable[[int, int], None],
    ) -> dict[str, Any]:
        settings: dict[str, Any] = model.settings
        if settings.get("fail") and settings.get("fail_at", "generate") == "generate":
            raise HostError(str(settings["fail"]), _told_to_fail(settings))
        options: dict[str, Any] = request.get("options") or {}
        # What it cannot write is refused before the steps, not after them.
        for output in request.get("outputs") or []:
            _check_fake_output(output, options)
        if settings.get("stdout_noise"):
            # A library that prints: descriptor 1 is stderr by now.
            print("fake engine: a line a library printed to stdout", flush=True)
        # The inputs are read first, as a pipeline reads them before its steps.
        references = {}
        for role, path in (request.get("inputs") or {}).items():
            references[role] = _read_image_head(str(role), str(path))
        steps = int(options.get("steps") or 4)
        ignore_cancel = bool(settings.get("ignore_cancel"))
        crash_at = settings.get("crash_at_step")
        for step in range(1, steps + 1):
            _block(int(settings.get("step_ms", 0)), cancel, ignore_cancel=ignore_cancel)
            on_step(step, steps)
            if crash_at == step:
                sys.stderr.write(f"fake engine: crashing at step {step}, as told\n")
                sys.stderr.flush()
                os._exit(70)
        # The decode after the last step: a cancel does not end it.
        _block(int(settings.get("decode_ms", 0)), None, ignore_cancel=True)
        written = []
        for output in request.get("outputs") or []:
            written.append(_write_fake(model.model, request, output, steps, references))
        return {"outputs": written, "steps": steps}

    def release(self, model: Any) -> None:
        _block(int(model.settings.get("release_ms", 0)), None, ignore_cancel=True)


def _told_to_fail(settings: dict[str, Any]) -> str:
    return f"the fake engine was told to fail with {settings['fail']}"


def _check_fake_output(output: dict[str, Any], options: dict[str, Any]) -> None:
    port = output.get("port")
    ext = os.path.splitext(str(output.get("path") or ""))[1].lower()
    if ext not in (".png", ".gif"):
        raise HostError(
            "bad-options",
            f"the fake engine writes .png and .gif files, and output port {port!r} asks for "
            f"{ext or 'no extension'}",
        )
    width, height = _size(options, (64, 64) if ext == ".png" else (32, 32))
    frames = int(options.get("frames") or 8) if ext == ".gif" else 1
    if width * height * frames > _FAKE_MAX_PIXELS:
        each = f" by {frames} frames" if ext == ".gif" else ""
        raise HostError(
            "bad-options",
            f"the fake engine writes at most {_FAKE_MAX_PIXELS:,} pixels to a file (2048 by "
            f"2048); output port {port!r} asks for {width}x{height}{each}",
        )


def _block(ms: int, cancel: Request | None, *, ignore_cancel: bool) -> None:
    """Spend ``ms`` milliseconds, or block (a negative ``ms``) up to the cap.
    A cancel ends the wait at once, unless the step ignores it as a GPU step
    does: then the host ends the call at the step's end (``on_step``)."""
    if ms == 0:
        return
    seconds = _BLOCK_CAP_S if ms < 0 else ms / 1000.0
    if cancel is None or ignore_cancel:
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            time.sleep(min(_POLL_S, max(0.0, deadline - time.monotonic())))
        return
    if cancel.cancelled.wait(seconds):
        raise Cancelled()


def _read_image_head(role: str, path: str) -> dict[str, Any]:
    """What the fake engine reads of an input image: that it is one, and the
    file it opened, which a test compares with the token's."""
    try:
        with open(path, "rb") as fp:
            head = fp.read(16)
    except OSError as exc:
        raise HostError("bad-input", f"cannot read the {role} image {path}: {exc}") from exc
    kind = _image_kind(head)
    if kind is None:
        raise HostError("bad-input", f"the {role} image {path} is not a PNG, JPEG, WebP or GIF")
    return {
        "name": os.path.basename(path),
        "path": path,
        "kind": kind,
        "sizeBytes": os.path.getsize(path),
    }


def _image_kind(head: bytes) -> str | None:
    if head.startswith(b"\x89PNG\r\n\x1a\n"):
        return "png"
    if head.startswith(b"\xff\xd8\xff"):
        return "jpeg"
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return "webp"
    if head.startswith(b"GIF8"):
        return "gif"
    return None


def _size(options: dict[str, Any], default: tuple[int, int]) -> tuple[int, int]:
    text = options.get("size")
    if not text:
        return default
    width, _, height = str(text).partition("x")
    return int(width), int(height)


def _colour(seed: int, index: int) -> bytes:
    return hashlib.sha256(f"{seed}:{index}".encode()).digest()[:3]


def _write_fake(
    model: str,
    request: dict[str, Any],
    output: dict[str, Any],
    steps: int,
    references: dict[str, Any],
) -> dict[str, Any]:
    path = str(output["path"])
    ext = os.path.splitext(path)[1].lower()
    seed = int(output["seed"])
    options: dict[str, Any] = request.get("options") or {}
    facts = {
        "model": model,
        "prompt": request.get("prompt", ""),
        "negativePrompt": request.get("negativePrompt"),
        "seed": seed,
        "steps": steps,
        "port": output.get("port"),
        "inputs": references,
        **(request.get("parameters") or {}),
    }
    text = json.dumps(facts, sort_keys=True)
    if ext == ".png":
        width, height = _size(options, (64, 64))
        data = _png(width, height, _colour(seed, 0), text)
        frames = 1
    elif ext == ".gif":
        width, height = _size(options, (32, 32))
        frames = int(options.get("frames") or 8)
        fps = int(options.get("fps") or 8)
        colours = [_colour(seed, index) for index in range(frames)]
        data = _gif(width, height, colours, max(1, round(100 / fps)), text)
    else:  # pragma: no cover - refused before the steps (_check_fake_output)
        raise HostError("bad-options", f"the fake engine writes .png and .gif files, not {ext}")
    with open(path, "wb") as fp:
        fp.write(data)
    return {
        "port": output.get("port"),
        "path": path,
        "width": width,
        "height": height,
        "frames": frames,
    }


def _png(width: int, height: int, rgb: bytes, text: str) -> bytes:
    """A valid PNG of one colour with a ``parameters`` text chunk."""

    def chunk(kind: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(kind + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", crc)

    row = b"\x00" + rgb * width
    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"tEXt", b"parameters\x00" + text.encode("latin-1", "replace"))
        + chunk(b"IDAT", zlib.compress(row * height))
        + chunk(b"IEND", b"")
    )


def _gif(width: int, height: int, colours: list[bytes], delay_cs: int, text: str) -> bytes:
    """An animated GIF, one colour per frame, looping, with a comment."""
    palette = colours[:256]
    table = b"".join(palette) + b"\x00\x00\x00" * (256 - len(palette))
    out = bytearray(b"GIF89a")
    # A global table of 256 colours: flag 1, resolution 7, size 2 ** (7 + 1).
    out += struct.pack("<HHBBB", width, height, 0xF7, 0, 0) + table
    out += b"\x21\xff\x0bNETSCAPE2.0\x03\x01\x00\x00\x00"
    out += b"\x21\xfe" + _sub_blocks(text.encode("ascii", "replace"))
    for index in range(len(colours)):
        out += b"\x21\xf9\x04\x00" + struct.pack("<H", delay_cs) + b"\x00\x00"
        out += b"\x2c" + struct.pack("<HHHHB", 0, 0, width, height, 0)
        pixels = bytes([index % 256]) * (width * height)
        out += b"\x08" + _sub_blocks(_lzw_literals(pixels))
    out += b"\x3b"
    return bytes(out)


def _sub_blocks(data: bytes) -> bytes:
    blocks = bytearray()
    for start in range(0, len(data), 255):
        part = data[start : start + 255]
        blocks += bytes([len(part)]) + part
    return bytes(blocks) + b"\x00"


def _lzw_literals(pixels: bytes) -> bytes:
    """GIF's LZW with literal codes only: nine-bit codes, and a clear code
    every 250 of them, before the decoder's table reaches 512 entries and its
    codes ten bits. Larger than real LZW, and right by construction."""
    clear, end = 256, 257
    out = bytearray()
    bits = 0
    count = 0

    def emit(code: int) -> None:
        nonlocal bits, count
        bits |= code << count
        count += 9
        while count >= 8:
            out.append(bits & 0xFF)
            bits >>= 8
            count -= 8

    emit(clear)
    for index, pixel in enumerate(pixels):
        if index and index % 250 == 0:
            emit(clear)
        emit(pixel)
    emit(end)
    if count:
        out.append(bits & 0xFF)
    return bytes(out)


class DiffusersEngine(Engine):
    """Hugging Face diffusers pipelines: not in this version of the host."""

    name = "diffusers"

    def load(self, request: dict[str, Any]) -> Any:
        raise HostError(
            "engine-missing",
            "the diffusers engine is not in this version of the model host: "
            "name a model of the fake engine (model='fake' or engine = \"fake\")",
        )


ENGINES: dict[str, Engine] = {"fake": FakeEngine(), "diffusers": DiffusersEngine()}


# ── The host ─────────────────────────────────────────────────────────────


class Host:
    def __init__(self, out: IO[str]) -> None:
        self._out = out
        self._write_lock = threading.Lock()
        self._guard = threading.Lock()
        self._loaded: dict[str, Loaded] = {}
        self._load_locks: dict[str, threading.Lock] = {}
        self._requests: dict[Any, Request] = {}
        # A cancel can be read before the request it names has started.
        self._early_cancels: collections.OrderedDict[Any, None] = collections.OrderedDict()
        self._slots = threading.Semaphore(1)
        self.name = ""
        self.device = "auto"

    # Writing ------------------------------------------------------------

    def send(self, message: dict[str, Any]) -> None:
        # The id first: a line wfpy cannot read whole still names its request.
        line = json.dumps({"id": message.get("id"), **message}, default=str)
        if len(line) > MAX_LINE_BYTES:  # ASCII: json.dumps escapes the rest
            if "event" in message:
                sys.stderr.write(f"model host: an event of {len(line)} bytes was not sent\n")
                return
            line = json.dumps(
                {
                    "id": message.get("id"),
                    "ok": False,
                    "error": {
                        "code": "failed",
                        "message": f"the host's reply was {len(line):,} bytes, more than "
                        f"the {MAX_LINE_BYTES:,} a line of the protocol may have",
                    },
                }
            )
        with self._write_lock:
            try:
                self._out.write(line + "\n")
                self._out.flush()
            except (BrokenPipeError, ValueError, OSError):
                # wfpy is gone: the main thread reads the end of stdin and exits.
                pass

    def reply(self, rid: Any, **fields: Any) -> None:
        self.send({"id": rid, "ok": True, **fields})

    def fail(self, rid: Any, code: str, message: str) -> None:
        if len(message) > MAX_ERROR_CHARS:
            half = MAX_ERROR_CHARS // 2
            message = message[:half] + " [cut] " + message[-half:]
        self.send({"id": rid, "ok": False, "error": {"code": code, "message": message}})

    # Reading ------------------------------------------------------------

    def serve(self, lines: IO[bytes]) -> None:
        while True:
            raw = lines.readline()
            if not raw:
                return
            if not raw.endswith(b"\n"):
                # The end of stdin cut it: wfpy is gone mid-line, and half a
                # request is not one to run.
                sys.stderr.write("model host: a request cut by the end of stdin was not run\n")
                return
            try:
                self.handle(raw)
            except Exception as exc:  # noqa: BLE001 - one message never ends the host
                traceback.print_exc()
                self.fail(None, "bad-request", f"{type(exc).__name__}: {exc}")

    def handle(self, raw: bytes) -> None:
        try:
            message = json.loads(raw.decode("utf-8"))
        except ValueError as exc:
            self.fail(None, "bad-request", f"a request that is not JSON: {exc}")
            return
        if not isinstance(message, dict):
            self.fail(None, "bad-request", "a request that is not a JSON object")
            return
        rid = message.get("id")
        op = message.get("op")
        if not _is_id(rid):
            self.fail(None, "bad-request", f"a request's id is an integer or a string, not {rid!r}")
            return
        if op == "hello":
            self.hello(rid, message)
        elif op == "cancel":
            target = message.get("target")
            if not _is_id(target):
                self.fail(rid, "bad-request", f"a cancel's target is a request id, not {target!r}")
                return
            self.cancel(target)
            self.reply(rid)
        elif op in ("load", "generate", "release"):
            worker = threading.Thread(
                target=self.run,
                args=(op, rid, message),
                name=f"wfpy-host-{op}-{rid}",
                daemon=True,
            )
            worker.start()
        else:
            self.fail(rid, "bad-request", f"no request {op!r}")

    def run(self, op: str, rid: Any, message: dict[str, Any]) -> None:
        try:
            if op == "load":
                result = self.load(rid, message)
            elif op == "generate":
                result = self.generate(rid, message)
            else:
                result = self.release(message)
            self.reply(rid, **result)
        except HostError as exc:
            self.fail(rid, exc.code, exc.message)
        except Cancelled:
            self.fail(rid, "cancelled", "the request was cancelled")
        except Exception as exc:  # noqa: BLE001 - the host answers, it does not die
            traceback.print_exc()
            self.fail(rid, "failed", f"{type(exc).__name__}: {exc}")

    # Requests -----------------------------------------------------------

    def hello(self, rid: Any, message: dict[str, Any]) -> None:
        if message.get("protocol") != PROTOCOL:
            self.fail(
                rid,
                "bad-request",
                f"protocol {message.get('protocol')!r}; this host speaks {PROTOCOL}",
            )
            return
        slots = message.get("maxConcurrent", 1)
        if isinstance(slots, bool) or not isinstance(slots, int) or slots < 1:
            self.fail(rid, "bad-request", f"maxConcurrent is a count of 1 or more, not {slots!r}")
            return
        self.name = str(message.get("host") or "")
        self.device = str(message.get("device") or "auto")
        self._slots = threading.Semaphore(slots)
        version = ".".join(str(part) for part in sys.version_info[:3])
        self.reply(
            rid, python=version, pid=os.getpid(), protocol=PROTOCOL, executable=sys.executable
        )

    def cancel(self, target: Any) -> None:
        with self._guard:
            request = self._requests.get(target)
            if request is None:
                self._early_cancels[target] = None
                while len(self._early_cancels) > _EARLY_CANCELS:
                    self._early_cancels.popitem(last=False)
        if request is not None:
            request.cancelled.set()

    def load(self, rid: Any, message: dict[str, Any]) -> dict[str, Any]:
        key = str(message.get("key") or "")
        engine = ENGINES.get(str(message.get("engine") or ""))
        if engine is None:
            raise HostError("bad-request", f"no engine {message.get('engine')!r}")
        with self._guard:
            loaded = self._loaded.get(key)
            if loaded is not None:
                return {"loadMs": 0, "engine": engine.name}
            lock = self._load_locks.setdefault(key, threading.Lock())
        # From here the request is the load, with a limit of its own in wfpy
        # (load_timeout_s): say so at once.
        self.send({"id": rid, "event": "loading"})
        # Two agents that name one model and fire at once load it once: the
        # second waits on the first's load, not on every other model's.
        with lock:
            with self._guard:
                loaded = self._loaded.get(key)
            if loaded is not None:
                return {"loadMs": 0, "engine": engine.name}
            started = time.monotonic()
            model = engine.load(message)
            load_ms = int((time.monotonic() - started) * 1000)
            with self._guard:
                self._loaded[key] = Loaded(key, engine, model, load_ms)
        return {"loadMs": max(1, load_ms), "engine": engine.name}

    def release(self, message: dict[str, Any]) -> dict[str, Any]:
        key = str(message.get("key") or "")
        with self._guard:
            loaded = self._loaded.get(key)
        if loaded is None:
            return {"released": False}
        with loaded.call_lock:
            with self._guard:
                self._loaded.pop(key, None)
            loaded.engine.release(loaded.model)
        return {"released": True}

    def release_all(self) -> None:
        with self._guard:
            loaded = list(self._loaded.values())
            self._loaded.clear()
        for entry in loaded:
            try:
                entry.engine.release(entry.model)
            except Exception:  # noqa: BLE001 - exiting anyway
                traceback.print_exc()

    def generate(self, rid: Any, message: dict[str, Any]) -> dict[str, Any]:
        key = str(message.get("key") or "")
        with self._guard:
            loaded = self._loaded.get(key)
        if loaded is None:
            raise HostError("bad-request", f"no model loaded for {key!r}: send load first")
        outputs = message.get("outputs") or []
        for output in outputs:
            _check_output(output)
        request = Request(rid, str(message.get("label") or rid))
        with self._guard:
            if rid in self._requests:
                raise HostError("bad-request", f"a generation with id {rid!r} is in flight")
            self._requests[rid] = request
            if rid in self._early_cancels:
                del self._early_cancels[rid]
                request.cancelled.set()
        try:
            return self._generate(loaded, request, message)
        finally:
            with self._guard:
                self._requests.pop(rid, None)

    def _generate(
        self, loaded: Loaded, request: Request, message: dict[str, Any]
    ) -> dict[str, Any]:
        started = time.monotonic()
        if not loaded.call_lock.acquire(blocking=False):
            self.send(
                {"id": request.id, "event": "waiting", "for": "model", "holder": loaded.holder}
            )
            self._acquire(loaded.call_lock, request)
        try:
            if not self._slots.acquire(blocking=False):
                self.send({"id": request.id, "event": "waiting", "for": "device"})
                self._acquire(self._slots, request)
            try:
                loaded.holder = request.label
                wait_ms = int((time.monotonic() - started) * 1000)
                self.send({"id": request.id, "event": "started", "waitMs": wait_ms})
                running = time.monotonic()

                def on_step(step: int, steps: int) -> None:
                    self.send({"id": request.id, "event": "step", "step": step, "steps": steps})
                    if request.cancelled.is_set():
                        raise Cancelled()

                result = loaded.engine.generate(loaded.model, message, request, on_step)
                result["waitMs"] = wait_ms
                result["inferenceMs"] = int((time.monotonic() - running) * 1000)
                return result
            finally:
                loaded.holder = ""
                self._slots.release()
        finally:
            loaded.call_lock.release()

    def _acquire(self, lock: Any, request: Request) -> None:
        """Wait for a model or a device, and stop waiting when cancelled."""
        while not lock.acquire(timeout=_POLL_S):
            if request.cancelled.is_set():
                raise Cancelled()


def _check_output(output: Any) -> None:
    """The host writes only the files a request names, absolute, with the
    extension of their port."""
    if not isinstance(output, dict):
        raise HostError("bad-request", "an output that is not an object")
    path = str(output.get("path") or "")
    ext = str(output.get("ext") or "").lower()
    if not os.path.isabs(path):
        raise HostError("bad-request", f"output path {path!r} is not absolute")
    if not ext or not path.lower().endswith(ext):
        raise HostError("bad-request", f"output path {path!r} does not end in {ext!r}")
    if ext not in IMAGE_EXTS + VIDEO_EXTS:
        raise HostError("bad-request", f"{ext!r} is neither an image nor a video extension")
    os.makedirs(os.path.dirname(path), exist_ok=True)


def _is_id(value: Any) -> bool:
    return isinstance(value, (int, str)) and not isinstance(value, bool)


def _pid_namespace() -> str | None:
    """This process's pid namespace, as the device and inode of
    ``/proc/self/ns/pid``; None where there is none to read. The same as
    ``_model_host_client._pid_namespace``, which this file cannot import."""
    try:
        info = os.stat("/proc/self/ns/pid")
    except OSError:
        return None
    return f"{info.st_dev}:{info.st_ino}"


def _wfpy_pid() -> int | None:
    """wfpy's process id, as wfpy gives it, when the host can tell that it is
    one of its own namespace (see the module's docstring); else None, said
    once on stderr. None on Windows, where the only question that tells
    whether a process exists, ``os.kill(pid, 0)``, ends it."""
    if os.name != "posix":  # pragma: no cover - Windows is not tested
        return None
    try:
        pid = int(os.environ.get(PARENT_ENV, ""))
    except ValueError:
        return None
    theirs = os.environ.get(PID_NS_ENV) or None
    ours = _pid_namespace()
    if theirs != ours:
        sys.stderr.write(
            f"model host: wfpy's process id {pid} is not one of this host's pid namespace "
            f"(wfpy's {theirs or 'not known'}, this host's {ours or 'not known'}); the host "
            "does not watch it, and ends with its parent or with the end of its stdin\n"
        )
        sys.stderr.flush()
        return None
    return pid


def _exists(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except OSError:  # it exists, and is not ours to signal
        return True
    return True


def _end_if_gone(parent: int, wfpy: int | None) -> None:
    """End the host if its parent, or wfpy, is gone (see the module's
    docstring)."""
    if os.getppid() != parent or (wfpy is not None and not _exists(wfpy)):
        sys.stderr.write(f"model host: wfpy (pid {wfpy or parent}) is gone; ending\n")
        sys.stderr.flush()
        os._exit(0)


def _watch_parent(parent: int, wfpy: int | None) -> None:
    """``_end_if_gone`` every ``PARENT_POLL_S``, after ``main``'s own look."""
    while True:
        time.sleep(PARENT_POLL_S)
        _end_if_gone(parent, wfpy)


def main() -> None:
    parent = os.getppid()
    # Keep stdout for the protocol and make descriptor 1 stderr, before any
    # engine is imported: nothing printed can then reach the protocol.
    protocol_fd = os.dup(1)
    os.dup2(2, 1)
    out = os.fdopen(protocol_fd, "w", encoding="utf-8", buffering=1)
    wfpy = _wfpy_pid()
    # Before any request is read: a host whose wfpy is gone already ends now,
    # and one that answers hello has seen it alive.
    _end_if_gone(parent, wfpy)
    threading.Thread(target=_watch_parent, args=(parent, wfpy), name="parent", daemon=True).start()
    host = Host(out)
    try:
        host.serve(sys.stdin.buffer)
    finally:
        host.release_all()
        out.flush()
    # Not a return: a generation still running on a thread must not keep the
    # process, whose wfpy has gone.
    os._exit(0)


if __name__ == "__main__":
    main()
