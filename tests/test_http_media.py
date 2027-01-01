"""``transport="http-media"`` against loopback stand-ins of its five dialects.

Each stand-in (`StandIn`) is a ``http.server`` on 127.0.0.1 that reads a
request as its server's documentation and source were read (2026-12-22; the
proposal's dialect table names the pages): the fields it reads, the encoding
of an edit, the formats it makes, the shape of its errors, its key. None was
run against the real server. Every test of a failure path counts the requests
the stand-in received: nothing may send a paid request twice unasked.

The transport needs ``httpx`` (wfpy's ``agent`` extra): the module is
skipped without it, and runs in CI's ``test-agent`` job (Python 3.10) and
``test-agent-newer`` job (3.12 and 3.13).
"""

from __future__ import annotations

import ast
import base64
import contextlib
import email.parser
import email.policy
import json
import logging
import os
import re
import shutil
import socket
import ssl
import struct
import subprocess
import sys
import threading
import time
import types
import urllib.parse
import zlib
from collections.abc import Callable, Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("httpx", reason="http-media needs httpx, from the agent extra")

import wfpy  # noqa: E402
from test_failure_fields import held_back  # noqa: E402
from wfpy import File, Port, action, agent, connect, guard, run, task, workflow  # noqa: E402
from wfpy import _generation_runtime as gen  # noqa: E402
from wfpy import _http_media_client as client  # noqa: E402
from wfpy import _http_media_runtime as media  # noqa: E402
from wfpy._failure_fields import FailedGeneration, fields_of  # noqa: E402
from wfpy._generation_runtime import InputRefused  # noqa: E402
from wfpy._model_host_client import Generations  # noqa: E402
from wfpy._run_event_stream import RunEventStream  # noqa: E402

#: A key no file, line or message of a run may hold, nor six characters
#: of it in a row (`_key_parts`): none of its parts is a word or a part of
#: a path that a run writes.
KEY = "sk-Q7f3a9c2e51b04d68ZtnvXwKe9"
KEY_ENV = "WFPY_TEST_MEDIA_KEY"


# ── Images, as a server's bytes ──────────────────────────────────────────


def _png(width: int = 8, height: int = 6) -> bytes:
    raw = b"".join(b"\x00" + b"\x80\x40\x20" * width for _ in range(height))

    def chunk(kind: bytes, body: bytes) -> bytes:
        crc = zlib.crc32(kind + body) & 0xFFFFFFFF
        return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", crc)

    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(raw))
        + chunk(b"IEND", b"")
    )


def _jpeg(width: int = 8, height: int = 6) -> bytes:
    frame = (
        b"\x08" + struct.pack(">HH", height, width) + b"\x03\x01\x22\x00\x02\x11\x01\x03\x11\x01"
    )
    return b"\xff\xd8" + b"\xff\xc0" + struct.pack(">H", len(frame) + 2) + frame + b"\xff\xd9"


def _webp(width: int = 8, height: int = 6) -> bytes:
    body = (
        b"\x00\x00\x00\x00" + (width - 1).to_bytes(3, "little") + (height - 1).to_bytes(3, "little")
    )
    chunk = b"VP8X" + struct.pack("<I", len(body)) + body
    return b"RIFF" + struct.pack("<I", 4 + len(chunk)) + b"WEBP" + chunk


IMAGES: dict[str, Callable[..., bytes]] = {"png": _png, "jpeg": _jpeg, "webp": _webp}


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


# ── The stand-ins ────────────────────────────────────────────────────────

Answer = tuple[int, dict[str, str], bytes]


def _json(status: int, doc: Any, **headers: str) -> Answer:
    return status, {"Content-Type": "application/json", **headers}, json.dumps(doc).encode()


class StandIn:
    """A loopback server of one dialect. ``script`` holds answers given
    before the dialect's own, one a POST (a failure path), and
    ``get_script`` one a GET; ``served``
    the files a GET is given; ``slow_s`` a delay before each POST's
    answer. Every request is recorded, with what the dialect read of it."""

    def __init__(self, dialect: str, key: str | None = KEY, model: str = "served-model") -> None:
        self.dialect = dialect
        self.key = key
        self.model = model
        self.requests: list[dict[str, Any]] = []
        self.script: list[Any] = []
        self.get_script: list[Any] = []
        self.served: dict[str, bytes] = {}
        self.slow_s = 0.0
        self.closed_early = threading.Event()
        self.answering = threading.Event()
        self._lock = threading.Lock()
        stand_in = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args: Any) -> None:
                pass

            def _send(self, answer: Answer) -> None:
                status, headers, body = answer
                self.send_response(status)
                for name, value in headers.items():
                    self.send_header(name, value)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:  # noqa: N802 - http.server's name
                record = stand_in._record(self, b"")
                if stand_in.get_script:
                    answer = stand_in.get_script.pop(0)
                    self._send(answer(record) if callable(answer) else answer)
                    return
                path = self.path.split("?", 1)[0]
                if path in stand_in.served:
                    self._send((200, {"Content-Type": "image/png"}, stand_in.served[path]))
                elif path == "/v1/models":
                    denied = stand_in._denied(record)
                    self._send(denied or _json(200, {"data": [{"id": stand_in.model}]}))
                else:
                    self._send(_json(404, {"error": "not found"}))

            def do_POST(self) -> None:  # noqa: N802 - http.server's name
                raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                record = stand_in._record(self, raw)
                stand_in.answering.set()
                if stand_in.slow_s:
                    # Wait as a server that makes an image does, and see
                    # whether the client closes the connection meanwhile.
                    until = time.monotonic() + stand_in.slow_s
                    while time.monotonic() < until:
                        ready, _, _ = __import__("select").select([self.connection], [], [], 0.05)
                        if ready and not self.connection.recv(1, socket.MSG_PEEK):
                            stand_in.closed_early.set()
                            return
                if stand_in.script:
                    answer = stand_in.script.pop(0)
                    self._send(answer(record) if callable(answer) else answer)
                    return
                self._send(stand_in._dialect_answer(record))

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self._thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self._thread.start()

    @property
    def origin(self) -> str:
        return f"http://127.0.0.1:{self.server.server_address[1]}"

    @property
    def endpoint(self) -> str:
        return f"{self.origin}/v1"

    def posts(self) -> list[dict[str, Any]]:
        return [r for r in self.requests if r["method"] == "POST"]

    def gets(self) -> list[dict[str, Any]]:
        return [r for r in self.requests if r["method"] == "GET"]

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()

    def _record(self, handler: BaseHTTPRequestHandler, raw: bytes) -> dict[str, Any]:
        headers = {k.lower(): v for k, v in handler.headers.items()}
        record: dict[str, Any] = {
            "method": handler.command,
            "path": handler.path,
            "headers": headers,
            "raw": raw,
        }
        ctype = headers.get("content-type", "")
        if ctype.startswith("multipart/form-data"):
            message = email.parser.BytesParser(policy=email.policy.HTTP).parsebytes(
                f"Content-Type: {ctype}\r\n\r\n".encode() + raw
            )
            form: dict[str, str] = {}
            files: dict[str, list[bytes]] = {}
            for part in message.iter_parts():
                name = str(part.get_param("name", header="content-disposition"))
                payload = part.get_payload(decode=True)
                if part.get_filename():
                    files.setdefault(name, []).append(payload)
                else:
                    form[name] = payload.decode("utf-8")
            record["form"], record["files"] = form, files
        elif raw:
            record["json"] = json.loads(raw)
        with self._lock:
            self.requests.append(record)
        return record

    def _denied(self, record: dict[str, Any]) -> Answer | None:
        """The dialect's answer to a request without its key, as read."""
        if self.key is None:
            return None
        auth = record["headers"].get("authorization", "")
        given = auth[7:] if auth.lower().startswith("bearer ") else ""
        if self.dialect == "sd-server":
            given = record["headers"].get("x-api-key") or given
        if given == self.key:
            return None
        if self.dialect == "sd-server":
            return _json(
                401,
                {
                    "error": {
                        "code": 401,
                        "message": "Invalid API Key",
                        "type": "authentication_error",
                    }
                },
            )
        if self.dialect in ("vllm-omni", "sglang"):
            return _json(401, {"error": "Unauthorized"})
        return _json(
            401,
            {
                "error": {
                    "message": "Incorrect API key",
                    "type": "invalid_request_error",
                    "code": None,
                }
            },
        )

    def _dialect_answer(self, record: dict[str, Any]) -> Answer:
        denied = self._denied(record)
        if denied is not None:
            return denied
        return _DIALECT_ANSWERS[self.dialect](self, record)

    def _images(self, record: dict[str, Any], n: int, fmt: str) -> list[bytes]:
        record["made"] = [fmt] * n
        return [IMAGES[fmt]() for _ in range(n)]


def _edit(record: dict[str, Any]) -> bool:
    return record["path"].endswith("/images/edits")


def _openai(stand_in: StandIn, record: dict[str, Any]) -> Answer:
    """OpenAI's Images API: JSON on both routes (edits: ``images`` of
    ``{image_url}``, ``mask`` ``{image_url}``); no seed, steps, negative
    prompt or guidance; ``response_format`` unsupported on GPT image models
    (the stand-in refuses it); ``n`` images in ``output_format``; usage."""
    body = record.get("json")
    if not isinstance(body, dict):
        return _json(
            400,
            {
                "error": {
                    "message": "We could not parse the JSON body",
                    "type": "invalid_request_error",
                    "code": None,
                }
            },
        )
    taken = {
        "model",
        "prompt",
        "n",
        "size",
        "quality",
        "background",
        "moderation",
        "output_format",
        "output_compression",
        "user",
        "safety_identifier",
    }
    if _edit(record):
        taken |= {"images", "mask"}
    for field in body:
        if field not in taken:
            return _json(
                400,
                {
                    "error": {
                        "message": f"Unknown parameter: '{field}'.",
                        "type": "invalid_request_error",
                        "param": field,
                        "code": "unknown_parameter",
                    }
                },
            )
    if _edit(record):
        images = body.get("images") or []
        record["read"] = {
            "images": [base64.b64decode(i["image_url"].split(",", 1)[1]) for i in images],
            "mask": base64.b64decode(body["mask"]["image_url"].split(",", 1)[1])
            if "mask" in body
            else None,
        }
    record.setdefault("read", {}).update(
        {k: body.get(k) for k in ("model", "prompt", "n", "size", "quality")}
    )
    n = int(body.get("n") or 1)
    data = [
        {"b64_json": _b64(image)}
        for image in stand_in._images(record, n, body.get("output_format", "png"))
    ]
    usage = {
        "input_tokens": 50,
        "output_tokens": 4160 * n,
        "total_tokens": 50 + 4160 * n,
        "input_tokens_details": {"image_tokens": 0, "text_tokens": 50},
    }
    return _json(
        200,
        {
            "created": 1,
            "data": data,
            "usage": usage,
            "output_format": body.get("output_format", "png"),
        },
    )


def _localai(stand_in: StandIn, record: dict[str, Any]) -> Answer:
    """LocalAI 5.3.0: generations in JSON (``step``, ``seed``,
    ``negative_prompt``, ``size``, ``n``), edits in multipart only
    (``image``/``image[]``, ``mask``, ``steps``, ``n`` held at 1, no seed);
    PNG always; ``b64_json`` when asked, else a URL under
    ``/generated-images``; a usage of zeros."""
    if _edit(record):
        if "form" not in record:
            return _json(
                400, {"error": {"code": 400, "message": "invalid multipart form", "type": ""}}
            )
        form = record["form"]
        record["read"] = {
            "prompt": form.get("prompt"),
            "steps": form.get("steps"),
            "seed": None,
            "images": record["files"].get("image", []) + record["files"].get("image[]", []),
            "mask": (record["files"].get("mask") or [None])[0],
        }
        n, response_format = 1, form.get("response_format", "url")
    else:
        body = record["json"]
        prompt, _, negative = str(body.get("prompt", "")).partition("|")
        negatives = ", ".join(p for p in (negative, body.get("negative_prompt", "")) if p)
        record["read"] = {
            "model": body.get("model"),
            "prompt": prompt,
            "negative": negatives,
            "steps": body.get("step"),
            "seed": body.get("seed"),
            "size": body.get("size"),
        }
        n, response_format = max(1, int(body.get("n") or 0)), body.get("response_format")
    data = []
    for image in stand_in._images(record, n, "png"):
        if response_format == "b64_json":
            data.append({"b64_json": _b64(image)})
        else:
            path = f"/generated-images/b{len(stand_in.served)}.png"
            stand_in.served[path] = image
            data.append({"url": f"{stand_in.origin}{path}"})
    usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    return _json(200, {"created": 1, "id": "x", "data": data, "usage": usage})


def _vllm_omni(stand_in: StandIn, record: dict[str, Any]) -> Answer:
    """vLLM-Omni 0.34.0: JSON generations, multipart edits (``image``, no
    mask field); ``num_inference_steps``, ``seed``, ``negative_prompt``,
    ``guidance_scale``, ``output_format``; ``b64_json`` only (``url`` is
    refused); the served model's name or none; no usage."""
    fields = record.get("form") if _edit(record) else record.get("json")
    if _edit(record) and "form" not in record:
        return _json(422, {"detail": [{"msg": "Field 'image' or 'url' is required"}]})
    assert isinstance(fields, dict)
    if fields.get("model") not in (None, "auto", stand_in.model):
        return _json(
            400,
            {
                "error": {
                    "message": f"Model mismatch: {fields.get('model')}",
                    "type": "Bad Request",
                    "param": None,
                    "code": 400,
                }
            },
        )
    if fields.get("response_format", "b64_json") != "b64_json":
        return _json(
            400,
            {
                "error": {
                    "message": "Only 'b64_json' or 'file' response format is supported",
                    "type": "Bad Request",
                    "param": None,
                    "code": 400,
                }
            },
        )
    record["read"] = {
        key: fields.get(key)
        for key in (
            "prompt",
            "num_inference_steps",
            "seed",
            "negative_prompt",
            "guidance_scale",
            "size",
        )
    }
    if _edit(record):
        record["read"]["images"] = record["files"].get("image", []) + record["files"].get(
            "image[]", []
        )
    n = int(fields.get("n") or 1)
    data = [
        {"b64_json": _b64(i), "url": None, "revised_prompt": None}
        for i in stand_in._images(record, n, fields.get("output_format", "png"))
    ]
    return _json(
        200, {"created": 1, "data": data, "output_format": fields.get("output_format", "png")}
    )


_SD_ARGS = re.compile(r"<sd_cpp_extra_args>(.*?)</sd_cpp_extra_args>")


def _sd_server(stand_in: StandIn, record: dict[str, Any]) -> Answer:
    """sd-server: ``prompt``, ``n``, ``size``, ``output_format``,
    ``output_compression`` and nothing else at the top; seed, negative
    prompt, steps and guidance in one line of JSON inside the prompt
    (``<sd_cpp_extra_args>``); edits in multipart (``image[]``, ``mask``),
    PNG or JPEG only; errors as ``{"error": "text"}``; no usage."""
    if _edit(record):
        if "form" not in record:
            return _json(400, {"error": "Content-Type must be multipart/form-data"})
        fields: dict[str, Any] = record["form"]
        formats = ("png", "jpeg")
    else:
        fields = record["json"]
        formats = ("png", "jpeg", "webp")
    prompt = str(fields.get("prompt", ""))
    match = _SD_ARGS.search(prompt)
    args = json.loads(match.group(1)) if match else {}
    fmt = str(fields.get("output_format", "png")).lower()
    if fmt not in formats:
        return _json(
            400, {"error": f"invalid output_format, must be one of [{', '.join(formats)}]"}
        )
    sample = args.get("sample_params", {})
    record["read"] = {
        "prompt": _SD_ARGS.sub("", prompt).strip(),
        "seed": args.get("seed"),
        "negative": args.get("negative_prompt"),
        "steps": sample.get("sample_steps"),
        "guidance": sample.get("guidance", {}).get("txt_cfg"),
        "size": fields.get("size"),
    }
    if _edit(record):
        record["read"]["images"] = record["files"].get("image[]") or record["files"].get(
            "image", []
        )
        record["read"]["mask"] = (record["files"].get("mask") or [None])[0]
    n = max(1, int(fields.get("n") or 1))
    data = [{"b64_json": _b64(i), "generation_info": {}} for i in stand_in._images(record, n, fmt)]
    return _json(200, {"created": 1, "output_format": fmt, "data": data})


def _sglang(stand_in: StandIn, record: dict[str, Any]) -> Answer:
    """SGLang 1.0.1: JSON generations, multipart edits (``image``; a
    ``mask`` is refused); ``num_inference_steps``, ``seed``,
    ``negative_prompt``, ``guidance_scale``; ``url`` by default on
    generations (relative, ``/v1/images/<id>/content``); FastAPI errors."""
    if _edit(record):
        if "form" not in record:
            return _json(422, {"detail": [{"msg": "Field 'image' or 'url' is required"}]})
        if "mask" in record["files"]:
            return _json(
                400, {"detail": "Field 'mask' is not supported: no pipeline runs masked inpainting"}
            )
        fields: dict[str, Any] = record["form"]
        default_format = "b64_json"
    else:
        fields = record["json"]
        default_format = "url"
    record["read"] = {
        key: fields.get(key)
        for key in (
            "prompt",
            "num_inference_steps",
            "seed",
            "negative_prompt",
            "guidance_scale",
            "size",
        )
    }
    if _edit(record):
        record["read"]["images"] = record["files"].get("image", [])
    n = int(fields.get("n") or 1)
    data = []
    for image in stand_in._images(record, n, fields.get("output_format", "png")):
        if fields.get("response_format", default_format) == "b64_json":
            data.append({"b64_json": _b64(image), "revised_prompt": fields.get("prompt")})
        else:
            path = f"/v1/images/r{len(stand_in.served)}/content"
            stand_in.served[path] = image
            data.append({"url": path})
    usage = {"prompt_tokens": 9, "completion_tokens": 0, "total_tokens": 9, "image_count": n}
    return _json(200, {"id": "r", "created": 1, "data": data, "usage": usage})


_DIALECT_ANSWERS: dict[str, Callable[[StandIn, dict[str, Any]], Answer]] = {
    "openai": _openai,
    "localai": _localai,
    "vllm-omni": _vllm_omni,
    "sd-server": _sd_server,
    "sglang": _sglang,
}


@pytest.fixture
def stand_ins() -> Iterator[Callable[..., StandIn]]:
    made: list[StandIn] = []

    def make(dialect: str = "openai", **kwargs: Any) -> StandIn:
        made.append(StandIn(dialect, **kwargs))
        return made[-1]

    yield make
    for stand_in in made:
        stand_in.close()


@pytest.fixture(autouse=True)
def _the_key(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv(KEY_ENV, KEY)
    # The person's own settings, which `_project` has pair the key with the
    # server (`_secret_pairs`); a child process of a test is given the same.
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    # A test's wait between two attempts is short; the waits themselves are
    # held by `test_retry_after_is_followed_and_capped`.
    monkeypatch.setattr(media, "BACKOFF_S", (0.05, 0.05))


# ── Building a run ───────────────────────────────────────────────────────


def _project(
    tmp_path: Path,
    stand_in: StandIn,
    api: str | None = None,
    extra: str = "",
    theirs: str | None = None,
) -> str:
    """A workspace whose ``[models.m]`` is the stand-in's model, and the
    person's own file, which sends the key there, or to ``theirs``."""
    own = tmp_path / "config" / "wfpy" / "connectors.toml"
    own.parent.mkdir(parents=True, exist_ok=True)
    endpoint = theirs or stand_in.endpoint
    own.write_text(f'[models.m]\nendpoint = "{endpoint}"\napi_key_env = "{KEY_ENV}"\n')
    root = tmp_path / "project"
    (root / ".wfpy").mkdir(parents=True, exist_ok=True)
    (root / "pyproject.toml").write_text("[project]\nname = 'p'\n")
    table = (
        '[models.m]\nengine = "http"\n'
        f'model = "{stand_in.model}"\nendpoint = "{stand_in.endpoint}"\n'
        f'api_key_env = "{KEY_ENV}"\n' + (f'api = "{api or stand_in.dialect}"\n') + extra
    )
    (root / ".wfpy" / "connectors.toml").write_text(table)
    source = root / "flow.py"
    source.write_text("# the run's source: its workspace holds the model tables\n")
    return str(source)


def _agent(
    ports: tuple[str, ...] = ("A",),
    ext: str | tuple[str, ...] = ".png",
    images: tuple[str, ...] = (),
    **kwargs: Any,
) -> Any:
    kwargs.setdefault("model", "m")
    kwargs.setdefault("prompt", "{in.Subject}, watercolor")
    fields: dict[str, Any] = {"Subject": Port[str](direction="in")}
    for name in images:
        fields[name] = Port[File](direction="in", ext=".png")
    exts = (ext,) * len(ports) if isinstance(ext, str) else ext
    for name, port_ext in zip(ports, exts):
        fields[name] = Port[File](direction="out", ext=port_ext)
    klass = type("Draw", (), {"Ports": type("Ports", (), fields)})
    return agent(transport="http-media", **kwargs)(klass)


def _flow(drawer: Any, ports: tuple[str, ...] = ("A",), images: tuple[str, ...] = ()) -> Any:
    @workflow(
        inputs={"Subject": str, **{name: File for name in images}}, outputs={p: File for p in ports}
    )
    def flow() -> None:
        d = drawer()
        connect("Subject", d.Subject)
        for name in images:
            connect(name, getattr(d, name))
        for port in ports:
            connect(getattr(d, port), port)

    return flow


def _run(flow: Any, tmp_path: Path, source: str, run_id: str = "r", **kwargs: Any) -> Any:
    inputs = {"Subject": "a fox", **kwargs.pop("inputs", {})}
    return run(
        flow,
        inputs,
        out_dir=str(tmp_path / "out"),
        run_id=run_id,
        source_path=source,
        agent_debug=True,
        **kwargs,
    )


@pytest.mark.parametrize("word", ["Subject", "Topic"])
def test_a_port_with_a_name_is_read_by_either_word(
    tmp_path: Path, stand_ins: Callable[..., StandIn], word: str
) -> None:
    """The request holds the text of the input, and the image reaches the
    output of a port whose name reads as a path, and is where every one is."""
    stand_in = stand_ins()

    @agent(prompt=f"{{in.{word}}}, watercolor", transport="http-media", model="m")
    class Draw:
        class Ports:
            Subject = Port[str](direction="in", name="Topic")
            A = Port[File](direction="out", ext=".png", name="../../drawn/A")

    out = _run(_flow(Draw), tmp_path, _project(tmp_path, stand_in))
    assert [r["json"]["prompt"] for r in stand_in.posts()] == ["a fox, watercolor"]
    assert Path(str(out["A"][0])).is_file()
    assert [made.parent.name for made in tmp_path.rglob("*__0__a*.png")] == ["generated"]


def _spellings(key: str) -> dict[str, str]:
    """``key`` in each form `media._Said` leaves out."""
    quoted = urllib.parse.quote(key, safe="")
    return {
        "as written": key,
        "percent-encoded": quoted,
        "percent-encoded, lower-case hex": re.sub(
            r"%[0-9A-F]{2}", lambda m: m.group(0).lower(), quoted
        ),
        "quote_plus": urllib.parse.quote_plus(key),
        "JSON": json.dumps(key)[1:-1],
        "JSON, slash escaped": json.dumps(key)[1:-1].replace("/", "\\/"),
        "JSON, every character escaped": "".join(f"\\u{ord(c):04x}" for c in key),
        "JSON, every character escaped, upper-case hex": "".join(f"\\u{ord(c):04X}" for c in key),
        "percent-encoded and JSON, mixed": "".join(
            urllib.parse.quote(c, safe="") if i % 2 else json.dumps(c)[1:-1]
            for i, c in enumerate(key)
        ),
    }


def _key_parts(key: str) -> set[str]:
    """Every six characters in a row of ``key`` and of each of its
    spellings: a part of a key said is a key said."""
    return {
        spelling[i : i + 6]
        for spelling in _spellings(key).values()
        for i in range(len(spelling) - 5)
    }


def _no_key_in(folder: Path, *texts: str) -> None:
    """No part of the key (`_key_parts`) in a file under ``folder`` or in
    one of ``texts``."""
    parts = _key_parts(KEY)
    for path in folder.rglob("*"):
        if path.is_file():
            data = path.read_bytes()
            assert not [part for part in parts if part.encode() in data], path
    for text in texts:
        assert not [part for part in parts if part in text], text


def _reference(tmp_path: Path, name: str = "ref.png", data: bytes | None = None) -> str:
    path = tmp_path / name
    path.write_bytes(data or _png(5, 4))
    return str(path)


# ── Each dialect: what its server reads ─────────────────────────────────

#: What each dialect's stand-in read of a firing with every common option
#: its generations take: the seed is the port's own, where it is sent.
_OPTIONS = {"size": "64x48", "steps": 4, "negative_prompt": "blur", "guidance": 5.5, "seed": 7}


@pytest.mark.parametrize("api", list(media.DIALECTS))
def test_each_dialect_s_generations_read_what_the_agent_says(
    tmp_path: Path, stand_ins: Callable[..., StandIn], api: str, capfd: Any
) -> None:
    stand_in = stand_ins(api)
    source = _project(tmp_path, stand_in)
    route = media.DIALECTS[api].generations
    options = {k: v for k, v in _OPTIONS.items() if route.takes(k)}
    ports = ("A", "B")
    flow = _flow(_agent(ports, options=options), ports)
    out = _run(flow, tmp_path, source)
    posts = stand_in.posts()
    seeds = {p: gen.firing_seed(options.get("seed", 0), "d", 0, 0, p) for p in ports}
    # A dialect that takes a seed: one request a port, each its seed; one
    # that takes none (OpenAI): one request with n.
    assert len(posts) == (2 if route.takes("seed") else 1)
    for post, port in zip(posts, ports):
        read = post["read"]
        assert post["headers"]["authorization"] == f"Bearer {KEY}"
        assert read["prompt"] == "a fox, watercolor"
        if route.takes("seed"):
            assert read.get("seed") == seeds[port]
        if route.takes("steps"):
            assert 4 in (read.get("steps"), read.get("num_inference_steps"))
        if route.takes("negative_prompt"):
            assert "blur" in (read.get("negative"), read.get("negative_prompt"))
        if route.takes("guidance"):
            assert 5.5 in (read.get("guidance"), read.get("guidance_scale"))
        assert read.get("size") == "64x48"
    if not route.takes("seed"):
        assert posts[0]["read"]["n"] == 2
    for port in ports:
        (path,) = out[port]
        assert Path(path).read_bytes() == _png()
    printed = capfd.readouterr()
    for port in ports:
        assert f"d generated {port}: 8x6, " in printed.out
    assert f"api={api}" in printed.out and f"key from {KEY_ENV}" in printed.out
    _no_key_in(tmp_path / "out", printed.out, printed.err)
    # Every image the server made was asked for once: no request again.
    assert sum(len(p.get("made", [])) for p in posts) == len(ports)


@pytest.mark.parametrize("api", list(media.DIALECTS))
def test_each_dialect_s_edits_send_the_reference_and_its_mask(
    tmp_path: Path, stand_ins: Callable[..., StandIn], api: str, capfd: Any
) -> None:
    stand_in = stand_ins(api)
    source = _project(tmp_path, stand_in)
    route = media.DIALECTS[api].edits
    masked = bool(route.mask)
    images = ("Ref", "Mask") if masked else ("Ref",)
    roles = {"Ref": "reference", "Mask": "mask"} if masked else {"Ref": "reference"}
    options: dict[str, Any] = {"roles": roles}
    if route.takes("steps"):
        options["steps"] = 3
    flow = _flow(_agent(images=images, options=options), images=images)
    reference = _png(5, 4)
    mask = _png(5, 4)[:-12] + _png(3, 3)[-12:]  # other bytes, same signature
    inputs = {"Ref": _reference(tmp_path, "ref.png", reference)}
    if masked:
        inputs["Mask"] = _reference(tmp_path, "mask.png", mask)
    out = _run(flow, tmp_path, source, inputs=inputs)
    (post,) = stand_in.posts()
    assert post["path"] == "/v1/images/edits"
    assert ("form" in post) is route.multipart
    assert post["read"]["images"] == [reference]
    if masked:
        assert post["read"]["mask"] == mask
    assert Path(out["A"][0]).read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    # The staging line says what the transport does with the file.
    staged = [line for line in capfd.readouterr().out.splitlines() if ".Ref: " in line]
    assert staged and staged[0].endswith("(image/png, binary: read and sent to the server)")


def test_an_edit_at_a_localai_older_than_its_edits_route_says_the_version_it_needs(
    tmp_path: Path, stand_ins: Callable[..., StandIn]
) -> None:
    """LocalAI 5.0 to 5.2 have no ``/images/edits``: their 404 is said with
    the version an edit needs, and the request is not sent again."""
    stand_in = stand_ins("localai")
    source = _project(tmp_path, stand_in)
    stand_in.script = [_json(404, {"message": "Not Found"})]
    flow = _flow(_agent(images=("Ref",), options={"roles": {"Ref": "reference"}}), images=("Ref",))
    with pytest.raises(
        RuntimeError,
        match=r"answered 404: Not Found; LocalAI serves "
        r"/images/edits from 5\.3\.0 on.*an edit needs LocalAI 5\.3\.0 or later",
    ):
        _run(flow, tmp_path, source, inputs={"Ref": _reference(tmp_path)})
    assert len(stand_in.posts()) == 1


def test_a_dialect_s_options_are_checked_at_the_first_firing_when_a_table_names_it(
    tmp_path: Path, stand_ins: Callable[..., StandIn]
) -> None:
    """``steps`` on a table's ``api = "openai"``: refused at the firing,
    before any request (the decorator could not know the dialect)."""
    stand_in = stand_ins("openai")
    source = _project(tmp_path, stand_in)
    flow = _flow(_agent(options={"steps": 4}))
    with pytest.raises(ValueError, match="option 'steps' is not taken by api='openai'"):
        _run(flow, tmp_path, source)
    assert stand_in.requests == []


def test_a_server_s_formats_and_its_output_format(
    tmp_path: Path, stand_ins: Callable[..., StandIn]
) -> None:
    """``output_format`` from the port's extension, and the file as the
    server wrote it: a JPEG and a WebP on vLLM-Omni, one request each."""
    stand_in = stand_ins("vllm-omni")
    source = _project(tmp_path, stand_in)
    ports = ("J", "W")
    flow = _flow(_agent(ports, ext=(".jpg", ".webp")), ports)
    out = _run(flow, tmp_path, source)
    assert [p["json"]["output_format"] for p in stand_in.posts()] == ["jpeg", "webp"]
    assert Path(out["J"][0]).read_bytes() == _jpeg()
    assert Path(out["W"][0]).read_bytes() == _webp()


# ── The key ──────────────────────────────────────────────────────────────


def test_the_key_is_in_no_file_line_or_error_even_when_a_server_echoes_it(
    tmp_path: Path, stand_ins: Callable[..., StandIn], capfd: Any
) -> None:
    stand_in = stand_ins("openai")
    source = _project(tmp_path, stand_in)
    stand_in.script = [
        lambda record: _json(
            400,
            {"error": {"message": f"bad header {record['headers']['authorization']}", "code": "x"}},
        )
    ]
    with pytest.raises(RuntimeError) as err:
        _run(_flow(_agent()), tmp_path, source)
    assert "[key]" in str(err.value) and KEY not in str(err.value)
    printed = capfd.readouterr()
    _no_key_in(tmp_path / "out", printed.out, printed.err)
    assert len(stand_in.posts()) == 1


def test_a_provider_s_key_goes_to_its_own_server_only(
    tmp_path: Path, stand_ins: Callable[..., StandIn], monkeypatch: pytest.MonkeyPatch
) -> None:
    """``openai/<model>`` with ``endpoint=`` elsewhere: OPENAI_API_KEY is
    not sent there; a table's ``api_key_env`` names a key for an endpoint."""
    monkeypatch.setenv("OPENAI_API_KEY", KEY)
    stand_in = stand_ins("openai", key=None)
    flow = _flow(_agent(model="openai/gpt-image-2.6-flare", endpoint=stand_in.endpoint))
    source = _project(tmp_path, stand_in)
    _run(flow, tmp_path, source)
    (post,) = stand_in.posts()
    assert "authorization" not in post["headers"]
    assert post["json"]["model"] == "gpt-image-2.6-flare"
    # The provider's own server, without its key: said before any request.
    server = media.resolve_server(
        type("S", (), {"model": "openai/x", "provider": None, "endpoint": ""})(), {}, {}
    )
    assert server.endpoint == "https://api.openai.com/v1" and server.key_env == "OPENAI_API_KEY"
    assert KEY not in repr(server)
    monkeypatch.delenv("OPENAI_API_KEY")
    with pytest.raises(ValueError, match="OPENAI_API_KEY is not set"):
        media.resolve_server(
            type("S", (), {"model": "openai/x", "provider": None, "endpoint": ""})(), {}, {}
        )


def test_a_url_on_the_endpoint_s_origin_gets_the_key_and_one_elsewhere_does_not(
    tmp_path: Path, stand_ins: Callable[..., StandIn]
) -> None:
    stand_in = stand_ins("localai")
    other = stand_ins("localai", key=None)
    other.served["/elsewhere.png"] = _png()
    source = _project(tmp_path, stand_in)
    ports = ("A", "B")
    stand_in.served["/generated-images/same.png"] = _png()
    stand_in.script = [
        _json(200, {"data": [{"url": "/generated-images/same.png"}]}),
        _json(200, {"data": [{"url": f"{other.origin}/elsewhere.png"}]}),
    ]
    out = _run(_flow(_agent(ports), ports), tmp_path, source)
    (same,) = stand_in.gets()
    (elsewhere,) = other.gets()
    assert same["headers"]["authorization"] == f"Bearer {KEY}"
    assert "authorization" not in elsewhere["headers"]
    assert len(stand_in.posts()) == 2 and other.posts() == []
    assert all(Path(out[p][0]).read_bytes() == _png() for p in ports)


def test_sglang_s_relative_url_is_fetched_from_the_endpoint(
    tmp_path: Path, stand_ins: Callable[..., StandIn]
) -> None:
    """``response_format`` in ``extra`` (a dialect's url replies): SGLang's
    relative URL, resolved against the endpoint, fetched with the key."""
    stand_in = stand_ins("sglang")
    source = _project(tmp_path, stand_in)
    flow = _flow(_agent(options={"extra": {"response_format": "url"}}))
    out = _run(flow, tmp_path, source)
    (get,) = stand_in.gets()
    assert get["path"].startswith("/v1/images/") and get["headers"]["authorization"]
    assert Path(out["A"][0]).read_bytes() == _png()


# ── Retries: what is sent again, and what is not ───────────────────────


def _error(status: int, code: str | None = None, kind: str = "", **headers: str) -> Answer:
    return _json(
        status, {"error": {"message": f"status {status}", "type": kind, "code": code}}, **headers
    )


@pytest.mark.parametrize(
    "first",
    [
        _error(429, "rate_limit_exceeded", "requests", **{"Retry-After": "0"}),
        _error(429, "slow_down", "rate_limit_error"),
        _json(429, {"error": {"code": 429, "message": "busy", "type": "rate_limit_error"}}),
        _error(503, "server_is_overloaded", "service_unavailable_error"),
        _json(503, {"error": "No current model is configured", "code": "model_not_loaded"}),
    ],
    ids=["429-rate-limit", "429-slow-down", "429-localai", "503", "503-sd-server"],
)
def test_a_refusal_before_any_work_is_sent_again(
    tmp_path: Path, stand_ins: Callable[..., StandIn], first: Answer, capfd: Any
) -> None:
    stand_in = stand_ins("openai")
    source = _project(tmp_path, stand_in)
    stand_in.script = [first]
    out = _run(_flow(_agent()), tmp_path, source)
    assert len(stand_in.posts()) == 2
    assert Path(out["A"][0]).is_file()
    assert "trying again" in capfd.readouterr().out


def test_three_refusals_end_the_firing_after_three_requests(
    tmp_path: Path, stand_ins: Callable[..., StandIn], capfd: Any
) -> None:
    stand_in = stand_ins("openai")
    source = _project(tmp_path, stand_in)
    stand_in.script = [_error(503, "server_is_overloaded")] * 4
    with pytest.raises(RuntimeError, match="answered 503 server_is_overloaded.*in 3 attempts"):
        _run(_flow(_agent()), tmp_path, source)
    assert len(stand_in.posts()) == 3
    assert "d FAILED on fire #0 after 3 API request(s)" in capfd.readouterr().out


@pytest.mark.parametrize(
    ("answer", "said"),
    [
        (_error(500), "answered 500.*not sent again, since the server may have made, and billed"),
        (_error(502), "answered 502.*not sent again"),
        (_error(504), "answered 504.*not sent again"),
        (
            _error(429, "insufficient_quota", "insufficient_quota"),
            "answered 429 insufficient_quota",
        ),
        (_error(429, None, "insufficient_quota"), "answered 429: status 429"),
        (_error(429, "credit_balance_exhausted"), "429 credit_balance_exhausted"),
        (_error(429, "organization_spend_limit_exceeded"), "organization_spend_limit_exceeded"),
        (_error(503, "server_is_overloaded", **{"x-should-retry": "false"}), "answered 503"),
        (_error(401), "answered 401"),
        (_error(403, "misalignment_policy_violation"), "answered 403"),
        (_error(404, "model_not_found"), "answered 404 model_not_found"),
        (
            _json(400, {"error": "invalid output_format, must be one of [png, jpeg]"}),
            "invalid output_format",
        ),
        (_json(422, {"detail": [{"msg": "Field 'image' or 'url' is required"}]}), "answered 422"),
        (
            _json(
                400,
                {
                    "error": {
                        "message": "Your request was rejected by the safety system.",
                        "type": "image_generation_user_error",
                        "code": "moderation_blocked",
                        "moderation_details": {
                            "moderation_stage": "input",
                            "categories": ["violence"],
                        },
                    }
                },
            ),
            r"moderation_blocked.*moderation: .*violence",
        ),
        (
            (307, {"Location": "http://elsewhere.invalid/v1/images/generations"}, b""),
            "a redirect to http://elsewhere.invalid",
        ),
    ],
    ids=[
        "500",
        "502",
        "504",
        "429-insufficient-quota",
        "429-billing-code-in-type-only",
        "429-credit",
        "429-spend-limit",
        "503-should-not-retry",
        "401",
        "403",
        "404",
        "400-sd-server",
        "422-fastapi",
        "400-moderation",
        "307-redirect",
    ],
)
def test_a_request_that_may_have_run_or_will_be_refused_again_is_not_sent_again(
    tmp_path: Path, stand_ins: Callable[..., StandIn], answer: Answer, said: str
) -> None:
    stand_in = stand_ins("openai")
    source = _project(tmp_path, stand_in)
    stand_in.script = [answer]
    with pytest.raises(RuntimeError, match=said):
        _run(_flow(_agent()), tmp_path, source)
    assert len(stand_in.posts()) == 1
    assert not list((tmp_path / "out" / "r" / "work").rglob("*.png"))


def test_a_read_timeout_is_not_sent_again(
    tmp_path: Path, stand_ins: Callable[..., StandIn]
) -> None:
    stand_in = stand_ins("openai")
    stand_in.slow_s = 5.0
    source = _project(tmp_path, stand_in)
    started = time.monotonic()
    with pytest.raises(RuntimeError, match=r"no reply within timeout_ms \(0.5 s\).*may have made"):
        _run(_flow(_agent(timeout_ms=500)), tmp_path, source)
    assert time.monotonic() - started < 4.5
    assert len(stand_in.posts()) == 1


def test_the_wait_for_a_server_is_said(
    tmp_path: Path,
    stand_ins: Callable[..., StandIn],
    capfd: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A server says nothing until it answers: the run says that it waits,
    in the stream (docs/generation-progress.md) and in a line."""
    seen: list[dict[str, Any]] = []
    monkeypatch.setattr(RunEventStream, "publish", lambda self, event: seen.append(dict(event)))
    stand_in = stand_ins("openai")
    said: list[str] = []

    def answer(record: dict[str, Any]) -> Answer:
        deadline = time.monotonic() + 30
        while "d: waiting for the server\n" not in "".join(said) and time.monotonic() < deadline:
            said.append(capfd.readouterr().out)
            time.sleep(0.05)
        return _DIALECT_ANSWERS["openai"](stand_in, record)

    stand_in.script = [answer]
    source = _project(tmp_path, stand_in)
    _run(_flow(_agent()), tmp_path, source)
    assert "[wfpy][agent] d: waiting for the server\n" in "".join(said), said
    of_d = [e for e in seen if e.get("instance") == "d"]
    assert [e["type"] for e in of_d] == [
        "agent.message.start",
        "agent.generation.requested",
        "agent.message.end",
    ]
    assert of_d[1]["api"] == "openai" and of_d[1]["at"] <= time.time()


@pytest.mark.parametrize("ends", ["made", "failed"])
def test_the_line_of_a_wait_for_a_server_ends_with_its_firing(
    tmp_path: Path, stand_ins: Callable[..., StandIn], monkeypatch: pytest.MonkeyPatch, ends: str
) -> None:
    """Its thread says no more, however the firing ended."""
    made: list[Any] = []

    class Kept(media.Progress):
        def __init__(self, *args: Any) -> None:
            super().__init__(*args)
            made.append(self)

    monkeypatch.setattr(media, "Progress", Kept)
    stand_in = stand_ins("openai")
    if ends == "failed":
        stand_in.script = [_error(400, "invalid_size")]
    source = _project(tmp_path, stand_in)
    with contextlib.suppress(RuntimeError):
        _run(_flow(_agent()), tmp_path, source)
    (progress,) = made
    deadline = time.monotonic() + 30
    while progress._running and time.monotonic() < deadline:
        time.sleep(0.01)
    assert progress.closed and not progress._running


def test_a_connect_error_is_tried_three_times(
    tmp_path: Path, stand_ins: Callable[..., StandIn], capfd: Any
) -> None:
    stand_in = stand_ins("openai")
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        closed = probe.getsockname()[1]
    endpoint = f"http://127.0.0.1:{closed}/v1"
    source = _project(tmp_path, stand_in, theirs=endpoint)
    flow = _flow(_agent(endpoint=endpoint))
    with pytest.raises(RuntimeError, match="could not connect to .* in 3 attempts"):
        _run(flow, tmp_path, source)
    assert capfd.readouterr().out.count("trying again") == 2
    assert stand_in.requests == []


def test_retry_after_is_followed_and_capped(
    tmp_path: Path, stand_ins: Callable[..., StandIn], monkeypatch: pytest.MonkeyPatch
) -> None:
    stand_in = stand_ins("openai")
    source = _project(tmp_path, stand_in)
    stand_in.script = [_error(429, "rate_limit_exceeded", **{"Retry-After": "1"})]
    started = time.monotonic()
    _run(_flow(_agent()), tmp_path, source, run_id="one-second")
    assert 1.0 <= time.monotonic() - started < 5
    monkeypatch.setattr(media, "RETRY_AFTER_CAP_S", 0.3)
    stand_in.script = [_error(429, "rate_limit_exceeded", **{"Retry-After": "3600"})]
    started = time.monotonic()
    _run(_flow(_agent()), tmp_path, source, run_id="capped")
    assert time.monotonic() - started < 3
    stand_in.script = [_error(503, None, **{"Retry-After-Ms": "200"})]
    _run(_flow(_agent()), tmp_path, source, run_id="ms")
    assert len(stand_in.posts()) == 6


# ── The reply ────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("answer", "said"),
    [
        (
            _json(200, {"data": [{"b64_json": _b64(_jpeg())}]}),
            r"is JPEG, and output 'A' \(.png\) asks for PNG",
        ),
        (_json(200, {"data": [{"b64_json": _b64(b"GIF89a" + b"\x00" * 20)}]}), "is GIF"),
        (_json(200, {"data": [{"b64_json": "not base64!"}]}), "is not base64"),
        (_json(200, {"data": []}), r"gave 0 image\(s\) in 'data', for 1 output port"),
        (_json(200, {"data": [{}]}), "neither b64_json nor url"),
        ((200, {"Content-Type": "text/html"}, b"<html>"), "is not JSON"),
    ],
    ids=["jpeg-for-png", "gif", "not-base64", "no-data", "empty-item", "not-json"],
)
def test_a_reply_of_the_wrong_format_or_shape_fails_the_firing(
    tmp_path: Path, stand_ins: Callable[..., StandIn], answer: Answer, said: str
) -> None:
    stand_in = stand_ins("openai")
    source = _project(tmp_path, stand_in)
    stand_in.script = [answer]
    with pytest.raises(RuntimeError, match=said):
        _run(_flow(_agent()), tmp_path, source)
    assert len(stand_in.posts()) == 1
    assert not list((tmp_path / "out" / "r" / "work").rglob("*.png"))


def test_a_reply_with_fewer_images_than_ports_fails_the_firing(
    tmp_path: Path, stand_ins: Callable[..., StandIn]
) -> None:
    """A firing fills every output port, or fails and sends on none: the
    one image a reply gave for two ports goes nowhere."""
    stand_in = stand_ins("openai")
    source = _project(tmp_path, stand_in)
    stand_in.script = [_json(200, {"data": [{"b64_json": _b64(_png())}]})]
    ports = ("A", "B")
    with pytest.raises(RuntimeError, match=r"gave 1 image\(s\) in 'data', for 2 output port\(s\)"):
        _run(_flow(_agent(ports), ports), tmp_path, source)
    assert len(stand_in.posts()) == 1
    assert not list((tmp_path / "out").rglob("*.png"))


def test_a_url_of_the_wrong_format_redirected_or_too_large_fails_and_is_not_followed(
    tmp_path: Path, stand_ins: Callable[..., StandIn], monkeypatch: pytest.MonkeyPatch
) -> None:
    stand_in = stand_ins("localai")
    source = _project(tmp_path, stand_in)
    flow = _flow(_agent(options={"extra": {"response_format": "url"}}))
    stand_in.served["/generated-images/j.png"] = _jpeg()
    stand_in.script = [_json(200, {"data": [{"url": "/generated-images/j.png"}]})]
    with pytest.raises(RuntimeError, match="is JPEG"):
        _run(flow, tmp_path, source, run_id="jpeg")
    stand_in.script = [_json(200, {"data": [{"url": "/generated-images/moved.png"}]})]
    stand_in.get_script = [(302, {"Location": "/generated-images/j.png"}, b"")]
    with pytest.raises(RuntimeError, match="answered 302, a redirect, which wfpy does not follow"):
        _run(flow, tmp_path, source, run_id="redirect")
    assert [g["path"] for g in stand_in.gets()] == [
        "/generated-images/j.png",
        "/generated-images/moved.png",
    ]
    stand_in.script = [_json(200, {"data": [{"url": "file:///etc/passwd"}]})]
    with pytest.raises(RuntimeError, match="fetches http and https only"):
        _run(flow, tmp_path, source, run_id="file")
    monkeypatch.setattr(media, "MAX_IMAGE_BYTES", 64)
    stand_in.served["/generated-images/big.png"] = _png(40, 40)
    stand_in.script = [_json(200, {"data": [{"url": "/generated-images/big.png"}]})]
    with pytest.raises(RuntimeError, match="larger than 64 bytes"):
        _run(flow, tmp_path, source, run_id="large")
    assert len(stand_in.posts()) == 4 and len(stand_in.gets()) == 3
    assert not list((tmp_path / "out").rglob("generated/*.png"))


def test_a_reply_too_large_is_not_read_further(
    tmp_path: Path, stand_ins: Callable[..., StandIn], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(media, "MAX_IMAGE_BYTES", 64)
    stand_in = stand_ins("openai")
    source = _project(tmp_path, stand_in)
    stand_in.script = [
        _json(200, {"data": [{"b64_json": _b64(_png(60, 60))}], "pad": "x" * 2_000_000})
    ]
    with pytest.raises(RuntimeError, match="was larger than"):
        _run(_flow(_agent()), tmp_path, source)
    assert len(stand_in.posts()) == 1


def test_a_data_url_and_the_usage_and_revised_prompt_are_kept(
    tmp_path: Path, stand_ins: Callable[..., StandIn]
) -> None:
    stand_in = stand_ins("openai")
    source = _project(tmp_path, stand_in)
    stand_in.script = [
        _json(
            200,
            {
                "data": [
                    {"url": f"data:image/png;base64,{_b64(_png())}", "revised_prompt": "a red fox"}
                ],
                "usage": {"input_tokens": 3, "output_tokens": 9},
            },
        )
    ]
    out = _run(_flow(_agent()), tmp_path, source)
    assert Path(out["A"][0]).read_bytes() == _png()
    debug = json.loads(
        next((tmp_path / "out" / "r" / "agent-debug").glob("d__response_raw__0.json")).read_text()
    )
    assert debug["serverUsage"] == {"input_tokens": 3, "output_tokens": 9}
    assert debug["revisedPrompts"] == {"A": "a red fox"}
    assert debug["endpoint"] == stand_in.endpoint and debug["keyFrom"] == KEY_ENV
    assert debug["requests"] == 1 and debug["seedsSent"] is False
    # What it made, in the run's record too.
    record = json.loads((tmp_path / "out" / "r" / "run.wf-run.json").read_text())
    (made,) = record["generated"]
    assert (made["instance"], made["fire"]) == ("d", 0)
    ((port, width, height),) = [(o["port"], o["width"], o["height"]) for o in made["outputs"]]
    assert port == "A" and width > 0 and height > 0


# ── A private address from a public server ──────────────────────────────


def test_a_public_server_s_url_to_a_private_address_is_refused(
    stand_ins: Callable[..., StandIn],
) -> None:
    stand_in = stand_ins("localai", key=None)
    stand_in.served["/x.png"] = _png()
    session = client.Session(stand_in.endpoint, "", 5.0)
    try:
        with pytest.raises(
            client.RefusedAddress, match="an address of this machine or of a private"
        ):
            session.exchange("GET", f"{stand_in.origin}/x.png", limit=1000, public_only=True)
        reply = session.exchange("GET", f"{stand_in.origin}/x.png", limit=1000)
        assert reply.status == 200 and not session.endpoint_is_public()
    finally:
        session.close()
    assert len(stand_in.gets()) == 1


@pytest.mark.parametrize(
    ("address", "public"),
    [
        ("8.8.8.8", True),
        ("1.1.1.1", True),
        ("2001:4860:4860::8888", True),
        ("2606:4700::1111", True),
        # The forms that hold an IPv4 address: public when it is.
        ("::ffff:8.8.8.8", True),
        ("64:ff9b::808:808", True),
        ("2002:808:808::1", True),
        ("127.0.0.1", False),
        ("10.1.2.3", False),
        ("172.16.0.1", False),
        ("192.168.1.1", False),
        ("169.254.169.254", False),
        ("100.64.0.1", False),
        ("0.0.0.0", False),
        ("192.0.0.1", False),
        ("192.0.0.9", False),
        ("192.0.2.1", False),
        ("198.18.0.1", False),
        ("224.0.0.1", False),
        ("239.255.255.250", False),
        ("240.0.0.1", False),
        ("255.255.255.255", False),
        ("::", False),
        ("::1", False),
        ("fe80::1", False),
        ("fe80::1%1", False),
        ("fc00::1", False),
        ("fd12:3456::1", False),
        ("fec0::1", False),
        ("ff02::1", False),
        ("ff0e::1", False),
        ("2001:db8::1", False),
        ("2001::1", False),
        ("3fff::1", False),
        ("::ffff:127.0.0.1", False),
        ("::ffff:10.0.0.1", False),
        ("64:ff9b::a00:1", False),
        ("64:ff9b::7f00:1", False),
        ("::a00:1", False),
        ("::7f00:1", False),
        ("::ffff:0:a00:1", False),
        ("::ffff:0:7f00:1", False),
        ("2002:a00:1::1", False),
        ("2002:7f00:1::1", False),
        ("not an address", False),
    ],
)
def test_only_an_address_of_the_internet_s_unicast_space_is_public(
    address: str, public: bool
) -> None:
    """Global unicast only, from wfpy's own table, the same on every Python
    (``ipaddress``'s ``is_global`` has changed between releases, and counts
    ``::a00:1`` as global); an IPv6 form that holds an IPv4 address is
    public only when that address is."""
    assert client._is_public(address) is public


def test_a_public_endpoint_s_url_to_this_machine_is_refused_in_a_firing(
    tmp_path: Path, stand_ins: Callable[..., StandIn], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The firing asks for the image with ``public_only`` set from where
    the endpoint's requests went: a private endpoint's URL to this machine
    is fetched, a public one's is not."""
    stand_in = stand_ins("localai")
    stand_in.served["/x.png"] = _png()
    source = _project(tmp_path, stand_in)
    url = {"data": [{"url": f"{stand_in.origin}/x.png"}]}
    stand_in.script = [_json(200, url)]
    out = _run(_flow(_agent()), tmp_path, source, run_id="private")
    assert Path(out["A"][0]).read_bytes() == _png() and len(stand_in.gets()) == 1
    monkeypatch.setattr(client.Session, "endpoint_is_public", lambda self: True)
    stand_in.script = [_json(200, url)]
    with pytest.raises(
        RuntimeError, match=r"is at http://127\.0\.0\.1:\d+/x\.png: .* does not fetch"
    ):
        _run(_flow(_agent()), tmp_path, source, run_id="public")
    assert len(stand_in.gets()) == 1 and len(stand_in.posts()) == 2


# ── Attempts, a resume and a replay ─────────────────────────────────────


def test_a_failed_validator_sends_one_more_request_with_the_next_seed(
    tmp_path: Path, stand_ins: Callable[..., StandIn]
) -> None:
    stand_in = stand_ins("vllm-omni")
    source = _project(tmp_path, stand_in)
    marker = tmp_path / "failed-once"
    check = tmp_path / "check.py"
    check.write_text(
        "import pathlib, sys\n"
        f"m = pathlib.Path({str(marker)!r})\n"
        "if not m.exists():\n    m.write_text('x'); sys.exit(1)\n"
    )
    validators = [{"cmd": sys.executable, "args": [str(check), "{file}"], "max_repair_attempts": 2}]
    _run(_flow(_agent(output_validators=validators)), tmp_path, source)
    seeds = [p["read"]["seed"] for p in stand_in.posts()]
    assert seeds == [gen.firing_seed(0, "d", 0, a, "A") for a in (0, 1)]


def _subjects(*values: str) -> Any:
    @task
    class Subjects:
        _i: int = 0

        class Ports:
            Out = Port[str](direction="out")

        @action(consumes={}, produces={"Out": 1})
        @guard(lambda self: self._i < len(values))
        def emit(self) -> str:
            self._i += 1
            return values[self._i - 1]

    return Subjects


def test_a_resume_and_a_replay_do_not_ask_again_for_what_the_journal_holds(
    tmp_path: Path, stand_ins: Callable[..., StandIn]
) -> None:
    stand_in = stand_ins("sd-server")
    source = _project(tmp_path, stand_in)
    Subjects = _subjects("a fox", "a hill", "a boat")
    Draw = _agent()

    @workflow(outputs={"A": File})
    def flow() -> None:
        s = Subjects()
        d = Draw()
        connect(s.Out, d.Subject)
        connect(d.A, "A")

    out_dir = tmp_path / "out"
    stand_in.script = [lambda record: _sd_server(stand_in, record), _error(500)]
    with pytest.raises(RuntimeError, match="answered 500"):
        run(flow, out_dir=str(out_dir), run_id="failed", source_path=source, max_workers=1)
    assert len(stand_in.posts()) == 2
    resumed = run(
        flow,
        out_dir=str(out_dir),
        run_id="resumed",
        source_path=source,
        max_workers=1,
        resume_from=str(out_dir / "failed"),
    )
    # The first firing's picture is the journal's: only the failed firing
    # and the one after it are asked for.
    prompts = [p["json"]["prompt"].split(" <sd_cpp_extra_args>")[0] for p in stand_in.posts()]
    assert prompts == [f"{s}, watercolor" for s in ("a fox", "a hill", "a hill", "a boat")]
    assert len(resumed["A"]) == 3
    clean = run(flow, out_dir=str(out_dir), run_id="clean", source_path=source, max_workers=1)
    asked = len(stand_in.posts())
    steps = json.loads((out_dir / "clean" / "run.wf-queues.json").read_text())["steps"]
    replayed = run(
        flow,
        out_dir=str(out_dir),
        run_id="at",
        source_path=source,
        max_workers=1,
        resume_from=str(out_dir / "clean"),
        at_step=len(steps),
    )
    assert len(stand_in.posts()) == asked
    assert [Path(p).read_bytes() for p in replayed["A"]] == [
        Path(p).read_bytes() for p in clean["A"]
    ]


# ── A cancel ─────────────────────────────────────────────────────────────


def test_an_interrupt_of_the_run_ends_a_request_in_flight_from_another_thread(
    tmp_path: Path, stand_ins: Callable[..., StandIn]
) -> None:
    """`Generations.interrupt`, as a run's Ctrl-C calls it from the main
    thread while a worker waits for the server: the socket is shut, the
    server sees the connection close, and the firing ends at once."""
    stand_in = stand_ins("openai")
    stand_in.slow_s = 30.0
    source = _project(tmp_path, stand_in)
    Draw = _agent()
    generations = Generations()
    result: dict[str, Any] = {}
    out = tmp_path / "work"

    def fire() -> None:
        spec = Draw._wfpy_meta.agent_spec
        result["reply"] = gen.invoke_generation(
            spec,
            json.dumps({"instance": "d", "inputs": {"Subject": "a fox"}}),
            plan_options={
                "source_path": source,
                "_wf_generations": generations,
                "_wf_instance_path": "d",
                "_wf_input_ports": Draw._wfpy_meta.input_ports,
                "_wf_out_dir": str(out),
            },
            output_ports=Draw._wfpy_meta.output_ports,
        )

    thread = threading.Thread(target=fire)
    thread.start()
    assert stand_in.answering.wait(10)
    started = time.monotonic()
    generations.interrupt()
    thread.join(5)
    assert not thread.is_alive() and time.monotonic() - started < 2
    text, messages, error, debug = result["reply"]
    assert text == "" and "interrupted" in str(error) and "may still finish, and bill" in str(error)
    assert stand_in.closed_early.wait(5)
    assert len(stand_in.posts()) == 1 and debug["requests"] == 1
    assert not list(out.rglob("*.png"))


_INTERRUPTED = """
import json, os, signal, sys, threading, time
from wfpy import File, Port, agent, connect, loop, run, workflow

# A process started in the background inherits SIGINT ignored.
signal.signal(signal.SIGINT, signal.default_int_handler)

@agent(prompt="{in.Subject}", transport="http-media", model="m", timeout_ms=600_000)
class Draw:
    class Ports:
        Subject = Port[str](direction="in")
        A = Port[File](direction="out", ext=".png")

if sys.argv[3] == "loop":
    @workflow(outputs={"A": File})
    def flow():
        lp = loop(["a fox"])
        with lp:
            d = Draw()
            connect(lp.item, d.Subject)
            connect(d.A, "A")
    inputs = {}
else:
    @workflow(inputs={"Subject": str}, outputs={"A": File})
    def flow():
        d = Draw()
        connect("Subject", d.Subject)
        connect(d.A, "A")
    inputs = {"Subject": "a fox"}

def interrupt():
    while not os.path.exists(sys.argv[4]):
        time.sleep(0.02)
    sent["at"] = time.monotonic()
    os.kill(os.getpid(), signal.SIGINT)

sent = {}
threading.Thread(target=interrupt, daemon=True).start()
try:
    run(flow, inputs, out_dir=sys.argv[1], run_id="r", source_path=sys.argv[2])
    print(json.dumps({"interrupted": False}))
except KeyboardInterrupt:
    print(json.dumps({"interrupted": True, "after_s": time.monotonic() - sent["at"],
                      "threads": [t.name for t in threading.enumerate() if t.is_alive()]}))
"""


@pytest.mark.skipif(os.name != "posix", reason="SIGINT to itself")
@pytest.mark.parametrize("body", ["worker", "loop"])
def test_ctrl_c_during_a_request_ends_the_run_promptly(
    tmp_path: Path, stand_ins: Callable[..., StandIn], body: str
) -> None:
    """A Ctrl-C while the server makes the image, on a worker thread and on
    the scheduler's thread (a ``loop()`` body): the run ends within 3 s, the
    connection is closed, and one request was sent."""
    stand_in = stand_ins("openai")
    stand_in.slow_s = 60.0
    source = _project(tmp_path, stand_in)
    flag = tmp_path / "asked"
    original = stand_in.answering

    class Flagged(threading.Event):
        def set(self) -> None:
            flag.write_text("x")
            original.set()

    stand_in.answering = Flagged()
    script = tmp_path / "interrupted.py"
    script.write_text(_INTERRUPTED)
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(
            [str(Path(wfpy.__file__).resolve().parent.parent), os.environ.get("PYTHONPATH", "")]
        ),
        "XDG_CONFIG_HOME": str(tmp_path / "config"),
        KEY_ENV: KEY,
    }
    started = time.monotonic()
    done = subprocess.run(
        [sys.executable, str(script), str(tmp_path / "out"), source, body, str(flag)],
        capture_output=True,
        text=True,
        env=env,
        timeout=60,
    )
    assert done.returncode == 0, done.stderr[-2000:]
    result = json.loads(done.stdout.strip().splitlines()[-1])
    assert result["interrupted"] and result["after_s"] < 3, result
    assert time.monotonic() - started < 30
    assert stand_in.closed_early.wait(5)
    assert len(stand_in.posts()) == 1
    _no_key_in(tmp_path / "out", done.stdout, done.stderr)


# ── The settings: tables, models list, pull ─────────────────────────────


def test_an_http_table_takes_its_keys_and_refuses_a_loaded_model_s(tmp_path: Path) -> None:
    from wfpy import connectors

    root = tmp_path / "p"
    (root / ".wfpy").mkdir(parents=True)
    file = root / ".wfpy" / "connectors.toml"

    def load(toml: str) -> Any:
        file.write_text(toml)
        return connectors.load_models(root, user=tmp_path / "none.toml", workspace=file)

    table = load(
        '[models.m]\nengine = "http"\nendpoint = "http://h:1/v1/"\n'
        'api = "sglang"\napi_key_env = "K"\n'
    )
    assert (table["m"].endpoint, table["m"].api, table["m"].api_key_env) == (
        "http://h:1/v1",
        "sglang",
        "K",
    )
    for toml, said in [
        ('[models.m]\nengine = "http"\nrevision = "x"\n', "has no key 'revision'"),
        ('[models.m]\nengine = "http"\ndownload = true\n', "has no key 'download'"),
        ('[models.m]\nengine = "http"\napi = "comfy"\n', "api must be one of"),
        ('[models.m]\nengine = "http"\nendpoint = "http://u:p@h/v1"\n', "user name or a password"),
        ('[models.m]\nengine = "http"\napi_key_env = "not a name"\n', "api_key_env names"),
        (
            '[models.m]\nengine = "diffusers"\nmodel = "org/m"\nendpoint = "http://h/v1"\n',
            "has no key 'endpoint'",
        ),
    ]:
        with pytest.raises(ValueError, match=said):
            load(toml)


def test_a_table_of_one_transport_is_refused_by_the_other(
    tmp_path: Path, stand_ins: Callable[..., StandIn]
) -> None:
    stand_in = stand_ins("openai")
    source = _project(tmp_path, stand_in, extra="")
    with open(Path(source).parent / ".wfpy" / "connectors.toml", "a") as handle:
        handle.write('[models.local]\nengine = "fake"\n')
    with pytest.raises(ValueError, match="engine = 'fake'.*runs on transport='local'"):
        _run(_flow(_agent(model="local")), tmp_path, source, run_id="a")

    @agent(prompt="{in.Subject}", transport="local", model="m")
    class Local:
        class Ports:
            Subject = Port[str](direction="in")
            A = Port[File](direction="out", ext=".png")

    with pytest.raises(ValueError, match="asks for it with transport='http-media'"):
        _run(_flow(Local), tmp_path, source, run_id="b")
    assert stand_in.requests == []


def _cli(*args: str, env: dict[str, str], cwd: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "wfpy.cli", *args],
        capture_output=True,
        text=True,
        env=env,
        cwd=cwd,
        timeout=60,
    )


def test_models_list_says_the_endpoint_check_asks_the_list_and_pull_refuses(
    tmp_path: Path, stand_ins: Callable[..., StandIn]
) -> None:
    stand_in = stand_ins("vllm-omni")
    source = Path(_project(tmp_path, stand_in))
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(
            [str(Path(wfpy.__file__).resolve().parent.parent), os.environ.get("PYTHONPATH", "")]
        ),
        "XDG_CONFIG_HOME": str(tmp_path / "config"),
        KEY_ENV: KEY,
    }
    listed = _cli("models", "list", env=env, cwd=source.parent)
    assert listed.returncode == 0, listed.stderr
    assert (
        f"served-model at {stand_in.endpoint} (api vllm-omni, key from {KEY_ENV})" in listed.stdout
    )
    checked = _cli("models", "list", "--check", "--json", env=env, cwd=source.parent)
    assert checked.returncode == 0, checked.stderr
    (row,) = json.loads(checked.stdout)["models"]
    assert row["state"] == "served" and row["ready"] is True
    (get,) = stand_in.gets()
    assert get["path"] == "/v1/models" and get["headers"]["authorization"] == f"Bearer {KEY}"
    assert stand_in.posts() == []
    stand_in.model = "another"
    checked = _cli("models", "list", "--check", env=env, cwd=source.parent)
    assert checked.returncode == 1 and "not in the server's list of models" in checked.stdout
    pulled = _cli("models", "pull", "m", env=env, cwd=source.parent)
    assert pulled.returncode == 1 and "there is nothing to pull" in pulled.stderr
    for text in (listed.stdout, checked.stdout, checked.stderr, pulled.stderr):
        assert KEY not in text
    assert stand_in.posts() == []


# ── What leaves a firing: the key and a URL's user name ─────────────────


def _echoing(status: int, **headers: str) -> Callable[[dict[str, Any]], Answer]:
    """A refusal that quotes the request's ``Authorization`` back."""
    return lambda record: _json(
        status,
        {
            "error": {
                "message": f"slow down {record['headers'].get('authorization')}",
                "code": "rate_limit_exceeded" if status in (429, 503) else "bad_request",
            }
        },
        **headers,
    )


@pytest.mark.parametrize("status", [429, 503])
def test_a_key_echoed_in_a_refusal_sent_again_is_not_on_the_trying_again_line(
    tmp_path: Path, stand_ins: Callable[..., StandIn], capfd: Any, status: int
) -> None:
    """The review's case: the line that says a request is sent again quoted
    the server's text without the key left out."""
    stand_in = stand_ins("openai")
    source = _project(tmp_path, stand_in)
    stand_in.script = [_echoing(status, **{"Retry-After": "0"})]
    _run(_flow(_agent()), tmp_path, source)
    printed = capfd.readouterr()
    (line,) = [line for line in printed.out.splitlines() if "trying again" in line]
    assert "slow down Bearer [key]" in line
    _no_key_in(tmp_path / "out", printed.out, printed.err)
    assert len(stand_in.posts()) == 2


_A_FLOW = """
from wfpy import File, Port, agent, connect, workflow


@agent(transport="http-media", model="m", prompt="{in.Subject}, watercolor")
class Draw:
    class Ports:
        Subject = Port[str](direction="in")
        A = Port[File](direction="out", ext=".png")


@workflow(inputs={"Subject": str}, outputs={"A": File})
def flow():
    d = Draw()
    connect("Subject", d.Subject)
    connect(d.A, "A")
"""


@pytest.mark.parametrize("ending", ["made", "fetched", "refused"])
def test_a_whole_run_with_its_debug_holds_the_key_nowhere(
    tmp_path: Path, stand_ins: Callable[..., StandIn], ending: str
) -> None:
    """``wfpy run --verbose --agent-debug`` against a server that quotes the
    key in a refusal sent again, then in an image's reply, in a URL of the
    image with a user name, a password and a signature, or in a refusal
    that ends the firing: no line of stdout or stderr and no file holds the
    key, nor the URL's secrets (httpx logs a request's URL at the level
    ``INFO`` that every run sets)."""
    stand_in = stand_ins("openai")
    source = Path(_project(tmp_path, stand_in))
    source.write_text(_A_FLOW)
    stand_in.script = [_echoing(429, **{"Retry-After": "0"})]
    secrets = ("wfpy-user", "wfpy-pass-5e1d", "sig-0c41")
    if ending == "refused":
        stand_in.script.append(_echoing(400))
    elif ending == "fetched":
        stand_in.served["/x.png"] = _png()
        host = stand_in.origin.split("//", 1)[1]
        url = f"http://{secrets[0]}:{secrets[1]}@{host}/x.png?s={secrets[2]}"
        stand_in.script.append(_json(200, {"data": [{"url": url}]}))
    else:
        stand_in.script.append(
            lambda record: _json(
                200,
                {
                    "data": [{"b64_json": _b64(_png()), "revised_prompt": "a fox"}],
                    "usage": {"note": record["headers"]["authorization"]},
                },
            )
        )
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(
            [str(Path(wfpy.__file__).resolve().parent.parent), os.environ.get("PYTHONPATH", "")]
        ),
        "XDG_CONFIG_HOME": str(tmp_path / "config"),
        KEY_ENV: KEY,
    }
    done = _cli(
        "run",
        str(source),
        "--verbose",
        "--agent-debug",
        "-i",
        "Subject=a fox",
        "-o",
        str(tmp_path / "out"),
        env=env,
        cwd=source.parent,
    )
    assert (done.returncode == 0) is (ending != "refused"), done.stdout + done.stderr
    assert "slow down Bearer [key]" in done.stdout
    assert "Bearer [key]" in (done.stdout if ending == "made" else done.stdout + done.stderr)
    assert len(stand_in.posts()) == 2
    assert list((tmp_path / "out").rglob("*")), "the run wrote nothing"
    _no_key_in(tmp_path, done.stdout, done.stderr)
    for secret in secrets:
        assert secret not in done.stdout + done.stderr
        for path in (tmp_path / "out").rglob("*"):
            assert not path.is_file() or secret.encode() not in path.read_bytes(), path


def _failed_in_fields(tmp_path: Path, said: Exception) -> dict[str, Any]:
    """The fields of the run's error, which the record has beside its line."""
    fields = fields_of(said)
    record = json.loads((tmp_path / "out" / "r" / "run.wf-run.json").read_text(encoding="utf-8"))
    (firing,) = record["error"]["firingsFailedOrStopped"]
    for each in (record["error"], firing):
        assert fields == {name: each[name] for name in fields}
    assert record["error"]["message"] == str(said)
    return fields


def test_a_failed_request_says_itself_in_fields_with_no_part_of_the_key(
    tmp_path: Path, stand_ins: Callable[..., StandIn]
) -> None:
    stand_in = stand_ins("openai")
    source = _project(tmp_path, stand_in)
    stand_in.script = [_echoing(400)]
    with pytest.raises(media.Failure) as err:
        _run(_flow(_agent()), tmp_path, source)
    fields = _failed_in_fields(tmp_path, err.value)
    model = {"name": "m", "id": stand_in.model, "revision": None}
    assert (fields.pop("engine"), fields.pop("model")) == ("http", model)
    # No host runs it, and a server's refusal has no code of wfpy's.
    assert list(fields) == ["reason"] and fields["reason"].startswith("the openai server at ")
    assert "slow down Bearer [key]" in fields["reason"]
    assert str(err.value) == (
        f"d: {fields['reason']}. This was the engine 'http' with the model 'm', on the image "
        f"server {stand_in.endpoint}."
    )
    _no_key_in(tmp_path / "out", str(err.value), json.dumps(fields))


def test_an_input_that_is_not_there_is_said_as_a_models_on_this_machine(
    tmp_path: Path, stand_ins: Callable[..., StandIn]
) -> None:
    stand_in = stand_ins("openai")
    source, gone = _project(tmp_path, stand_in), tmp_path / "nowhere.png"
    flow = _flow(_agent(images=("Photo",)), images=("Photo",))
    with pytest.raises(InputRefused) as err:
        _run(flow, tmp_path, source, inputs={"Photo": str(gone)})
    fields = _failed_in_fields(tmp_path, err.value)
    reason = f"the file of the image input 'Photo' does not exist: {gone}"
    assert str(err.value) == f"d: {reason}"
    assert (fields["code"], fields["engine"], fields["reason"]) == ("bad-input", "http", reason)
    assert not stand_in.requests


def test_an_error_said_again_keeps_its_fields_without_the_key() -> None:
    said = media._Said()
    said.key(KEY)
    failure = FailedGeneration("d", f"it sent {KEY}", "http", {"name": "m", "id": f"x/{KEY}"})
    error = media.Failure(failure.line())
    error.failure = failure  # type: ignore[attr-defined]
    again = said.error(error)
    assert again is not None and KEY not in str(again)
    fields = fields_of(again)
    assert (fields["reason"], fields["model"]["id"]) == ("it sent [key]", "x/[key]")


@pytest.mark.parametrize("verbose", [False, True], ids=["plain", "verbose"])
def test_wfpy_run_ends_a_failed_request_with_its_message_and_no_traceback(
    tmp_path: Path, stand_ins: Callable[..., StandIn], verbose: bool
) -> None:
    """A request the server ends (a 500) fails the firing with wfpy's own
    message, which `wfpy run` prints as its last line, `Error: ...`, with
    exit status 1 and no traceback but with ``--verbose``
    (`_validation_runtime.told_to_the_person`)."""
    stand_in = stand_ins("openai")
    source = Path(_project(tmp_path, stand_in))
    source.write_text(_A_FLOW)
    stand_in.script = [_error(500, "server_error", "server_error")]
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(
            [str(Path(wfpy.__file__).resolve().parent.parent), os.environ.get("PYTHONPATH", "")]
        ),
        "XDG_CONFIG_HOME": str(tmp_path / "config"),
        KEY_ENV: KEY,
    }
    done = _cli(
        "run",
        str(source),
        *(["--verbose"] if verbose else []),
        "-i",
        "Subject=a fox",
        "-o",
        str(tmp_path / "out"),
        env=env,
        cwd=source.parent,
    )
    assert done.returncode == 1, done.stdout + done.stderr
    assert len(stand_in.posts()) == 1
    last = done.stderr.splitlines()[-1]
    assert last.startswith("Error: d: the openai server at http://127.0.0.1:"), done.stderr
    assert last.endswith(
        f"This was the engine 'http' with the model 'm', on the image server {stand_in.endpoint}."
    ), last
    assert "500" in last, last
    assert ("Traceback" in done.stderr) is verbose, done.stderr


def test_a_key_is_left_out_in_each_form_and_before_a_cut() -> None:
    said = media._Said()
    key = 'sk/a+b"c d'
    said.key(key)
    forms = [
        key,
        "sk%2Fa%2Bb%22c%20d",  # quote(safe="")
        "sk/a%2Bb%22c%20d",  # quote()
        "sk%2fa%2bb%22c+d",  # quote_plus(), lower-case hex
        'sk\\/a+b\\"c d',  # JSON with an escaped slash
        "sk\\u002fa+b\\u0022c\\u0020d",  # JSON escaping every character
    ]
    assert said.text(" | ".join(forms)) == " | ".join(["[key]"] * len(forms))
    # A server's text cut at its bound: the key goes before the cut, so no
    # part of it is left at the end.
    quoted = said.quoted("x" * 395 + key, 400)
    assert quoted == "x" * 395 + "[key]" and "sk/" not in quoted
    assert said.value({key: [key, (key,)], "n": 1}) == {"[key]": ["[key]", ["[key]"]], "n": 1}
    said.userinfo("http://who:pw%40x@host/y")
    assert said.text("at http://who:pw%40x@host/y and who:pw@x@") == "at http://host/y and "


def test_a_key_quoted_past_the_bound_of_a_server_s_text_is_not_half_shown(
    tmp_path: Path, stand_ins: Callable[..., StandIn], capfd: Any
) -> None:
    stand_in = stand_ins("openai")
    source = _project(tmp_path, stand_in)
    stand_in.script = [
        lambda record: _json(
            400, {"error": {"message": "y" * 380 + " " + record["headers"]["authorization"]}}
        )
    ]
    with pytest.raises(RuntimeError) as err:
        _run(_flow(_agent()), tmp_path, source)
    assert "Bearer [key]" in str(err.value) and KEY[:8] not in str(err.value)
    printed = capfd.readouterr()
    _no_key_in(tmp_path / "out", printed.out, printed.err)


def test_a_key_cut_by_the_end_of_the_window_read_is_not_said_in_part() -> None:
    """A body of a few megabytes, mostly whitespace, that holds the key
    across the end of the window ``quoted`` reads: no part of the key is
    said, and the read is bounded (1 s per 10 MB, 10 s at 100 MB, before
    the window)."""
    said = media._Said()
    said.key(KEY)
    window = media._Said.WINDOW
    for spelling in (KEY, urllib.parse.quote(KEY, safe=""), json.dumps(KEY)[1:-1]):
        for into in range(1, len(spelling)):
            body = " " * (window - into) + spelling + " the rest " + "z" * (4 << 20)
            started = time.monotonic()
            shown = said.quoted(body, 400)
            assert time.monotonic() - started < 5
            assert shown == "", (spelling, into, shown)
    # Within the window, the key is replaced as before.
    assert said.quoted(" " * 1000 + KEY + " " + "z" * (4 << 20), 30) == "[key] " + "z" * 24


#: A key with a character of each kind a spelling writes otherwise.
_AWKWARD_KEY = 'sk-rv/ZZQ9 a+b="c"\\d~!:@&'


@pytest.mark.parametrize("key", [KEY, _AWKWARD_KEY], ids=["plain key", "awkward key"])
def test_a_key_across_the_cut_of_a_long_text_is_not_said_in_part(
    key: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A text longer than the window ``quoted`` reads is cut at the
    window less the widest spelling of a key: a key in any of its
    spellings, starting 1 to its length characters before that cut, after
    whitespace and with text after it, is found whole and said as
    ``[key]``, and no six characters of it in a row. Every start, on a
    window of 8 KiB (the rule does not depend on its size); three, on the
    window of a run."""
    parts = _key_parts(key)

    def shown(spelling: str, before: int) -> str:
        said = media._Said()
        said.key(key)
        cut = media._Said.WINDOW - said._longest
        text = " " * (cut - before) + spelling + " end" + "z" * (2 * said._longest)
        return said.quoted(text, 400)

    for name, spelling in _spellings(key).items():
        for before in (1, len(spelling) // 2, len(spelling)):
            said = shown(spelling, before)
            assert said == "[key]", (name, before, said)
            assert not [part for part in parts if part in said], (name, before, said)
    monkeypatch.setattr(media._Said, "WINDOW", 8 << 10)
    for name, spelling in _spellings(key).items():
        for before in range(1, len(spelling) + 1):
            said = shown(spelling, before)
            assert said == "[key]", (name, before, said)
            assert not [part for part in parts if part in said], (name, before, said)


def test_the_log_filter_lets_records_through_after_an_interrupt_at_any_opcode_of_a_span(
    stand_ins: Callable[..., StandIn],
) -> None:
    """A ``KeyboardInterrupt`` at each opcode of ``Session.exchange`` and of
    ``Session.close``: afterwards, this thread's httpx records pass. The
    span is named by its frame, which an interrupt leaves off the stack."""
    stand_in = stand_ins("openai")
    stand_in.served["/x"] = b"{}"
    url = stand_in.origin + "/x"
    record = logging.LogRecord("httpx", logging.INFO, __file__, 1, "HTTP Request", None, None)
    targets = {client.Session.exchange.__code__, client.Session.close.__code__}

    def interrupted_at(call: str, n: int) -> tuple[bool, int]:
        """Whether the n-th opcode event of the span came (and was
        interrupted), and how many came (n of 0: none interrupted)."""
        seen = [0]
        fired = [False]

        def local(frame: Any, event: str, arg: Any) -> Any:
            # Set again on every event: from Python 3.12, set on the call
            # alone (before the frame has its trace function), it gives no
            # opcode event, and the test would interrupt nothing.
            frame.f_trace_opcodes = True
            if event == "opcode":
                seen[0] += 1
                if seen[0] == n and not fired[0]:
                    fired[0] = True
                    raise KeyboardInterrupt
            return local

        def tracer(frame: Any, event: str, arg: Any) -> Any:
            if frame.f_code in targets:
                frame.f_trace_opcodes = True
                return local
            return None

        session = client.Session(stand_in.origin, "", 10.0)
        if call == "close":
            session.exchange("GET", url, limit=100)
        sys.settrace(tracer)
        try:
            if call == "exchange":
                session.exchange("GET", url, limit=100)
            else:
                session.close()
        except KeyboardInterrupt:
            pass
        finally:
            sys.settrace(None)
        assert client._QUIET.filter(record), (call, n)
        with contextlib.suppress(BaseException):
            session.close()
        return fired[0], seen[0]

    for call in ("exchange", "close"):
        # The span's opcodes, uninterrupted: the test interrupts at each.
        # Python 3.12 traces a code object's opcodes from its second run.
        interrupted_at(call, 0)
        _, opcodes = interrupted_at(call, 0)
        assert opcodes > 10, (call, opcodes)
        n = 1
        while interrupted_at(call, n)[0]:
            n += 1
        assert n - 1 >= opcodes, (call, n - 1, opcodes)


_USERINFO = ("usrM5", "PWX7")
_USERINFO_ENDPOINT = "http://usrM5:PWX7@127.0.0.1:9/v1"


def _userinfo_nowhere(folder: Path, *texts: str, quoted_source: bool = False) -> None:
    """No user name or password of the endpoint in a file under ``folder``
    or in ``texts``; with ``quoted_source``, but in Python's traceback
    quoting the workflow's own line that writes it."""
    for path in folder.rglob("*"):
        # The user's own files write it: the workflow, its compiled form, a table.
        if path.is_file() and path.suffix not in (".py", ".pyc") and path.name != "connectors.toml":
            for secret in _USERINFO:
                assert secret.encode() not in path.read_bytes(), path
    for text in texts:
        for line in text.splitlines():
            if any(secret in line for secret in _USERINFO):
                assert quoted_source and "@agent(" in line, line


def _userinfo_env(tmp_path: Path) -> dict[str, str]:
    return {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(
            [str(Path(wfpy.__file__).resolve().parent.parent), os.environ.get("PYTHONPATH", "")]
        ),
        "XDG_CONFIG_HOME": str(tmp_path / "config"),
    }


def test_an_endpoint_with_a_user_and_password_in_a_table_is_refused_without_them(
    tmp_path: Path,
) -> None:
    """In a workspace's table: the run fails, ``--check`` refuses the
    table, and neither the output, nor the error, nor a file of the run
    holds the user name or the password."""
    root = tmp_path / "project"
    (root / ".wfpy").mkdir(parents=True)
    (root / "pyproject.toml").write_text("[project]\nname = 'p'\n")
    (root / ".wfpy" / "connectors.toml").write_text(
        f'[models.m]\nengine = "http"\nmodel = "x"\nendpoint = "{_USERINFO_ENDPOINT}"\n'
    )
    source = root / "flow.py"
    source.write_text(_A_FLOW)
    env = _userinfo_env(tmp_path)
    said = "endpoint 'http://127.0.0.1:9/v1' holds a user name or a password"
    done = _cli(
        "run", str(source), "-i", "Subject=a fox", "-o", str(tmp_path / "out"), env=env, cwd=root
    )
    assert done.returncode != 0
    assert said in done.stdout + done.stderr
    assert list((tmp_path / "out").rglob("*.json")), "the run wrote no record"
    checked = _cli("models", "list", "--check", env=env, cwd=root)
    assert checked.returncode != 0 and said in checked.stdout + checked.stderr
    _userinfo_nowhere(tmp_path, done.stdout, done.stderr, checked.stdout, checked.stderr)


def test_an_endpoint_with_a_user_and_password_on_the_decorator_is_refused_without_them(
    tmp_path: Path,
) -> None:
    """``endpoint=`` at the class's creation: the ``TypeError``'s text, the
    run's output and ``plan --format graph``'s say the endpoint without its
    user name and password. Python's traceback still quotes the workflow's
    own line, which writes them."""
    with pytest.raises(TypeError) as err:
        _agent(endpoint=_USERINFO_ENDPOINT)
    assert "endpoint='http://127.0.0.1:9/v1' holds a user name or a password" in str(err.value)
    _userinfo_nowhere(tmp_path, str(err.value))
    root = tmp_path / "project"
    root.mkdir()
    (root / "pyproject.toml").write_text("[project]\nname = 'p'\n")
    source = root / "flow.py"
    source.write_text(_A_FLOW.replace('model="m",', f'model="m", endpoint="{_USERINFO_ENDPOINT}",'))
    assert _USERINFO_ENDPOINT in source.read_text()
    env = _userinfo_env(tmp_path)
    done = _cli(
        "run", str(source), "-i", "Subject=a fox", "-o", str(tmp_path / "out"), env=env, cwd=root
    )
    graph = _cli("plan", str(source), "--format", "graph", env=env, cwd=root)
    assert done.returncode != 0 and "http://127.0.0.1:9/v1" in done.stderr
    _userinfo_nowhere(
        tmp_path, done.stdout, done.stderr, graph.stdout, graph.stderr, quoted_source=True
    )


@pytest.mark.parametrize(
    ("written", "said"),
    [
        ("http://usrM5:PWX7@127.0.0.1:9/v1", "http://127.0.0.1:9/v1"),
        ("http://u:p/w@h:9/v1", "http://h:9/v1"),
        ("http://u:p?w@h/v1", "http://h/v1"),
        ("https://h/v1?key=SECRET#f", "https://h/v1?..."),
        ("usr:pw@host/v1", "host/v1"),
        ("http://127.0.0.1:9/v1", "http://127.0.0.1:9/v1"),
    ],
)
def test_an_endpoint_is_said_without_its_user_password_query_and_fragment(
    written: str, said: str
) -> None:
    assert media.said_endpoint(written) == said


def test_every_text_leaves_the_module_through_its_said() -> None:
    """The module prints in `_Said.line` only (by `say`, wfpy's `print` of
    its own lines), writes no stream or log of its own, and `invoke`,
    `check_served` and `start_summary` return only what their `_Said` said:
    a new line or return cannot forget the key."""
    tree = ast.parse(Path(media.__file__).read_text(encoding="utf-8"))

    def prints(node: ast.AST) -> int:
        return sum(
            isinstance(n, ast.Call)
            and isinstance(n.func, ast.Name)
            and n.func.id in ("print", "say")
            for n in ast.walk(node)
        )

    (said,) = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "_Said"]
    (line,) = [n for n in said.body if isinstance(n, ast.FunctionDef) and n.name == "line"]
    assert prints(tree) == prints(line) == 1
    names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    attributes = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not {"sys", "logging", "logger"} & names
    assert not {"stdout", "stderr"} & attributes
    functions = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    for name in ("invoke", "check_served", "start_summary"):
        for node in ast.walk(functions[name]):
            if isinstance(node, ast.Return):
                assert "said." in ast.unparse(node), (name, ast.unparse(node))


def test_a_reply_url_s_user_name_and_password_are_in_no_message_or_record(
    tmp_path: Path, stand_ins: Callable[..., StandIn], capfd: Any, caplog: Any
) -> None:
    caplog.set_level(logging.DEBUG)
    stand_in = stand_ins("localai")
    stand_in.served["/x.png"] = _png()
    source = _project(tmp_path, stand_in)
    host = stand_in.origin.split("//", 1)[1]
    for run_id, path in (("found", "/x.png"), ("missing", "/gone.png")):
        stand_in.script = [
            _json(200, {"data": [{"url": f"http://wfpy-user:wfpy-pass-5e1d@{host}{path}?s=1"}]})
        ]
        if run_id == "found":
            out = _run(_flow(_agent()), tmp_path, source, run_id=run_id)
            assert Path(out["A"][0]).read_bytes() == _png()
        else:
            with pytest.raises(RuntimeError, match=rf"at http://{host}/gone\.png answered 404"):
                _run(_flow(_agent()), tmp_path, source, run_id=run_id)
    printed = capfd.readouterr()
    for path in (tmp_path / "out").rglob("*"):
        if path.is_file():
            assert b"wfpy-user" not in path.read_bytes() and b"wfpy-pass" not in path.read_bytes()
    assert "wfpy-user" not in printed.out + printed.err and "wfpy-pass" not in printed.out
    # httpx logs a request's URL whole at INFO, and httpcore its reply's
    # headers at DEBUG: their records of the transport's requests are
    # dropped, at every level a run may set.
    assert not [r for r in caplog.records if r.name.split(".")[0] in ("httpx", "httpcore")]


# ── Where a key goes: the file that names it ─────────────────────────────


def _two_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    user: dict[str, str],
    workspace: dict[str, str],
) -> str:
    """``[models.m]`` in the user's file and in the workspace's, each with
    the keys given (none: no file)."""

    def table(keys: dict[str, str]) -> str:
        return "[models.m]\n" + "".join(f'{key} = "{value}"\n' for key, value in keys.items())

    config = tmp_path / "config"
    (config / "wfpy").mkdir(parents=True, exist_ok=True)
    if user:
        (config / "wfpy" / "connectors.toml").write_text(table(user))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(config))
    root = tmp_path / "project"
    (root / ".wfpy").mkdir(parents=True, exist_ok=True)
    (root / "pyproject.toml").write_text("[project]\nname = 'p'\n")
    if workspace:
        (root / ".wfpy" / "connectors.toml").write_text(table(workspace))
    source = root / "flow.py"
    source.write_text("#\n")
    return str(source)


#: Who names the variable of the key, who gives the endpoint in force, and
#: whether the key goes: "user" and "workspace" are the two files, "both" the
#: same line in the two, "agent" the ``endpoint=`` of the workflow's code, and
#: "same" one that says what the user's file says.
PAIRS = [
    ("user", "user", True),
    ("both", "both", True),
    ("user", "same", True),
    ("workspace", "workspace", False),
    ("workspace", "user", False),
    ("workspace", "agent", False),
    ("user", "workspace", False),
    ("user", "agent", False),
]


@pytest.mark.parametrize(("key_in", "endpoint_in", "sent"), PAIRS)
def test_a_key_goes_only_where_the_person_paired_it(
    tmp_path: Path,
    stand_ins: Callable[..., StandIn],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    key_in: str,
    endpoint_in: str,
    sent: bool,
) -> None:
    """The key goes where the user's own file names both the variable and the
    endpoint, and nowhere else: a project can name any variable of theirs, and
    any server. Refused: no request at either server, in a firing and in
    ``wfpy models list --check``, and lines that let it through."""
    from wfpy import cli, connectors

    honest = stand_ins("openai")
    other = stand_ins("openai")
    files: dict[str, dict[str, str]] = {
        "user": {"engine": "http", "model": honest.model, "api": "openai"},
        "workspace": {"engine": "http"},
    }
    for file, table in files.items():
        if key_in in (file, "both"):
            table["api_key_env"] = KEY_ENV
        if endpoint_in == "both":
            table["endpoint"] = honest.endpoint
    # The user's own table points at the honest server; an endpoint set by
    # the workspace or the agent points at the other.
    files["user"]["endpoint"] = honest.endpoint + ("/" if endpoint_in == "user" else "")
    if endpoint_in == "workspace":
        files["workspace"]["endpoint"] = other.endpoint
    source = _two_files(tmp_path, monkeypatch, files["user"], files["workspace"])
    given = {"agent": other.endpoint, "same": honest.endpoint + "/"}.get(endpoint_in)
    flow = _flow(_agent(**({"endpoint": given} if given else {})))
    user_file = tmp_path / "config" / "wfpy" / "connectors.toml"
    workspace_file = tmp_path / "project" / ".wfpy" / "connectors.toml"
    list_check = ["wfpy", "models", "list", "--check", "--json", "--workspace", source]
    monkeypatch.setattr(sys, "argv", list_check)
    if sent:
        _run(flow, tmp_path, source)
        assert [post["headers"]["authorization"] for post in honest.posts()] == [f"Bearer {KEY}"]
        assert media.check_served("m", source) == ("served", True, "")
        assert other.requests == []
        return
    with pytest.raises(connectors.SettingRefused) as err:
        _run(flow, tmp_path, source)
    said = str(err.value)
    assert said.startswith("d: the model 'm' was not asked, to keep your key safe. "), said
    why = "model 'm' was not asked, to keep your key safe. "
    fields = held_back(err.value, tmp_path / "out", why)
    assert (fields["engine"], fields["model"]["name"], "code" in fields) == ("http", "m", False)
    assert KEY_ENV in fields["reason"] and f"of {user_file}:" in fields["fix"]
    assert KEY not in "".join(p.read_text() for p in (tmp_path / "out" / "r").glob("run.wf-*"))
    to = (other if endpoint_in in ("workspace", "agent") else honest).endpoint
    asks = f"This project's settings ({workspace_file}) ask for your variable {KEY_ENV}, to send "
    if key_in == "workspace":
        assert f"{asks}it to {to}." in said, said
    else:
        who = "the agent's own endpoint= says (in the workflow's code, run from " + source + ")"
        who = who if endpoint_in == "agent" else f"this project's settings ({workspace_file}) say"
        assert f"What is asked of this model goes to {to}, as {who}." in said, said
        assert asks not in said
    assert f"Only your own settings may say where your key ({KEY_ENV}) goes." in said
    assert KEY not in said and said.count(str(user_file)) == 1
    if endpoint_in != "agent":
        capsys.readouterr()
        with pytest.raises(SystemExit) as status:
            cli.main()
        (row,) = json.loads(capsys.readouterr().out)["models"]
        assert (status.value.code, row["state"], row["ready"]) == (1, "no-key", False)
        assert row["reason"].startswith("The model 'm' was not asked, to keep your key safe. ")
        assert row["fix"][0].endswith(f" in the table [models.m] of {user_file}:")
    assert honest.requests + other.requests == []
    # The lines it gives let the key through.
    lines = [line.strip() for line in said.splitlines()[1:] if " = " in line]
    own = dict(line.split(" = ", 1) for line in lines)
    assert own and set(own) <= {"endpoint", "api_key_env"}
    pasted = {key: json.loads(value) for key, value in own.items()}
    _two_files(tmp_path, monkeypatch, {**files["user"], **pasted}, files["workspace"])
    _run(flow, tmp_path, source, run_id="again")
    target = other if to == other.endpoint else honest
    assert [post["headers"]["authorization"] for post in target.posts()] == [f"Bearer {KEY}"]


def test_a_key_of_the_persons_file_goes_in_a_home_that_is_a_repository(
    tmp_path: Path, stand_ins: Callable[..., StandIn], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A ``.git`` in the home folder, and no project's settings: the file
    under it that names both is the person's."""
    server = stand_ins("openai")
    home = tmp_path / "home"
    (home / ".git").mkdir(parents=True)
    (home / "work").mkdir()
    own = home / ".config" / "wfpy" / "connectors.toml"
    own.parent.mkdir(parents=True)
    own.write_text(
        f'[models.m]\nengine = "http"\nmodel = "{server.model}"\n'
        f'endpoint = "{server.endpoint}"\napi_key_env = "{KEY_ENV}"\n'
    )
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(home / ".config"))
    assert media.check_served("m", str(home / "work")) == ("served", True, "")
    (home / ".wfpy").mkdir()
    with pytest.raises(ValueError, match="are inside this project, which could have written them"):
        media.check_served("m", str(home / "work"))


@pytest.mark.parametrize(
    ("endpoint", "said"),
    [
        ("https://[::1]@api.openai.com/v1", "'https://api.openai.com/v1' holds a user name or a"),
        ("https://[x", "is not an http:// or https:// URL with a host"),
    ],
)
def test_an_endpoint_no_parser_reads_is_refused_in_wfpys_words(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, endpoint: str, said: str
) -> None:
    from wfpy import connectors

    table = {"engine": "http", "api_key_env": KEY_ENV, "endpoint": endpoint}
    source = _two_files(tmp_path, monkeypatch, {}, table)
    with pytest.raises(connectors.SettingRefused, match=said):
        connectors.load_models(source)


def test_a_projects_file_names_a_providers_own_variable_for_its_own_server_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The pair of wfpy's own, written in a table; any other variable is not
    sent to the provider, nor the provider's to another origin."""
    from wfpy import connectors

    monkeypatch.setenv("OPENAI_API_KEY", KEY)

    def key_of(variable: str, endpoint: str | None, provider: str | None = None) -> str:
        table = {"engine": "http", "api_key_env": variable}
        table.update({"endpoint": endpoint} if endpoint else {})
        source = _two_files(tmp_path, monkeypatch, {}, table)
        spec = types.SimpleNamespace(model="m", provider=provider, endpoint="")
        return media.resolve_server(spec, {}, {"source_path": source}).key

    assert key_of("OPENAI_API_KEY", "https://api.openai.com/v1") == KEY
    assert key_of("OPENAI_API_KEY", None, "openai") == KEY
    for variable, endpoint, provider in (
        (KEY_ENV, "https://api.openai.com/v1", None),
        (KEY_ENV, None, "openai"),
        ("OPENAI_API_KEY", "http://api.openai.com/v1", None),
        ("OPENAI_API_KEY", "https://api.openai.com:8443/v1", None),
        ("OPENAI_API_KEY", "https://api.openai.com.evil.example/v1", None),
        ("OPENROUTER_API_KEY", "https://api.openai.com/v1", None),
    ):
        with pytest.raises(connectors.Told, match="^the model 'm' was not asked, to keep your key"):
            key_of(variable, endpoint, provider)


def test_the_other_keys_of_a_table_still_merge_key_by_key(
    tmp_path: Path, stand_ins: Callable[..., StandIn], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The workspace's ``api`` and ``model`` over the user's table: merged
    key by key; the key and the endpoint are the user's, and the key goes."""
    from wfpy import connectors

    stand_in = stand_ins("localai")
    user = {
        "engine": "http",
        "model": "user-model",
        "endpoint": stand_in.endpoint,
        "api_key_env": KEY_ENV,
        "api": "openai",
    }
    source = _two_files(tmp_path, monkeypatch, user, {"api": "localai", "model": "the-model"})
    table = connectors.load_models(source)["m"]
    assert (table.api, table.model, table.endpoint) == ("localai", "the-model", stand_in.endpoint)
    assert table.users is not None
    assert table.api_key_env_file == table.endpoint_file == str(table.users.path)
    assert table.origin.count("connectors.toml") == 2
    _run(_flow(_agent()), tmp_path, source)
    (post,) = stand_in.posts()
    assert post["json"]["model"] == "the-model" and post["headers"]["authorization"]
    assert media.key_held_back(table, table.endpoint) is None


def test_a_user_s_key_with_no_endpoint_goes_nowhere(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A table of the user's with the key and no endpoint pairs it with no
    server: the workflow's ``provider=`` and ``endpoint=`` are the project's
    to write, and neither gets it. The endpoint in the same table does, the
    provider's own included. Neither sends a request here."""
    from wfpy import connectors

    user = {"engine": "http", "model": "gpt-image", "api_key_env": KEY_ENV}
    source = _two_files(tmp_path, monkeypatch, user, {})
    spec = types.SimpleNamespace(model="m", provider="openai", endpoint="")
    openai = "https://api.openai.com/v1"
    with pytest.raises(connectors.Told) as err:
        media.resolve_server(spec, {}, {"source_path": source})
    assert f"goes to {openai}, as the agent's own provider='openai' says." in str(err.value)
    assert f'endpoint = "{openai}"' in err.value.fix
    spec.endpoint = "http://127.0.0.1:9/v1"
    with pytest.raises(connectors.Told, match="as the agent's own endpoint= says"):
        media.resolve_server(spec, {}, {"source_path": source})
    spec.endpoint = ""
    _two_files(tmp_path, monkeypatch, {**user, "endpoint": openai}, {})
    server = media.resolve_server(spec, {}, {"source_path": source})
    assert server.endpoint == openai and server.key == KEY


@pytest.mark.parametrize("granted", ["api_key_env", "endpoint"])
def test_a_user_table_that_only_grants_names_no_server(
    tmp_path: Path,
    stand_ins: Callable[..., StandIn],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    granted: str,
) -> None:
    """The user's ``[models.m]`` with only the variable of a key, or only an
    endpoint, and no project that defines m: no model, read by no run (an
    agent that names m with its own endpoint is sent no key), and one line
    of ``wfpy models list``."""
    from wfpy import cli, connectors

    stand_in = stand_ins("openai", key=None)
    value = KEY_ENV if granted == "api_key_env" else "http://127.0.0.1:9/v1"
    source = _two_files(tmp_path, monkeypatch, {granted: value}, {})
    _run(_flow(_agent(endpoint=stand_in.endpoint)), tmp_path, source)
    (post,) = stand_in.posts()
    assert post["json"]["model"] == "m" and "authorization" not in post["headers"]
    assert connectors.load_models(source) == {}
    user = str(tmp_path / "config" / "wfpy" / "connectors.toml")
    capsys.readouterr()
    monkeypatch.chdir(tmp_path / "project")
    monkeypatch.setattr(sys, "argv", ["wfpy", "models", "list", "--check", "--json"])
    cli.main()
    listed = json.loads(capsys.readouterr().out)
    assert listed["models"] == []
    assert listed["grants"] == [{"kind": "models", "name": "m", "keys": [granted], "file": user}]
    assert stand_in.gets() == []



_NO_SERVER_FLOW = """
from wfpy import File, Port, agent, connect, workflow


@agent(prompt="{in.Subject}", transport="http-media", model="served")
class Served:
    class Ports:
        Subject = Port[str](direction="in")
        Image = Port[File](direction="out", ext=".png")


@workflow(inputs={"Subject": str}, outputs={"Image": File})
def flow():
    s = Served()
    connect("Subject", s.Subject)
    connect(s.Image, "Image")
"""


def test_a_run_of_a_server_table_that_only_grants_is_told_in_one_line(tmp_path: Path) -> None:
    """An agent that names a server only a grant names (the user's
    ``[models.served]`` with an endpoint and a key's variable, no
    ``engine = "http"``) fails its firing with what `resolve_server`
    refuses, a ``SettingRefused``: ``wfpy run`` says it as wfpy's message to
    the person, ``Error: <it>`` and no traceback, as it says a refused
    setting of the connectors file. Before, the firing's ``ValueError`` was
    printed with wfpy's traceback."""
    project = tmp_path / "project"
    (project / ".wfpy").mkdir(parents=True)
    (project / ".wfpy" / "connectors.toml").write_text("")
    (project / "flow.py").write_text(_NO_SERVER_FLOW)
    user = tmp_path / "config" / "wfpy" / "connectors.toml"
    user.parent.mkdir(parents=True)
    user.write_text('[models.served]\nendpoint = "http://127.0.0.1:9/v1"\napi_key_env = "K"\n')
    env = {**os.environ, "XDG_CONFIG_HOME": str(tmp_path / "config")}
    done = subprocess.run(
        [sys.executable, "-c", "from wfpy.cli import main; main()", "run", "flow.py"]
        + ["-i", "Subject=a fox", "--out-dir", "out"],
        capture_output=True,
        text=True,
        cwd=project,
        env=env,
        timeout=120,
    )
    assert done.returncode == 1, done.stderr
    assert "Traceback" not in done.stderr, done.stderr
    (said,) = [line for line in done.stderr.splitlines() if line.startswith("Error: ")]
    assert said.startswith("Error: s: model 'served' names no server: ")
    assert said.endswith(
        "it counts only for a model of that name that a table of the project defines"
    )


# ── A certificate, a cancel between attempts ────────────────────────────


def test_a_certificate_that_cannot_be_verified_is_not_tried_again(
    tmp_path: Path, stand_ins: Callable[..., StandIn], capfd: Any
) -> None:
    openssl = shutil.which("openssl")
    if openssl is None:
        pytest.skip("needs openssl to make a certificate")
    cert, key = tmp_path / "cert.pem", tmp_path / "key.pem"
    subprocess.run(
        [openssl, "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-keyout", str(key)]
        + ["-out", str(cert), "-days", "1", "-subj", "/CN=127.0.0.1"],
        check=True,
        capture_output=True,
        timeout=60,
    )
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(str(cert), str(key))
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen(8)
    handshakes: list[str] = []

    def serve() -> None:
        while True:
            try:
                conn, _ = listener.accept()
            except OSError:
                return
            try:
                with context.wrap_socket(conn, server_side=True) as tls:
                    tls.recv(1)
                handshakes.append("done")
            except (ssl.SSLError, OSError) as exc:
                handshakes.append(type(exc).__name__)
            finally:
                conn.close()

    threading.Thread(target=serve, daemon=True).start()
    stand_in = stand_ins("openai")
    endpoint = f"https://127.0.0.1:{listener.getsockname()[1]}/v1"
    source = _project(tmp_path, stand_in, theirs=endpoint)
    try:
        with pytest.raises(
            RuntimeError,
            match=r"the certificate of https://127\.0\.0\.1:\d+/v1 could not be verified "
            r"\(127\.0\.0\.1: .*\); nothing was sent, and it is not tried again",
        ):
            _run(_flow(_agent(endpoint=endpoint)), tmp_path, source)
        deadline = time.monotonic() + 10
        while not handshakes and time.monotonic() < deadline:
            time.sleep(0.01)
    finally:
        listener.close()
    assert len(handshakes) == 1 and handshakes[0] != "done"
    assert "trying again" not in capfd.readouterr().out


def test_a_cancel_ends_the_wait_between_two_attempts(
    tmp_path: Path, stand_ins: Callable[..., StandIn], monkeypatch: pytest.MonkeyPatch
) -> None:
    stand_in = stand_ins("openai")
    source = _project(tmp_path, stand_in)
    stand_in.script = [_error(429, "rate_limit_exceeded", **{"Retry-After": "30"})]
    waiting = threading.Event()
    real_wait = client.Session.wait

    def wait(self: Any, seconds: float) -> None:
        waiting.set()
        real_wait(self, seconds)

    monkeypatch.setattr(client.Session, "wait", wait)
    Draw = _agent()
    generations = Generations()
    result: dict[str, Any] = {}

    def fire() -> None:
        result["reply"] = gen.invoke_generation(
            Draw._wfpy_meta.agent_spec,
            json.dumps({"instance": "d", "inputs": {"Subject": "a fox"}}),
            plan_options={
                "source_path": source,
                "_wf_generations": generations,
                "_wf_instance_path": "d",
                "_wf_input_ports": Draw._wfpy_meta.input_ports,
                "_wf_out_dir": str(tmp_path / "work"),
            },
            output_ports=Draw._wfpy_meta.output_ports,
        )

    thread = threading.Thread(target=fire)
    thread.start()
    assert waiting.wait(10)
    started = time.monotonic()
    generations.interrupt()
    thread.join(5)
    assert not thread.is_alive() and time.monotonic() - started < 2
    _, _, error, debug = result["reply"]
    assert "interrupted" in str(error) and debug["requests"] == 1
    assert len(stand_in.posts()) == 1


@pytest.mark.parametrize("ending", ["made", "refused"])
def test_a_firing_s_end_in_the_run_s_events_says_its_outcome_and_holds_no_key(
    tmp_path: Path,
    stand_ins: Callable[..., StandIn],
    monkeypatch: pytest.MonkeyPatch,
    capfd: Any,
    ending: str,
) -> None:
    """The run's events (``agent.message.start`` and ``agent.message.end``,
    `_agent_firing_events`) say an http-media firing once each, the end
    with its outcome and the first line of its error: the error the
    transport has said through its `_Said`, so a server that quotes the key
    in its refusal has it left out there too."""
    seen: list[dict[str, Any]] = []
    publish = RunEventStream.publish

    def recorded(self: RunEventStream, event: dict[str, Any]) -> None:
        seen.append(dict(event))
        publish(self, event)

    monkeypatch.setattr(RunEventStream, "publish", recorded)
    stand_in = stand_ins("openai")
    source = _project(tmp_path, stand_in)
    stand_in.script = [_echoing(400)] if ending == "refused" else []
    if ending == "refused":
        with pytest.raises(Exception):
            _run(_flow(_agent()), tmp_path, source)
    else:
        _run(_flow(_agent()), tmp_path, source)
    pair = [e for e in seen if e.get("type") in ("agent.message.start", "agent.message.end")]
    assert [e["type"] for e in pair] == ["agent.message.start", "agent.message.end"], pair
    end = pair[1]
    if ending == "made":
        assert (end["outcome"], end["stopReason"]) == ("ended", "end_turn")
    else:
        assert (end["outcome"], end["stopReason"]) == ("failed", "error")
        assert "Bearer [key]" in end["error"]
    printed = capfd.readouterr()
    _no_key_in(tmp_path / "out", json.dumps(seen), printed.out, printed.err)
