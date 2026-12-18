"""A File input that is not text reaches an agent by its path.

`_build_file_input_meta` read every File input with
`read_text(errors="replace")` and put its first 200,000 characters in the
payload as `fileInputs.<port>.content`, on every transport. An image, a PDF
or an archive became a string of replacement characters and escaped control
bytes: a 1 MiB PNG made a payload of about 794 kB. On `claude-cli` and
`codex-cli` the prompt is one argument of the command line, and a 64 KiB
image put it past the limit Linux sets on one argument: the agent did not
start.

A binary file is now given by its path, its size and its media type, with
`binary: true` and a note that it was not read. On `acp` and the CLI
transports the path is the copy staged under the run's `work/agent-inputs/`.
A text file gives the payload it gave, a text file with a NUL byte in it
too: RECORDED_ENTRIES and the payloads below were recorded from the source
of origin/main (7dcc6d1), by the same firings with `_invoke_agent` replaced,
and are compared byte for byte.
"""

from __future__ import annotations

import codecs
import io
import json
import locale
import os
import random
import shlex
import sys
import tarfile
from pathlib import Path
from typing import Any

import pytest

from wfpy import File, Port, agent, connect, run, workflow
from wfpy._agent_staging_runtime import _build_file_input_meta
from wfpy.runner import FifoPlan, Queue, RuntimeActor, _step_agent

NOTE = "Binary file, not read: its content is not in this payload. The file is at path."
UNSTAGED = ["http", "mock"]
STAGED = ["acp", "opencode-cli", "claude-cli", "codex-cli"]
MIB = 1 << 20
FAKE_ACP_AGENT = Path(__file__).resolve().parent / "fake_acp_agent.py"

# `read_text` decodes in the locale's encoding: the text below was recorded
# under UTF-8, and a Latin-1 file reads otherwise under another.
UTF8_LOCALE = codecs.lookup(locale.getpreferredencoding(False)).name == "utf-8"
needs_utf8_locale = pytest.mark.skipif(not UTF8_LOCALE, reason="recorded under a UTF-8 locale")


def noise(n: int) -> bytes:
    return random.Random(1).randbytes(n)


PNG = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x01\x00\x00\x00\x01\x00\x08\x02"
JPEG = b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00"
# A PDF whose head is plain ASCII: its signature alone makes it binary.
PDF = b"%PDF-1.7\n" + b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n" * 200

IMAGES = {
    "png": (PNG + noise(4096), "image/png"),
    "jpeg": (JPEG + noise(4096), "image/jpeg"),
    "pdf": (PDF, "application/pdf"),
}


def dark(n: int) -> bytes:
    """Printable pixels: behind no signature such bytes are text, and they
    read back as they were (a carriage return would not)."""
    return bytes(32 + i * 7 % 95 for i in range(n))


def iso_media(brand: bytes) -> bytes:
    return b"\x00\x00\x00\x18ftyp" + brand + b"\x00\x00\x00\x00mif1"


# Images and an archive whose head is UTF-8: only their signature makes them
# binary. A 4 by 4 bitmap of 24 bits, with a 40-byte info header.
BMP = (
    b"BM\x66\x00\x00\x00\x00\x00\x00\x00\x36\x00\x00\x00\x28\x00\x00\x00"
    b"\x04\x00\x00\x00\x04\x00\x00\x00\x01\x00\x18\x00" + bytes(24) + dark(48)
)
AR_MEMBER = b"/".ljust(16) + b"0".ljust(12) + b"0".ljust(6) + b"0".ljust(6) + b"644".ljust(8)
AR = b"!<arch>\n" + AR_MEMBER + b"16".ljust(10) + b"`\n" + b"a member of text"
# A PAM header as ffmpeg and ImageMagick write it.
PAM = b"P7\nWIDTH 4\nHEIGHT 4\nDEPTH 3\nMAXVAL 255\nTUPLTYPE RGB\nENDHDR\n" + dark(48)
PAM_16 = b"P7\nWIDTH 4\nHEIGHT 4\nDEPTH 3\nMAXVAL 65535\nTUPLTYPE RGB\nENDHDR\n" + dark(96)


def tar_of_text(format: int) -> bytes:
    archive = io.BytesIO()
    with tarfile.open(fileobj=archive, mode="w", format=format) as tar:
        member = tarfile.TarInfo("notes.txt")
        member.size = 12
        tar.addfile(member, io.BytesIO(b"plain notes\n"))
    return archive.getvalue()


def safetensors(header_length: int) -> bytes:
    """A LoRA's layout: the JSON header, padded with spaces as writers align
    it, runs past the head; its length bytes are UTF-8 for this one."""
    header = json.dumps({"t0": {"dtype": "F16", "shape": [4, 64], "data_offsets": [0, 512]}})
    data = bytes(range(256)) * 2
    return header_length.to_bytes(8, "little") + header.encode().ljust(header_length) + data


def gguf_head() -> bytes:
    """Version 3, one tensor, and the first of its keys."""
    key = b"general.architecture"
    return (
        b"GGUF"
        + (3).to_bytes(4, "little")
        + (1).to_bytes(8, "little")
        + (1).to_bytes(8, "little")
        + len(key).to_bytes(8, "little")
        + key
        + (8).to_bytes(4, "little")
        + (5).to_bytes(8, "little")
        + b"llama"
        + dark(64)
    )


HEADS = {
    **IMAGES,
    "gif": (b"GIF89a\x01\x00\x01\x00\x80\x00\x00", "image/gif"),
    "tiff": (b"II*\x00\x08\x00\x00\x00", "image/tiff"),
    "webp": (b"RIFF\x24\x00\x00\x00WEBPVP8 ", "image/webp"),
    "avif": (b"\x00\x00\x00\x1cftypavif\x00\x00\x00\x00", "image/avif"),
    "wav": (b"RIFF\x24\x00\x00\x00WAVEfmt ", "audio/wav"),
    "mp3": (b"ID3\x04\x00\x00\x00\x00\x00\x00", "audio/mpeg"),
    "ogg": (b"OggS\x00\x02\x00\x00", "audio/ogg"),
    "flac": (b"fLaC\x00\x00\x00\x22", "audio/flac"),
    "mp4": (b"\x00\x00\x00\x20ftypisom\x00\x00\x02\x00", "video/mp4"),
    "mov": (b"\x00\x00\x00\x14ftypqt  \x00\x00\x02\x00", "video/quicktime"),
    "webm": (b"\x1aE\xdf\xa3\x9fB\x86\x81\x01", "video/x-matroska"),
    "zip": (b"PK\x03\x04\x14\x00\x00\x00\x08\x00", "application/zip"),
    "gzip": (b"\x1f\x8b\x08\x00\x00\x00\x00\x00", "application/gzip"),
    "nul": (b"a header\xff with a NUL\x00 in it", "application/octet-stream"),
    "bmp": (BMP, "image/bmp"),
    "pbm": (b"P4\n8 2\n" + dark(2), "image/x-portable-bitmap"),
    "pgm": (
        b"P5\n# CREATOR: GIMP PNM Filter Version 1.0\n4 4\n255\n" + dark(16),
        "image/x-portable-graymap",
    ),
    "ppm": (b"P6\n4 4\n255\n" + dark(48), "image/x-portable-pixmap"),
    "pgm-16-bit": (b"P5\n4 4\n65535\n" + dark(32), "image/x-portable-graymap"),
    "ppm-16-bit": (b"P6\n4 4\n65535\n" + dark(96), "image/x-portable-pixmap"),
    "pbm-stream": (b"P4\n8 2\n" + dark(2) + b"P4\n8 2\n" + dark(2), "image/x-portable-bitmap"),
    "pam": (PAM, "image/x-portable-arbitrarymap"),
    "pam-16-bit": (PAM_16, "image/x-portable-arbitrarymap"),
    "ar": (AR, "application/x-archive"),
    "tar-posix": (tar_of_text(tarfile.USTAR_FORMAT), "application/x-tar"),
    "tar-gnu": (tar_of_text(tarfile.GNU_FORMAT), "application/x-tar"),
    "safetensors": (safetensors(0x2420), "application/x-safetensors"),
    "gguf": (gguf_head(), "application/x-gguf"),
    "heix": (iso_media(b"heix"), "image/heic"),
    "heim": (iso_media(b"heim"), "image/heic"),
    "heis": (iso_media(b"heis"), "image/heic"),
    "hevc": (iso_media(b"hevc"), "image/heic-sequence"),
    "hevx": (iso_media(b"hevx"), "image/heic-sequence"),
    "avis": (iso_media(b"avis"), "image/avif"),
    "msf1": (iso_media(b"msf1"), "image/heif-sequence"),
    "cr3": (iso_media(b"crx "), "image/x-canon-cr3"),
}

# Text that begins as a signature does, each read as text as on main. A
# netpbm header must also declare the raster that ends the file, with a width
# and a height above 0, a maximum value from 1 to 65535 and one whitespace
# byte after it; a table whose first row reads like one does not.
NEAR_MISSES = {
    "id3": b"ID3 tags hold the title of a song.\n",
    "ftyp": b"The ftyp box comes first in an MP4 file.\n",
    "ogg": b"OggS is the capture pattern of an Ogg page.\n",
    "riff": b"RIFF and WAVE name a sound file.\n",
    "zip": b"PK is how a zip archive starts.\n",
    "bmp": b"BM is how a bitmap starts.\n",
    "p4": b"P4 is the bitmap of netpbm.\n",
    "p6": b"P6 is the pixmap of netpbm.\n",
    "p6-no-maximum": b"P6 640 480 is the size of a frame.\n",
    "p3-plain-pixmap": b"P3\n2 1\n255\n255 0 0  0 0 255\n",
    "p4-table": b"P4 2 3 LED_R\nP5 2 4 LED_G\n",
    "p5-table": b"P5 12 7 3 0.42\nP6 15 9 4 0.51\nP1 10 8 2 0.38\n",
    "p6-table": b"P6 15 9 4 0.51\nP5 12 7 3 0.42\n",
    "p6-no-width": b"P6 0 4 255\n",
    "p5-maximum-0": b"P5 4 4 0\n" + dark(16),
    "p5-maximum-70000": b"P5 4 4 70000\n" + dark(32),
    "p6-no-space-after-maximum": b"P6 4 4 255." + dark(47),
    "p4-no-space-after-height": b"P4 8 2." + dark(1),
    "pam": b"P7 is the arbitrary map of netpbm.\n",
    "pam-prose-line": (
        b"P7\nWIDTH 4\nHEIGHT 4\nDEPTH 3\nMAXVAL 255\nA note on this image.\nENDHDR\n" + dark(48)
    ),
    "pam-no-maximum": b"P7\nWIDTH 4\nHEIGHT 4\nDEPTH 3\nENDHDR\n" + dark(48),
    "ar": b"!<arch> is the first line of an archive.\n",
    "ar-no-member": b"!<arch>\nThis line follows the first line of an archive.\n",
    "tar": (b"Notes. " * 37)[:257] + b"ustar is the name tar gives its format.\n",
    "safetensors": b'settings{"theme": "dark"}\n',
    "gguf": b"GGUF is a file format for model weights.\n",
}


def cpio_of_text() -> bytes:
    """A cpio archive (newc) of one text file: ASCII headers, NUL padding."""

    def entry(name: bytes, data: bytes, mode: int) -> bytes:
        fields = [1, mode, 0, 0, 1, 0, len(data), 0, 0, 0, 0, len(name) + 1, 0]
        head = b"070701" + b"".join(b"%08X" % field for field in fields) + name + b"\x00"
        return head.ljust(-(-len(head) // 4) * 4, b"\x00") + data.ljust(
            -(-len(data) // 4) * 4, b"\x00"
        )

    return entry(b"notes.txt", b"plain notes\n", 0o100644) + entry(b"TRAILER!!!", b"", 0)


# Binary formats wfpy does not recognise, whose head is UTF-8: read as text.
UNKNOWN_FORMATS = {
    "cpio": cpio_of_text(),
    # A bitmap with the 16-byte header of OS/2 2.x.
    "os2-bmp": (
        b"BM"
        + (78).to_bytes(4, "little")
        + bytes(4)
        + (30).to_bytes(4, "little")
        + (16).to_bytes(4, "little")
        + (4).to_bytes(4, "little")
        + (4).to_bytes(4, "little")
        + (1).to_bytes(2, "little")
        + (24).to_bytes(2, "little")
        + dark(48)
    ),
}

TEXTS = {
    "utf8.txt": "Grüße, naïve café, 日本語\nsecond line\n".encode(),
    "latin1.txt": "Grüße, naïve café\nsecond line\n".encode("latin-1"),
    "empty.txt": b"",
    "utf16.txt": b"\xff\xfe" + "hello\nworld\n".encode("utf-16-le"),
    # Text with NUL bytes in it, UTF-8 all the same: a stray NUL of a crashed
    # write, a log behind a hole of NUL bytes, a `find -print0` list, and
    # UTF-16 of ASCII with no byte order mark.
    "nul.log": b"[1/3] compiling a.c\n\x00[2/3] compiling b.c\n[3/3] linking\n",
    "hole.log": b"\x00" * 16 + b"2026-12-18 10:00:01 INFO started\n",
    "files.lst": b"./src/a.py\x00./src/b.py\x00./README.md\x00",
    "utf16-nobom.csv": "name,slack\nclk,0.12\n".encode("utf-16-le"),
}
# `json.dumps(entry)` on origin/main, its path written "<path>".
RECORDED_ENTRIES = {
    "utf8.txt": (
        '{"path": "<path>", "content": "Gr\\u00fc\\u00dfe, na\\u00efve caf\\u00e9, '
        '\\u65e5\\u672c\\u8a9e\\nsecond line\\n", "sizeBytes": 45, "truncated": false}'
    ),
    "latin1.txt": (
        '{"path": "<path>", "content": "Gr\\ufffd\\ufffde, '
        'na\\ufffdve caf\\ufffd\\nsecond line\\n", "sizeBytes": 30, "truncated": false}'
    ),
    "empty.txt": '{"path": "<path>", "content": "", "sizeBytes": 0, "truncated": false}',
    "utf16.txt": (
        '{"path": "<path>", '
        '"content": "\\ufffd\\ufffdh\\u0000e\\u0000l\\u0000l\\u0000o\\u0000\\n\\u0000'
        'w\\u0000o\\u0000r\\u0000l\\u0000d\\u0000\\n\\u0000", "sizeBytes": 26, "truncated": false}'
    ),
    "nul.log": (
        '{"path": "<path>", '
        '"content": "[1/3] compiling a.c\\n\\u0000[2/3] compiling b.c\\n[3/3] linking\\n", '
        '"sizeBytes": 55, "truncated": false}'
    ),
    "hole.log": (
        '{"path": "<path>", '
        '"content": "\\u0000\\u0000\\u0000\\u0000\\u0000\\u0000\\u0000\\u0000'
        "\\u0000\\u0000\\u0000\\u0000\\u0000\\u0000\\u0000\\u0000"
        '2026-12-18 10:00:01 INFO started\\n", "sizeBytes": 49, "truncated": false}'
    ),
    "files.lst": (
        '{"path": "<path>", "content": "./src/a.py\\u0000./src/b.py\\u0000./README.md\\u0000", '
        '"sizeBytes": 34, "truncated": false}'
    ),
    "utf16-nobom.csv": (
        '{"path": "<path>", '
        '"content": "n\\u0000a\\u0000m\\u0000e\\u0000,\\u0000s\\u0000l\\u0000a\\u0000'
        "c\\u0000k\\u0000\\n\\u0000c\\u0000l\\u0000k\\u0000,\\u0000"
        '0\\u0000.\\u00001\\u00002\\u0000\\n\\u0000", "sizeBytes": 40, "truncated": false}'
    ),
}
# The payload text of one firing on origin/main, the folder of the test
# written "<tmp>": the part every firing shares, then the part of each file,
# unstaged (http, mock) and staged (acp and the CLI transports).
RECORDED_PAYLOAD_HEAD = (
    '{"instance": "agent1", "parameters": {}, "inputs": {}, "contextView": {}, '
    '"contextVersion": 0, "contextPolicy": {"read": ["global.*", "agent.agent1.*", '
    '"artifacts.latest", "tools.*"], "write": ["agent.agent1.*", "artifacts.byNode.agent1", '
    '"artifacts.latest"]}, "outputPorts": [{"name": "Out", "type": "<class \'str\'>"}], '
)
RECORDED_PAYLOAD_TAILS = {
    ("utf8.txt", False): (
        '"fileInputs": {"In": {"path": "<tmp>/utf8.txt", "content": "Gr\\u00fc\\u00dfe, '
        'na\\u00efve caf\\u00e9, \\u65e5\\u672c\\u8a9e\\nsecond line\\n", "sizeBytes": 45, '
        '"truncated": false}}, "resourceInputs": {"In": {"path": "<tmp>/utf8.txt", "kind": "file", '
        '"exists": true, "isDir": false, "isFile": true}}}'
    ),
    ("latin1.txt", False): (
        '"fileInputs": {"In": {"path": "<tmp>/latin1.txt", "content": "Gr\\ufffd\\ufffde, '
        'na\\ufffdve caf\\ufffd\\nsecond line\\n", "sizeBytes": 30, "truncated": false}}, '
        '"resourceInputs": {"In": {"path": "<tmp>/latin1.txt", "kind": "file", "exists": true, '
        '"isDir": false, "isFile": true}}}'
    ),
    ("empty.txt", False): (
        '"fileInputs": {"In": {"path": "<tmp>/empty.txt", "content": "", "sizeBytes": 0, '
        '"truncated": false}}, "resourceInputs": {"In": {"path": "<tmp>/empty.txt", '
        '"kind": "file", "exists": true, "isDir": false, "isFile": true}}}'
    ),
    ("utf16.txt", False): (
        '"fileInputs": {"In": {"path": "<tmp>/utf16.txt", '
        '"content": "\\ufffd\\ufffdh\\u0000e\\u0000l\\u0000l\\u0000o\\u0000\\n\\u0000'
        'w\\u0000o\\u0000r\\u0000l\\u0000d\\u0000\\n\\u0000", "sizeBytes": 26, '
        '"truncated": false}}, '
        '"resourceInputs": {"In": {"path": "<tmp>/utf16.txt", "kind": "file", "exists": true, '
        '"isDir": false, "isFile": true}}}'
    ),
    ("utf8.txt", True): (
        '"fileInputs": {"In": {"path": "<tmp>/agent-inputs/agent1/In__utf8.txt", '
        '"content": "Gr\\u00fc\\u00dfe, na\\u00efve caf\\u00e9, '
        '\\u65e5\\u672c\\u8a9e\\nsecond line\\n", "sizeBytes": 45, "truncated": false, '
        '"originalPath": "<tmp>/utf8.txt"}}, '
        '"resourceInputs": {"In": {"path": "<tmp>/agent-inputs/agent1/In__utf8.txt", '
        '"kind": "file", "exists": true, "isDir": false, "isFile": true, '
        '"originalPath": "<tmp>/utf8.txt"}}}'
    ),
    ("latin1.txt", True): (
        '"fileInputs": {"In": {"path": "<tmp>/agent-inputs/agent1/In__latin1.txt", '
        '"content": "Gr\\ufffd\\ufffde, na\\ufffdve caf\\ufffd\\nsecond line\\n", "sizeBytes": 30, '
        '"truncated": false, "originalPath": "<tmp>/latin1.txt"}}, '
        '"resourceInputs": {"In": {"path": "<tmp>/agent-inputs/agent1/In__latin1.txt", '
        '"kind": "file", "exists": true, "isDir": false, "isFile": true, '
        '"originalPath": "<tmp>/latin1.txt"}}}'
    ),
    ("empty.txt", True): (
        '"fileInputs": {"In": {"path": "<tmp>/agent-inputs/agent1/In__empty.txt", "content": "", '
        '"sizeBytes": 0, "truncated": false, "originalPath": "<tmp>/empty.txt"}}, '
        '"resourceInputs": {"In": {"path": "<tmp>/agent-inputs/agent1/In__empty.txt", '
        '"kind": "file", "exists": true, "isDir": false, "isFile": true, '
        '"originalPath": "<tmp>/empty.txt"}}}'
    ),
    ("utf16.txt", True): (
        '"fileInputs": {"In": {"path": "<tmp>/agent-inputs/agent1/In__utf16.txt", '
        '"content": "\\ufffd\\ufffdh\\u0000e\\u0000l\\u0000l\\u0000o\\u0000\\n\\u0000'
        'w\\u0000o\\u0000r\\u0000l\\u0000d\\u0000\\n\\u0000", "sizeBytes": 26, "truncated": false, '
        '"originalPath": "<tmp>/utf16.txt"}}, '
        '"resourceInputs": {"In": {"path": "<tmp>/agent-inputs/agent1/In__utf16.txt", '
        '"kind": "file", "exists": true, "isDir": false, "isFile": true, '
        '"originalPath": "<tmp>/utf16.txt"}}}'
    ),
    ("nul.log", False): (
        '"fileInputs": {"In": {"path": "<tmp>/nul.log", '
        '"content": "[1/3] compiling a.c\\n\\u0000[2/3] compiling b.c\\n[3/3] linking\\n", '
        '"sizeBytes": 55, "truncated": false}}, "resourceInputs": {"In": {"path": "<tmp>/nul.log", '
        '"kind": "file", "exists": true, "isDir": false, "isFile": true}}}'
    ),
    ("nul.log", True): (
        '"fileInputs": {"In": {"path": "<tmp>/agent-inputs/agent1/In__nul.log", '
        '"content": "[1/3] compiling a.c\\n\\u0000[2/3] compiling b.c\\n[3/3] linking\\n", '
        '"sizeBytes": 55, "truncated": false, "originalPath": "<tmp>/nul.log"}}, '
        '"resourceInputs": {"In": {"path": "<tmp>/agent-inputs/agent1/In__nul.log", '
        '"kind": "file", "exists": true, "isDir": false, "isFile": true, '
        '"originalPath": "<tmp>/nul.log"}}}'
    ),
    ("hole.log", False): (
        '"fileInputs": {"In": {"path": "<tmp>/hole.log", '
        '"content": "\\u0000\\u0000\\u0000\\u0000\\u0000\\u0000\\u0000\\u0000'
        "\\u0000\\u0000\\u0000\\u0000\\u0000\\u0000\\u0000\\u0000"
        '2026-12-18 10:00:01 INFO started\\n", "sizeBytes": 49, '
        '"truncated": false}}, "resourceInputs": {"In": {"path": "<tmp>/hole.log", "kind": "file", '
        '"exists": true, "isDir": false, "isFile": true}}}'
    ),
    ("hole.log", True): (
        '"fileInputs": {"In": {"path": "<tmp>/agent-inputs/agent1/In__hole.log", '
        '"content": "\\u0000\\u0000\\u0000\\u0000\\u0000\\u0000\\u0000\\u0000'
        "\\u0000\\u0000\\u0000\\u0000\\u0000\\u0000\\u0000\\u0000"
        '2026-12-18 10:00:01 INFO started\\n", "sizeBytes": 49, '
        '"truncated": false, "originalPath": "<tmp>/hole.log"}}, '
        '"resourceInputs": {"In": {"path": "<tmp>/agent-inputs/agent1/In__hole.log", '
        '"kind": "file", "exists": true, "isDir": false, "isFile": true, '
        '"originalPath": "<tmp>/hole.log"}}}'
    ),
    ("files.lst", False): (
        '"fileInputs": {"In": {"path": "<tmp>/files.lst", '
        '"content": "./src/a.py\\u0000./src/b.py\\u0000./README.md\\u0000", "sizeBytes": 34, '
        '"truncated": false}}, "resourceInputs": {"In": {"path": "<tmp>/files.lst", '
        '"kind": "file", "exists": true, "isDir": false, "isFile": true}}}'
    ),
    ("files.lst", True): (
        '"fileInputs": {"In": {"path": "<tmp>/agent-inputs/agent1/In__files.lst", '
        '"content": "./src/a.py\\u0000./src/b.py\\u0000./README.md\\u0000", "sizeBytes": 34, '
        '"truncated": false, "originalPath": "<tmp>/files.lst"}}, '
        '"resourceInputs": {"In": {"path": "<tmp>/agent-inputs/agent1/In__files.lst", '
        '"kind": "file", "exists": true, "isDir": false, "isFile": true, '
        '"originalPath": "<tmp>/files.lst"}}}'
    ),
    ("utf16-nobom.csv", False): (
        '"fileInputs": {"In": {"path": "<tmp>/utf16-nobom.csv", '
        '"content": "n\\u0000a\\u0000m\\u0000e\\u0000,\\u0000s\\u0000l\\u0000a\\u0000'
        "c\\u0000k\\u0000\\n\\u0000c\\u0000l\\u0000k\\u0000,\\u0000"
        '0\\u0000.\\u00001\\u00002\\u0000\\n\\u0000", "sizeBytes": 40, "truncated": false}}, '
        '"resourceInputs": {"In": {"path": "<tmp>/utf16-nobom.csv", "kind": "file", '
        '"exists": true, "isDir": false, "isFile": true}}}'
    ),
    ("utf16-nobom.csv", True): (
        '"fileInputs": {"In": {"path": "<tmp>/agent-inputs/agent1/In__utf16-nobom.csv", '
        '"content": "n\\u0000a\\u0000m\\u0000e\\u0000,\\u0000s\\u0000l\\u0000a\\u0000'
        "c\\u0000k\\u0000\\n\\u0000c\\u0000l\\u0000k\\u0000,\\u0000"
        '0\\u0000.\\u00001\\u00002\\u0000\\n\\u0000", "sizeBytes": 40, "truncated": false, '
        '"originalPath": "<tmp>/utf16-nobom.csv"}}, '
        '"resourceInputs": {"In": {"path": "<tmp>/agent-inputs/agent1/In__utf16-nobom.csv", '
        '"kind": "file", "exists": true, "isDir": false, "isFile": true, '
        '"originalPath": "<tmp>/utf16-nobom.csv"}}}'
    ),
}


@pytest.fixture
def fire(monkeypatch, make_task_meta, make_port, make_agent_spec):
    """Fire one agent on the file at a path, as `mock_invoke_agent` does but
    keeping the payload text as the transport is given it. The run's folder
    is the file's, so a staged copy is under `<folder>/agent-inputs/`."""
    sent: list[str] = []

    def fake_invoke(agent_spec: Any, payload_text: str, verbose: bool, **kwargs: Any) -> Any:
        sent.append(payload_text)
        return "ok", [{"role": "assistant", "content": "ok"}], None, {}

    monkeypatch.setattr("wfpy.runner._invoke_agent", fake_invoke)
    # Set by a run, it would put the staged copy under that run's folder.
    monkeypatch.delenv("WF_RUN_OUT_DIR", raising=False)

    def _fire(src: Path, transport: str) -> str:
        meta = make_task_meta(
            name="AgentTask",
            kind="agent",
            input_ports={"In": make_port("In", File, "in")},
            output_ports={"Out": make_port("Out", str, "out")},
            agent_spec=make_agent_spec(prompt="p", model="m", transport=transport),
        )
        actor = RuntimeActor(name="agent1", kind="agent", instance=object(), meta=meta)
        actor.in_queues = {"In": [Queue(queue_id="in")]}
        actor.in_queues["In"][0].enqueue(str(src))
        actor.out_queues = {"Out": [Queue(queue_id="q")]}
        plan = FifoPlan(name="wf")
        plan.options = {}
        plan.work_dir = str(src.parent / "workdir")
        assert _step_agent(actor, src.parent, plan, verbose=False) is True
        return sent[-1]

    return _fire


def assert_given_by_path(entry: dict[str, Any], src: Path, media_type: str, staged: bool) -> None:
    assert "content" not in entry
    assert entry["binary"] is True
    assert entry["mediaType"] == media_type
    assert entry["sizeBytes"] == src.stat().st_size
    assert entry["note"] == NOTE
    assert Path(entry["path"]).read_bytes() == src.read_bytes()
    if staged:
        assert "agent-inputs" in Path(entry["path"]).parts
        assert entry["originalPath"] == str(src)
    else:
        assert entry["path"] == str(src)
        assert "originalPath" not in entry


class TestTheRule:
    @pytest.mark.parametrize("kind", sorted(HEADS))
    def test_a_binary_file_is_its_path_size_and_media_type(self, tmp_path, kind):
        data, media_type = HEADS[kind]
        src = tmp_path / f"file.{kind}"
        src.write_bytes(data)
        assert _build_file_input_meta(str(src)) == {
            "path": str(src),
            "sizeBytes": len(data),
            "binary": True,
            "mediaType": media_type,
            "note": NOTE,
        }

    def test_the_note_asks_the_agent_to_do_nothing(self):
        """Under the default tool policy, `wfpy-none`, the agent is told to use
        no tool: the note says what the entry is, and names no act that would
        reach the file. Every binary entry carries this note."""
        words = set(NOTE.lower().replace(":", " ").replace(".", " ").split())
        acts = {"open", "opens", "use", "tool", "tools", "shell", "run", "call", "load", "view"}
        assert words.isdisjoint(acts)

    @needs_utf8_locale
    @pytest.mark.parametrize("name", sorted(TEXTS))
    def test_a_text_file_gives_the_entry_it_gave(self, tmp_path, name):
        """Latin-1 is not UTF-8 and is text; a UTF-16 file with a byte order
        mark has NUL bytes and is text; UTF-8 with NUL bytes is text: each
        reads as it did."""
        src = tmp_path / name
        src.write_bytes(TEXTS[name])
        entry = _build_file_input_meta(str(src))
        assert entry is not None
        assert entry["path"] == str(src)
        assert json.dumps({**entry, "path": "<path>"}) == RECORDED_ENTRIES[name]

    @pytest.mark.parametrize(
        "data",
        [
            b"\xfe\xff" + "hello\n".encode("utf-16-be"),
            b"\xff\xfe\x00\x00" + "hello\n".encode("utf-32-le"),
            b"\x00\x00\xfe\xff" + "hello\n".encode("utf-32-be"),
        ],
        ids=["utf16-be", "utf32-le", "utf32-be"],
    )
    def test_a_file_with_a_utf16_or_utf32_byte_order_mark_is_text(self, tmp_path, data):
        src = tmp_path / "text.txt"
        src.write_bytes(data)
        entry = _build_file_input_meta(str(src))
        assert entry is not None
        assert "binary" not in entry
        assert entry["content"] == data.decode(locale.getpreferredencoding(False), "replace")

    def test_utf16_past_ascii_without_a_byte_order_mark_is_binary(self, tmp_path):
        """Nothing in it says it is text, and with characters past ASCII its
        NUL bytes are not UTF-8. UTF-16 of ASCII alone is UTF-8, and text."""
        src = tmp_path / "text.txt"
        src.write_bytes("café\nnaïve\n".encode("utf-16-le"))
        entry = _build_file_input_meta(str(src))
        assert entry is not None
        assert entry["mediaType"] == "application/octet-stream"
        assert "content" not in entry

    @needs_utf8_locale
    def test_a_character_cut_by_the_end_of_the_head_leaves_utf8_text(self, tmp_path):
        """The head holds a NUL byte and ends inside a three-byte character."""
        data = b"a\x00b" + b"x" * 7995 + "€ and the rest\n".encode()
        assert data[:8000].endswith(b"\xe2\x82")
        src = tmp_path / "notes.txt"
        src.write_bytes(data)
        entry = _build_file_input_meta(str(src))
        assert entry is not None
        assert entry["content"] == data.decode()

    @pytest.mark.parametrize("name", sorted(NEAR_MISSES))
    def test_text_that_starts_like_a_signature_is_text(self, tmp_path, name):
        text = NEAR_MISSES[name]
        src = tmp_path / "notes.txt"
        src.write_bytes(text)
        entry = _build_file_input_meta(str(src))
        assert entry is not None
        assert entry["content"] == text.decode()
        assert "binary" not in entry

    @pytest.mark.parametrize(
        "head",
        [BMP[:6] + b"ab\x00\x00" + BMP[10:], BMP[:14] + b"\x29" + BMP[15:]],
        ids=["reserved-bytes-not-zero", "unknown-info-header-size"],
    )
    def test_a_head_that_is_almost_a_bitmap_is_not_one(self, tmp_path, head):
        """Every byte of BMP is below 0x80: a head that the bitmap test
        refuses is UTF-8, and text."""
        src = tmp_path / "file.bmp"
        src.write_bytes(head)
        entry = _build_file_input_meta(str(src))
        assert entry is not None
        assert "binary" not in entry

    @pytest.mark.parametrize("name", sorted(UNKNOWN_FORMATS))
    def test_a_binary_format_wfpy_does_not_know_is_read_as_text(self, tmp_path, name):
        """As on main: with no signature it knows, a head that is UTF-8 is text."""
        data = UNKNOWN_FORMATS[name]
        src = tmp_path / f"file.{name}"
        src.write_bytes(data)
        entry = _build_file_input_meta(str(src))
        assert entry is not None
        assert entry["content"] == data.decode()

    @pytest.mark.parametrize(("offset", "binary"), [(7999, True), (8000, False)])
    def test_only_the_first_8000_bytes_decide(self, tmp_path, offset, binary):
        """A NUL byte in a head that is not UTF-8 makes a file binary; one
        further in does not."""
        data = bytearray(b"\xff" + b"x" * 9_999)
        data[offset] = 0
        src = tmp_path / "log.txt"
        src.write_bytes(bytes(data))
        entry = _build_file_input_meta(str(src))
        assert entry is not None
        assert ("content" not in entry) is binary
        assert entry["sizeBytes"] == 10_000

    def test_a_binary_file_is_not_read_as_text(self, tmp_path, monkeypatch):
        image = tmp_path / "big.png"
        image.write_bytes(PNG + noise(2 * MIB))
        read_as_text: list[str] = []
        real_read_text = Path.read_text

        def spy(self: Path, *args: Any, **kwargs: Any) -> str:
            read_as_text.append(str(self))
            return real_read_text(self, *args, **kwargs)

        monkeypatch.setattr(Path, "read_text", spy)
        entry = _build_file_input_meta(str(image))
        assert read_as_text == []
        assert entry is not None
        assert entry["sizeBytes"] == len(PNG) + 2 * MIB

    @pytest.mark.skipif(
        sys.platform == "win32" or os.geteuid() == 0, reason="needs a file its owner cannot read"
    )
    def test_a_file_that_cannot_be_read_is_not_a_file_input(self, tmp_path, fire):
        """As before: its path goes in `inputs`."""
        locked = tmp_path / "locked.png"
        locked.write_bytes(PNG + noise(64))
        locked.chmod(0)
        try:
            payload = json.loads(fire(locked, "http"))
        finally:
            locked.chmod(0o600)
        assert "fileInputs" not in payload
        assert payload["inputs"] == {"In": str(locked)}


class TestEachTransport:
    @pytest.mark.parametrize("kind", sorted(IMAGES))
    @pytest.mark.parametrize("transport", UNSTAGED + STAGED)
    def test_an_image_or_a_pdf_reaches_the_agent_by_its_path(self, tmp_path, fire, transport, kind):
        data, media_type = IMAGES[kind]
        src = tmp_path / f"input.{kind}"
        src.write_bytes(data)
        payload = json.loads(fire(src, transport))
        entry = payload["fileInputs"]["In"]
        assert_given_by_path(entry, src, media_type, staged=transport in STAGED)
        assert payload["resourceInputs"]["In"]["path"] == entry["path"]

    @needs_utf8_locale
    @pytest.mark.parametrize("name", sorted(TEXTS))
    @pytest.mark.parametrize("transport", UNSTAGED + STAGED)
    def test_a_text_file_gives_the_payload_it_gave(self, tmp_path, fire, transport, name):
        src = tmp_path / name
        src.write_bytes(TEXTS[name])
        payload_text = fire(src, transport)
        tail = RECORDED_PAYLOAD_TAILS[(name, transport in STAGED)]
        assert payload_text.replace(str(tmp_path), "<tmp>") == RECORDED_PAYLOAD_HEAD + tail

    @pytest.mark.parametrize("transport", ["http", "claude-cli"])
    def test_a_1_mib_image_makes_a_payload_of_less_than_4_kib(self, tmp_path, fire, transport):
        """On origin/main this firing's payload was about 794 kB on either
        transport: the first 200,000 characters of the image, escaped."""
        image = tmp_path / "big.png"
        image.write_bytes(b"\x89PNG\r\n\x1a\n" + noise(MIB - 8))
        assert len(fire(image, transport).encode()) < 4096

    def test_the_run_log_says_the_file_was_given_by_path(self, tmp_path, fire, capsys):
        image = tmp_path / "plot.png"
        image.write_bytes(PNG + noise(4096))
        fire(image, "http")
        [line] = [line for line in capsys.readouterr().out.splitlines() if "agent1.In: " in line]
        assert line.endswith("(image/png, binary: given by path, not read)")


# ── Through the transports themselves, offline ─────────────────────────────

# A stand-in for `claude`, `codex` and `opencode`: it writes the prompt it was
# given (an argument, or the file OpenCode is given when the argument is too
# long) to LOG, the file at the path the payload names to LOG.seen, and
# answers as the CLI does.
STAND_IN = """\
import json, shutil, sys
from pathlib import Path

log, style, *args = sys.argv[1:]
if "--help" in args:
    print("opencode run [flags] --variant")
    sys.exit(0)
prompt = args[-1]
if "--file" in args:
    prompt = Path(args[args.index("--file") + 1]).read_text(encoding="utf-8")
Path(log).write_text(prompt, encoding="utf-8")
payload = json.JSONDecoder().raw_decode(prompt.split("(strict JSON):\\n", 1)[1])[0]
shutil.copyfile(payload["fileInputs"]["In"]["path"], log + ".seen")
answer = json.dumps({"outputs": {"Out": "seen"}})
print(json.dumps({"type": "text", "part": {"text": answer}}) if style == "opencode" else answer)
"""


def payload_in(prompt: str) -> dict[str, Any]:
    """The payload of a CLI or ACP prompt, which follows its header."""
    text = prompt.split("Runtime payload (strict JSON):\n", 1)[1]
    payload: dict[str, Any] = json.JSONDecoder().raw_decode(text)[0]
    return payload


def through_a_workflow(
    transport: str, src: Path, out_dir: Path, agent_kw: dict[str, Any] | None = None, **run_kw: Any
) -> Any:
    kw = {"use_skill": False, "stateful": False, **(agent_kw or {})}

    @agent(prompt="Look at it.", transport=transport, **kw)
    class Looker:
        class Ports:
            In = Port[File](direction="in")
            Out = Port[str](direction="out")

    @workflow(inputs={"In": File}, outputs={"Out": str})
    def wf() -> None:
        looker = Looker()
        connect("In", looker.In)
        connect(looker.Out, "Out")

    return run(wf, {"In": str(src)}, out_dir=out_dir, run_id="r", **run_kw)


class TestThroughEachTransport:
    """A 64 KiB PNG through a workflow, on each transport that runs offline."""

    @pytest.fixture
    def image(self, tmp_path: Path) -> Path:
        image = tmp_path / "photo.png"
        image.write_bytes(PNG + noise(64 * 1024))
        return image

    @pytest.mark.parametrize(
        ("transport", "option", "style"),
        [
            ("claude-cli", "agent_cli_claude_command", "claude"),
            ("codex-cli", "agent_cli_codex_command", "codex"),
            ("opencode-cli", "agent_cli_opencode_command", "opencode"),
        ],
    )
    def test_a_cli_agent_is_given_the_staged_copy(self, tmp_path, image, transport, option, style):
        """On origin/main `claude-cli` and `codex-cli` failed before launch
        ("Argument list too long"), and `opencode-cli` was sent the
        characters of the image in a file."""
        stand_in = tmp_path / "stand_in.py"
        stand_in.write_text(STAND_IN, encoding="utf-8")
        log = tmp_path / "prompt.txt"
        command = shlex.join([sys.executable, str(stand_in), str(log), style])

        result = through_a_workflow(transport, image, tmp_path / "out", **{option: command})

        assert result["Out"] == ["seen"]
        entry = payload_in(log.read_text(encoding="utf-8"))["fileInputs"]["In"]
        assert "content" not in entry
        assert entry["mediaType"] == "image/png"
        assert entry["note"] == NOTE
        assert "agent-inputs" in Path(entry["path"]).parts
        assert Path(str(log) + ".seen").read_bytes() == image.read_bytes()

    def test_an_acp_agent_is_given_the_staged_copy(self, tmp_path, image):
        pytest.importorskip("acp")
        log = tmp_path / "connector.jsonl"
        command = shlex.join([sys.executable, str(FAKE_ACP_AGENT), str(log)])

        result = through_a_workflow("acp", image, tmp_path / "out", agent_cli_acp_command=command)

        assert result["Out"] == ["reply 1"]
        [sent] = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
        entry = payload_in(sent["prompt"])["fileInputs"]["In"]
        assert "content" not in entry
        assert entry["mediaType"] == "image/png"
        assert "agent-inputs" in Path(entry["path"]).parts
        assert len(sent["prompt"]) < 8192

    def test_an_http_model_is_sent_the_path_and_no_content(self, tmp_path, image, monkeypatch):
        httpx = pytest.importorskip("httpx")
        bodies: list[dict[str, Any]] = []

        class Reply:
            status_code = 200
            text = ""
            headers: dict[str, str] = {}

            def json(self) -> dict[str, Any]:
                answer = json.dumps({"outputs": {"Out": "seen"}})
                return {"choices": [{"message": {"role": "assistant", "content": answer}}]}

            def raise_for_status(self) -> None:
                return None

        def post(url: str, **kwargs: Any) -> Reply:
            bodies.append(kwargs["json"])
            return Reply()

        monkeypatch.setattr(httpx, "post", post)
        monkeypatch.setenv("OPENAI_API_KEY", "not-a-key")
        monkeypatch.setenv("HOME", str(tmp_path))  # no config file of the tester

        # Port 9 of this machine, never reached: `httpx.post` is replaced.
        endpoint = "http://127.0.0.1:9/v1/chat/completions"
        result = through_a_workflow("http", image, tmp_path / "out", {"endpoint": endpoint})

        assert result["Out"] == ["seen"]
        [body] = bodies
        payload_text = body["messages"][-1]["content"]
        entry = json.loads(payload_text)["fileInputs"]["In"]
        assert_given_by_path(entry, image, "image/png", staged=False)
        assert len(payload_text) < 4096

    def test_a_mock_agent_records_the_path_and_no_content(self, tmp_path, image):
        """The conversation the mock transport adds to holds the payload."""
        through_a_workflow("mock", image, tmp_path / "out", {"stateful": True}, agent_debug=True)
        debug = tmp_path / "out" / "r" / "agent-debug"
        [user, _] = json.loads((debug / "looker__chat_history__0.json").read_text())
        entry = json.loads(user["content"])["fileInputs"]["In"]
        assert_given_by_path(entry, image, "image/png", staged=False)
