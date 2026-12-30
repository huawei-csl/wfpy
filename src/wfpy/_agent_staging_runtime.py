"""Internal helpers for agent file input staging (CLI transports)."""

from __future__ import annotations

import codecs
import json
import os
import re
import shutil
from pathlib import Path
from typing import Any

from wfpy import _run_folder
from wfpy._agent_validation_runtime import _is_resource_type
from wfpy._file_names import name_part
from wfpy.types import Resource, infer_resource_kind

AGENT_FILE_INPUT_MAX_CHARS = 200_000
CLI_AGENT_STAGED_INPUT_DIRNAME = "agent-inputs"

# The rule that tells a binary File input from a text one, here and nowhere
# else (`_binary_media_type`). A file is binary when its first
# AGENT_FILE_INPUT_SNIFF_BYTES bytes (git's 8000) start with the signature of
# an image, audio, video, archive, PDF or model format below, or when they
# hold a NUL byte and are not all UTF-8. Text with a NUL byte in it (a log
# behind a hole of NUL bytes, a `find -print0` list, UTF-16 of ASCII with no
# byte order mark) is UTF-8 and stays text, as before; data with a NUL byte
# is almost never UTF-8. A file that starts with a UTF-16 or UTF-32 byte
# order mark declares itself text and is read as text, as before. Text that
# this takes for binary, and that was read as text before, either has a NUL
# byte in a head that is not all UTF-8 (a legacy encoding, UTF-16 past ASCII
# with no byte order mark, UTF-8 with one stray byte of another encoding),
# or begins with one of the printable signatures below. A binary file of a
# format not below, whose head is UTF-8 or holds no NUL byte, is read as
# text, as before. The bytes past the head do not count, but for the file's
# size, and a character cut by the end of the head is not an error. An empty
# file is text. A file that cannot be read is not a file input, as before.
AGENT_FILE_INPUT_SNIFF_BYTES = 8000
AGENT_BINARY_FILE_INPUT_NOTE = (
    "Binary file, not read: its content is not in this payload. The file is at path."
)
_TEXT_BYTE_ORDER_MARKS = (b"\xff\xfe", b"\xfe\xff", b"\x00\x00\xfe\xff")
# A signature that holds a NUL, a control byte or a byte that is not UTF-8
# where it stands is certain: no text starts with it. GIF87a, GIF89a, %PDF-
# and fLaC are printable, as is a RIFF header whose size is: a text file that
# begins with one of them is taken for that format, on purpose, since such
# text is rare and such a file read as text is of no use.
_BINARY_SIGNATURES: tuple[tuple[bytes, str], ...] = (
    (b"\x89PNG\r\n\x1a\n", "image/png"),
    (b"\xff\xd8\xff", "image/jpeg"),
    (b"GIF87a", "image/gif"),
    (b"GIF89a", "image/gif"),
    (b"II*\x00", "image/tiff"),
    (b"MM\x00*", "image/tiff"),
    (b"%PDF-", "application/pdf"),
    (b"PK\x03\x04", "application/zip"),
    (b"PK\x05\x06", "application/zip"),
    (b"\x1f\x8b", "application/gzip"),
    (b"7z\xbc\xaf\x27\x1c", "application/x-7z-compressed"),
    (b"\xfd7zXZ\x00", "application/x-xz"),
    (b"\x28\xb5\x2f\xfd", "application/zstd"),
    (b"Rar!\x1a\x07", "application/vnd.rar"),
    (b"ID3\x02", "audio/mpeg"),
    (b"ID3\x03", "audio/mpeg"),
    (b"ID3\x04", "audio/mpeg"),
    (b"OggS\x00", "audio/ogg"),
    (b"fLaC", "audio/flac"),
    (b"\x1aE\xdf\xa3", "video/x-matroska"),
)
# Two containers name their format further in: a RIFF file at byte 8, and a
# file of the ISO base media format (MP4, MOV, HEIF, AVIF) in the brand of
# its first box, `ftyp`. That box is shorter than 65536 bytes, so its size
# puts NUL in the first two: text with "ftyp" at byte 4 is not taken for one.
_RIFF_FORMS = {b"WEBP": "image/webp", b"WAVE": "audio/wav", b"AVI ": "video/x-msvideo"}
_ISO_MEDIA_BRANDS = {
    b"avif": "image/avif",
    b"avis": "image/avif",
    b"heic": "image/heic",
    b"heix": "image/heic",
    b"heim": "image/heic",
    b"heis": "image/heic",
    b"hevc": "image/heic-sequence",
    b"hevx": "image/heic-sequence",
    b"mif1": "image/heif",
    b"msf1": "image/heif-sequence",
    b"crx ": "image/x-canon-cr3",
    b"M4A ": "audio/mp4",
    b"qt  ": "video/quicktime",
}
# The printable signatures that prose or a table can begin with are taken
# only with the header that follows them, which prose does not hold. A bitmap
# starts "BM": its four reserved bytes are zero and its info header has one
# of the known sizes.
_BMP_INFO_HEADER_SIZES = frozenset(
    size.to_bytes(4, "little") for size in (12, 40, 52, 56, 64, 108, 124)
)
# A binary netpbm image (P4 bitmap, P5 graymap, P6 pixmap) gives its width
# and height, above 0, and but for P4 its maximum value, from 1 to 65535, in
# decimal between whitespace and comments, then one whitespace byte. A table
# whose first row reads "P5 12 7 3 ..." has such a header, so the raster it
# declares (two bytes a sample above 255) must also end the file, or be
# followed by the next image of a stream. P1 to P3 are text.
_NETPBM_SPACE = rb"(?:\s|#[^\r\n]*[\r\n])+"
_NETPBM_BITMAP = re.compile(
    rb"P4" + _NETPBM_SPACE + rb"(\d{1,9})" + _NETPBM_SPACE + rb"(\d{1,9})\s"
)
_NETPBM_MAP = re.compile(
    rb"P([56])"
    + _NETPBM_SPACE
    + rb"(\d{1,9})"
    + _NETPBM_SPACE
    + rb"(\d{1,9})"
    + _NETPBM_SPACE
    + rb"(\d{1,5})\s"
)
# A PAM image (P7) gives its header as lines, closed by ENDHDR: WIDTH,
# HEIGHT, DEPTH and MAXVAL in decimal, TUPLTYPE, and comments.
_PAM_HEADER = re.compile(rb"P7\n((?:[^\n]*\n)*?)ENDHDR\n")
_PAM_LINE = re.compile(rb"\s*(?:#.*|TUPLTYPE\s.*|(WIDTH|HEIGHT|DEPTH|MAXVAL)\s+\d{1,9}\s*)?")
_PAM_FIELDS = frozenset((b"WIDTH", b"HEIGHT", b"DEPTH", b"MAXVAL"))
# An ar archive (a static library, a Debian package) follows its magic line
# with the header of its first member, which ends with "`\n" at byte 66. A
# tar archive names its format at byte 257, as POSIX or as GNU writes it.
_AR_MAGIC = b"!<arch>\n"
_TAR_MAGICS = (b"ustar\x0000", b"ustar  \x00")
# Model weights. A safetensors file gives the length of its JSON header in
# eight bytes, then the header: a JSON text with "{" at byte 8 has a length
# there far past its own size. A GGUF file gives its version in four bytes
# after "GGUF", the upper three zero.
_SAFETENSORS_HEADER = b'{"'
_GGUF_MAGIC = b"GGUF"


def _dequeue_agent_inputs(
    actor: Any,
    input_ports: dict[str, Any],
) -> tuple[bool, dict[str, Any]]:
    """Check input availability and dequeue if available.

    Returns:
        (has_inputs, input_values) — has_inputs is True when tokens were
        available on all input ports. input_values is empty when has_inputs
        is False.

    An agent that declares no input port has no inputs: "a token on every
    port" would hold of it at every step, and it would fire without end. Such
    an agent fires out of its budget (`_agent_fire_budget`).
    """
    has_inputs = bool(input_ports)
    for port_name in input_ports:
        queues = actor.in_queues.get(port_name, [])
        if not queues or queues[0].size() < 1:
            has_inputs = False
            break

    input_values: dict[str, Any] = {}
    if has_inputs:
        for port_name in input_ports:
            q = actor.in_queues[port_name][0]
            input_values[port_name] = q.dequeue()

    return has_inputs, input_values


def _directory_listing(root: str, max_entries: int = 200, max_depth: int = 4) -> list[str]:
    """Return a flat list of relative paths under *root* (capped)."""
    entries: list[str] = []
    root_path = Path(root)
    try:
        for item in sorted(root_path.rglob("*")):
            if len(entries) >= max_entries:
                entries.append(f"... (truncated at {max_entries} entries)")
                break
            rel = item.relative_to(root_path)
            if len(rel.parts) > max_depth:
                continue
            suffix = "/" if item.is_dir() else ""
            entries.append(str(rel) + suffix)
    except OSError:
        pass
    return entries


def _resource_meta(value: Any) -> dict[str, Any] | None:
    """Build structured resource metadata for an agent input value."""
    locator = ""
    declared_kind = ""
    if isinstance(value, Resource):
        locator = str(value.path or str(value))
        declared_kind = str(value.kind or "").strip().lower()
    elif isinstance(value, Path):
        locator = str(value)
    elif isinstance(value, str):
        locator = value
    else:
        return None

    locator = locator.strip()
    kind = infer_resource_kind(value if isinstance(value, Resource) else locator)
    is_url_like = bool(re.match(r"^[A-Za-z][A-Za-z0-9+.-]*://", locator))
    exists = False
    is_dir = False
    is_file = False
    if locator and not is_url_like:
        exists = os.path.exists(locator)
        is_dir = os.path.isdir(locator)
        is_file = os.path.isfile(locator)

    meta: dict[str, Any] = {
        "path": locator,
        "kind": kind,
        "exists": exists,
        "isDir": is_dir,
        "isFile": is_file,
    }
    if declared_kind and declared_kind != kind:
        meta["declaredKind"] = declared_kind
    # For local directories, include a recursive file listing
    if is_dir:
        meta["listing"] = _directory_listing(locator)
    return meta


def _binary_media_type(head: bytes, size: int) -> str | None:
    """The media type of a file from its first bytes and its size in bytes,
    or None for a text file.

    An unknown binary file is ``application/octet-stream``.
    """
    for signature, media_type in _BINARY_SIGNATURES:
        if head.startswith(signature):
            return media_type
    if head[:4] == b"RIFF" and head[8:12] in _RIFF_FORMS:
        return _RIFF_FORMS[head[8:12]]
    if head[:2] == b"\x00\x00" and head[4:8] == b"ftyp":
        return _ISO_MEDIA_BRANDS.get(head[8:12], "video/mp4")
    if head[:2] == b"BM" and head[6:10] == bytes(4) and head[14:18] in _BMP_INFO_HEADER_SIZES:
        return "image/bmp"
    netpbm = _netpbm_media_type(head, size) or _pam_media_type(head)
    if netpbm is not None:
        return netpbm
    if head.startswith(_AR_MAGIC) and head[66:68] == b"`\n":
        return "application/x-archive"
    if head[257:265] in _TAR_MAGICS:
        return "application/x-tar"
    if head[8:10] == _SAFETENSORS_HEADER and 8 + int.from_bytes(head[:8], "little") <= size:
        return "application/x-safetensors"
    if head[:4] == _GGUF_MAGIC and head[5:8] == bytes(3):
        return "application/x-gguf"
    if head.startswith(_TEXT_BYTE_ORDER_MARKS):
        return None
    if b"\x00" in head and not _is_utf8(head):
        return "application/octet-stream"
    return None


def _netpbm_media_type(head: bytes, size: int) -> str | None:
    """The media type of a binary netpbm image from its header and the
    file's size, or None."""
    bitmap = _NETPBM_BITMAP.match(head)
    pixmap = _NETPBM_MAP.match(head)
    if bitmap:
        width, height, end = int(bitmap[1]), int(bitmap[2]), bitmap.end()
        raster = (width + 7) // 8 * height
        media_type = "image/x-portable-bitmap"
    elif pixmap and 0 < int(pixmap[4]) < 65536:
        width, height, end = int(pixmap[2]), int(pixmap[3]), pixmap.end()
        samples = 1 if pixmap[1] == b"5" else 3
        sample_bytes = 1 if int(pixmap[4]) < 256 else 2
        raster = width * height * samples * sample_bytes
        media_type = "image/x-portable-graymap" if pixmap[1] == b"5" else "image/x-portable-pixmap"
    else:
        return None
    if width == 0 or height == 0:
        return None
    if size == end + raster or head.startswith(head[:2], end + raster):
        return media_type
    return None


def _pam_media_type(head: bytes) -> str | None:
    """`image/x-portable-arbitrarymap` for a PAM header, or None."""
    header = _PAM_HEADER.match(head)
    if header is None:
        return None
    fields = set()
    for line in header[1].splitlines():
        field = _PAM_LINE.fullmatch(line)
        if field is None:
            return None
        fields.add(field[1])
    return "image/x-portable-arbitrarymap" if _PAM_FIELDS <= fields else None


def _is_utf8(head: bytes) -> bool:
    """Whether the head decodes as UTF-8. A character cut by the end of the
    head is not an error: the rest of it is past the head."""
    try:
        codecs.getincrementaldecoder("utf-8")().decode(head, final=False)
    except UnicodeDecodeError:
        return False
    return True


def _build_file_input_meta(file_path: str) -> dict[str, Any] | None:
    """Read a file and return truncated content metadata for the agent payload.

    A binary file (`_binary_media_type`) is not read: its entry gives its
    path, size and media type, and no content. Read as text, an image filled
    the request with up to 200,000 characters, most of them replacement
    characters.
    """
    try:
        with open(file_path, "rb") as handle:
            size = os.fstat(handle.fileno()).st_size
            media_type = _binary_media_type(handle.read(AGENT_FILE_INPUT_SNIFF_BYTES), size)
        raw = "" if media_type else Path(file_path).read_text(errors="replace")
    except Exception:
        return None
    if media_type is not None:
        return {
            "path": file_path,
            "sizeBytes": size,
            "binary": True,
            "mediaType": media_type,
            "note": AGENT_BINARY_FILE_INPUT_NOTE,
        }
    truncated = len(raw) > AGENT_FILE_INPUT_MAX_CHARS
    return {
        "path": file_path,
        "content": raw[:AGENT_FILE_INPUT_MAX_CHARS],
        "sizeBytes": os.path.getsize(file_path),
        "truncated": truncated,
    }


def _build_input_collections(
    input_values: dict[str, Any],
    input_ports: dict[str, Any],
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]], dict[str, Any]]:
    """Build file_inputs, resource_inputs, and inputs_payload from dequeued values.

    Returns:
        (file_inputs, resource_inputs, inputs_payload)
    """
    file_inputs: dict[str, dict[str, Any]] = {}
    resource_inputs: dict[str, dict[str, Any]] = {}
    inputs_payload: dict[str, Any] = {}

    for port_name, value in input_values.items():
        pd = input_ports.get(port_name)
        is_file = pd and _is_resource_type(pd.port_type)
        if is_file:
            rmeta = _resource_meta(value)
            if rmeta is not None:
                resource_inputs[port_name] = rmeta
        # Resolve File/Resource objects to their string path for content reading
        str_value: str | None = None
        if isinstance(value, str):
            str_value = value
        elif isinstance(value, Resource):
            str_value = value.path or None
        if str_value and os.path.isfile(str_value):
            is_file = True
        if is_file and str_value and os.path.isfile(str_value):
            file_input_meta = _build_file_input_meta(str_value)
            if file_input_meta is not None:
                file_inputs[port_name] = file_input_meta
            else:
                inputs_payload[port_name] = value
        else:
            inputs_payload[port_name] = value

    return file_inputs, resource_inputs, inputs_payload


# ── CLI file staging ──────────────────────────────────────────────────


def _resolve_cli_staged_dir(
    transport: str,
    actor_name: str,
    out_dir: Path,
) -> Path | None:
    """Resolve the CLI staging directory for a given transport.

    Returns None if the transport is not a CLI transport.
    """
    if transport not in {"opencode-cli", "opencode-acp", "claude-cli", "codex-cli"}:
        return None
    run_out = _run_folder.current()
    cli_root = Path(run_out) / "work" if run_out else out_dir
    staged_dir = cli_root / CLI_AGENT_STAGED_INPUT_DIRNAME / actor_name
    staged_dir.mkdir(parents=True, exist_ok=True)
    return staged_dir


def _safe_stage_name(
    port_name: str,
    original_path: str,
    input_ports: dict[str, Any],
) -> str:
    """Generate a filesystem-safe staged filename for a CLI agent input.

    `port_name` is a port's name, or made of the keys of a JSON input, which
    hold anything (`_stage_cli_json_path`)."""
    src = Path(original_path)
    port_desc = input_ports.get(port_name)
    suffix = src.suffix or (port_desc.ext if port_desc and port_desc.ext else ".txt")
    stem = src.stem or port_name
    port_part = name_part(port_name)
    safe_stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", stem).strip("_") or port_part
    return f"{port_part}__{safe_stem}{suffix}"


def _stage_cli_file_input(
    port_name: str,
    original_path: str,
    cli_staged_dir: Path,
    input_ports: dict[str, Any],
) -> str:
    """Copy a file to the CLI staging directory and return the staged path."""
    staged_path = cli_staged_dir / _safe_stage_name(port_name, original_path, input_ports)
    if not staged_path.exists() or os.path.realpath(original_path) != os.path.realpath(
        str(staged_path)
    ):
        shutil.copy2(original_path, staged_path)
    support_dir = Path(original_path).parent / "include"
    if support_dir.is_dir():
        staged_support_dir = cli_staged_dir / "include"
        staged_support_dir.mkdir(parents=True, exist_ok=True)
        for item in support_dir.iterdir():
            dst = staged_support_dir / item.name
            if item.is_dir():
                shutil.copytree(item, dst, dirs_exist_ok=True)
            else:
                shutil.copy2(item, dst)
    return str(staged_path)


def _stage_cli_json_path(
    path_label: str,
    original_path: str,
    *,
    cli_staged_dir: Path,
    input_ports: dict[str, Any],
    staged_path_by_original: dict[str, str],
    relative_to: Path | None = None,
) -> str | None:
    """Stage a file referenced inside a JSON input and return the staged path."""
    candidate = original_path.strip()
    if not candidate or re.match(r"^[A-Za-z][A-Za-z0-9+.-]*://", candidate):
        return None
    if relative_to is not None:
        candidate_path = Path(candidate)
        if not candidate_path.is_absolute():
            candidate = str((relative_to / candidate_path).resolve())
    staged_existing = staged_path_by_original.get(candidate)
    if staged_existing is not None:
        return staged_existing
    if not os.path.isfile(candidate):
        return None
    staged_path = _stage_cli_file_input(path_label, candidate, cli_staged_dir, input_ports)
    staged_path_by_original[candidate] = staged_path
    return staged_path


def _rewrite_staged_json_paths(
    value: Any,
    field_name: str | None = None,
    path_label: str = "Context",
    *,
    cli_staged_dir: Path,
    input_ports: dict[str, Any],
    staged_path_by_original: dict[str, str],
    relative_to: Path | None = None,
) -> tuple[Any, bool]:
    """Recursively rewrite path fields in a JSON value to staged paths."""
    if isinstance(value, dict):
        changed = False
        rewritten: dict[str, Any] = {}
        for key, item in value.items():
            child_key = str(key)
            child_label = f"{path_label}_{child_key}"
            new_item, item_changed = _rewrite_staged_json_paths(
                item,
                child_key,
                child_label,
                cli_staged_dir=cli_staged_dir,
                input_ports=input_ports,
                staged_path_by_original=staged_path_by_original,
                relative_to=relative_to,
            )
            rewritten[key] = new_item
            changed = changed or item_changed
        return rewritten, changed
    if isinstance(value, list):
        changed = False
        rewritten_items: list[Any] = []
        for idx, item in enumerate(value):
            child_label = f"{path_label}_{idx}"
            new_item, item_changed = _rewrite_staged_json_paths(
                item,
                field_name,
                child_label,
                cli_staged_dir=cli_staged_dir,
                input_ports=input_ports,
                staged_path_by_original=staged_path_by_original,
                relative_to=relative_to,
            )
            rewritten_items.append(new_item)
            changed = changed or item_changed
        return rewritten_items, changed
    if isinstance(value, str) and field_name:
        normalized_name = field_name.lower()
        if normalized_name == "path" or normalized_name.endswith("_path"):
            staged_path = _stage_cli_json_path(
                path_label,
                value,
                cli_staged_dir=cli_staged_dir,
                input_ports=input_ports,
                staged_path_by_original=staged_path_by_original,
                relative_to=relative_to,
            )
            if staged_path is not None:
                return staged_path, True
    return value, False


def _rewrite_staged_json_file(
    staged_path: str,
    *,
    staged_path_by_original: dict[str, Any],
    cli_staged_dir: Path,
    input_ports: dict[str, Any],
    original_path: str | None = None,
) -> None:
    """Rewrite path references inside a staged JSON file."""
    staged_file = Path(staged_path)
    if staged_file.suffix.lower() != ".json" or not staged_path_by_original:
        return
    try:
        payload_obj = json.loads(staged_file.read_text(errors="replace"))
    except Exception:
        return
    relative_to = staged_file.parent
    if original_path:
        try:
            relative_to = Path(original_path).resolve().parent
        except OSError:
            relative_to = staged_file.parent
    rewritten_obj, changed = _rewrite_staged_json_paths(
        payload_obj,
        cli_staged_dir=cli_staged_dir,
        input_ports=input_ports,
        staged_path_by_original=staged_path_by_original,
        relative_to=relative_to,
    )
    if not changed:
        return
    staged_file.write_text(json.dumps(rewritten_obj, indent=2) + "\n")


def _refresh_file_input_content(meta_entry: dict[str, Any]) -> None:
    """Re-read file content after staging rewrites have modified the file."""
    staged_path = str(meta_entry.get("path") or "").strip()
    if not staged_path or not os.path.isfile(staged_path):
        return
    refreshed = _build_file_input_meta(staged_path)
    # A binary input has no content to refresh: staging copies it unchanged.
    if refreshed is None or refreshed.get("binary"):
        return
    meta_entry["content"] = refreshed["content"]
    meta_entry["sizeBytes"] = refreshed["sizeBytes"]
    meta_entry["truncated"] = refreshed["truncated"]


def _stage_cli_inputs(
    file_inputs: dict[str, dict[str, Any]],
    resource_inputs: dict[str, dict[str, Any]],
    cli_staged_dir: Path,
    input_ports: dict[str, Any],
) -> dict[str, str]:
    """Stage file inputs for CLI transports.

    Copies files to the staging directory and rewrites JSON path references.

    Returns:
        staged_path_by_original mapping.
    """
    staged_path_by_original: dict[str, str] = {}

    for port_name, meta_entry in resource_inputs.items():
        if not isinstance(meta_entry, dict):
            continue
        original_path = str(meta_entry.get("path") or "").strip()
        if original_path and os.path.isfile(original_path):
            staged_path = _stage_cli_file_input(
                port_name, original_path, cli_staged_dir, input_ports
            )
            staged_path_by_original.setdefault(original_path, staged_path)
            meta_entry["path"] = staged_path
            meta_entry["originalPath"] = original_path

    for port_name, meta_entry in file_inputs.items():
        if not isinstance(meta_entry, dict):
            continue
        original_path = str(meta_entry.get("path") or "").strip()
        if original_path and os.path.isfile(original_path):
            staged_path = _stage_cli_file_input(
                port_name, original_path, cli_staged_dir, input_ports
            )
            staged_path_by_original.setdefault(original_path, staged_path)
            meta_entry["path"] = staged_path
            meta_entry["originalPath"] = original_path

    for meta_entry in file_inputs.values():
        if not isinstance(meta_entry, dict) or "originalPath" not in meta_entry:
            continue
        staged_path = str(meta_entry.get("path") or "").strip()
        if staged_path and os.path.isfile(staged_path):
            _rewrite_staged_json_file(
                staged_path,
                staged_path_by_original=staged_path_by_original,
                cli_staged_dir=cli_staged_dir,
                input_ports=input_ports,
                original_path=str(meta_entry.get("originalPath") or "").strip() or None,
            )
            _refresh_file_input_content(meta_entry)

    return staged_path_by_original
