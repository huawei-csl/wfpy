"""A stand-in for huggingface_hub 2.8: its constants, and the two downloads
the engine calls for a LoRA, ``hf_hub_download`` and ``snapshot_download``,
from the stand-in hub of ``WFPY_STUB_REMOTE`` into a cache laid out as the
hub lays it out (see ``_wfpy_stub`` and the stand-in of diffusers, whose
download of a pipeline is built on the same fetch).

As the real ones: a look into the cache (``local_files_only``) raises
``LocalEntryNotFoundError`` where the file or the revision's snapshot is not
there, and ``IncompleteSnapshotError`` where the files the repository's
listing names, after the patterns, are not all there; a download writes the
listing first, then each file under a partial name renamed once whole.
"""

from __future__ import annotations

import builtins
import fnmatch
import hashlib
import json
import os
import secrets
import time
from typing import Any

import _wfpy_stub as stub

from huggingface_hub.errors import (
    EntryNotFoundError,
    IncompleteSnapshotError,
    LocalEntryNotFoundError,
)

__version__ = "2.8.0+stub"


def _cache() -> str:
    from huggingface_hub import constants

    return constants.HF_HUB_CACHE


def _repo(model: str) -> str:
    return os.path.join(_cache(), "models--" + model.replace("/", "--"))


def _read(path: str) -> str | None:
    try:
        with builtins.open(path, encoding="utf-8") as fp:
            return fp.read().strip()
    except OSError:
        return None


def _fetch(repo: str, data: bytes, target: str, seconds: float) -> None:
    """One file, as huggingface_hub 2.8 fetches it: into a partial file of a
    name of its own, removed if the download raises and left if its process
    is killed; renamed to the repository's blob once whole; moved to the
    cache's shared store, the blob made a link to it; and linked from the
    snapshot."""
    digest = hashlib.sha256(data).hexdigest()
    blob = os.path.join(repo, "blobs", digest[:20])
    partial = f"{blob}.{secrets.token_hex(4)}.incomplete"
    try:
        with builtins.open(partial, "wb") as out:
            pieces = 10
            for index in range(pieces):
                out.write(data[index * len(data) // pieces : (index + 1) * len(data) // pieces])
                out.flush()
                time.sleep(seconds / pieces)
        os.replace(partial, blob)
    finally:
        if os.path.exists(partial):
            os.unlink(partial)
    store = os.path.join(_cache(), "blobs", digest[:2], digest)
    os.makedirs(os.path.dirname(store), exist_ok=True)
    os.replace(blob, store)
    os.symlink(os.path.relpath(store, os.path.dirname(blob)), blob)
    os.makedirs(os.path.dirname(target), exist_ok=True)
    os.symlink(os.path.relpath(blob, os.path.dirname(target)), target)


def _commit(repo: str, revision: str | None) -> str | None:
    if revision and len(revision) == 40:
        return revision
    return _read(os.path.join(repo, "refs", revision or "main"))


def _filtered(files: list[str], allow_patterns: Any, ignore_patterns: Any) -> list[str]:
    """As ``huggingface_hub.utils.filter_repo_objects``: the files that match
    a pattern of ``allow_patterns`` (every file without it) and none of
    ``ignore_patterns``."""
    allow = [allow_patterns] if isinstance(allow_patterns, str) else allow_patterns
    ignore = [ignore_patterns] if isinstance(ignore_patterns, str) else ignore_patterns
    return [
        name
        for name in files
        if (allow is None or any(fnmatch.fnmatch(name, p) for p in allow))
        and not any(fnmatch.fnmatch(name, p) for p in ignore or [])
    ]


def _remote(repo_id: str, token: Any) -> tuple[str, str, list[str]]:
    """The stand-in hub's repository: its folder of files, its commit and
    its file listing; refused as the hub refuses."""
    if stub.setting("NETWORK") == "down":
        raise OSError("Cannot reach https://huggingface.co: [Errno 111] Connection refused")
    remote = os.path.join(stub.setting("REMOTE"), repo_id.replace("/", "--"))
    if not os.path.isdir(remote):
        raise OSError(
            f"404 Client Error: Repository Not Found for url: https://huggingface.co/api/models/{repo_id}"
        )
    if os.path.exists(os.path.join(remote, "gated")) and token != stub.setting("TOKEN"):
        raise OSError(f"401 Client Error: Access to model {repo_id} is restricted")
    root = os.path.join(remote, "files")
    files = sorted(
        os.path.relpath(os.path.join(folder, name), root).replace(os.sep, "/")
        for folder, _dirs, names in os.walk(root)
        for name in names
    )
    return root, _read(os.path.join(remote, "commit")) or "0" * 40, files


def _fetch_files(
    repo_id: str, revision: str | None, wanted: list[str], root: str, commit: str, files: list[str]
) -> str:
    repo = _repo(repo_id)
    for folder in ("refs", "trees", "blobs", os.path.join("snapshots", commit)):
        os.makedirs(os.path.join(repo, folder), exist_ok=True)
    if not revision:
        with builtins.open(os.path.join(repo, "refs", "main"), "w", encoding="utf-8") as fp:
            fp.write(commit)
    with builtins.open(os.path.join(repo, "trees", f"{commit}.json"), "w", encoding="utf-8") as fp:
        json.dump(files, fp)
    stub.record("download.files", model=repo_id, files=wanted)
    per_file = stub.number("DOWNLOAD_S", 0)
    for name in wanted:
        target = os.path.join(repo, "snapshots", commit, name)
        if os.path.exists(target):
            continue
        with builtins.open(os.path.join(root, name), "rb") as fp:
            data = fp.read()
        _fetch(repo, data, target, per_file)
    return os.path.join(repo, "snapshots", commit)


def hf_hub_download(
    repo_id: str,
    filename: str,
    *,
    revision: str | None = None,
    token: Any = None,
    local_files_only: bool = False,
) -> str:
    stub.record(
        "hub.file",
        model=repo_id,
        filename=filename,
        revision=revision,
        token=token,
        local_files_only=local_files_only,
    )
    stub.noise("look" if local_files_only else "fetch")
    if local_files_only:
        repo = _repo(repo_id)
        commit = _commit(repo, revision)
        path = os.path.join(repo, "snapshots", commit or "", filename)
        if not commit or not os.path.isfile(path):
            raise LocalEntryNotFoundError(
                "Cannot find the requested files in the disk cache and outgoing traffic has been "
                "disabled. To enable hf.co look-ups and downloads online, set 'local_files_only' "
                "to False."
            )
        return path
    root, commit, files = _remote(repo_id, token)
    if filename not in files:
        raise EntryNotFoundError(f"404 Client Error. Entry Not Found for url: {filename}")
    snapshot = _fetch_files(repo_id, revision, [filename], root, commit, files)
    return os.path.join(snapshot, filename)


def snapshot_download(
    repo_id: str,
    *,
    revision: str | None = None,
    token: Any = None,
    local_files_only: bool = False,
    allow_patterns: Any = None,
    ignore_patterns: Any = None,
) -> str:
    stub.record(
        "hub.snapshot",
        model=repo_id,
        revision=revision,
        token=token,
        local_files_only=local_files_only,
        allow_patterns=allow_patterns,
        ignore_patterns=ignore_patterns,
    )
    stub.noise("look" if local_files_only else "fetch")
    if local_files_only:
        repo = _repo(repo_id)
        commit = _commit(repo, revision)
        snapshot = os.path.join(repo, "snapshots", commit or "")
        if not commit or not os.path.isdir(snapshot):
            raise LocalEntryNotFoundError(
                "Cannot find an appropriate cached snapshot folder for the specified revision on "
                "the local disk and outgoing traffic has been disabled. To enable repo look-ups "
                "and downloads online, pass 'local_files_only=False' as input."
            )
        listing = _read(os.path.join(repo, "trees", f"{commit}.json"))
        if listing is not None:
            missing = [
                name
                for name in _filtered(json.loads(listing), allow_patterns, ignore_patterns)
                if not os.path.exists(os.path.join(snapshot, name))
            ]
            if missing:
                raise IncompleteSnapshotError(
                    f"The cached snapshot for '{repo_id}' (revision '{revision}', commit "
                    f"{commit}) is incomplete: {len(missing)} file(s) are missing "
                    f"({', '.join(missing[:3])})."
                )
        return snapshot
    root, commit, files = _remote(repo_id, token)
    wanted = _filtered(files, allow_patterns, ignore_patterns)
    return _fetch_files(repo_id, revision, wanted, root, commit, files)
