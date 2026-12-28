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
``dry_run=True`` says what a download would fetch (``DryRunFileInfo``: each
file, its size, whether it is in the cache), fetching nothing; a
``tqdm_class`` is given the bars the real ones make of it (a class that is
not the hub's own ``tqdm`` is called with the bar's keywords alone): a
snapshot's ``Downloading bytes``, ``Reconstructing (incomplete total...)``,
to which each file adds its size and its bytes, and ``Fetching N files``;
a single file's bar has the file's name. ``WFPY_STUB_NO_SIZE`` names files,
by commas, whose size the stand-in hub does not give.
"""

from __future__ import annotations

import builtins
import dataclasses
import fcntl
import fnmatch
import hashlib
import json
import os
import secrets
import time
from pathlib import Path
from typing import Any

import _wfpy_stub as stub

from huggingface_hub.errors import (
    EntryNotFoundError,
    GatedRepoError,
    IncompleteSnapshotError,
    LocalEntryNotFoundError,
    RepositoryNotFoundError,
)
from huggingface_hub.hf_api import HfApi, ModelInfo  # noqa: F401 - the hub's own names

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


@dataclasses.dataclass
class DryRunFileInfo:
    """What a dry run says of one file, as huggingface_hub 2.8's."""

    commit_hash: str
    file_size: int | None
    filename: str
    local_path: str
    is_cached: bool
    will_download: bool


def _update_transfer_bar(bar: Any, inc: int) -> None:
    """As ``utils._xet_progress_reporting._update_transfer_bar``: the bytes
    received, its total grown past them."""
    n_after = getattr(bar, "n", 0) + inc
    current_total = getattr(bar, "total", 0) or 0
    if n_after > 0 and current_total < n_after:
        bar.total = max(current_total, int(n_after * 1.25) + 1)
    bar.update(inc)


class _Aggregated:
    """A snapshot's bar for each file, as its ``_AggregatedTqdm``: its
    total added to the bars of the bytes written and received, its bytes
    written to the one and received to the other."""

    def __init__(self, written: Any, transfer: Any, total: int | None) -> None:
        self._written = written
        self._transfer = transfer
        if total is not None:
            written.total = (written.total or 0) + total
            transfer.total = (transfer.total or 0) + total

    def update(self, n: Any = 1) -> None:
        self._written.update(n)

    def update_transfer(self, n: Any = 1) -> None:
        _update_transfer_bar(self._transfer, int(n or 0))


class _NoBar:
    """The hub's own bar, which ``HF_HUB_DISABLE_PROGRESS_BARS`` turns off."""

    total = 0
    n = 0

    def update(self, n: Any = 1) -> None:
        pass

    def close(self) -> None:
        pass


def _bar(tqdm_class: Any, **kwargs: Any) -> Any:
    """A bar as ``_create_progress_bar`` makes one of a class that is not
    the hub's ``tqdm``: the class called with the bar's keywords."""
    return _NoBar() if tqdm_class is None else tqdm_class(**kwargs)


def _size(root: str, name: str) -> int | None:
    if name in stub.setting("NO_SIZE").split(","):
        return None
    return os.path.getsize(os.path.join(root, name))


def _dry_run(repo_id: str, wanted: list[str], root: str, commit: str) -> list[DryRunFileInfo]:
    repo = _repo(repo_id)
    infos = []
    held = []
    for name in wanted:
        pointer = os.path.join(repo, "snapshots", commit, name)
        cached = os.path.exists(pointer)
        if cached:
            held.append(name)
        infos.append(DryRunFileInfo(commit, _size(root, name), name, pointer, cached, not cached))
    stub.record("hub.dry_run", model=repo_id, files=wanted, repo=repo, cached=held)
    return infos


def _fetch(
    repo: str,
    data: bytes,
    target: str,
    seconds: float,
    bar: Any = None,
    source: str | None = None,
    name: str = "",
) -> None:
    """One file, as huggingface_hub 2.8 fetches it: into a partial file of a
    name of its own, removed if the download raises and left if its process
    is killed; renamed to the repository's blob once whole; moved to the
    cache's shared store, the blob made a link to it; and linked from the
    snapshot."""
    digest = hashlib.sha256(data).hexdigest()
    from huggingface_hub import constants

    if constants.HF_HUB_DISABLE_XET and source is not None:
        # Over plain HTTP: the blob is the file itself, named by its etag
        # (an LFS file's SHA-256), fetched by the download into the cache
        # the module's name finds (which a caller may have replaced).
        blob = os.path.join(repo, "blobs", digest)
        # The hub's lock of the file for its download (``WeakFileLock``, a
        # ``filelock`` that is an ``flock`` of ``.locks/<repo>/<etag>.lock``).
        locks = os.path.join(_cache(), ".locks", os.path.basename(repo))
        os.makedirs(locks, exist_ok=True)
        lock = os.open(os.path.join(locks, f"{digest}.lock"), os.O_RDWR | os.O_CREAT, 0o664)
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            _fetch_over_http(blob, source, data, name, digest, bar)
        finally:
            os.close(lock)
        os.makedirs(os.path.dirname(target), exist_ok=True)
        os.symlink(os.path.relpath(blob, os.path.dirname(target)), target)
        return
    blob = os.path.join(repo, "blobs", digest[:20])
    _fetch_over_xet(repo, blob, data, target, seconds, bar, digest)


def _fetch_over_http(blob: str, source: str, data: bytes, name: str, digest: str, bar: Any) -> None:
    from huggingface_hub import file_download

    file_download._download_to_tmp_and_move(
        incomplete_path=Path(blob + ".incomplete"),
        destination_path=Path(blob),
        url_to_download=source,
        headers={},
        expected_size=len(data),
        filename=name,
        force_download=False,
        etag=digest,
        xet_file_data=None,
        tqdm_class=bar,
    )


def _fetch_over_xet(
    repo: str, blob: str, data: bytes, target: str, seconds: float, bar: Any, digest: str
) -> None:
    partial = f"{blob}.{secrets.token_hex(4)}.incomplete"
    try:
        with builtins.open(partial, "wb") as out:
            pieces = 10
            for index in range(pieces):
                piece = data[index * len(data) // pieces : (index + 1) * len(data) // pieces]
                out.write(piece)
                out.flush()
                if bar is not None:
                    # As ``file_download.http_get``: each chunk counted
                    # written, and received where the bar takes it (a
                    # snapshot's ``_AggregatedTqdm``).
                    bar.update(len(piece))
                    if callable(update_transfer := getattr(bar, "update_transfer", None)):
                        update_transfer(len(piece))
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
        raise RepositoryNotFoundError(
            f"404 Client Error: Repository Not Found for url: https://huggingface.co/api/models/{repo_id}"
        )
    if os.path.exists(os.path.join(remote, "gated")) and token != stub.setting("TOKEN"):
        raise GatedRepoError(f"401 Client Error: Access to model {repo_id} is restricted")
    root = os.path.join(remote, "files")
    files = sorted(
        os.path.relpath(os.path.join(folder, name), root).replace(os.sep, "/")
        for folder, _dirs, names in os.walk(root)
        for name in names
    )
    return root, _read(os.path.join(remote, "commit")) or "0" * 40, files


def _fetch_files(
    repo_id: str,
    revision: str | None,
    wanted: list[str],
    root: str,
    commit: str,
    files: list[str],
    tqdm_class: Any = None,
    single: bool = False,
) -> str:
    repo = _repo(repo_id)
    for folder in ("refs", "blobs", os.path.join("snapshots", commit)):
        os.makedirs(os.path.join(repo, folder), exist_ok=True)
    if not revision:
        with builtins.open(os.path.join(repo, "refs", "main"), "w", encoding="utf-8") as fp:
            fp.write(commit)
    if not single:
        # The commit's file listing is the snapshot's (huggingface_hub 2.8's
        # ``write_tree_cache``, which ``hf_hub_download`` never calls).
        os.makedirs(os.path.join(repo, "trees"), exist_ok=True)
        with builtins.open(
            os.path.join(repo, "trees", f"{commit}.json"), "w", encoding="utf-8"
        ) as fp:
            json.dump(files, fp)
    stub.record("download.files", model=repo_id, files=wanted)
    per_file = stub.number("DOWNLOAD_S", 0)
    if not single:
        # A snapshot's bars: the bytes received, the bytes written (each
        # file adds its size to it as its download starts), the files.
        transfer = _bar(
            tqdm_class, desc="Downloading bytes", total=0, initial=0, unit="B", unit_scale=True
        )
        written = _bar(
            tqdm_class,
            desc="Reconstructing (incomplete total...)",
            total=0,
            initial=0,
            unit="B",
            unit_scale=True,
        )
        count = _bar(tqdm_class, desc=f"Fetching {len(wanted)} files", total=len(wanted))
    for name in wanted:
        target = os.path.join(repo, "snapshots", commit, name)
        if not os.path.exists(target):
            with builtins.open(os.path.join(root, name), "rb") as fp:
                data = fp.read()
            size = _size(root, name)
            if single:
                bar = _bar(tqdm_class, desc=name, total=size, initial=0, unit="B", unit_scale=True)
            else:
                bar = _Aggregated(written, transfer, size)
            _fetch(repo, data, target, per_file, bar, os.path.join(root, name), name)
        if not single:
            count.update(1)
    return os.path.join(repo, "snapshots", commit)


def hf_hub_download(
    repo_id: str,
    filename: str,
    *,
    revision: str | None = None,
    cache_dir: Any = None,
    token: Any = None,
    local_files_only: bool = False,
    tqdm_class: Any = None,
    dry_run: bool = False,
) -> Any:
    stub.record(
        "hub.file",
        model=repo_id,
        filename=filename,
        revision=revision,
        cache_dir=None if cache_dir is None else str(cache_dir),
        token=token,
        local_files_only=local_files_only,
        dry_run=dry_run,
        xet=os.environ.get("HF_HUB_DISABLE_XET", "").upper() not in {"1", "ON", "YES", "TRUE"},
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
    from huggingface_hub import constants

    if constants.HF_HUB_OFFLINE:
        raise LocalEntryNotFoundError(
            "Cannot find the requested files in the disk cache and outgoing traffic has been "
            "disabled. To enable hf.co look-ups and downloads online, set 'local_files_only' "
            "to False."
        )
    root, commit, files = _remote(repo_id, token)
    if filename not in files:
        raise EntryNotFoundError(f"404 Client Error. Entry Not Found for url: {filename}")
    if cache_dir is not None:
        # A cache of the caller's: the file there, as the hub lays it out.
        repo = os.path.join(str(cache_dir), "models--" + repo_id.replace("/", "--"))
        target = os.path.join(repo, "snapshots", commit, filename)
        os.makedirs(os.path.dirname(target), exist_ok=True)
        os.makedirs(os.path.join(repo, "refs"), exist_ok=True)
        with builtins.open(os.path.join(repo, "refs", revision or "main"), "w") as fp:
            fp.write(commit)
        with builtins.open(os.path.join(root, filename), "rb") as src:
            data = src.read()
        with builtins.open(target, "wb") as out:
            out.write(data)
        return target
    if dry_run:
        return _dry_run(repo_id, [filename], root, commit)[0]
    snapshot = _fetch_files(
        repo_id, revision, [filename], root, commit, files, tqdm_class, single=True
    )
    return os.path.join(snapshot, filename)


def snapshot_download(
    repo_id: str,
    *,
    revision: str | None = None,
    token: Any = None,
    local_files_only: bool = False,
    allow_patterns: Any = None,
    ignore_patterns: Any = None,
    tqdm_class: Any = None,
    dry_run: bool = False,
) -> Any:
    stub.record(
        "hub.snapshot",
        model=repo_id,
        revision=revision,
        token=token,
        local_files_only=local_files_only,
        allow_patterns=allow_patterns,
        ignore_patterns=ignore_patterns,
        dry_run=dry_run,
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
    if dry_run:
        return _dry_run(repo_id, wanted, root, commit)
    return _fetch_files(repo_id, revision, wanted, root, commit, files, tqdm_class)


if os.environ.get("WFPY_STUB_HUB_WITHOUT_BARS"):
    # A huggingface_hub from before ``dry_run`` and ``tqdm_class``: no plan,
    # no count of the bytes received or written, only the files on disk.
    _snapshot_download_with_bars = snapshot_download

    def snapshot_download(  # type: ignore[no-redef]
        repo_id: str,
        *,
        revision: str | None = None,
        token: Any = None,
        local_files_only: bool = False,
        allow_patterns: Any = None,
        ignore_patterns: Any = None,
    ) -> Any:
        return _snapshot_download_with_bars(
            repo_id,
            revision=revision,
            token=token,
            local_files_only=local_files_only,
            allow_patterns=allow_patterns,
            ignore_patterns=ignore_patterns,
        )
