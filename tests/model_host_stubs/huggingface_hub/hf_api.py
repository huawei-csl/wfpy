"""A stand-in for ``huggingface_hub.hf_api``: the hub's listing of models
(``HfApi.list_models``) and one model's facts (``HfApi.model_info``), read
from the stand-in hub of ``WFPY_STUB_REMOTE`` (see the stand-in of
``huggingface_hub``).

A repository's folder there may hold ``listing.json``, the facts the hub's
listing gives of it (``downloads``, ``likes``, ``lastModified``,
``pipeline_tag``, ``tags``, ``cardData``, ``library_name``); its
``config`` is read, as the hub reads it, from the ``_class_name`` of its
``model_index.json``, and a file ``gated`` makes it gated (``manual``). As
the real ones: a request made with ``HF_HUB_OFFLINE`` set raises
``OfflineModeIsEnabled``, one to a hub that cannot be reached
(``WFPY_STUB_NETWORK=down``) httpx's ``ConnectError``, a repository or a
revision the hub has not ``RepositoryNotFoundError`` or
``RevisionNotFoundError``; ``WFPY_STUB_HUB_S`` is the time the hub takes to
answer each request. ``list_models`` asks the hub when it is iterated.
``parse_safetensors_file_metadata`` reads a published file's header, as the
hub's range requests do; a gated repository's only with ``WFPY_STUB_TOKEN``,
and ``WFPY_STUB_HEADERS=down`` makes that request fail as one that does not
reach the hub.
"""

from __future__ import annotations

import builtins
import datetime
import functools
import json
import operator
import os
import struct
import time
from dataclasses import dataclass, field
from typing import Any, Iterator

import _wfpy_stub as stub
import httpx2

from huggingface_hub import constants
from huggingface_hub.errors import (
    GatedRepoError,
    OfflineModeIsEnabled,
    RepositoryNotFoundError,
    RevisionNotFoundError,
)


class RepoSibling:
    """A file of a repository, as the hub lists it."""

    def __init__(self, rfilename: str, size: int | None = None) -> None:
        self.rfilename = rfilename
        self.size = size
        self.blob_id = None
        self.lfs = None


@dataclass
class TensorInfo:
    """A tensor of a safetensors header, as the hub's library gives it."""

    dtype: str
    shape: list[int]
    data_offsets: tuple[int, int]
    parameter_count: int = field(init=False)

    def __post_init__(self) -> None:
        try:
            self.parameter_count = functools.reduce(operator.mul, self.shape)
        except TypeError:
            self.parameter_count = 1


@dataclass
class SafetensorsFileMetadata:
    """A safetensors file's header, as the hub's library gives it."""

    metadata: dict[str, str]
    tensors: dict[str, TensorInfo]
    parameter_count: dict[str, int] = field(init=False)

    def __post_init__(self) -> None:
        counts: dict[str, int] = {}
        for tensor in self.tensors.values():
            counts[tensor.dtype] = counts.get(tensor.dtype, 0) + tensor.parameter_count
        self.parameter_count = counts


class ModelCardData:
    def __init__(self, **kwargs: Any) -> None:
        self.license = kwargs.get("license")
        self.license_name = kwargs.get("license_name")
        self.license_link = kwargs.get("license_link")
        self._data = kwargs

    def get(self, key: str, default: Any = None) -> Any:
        return self._data.get(key, default)


class ModelInfo:
    """One model's facts, with the real one's names."""

    def __init__(self, **kwargs: Any) -> None:
        self.id = kwargs["id"]
        self.sha = kwargs.get("sha")
        modified = kwargs.get("lastModified")
        self.last_modified = datetime.datetime.fromisoformat(modified) if modified else None
        self.gated = kwargs.get("gated")
        self.downloads = kwargs.get("downloads")
        self.likes = kwargs.get("likes")
        self.library_name = kwargs.get("library_name")
        self.tags = kwargs.get("tags")
        self.pipeline_tag = kwargs.get("pipeline_tag")
        card = kwargs.get("cardData")
        self.card_data = ModelCardData(**card) if isinstance(card, dict) else None
        self.config = kwargs.get("config")
        self.siblings = kwargs.get("siblings")


def _ask(url: str) -> None:
    if constants.HF_HUB_OFFLINE:
        raise OfflineModeIsEnabled(
            f"Cannot reach {url}: offline mode is enabled. To disable it, please unset the "
            "`HF_HUB_OFFLINE` environment variable."
        )
    if stub.setting("NETWORK") == "down":
        raise httpx2.ConnectError("[Errno 111] Connection refused")
    time.sleep(stub.number("HUB_S", 0))


def _repositories() -> list[str]:
    remote = stub.setting("REMOTE")
    if not remote or not os.path.isdir(remote):
        return []
    return sorted(
        name.replace("--", "/", 1)
        for name in os.listdir(remote)
        if os.path.isdir(os.path.join(remote, name, "files"))
    )


def _facts(repo_id: str, files_metadata: bool) -> dict[str, Any]:
    folder = os.path.join(stub.setting("REMOTE"), repo_id.replace("/", "--"))
    root = os.path.join(folder, "files")
    facts: dict[str, Any] = {"id": repo_id, "downloads": 0, "likes": 0, "tags": []}
    try:
        with builtins.open(os.path.join(folder, "listing.json"), encoding="utf-8") as fp:
            facts.update(json.load(fp))
    except OSError:
        pass
    try:
        with builtins.open(os.path.join(root, "model_index.json"), encoding="utf-8") as fp:
            # What the listing says, where a test wrote it, else the file's.
            facts.setdefault(
                "config", {"diffusers": {"_class_name": json.load(fp).get("_class_name")}}
            )
        facts.setdefault("library_name", "diffusers")
    except (OSError, ValueError, RecursionError, AttributeError):
        pass
    if os.path.exists(os.path.join(folder, "gated")):
        facts["gated"] = "manual"
    else:
        facts.setdefault("gated", False)
    try:
        with builtins.open(os.path.join(folder, "commit"), encoding="utf-8") as fp:
            facts["sha"] = fp.read().strip()
    except OSError:
        facts["sha"] = "0" * 40
    files = sorted(
        os.path.relpath(os.path.join(at, name), root).replace(os.sep, "/")
        for at, _dirs, names in os.walk(root)
        for name in names
    )
    facts["siblings"] = [
        RepoSibling(name, os.path.getsize(os.path.join(root, name)) if files_metadata else None)
        for name in files
    ]
    return facts


class HfApi:
    def __init__(self, endpoint: str | None = None, token: Any = None) -> None:
        self.endpoint = endpoint
        self.token = token

    def list_models(
        self,
        *,
        filter: Any = None,
        search: str | None = None,
        pipeline_tag: str | None = None,
        sort: str | None = None,
        limit: int | None = None,
        expand: list[str] | None = None,
        token: Any = None,
    ) -> Iterator[ModelInfo]:
        stub.record(
            "hub.list",
            filter=filter,
            search=search,
            pipeline_tag=pipeline_tag,
            sort=sort,
            limit=limit,
            expand=expand,
            token=token,
            xet=not constants.HF_HUB_DISABLE_XET,
        )
        _ask("https://huggingface.co/api/models")
        wanted = [filter] if isinstance(filter, str) else list(filter or [])
        found = []
        for repo_id in _repositories():
            facts = _facts(repo_id, False)
            tags = set(facts.get("tags") or []) | {str(facts.get("library_name") or "")}
            if any(tag not in tags for tag in wanted):
                continue
            if search and search.lower() not in repo_id.lower():
                continue
            if pipeline_tag and facts.get("pipeline_tag") != pipeline_tag:
                continue
            found.append(facts)
        if sort:
            key = {"downloads": "downloads", "likes": "likes"}.get(sort, sort)
            found.sort(key=lambda facts: facts.get(key) or 0, reverse=True)
        for facts in found[: limit or None]:
            if not expand or "siblings" not in expand:
                facts.pop("siblings", None)
            if expand is not None:
                # The hub answers the fields asked for, and the id.
                facts = {k: v for k, v in facts.items() if k == "id" or k in expand}
            yield ModelInfo(**facts)

    def model_info(
        self,
        repo_id: str,
        *,
        revision: str | None = None,
        timeout: float | None = None,
        files_metadata: bool = False,
        expand: list[str] | None = None,
        token: Any = None,
    ) -> ModelInfo:
        stub.record(
            "hub.model_info",
            model=repo_id,
            revision=revision,
            files_metadata=files_metadata,
            token=token,
            timeout=timeout,
            xet=not constants.HF_HUB_DISABLE_XET,
        )
        _ask(f"https://huggingface.co/api/models/{repo_id}")
        if repo_id not in _repositories():
            raise RepositoryNotFoundError(
                f"404 Client Error. Repository Not Found for url: "
                f"https://huggingface.co/api/models/{repo_id}."
            )
        facts = _facts(repo_id, files_metadata)
        if revision not in (None, "main", facts["sha"]):
            raise RevisionNotFoundError(
                f"404 Client Error. Revision Not Found for url: "
                f"https://huggingface.co/api/models/{repo_id}/revision/{revision}."
            )
        return ModelInfo(**facts)

    def parse_safetensors_file_metadata(
        self,
        repo_id: str,
        filename: str,
        *,
        repo_type: str | None = None,
        revision: str | None = None,
        token: Any = None,
        timeout: float | None = 10,
    ) -> SafetensorsFileMetadata:
        stub.record(
            "hub.header",
            model=repo_id,
            filename=filename,
            revision=revision,
            token=token,
            timeout=timeout,
            xet=not constants.HF_HUB_DISABLE_XET,
        )
        _ask(f"https://huggingface.co/{repo_id}/resolve/{revision or 'main'}/{filename}")
        if stub.setting("HEADERS") == "down":
            raise httpx2.ConnectError("[Errno 111] Connection refused")
        folder = os.path.join(stub.setting("REMOTE"), repo_id.replace("/", "--"))
        if os.path.exists(os.path.join(folder, "gated")) and token != stub.setting("TOKEN"):
            raise GatedRepoError(f"401 Client Error: Access to model {repo_id} is restricted")
        with builtins.open(os.path.join(folder, "files", filename), "rb") as fp:
            (length,) = struct.unpack("<Q", fp.read(8))
            header = json.loads(fp.read(length))
        metadata = header.pop("__metadata__", None) or {}
        return SafetensorsFileMetadata(
            metadata=metadata,
            tensors={
                key: TensorInfo(
                    dtype=t["dtype"], shape=t["shape"], data_offsets=tuple(t["data_offsets"])
                )
                for key, t in header.items()
            },
        )
