"""A stand-in for the part of ``huggingface_hub.file_download`` 2.8 that a
file's download over plain HTTP goes through (``HF_HUB_DISABLE_XET``): the
download into the cache calls ``_download_to_tmp_and_move`` by this
module's name, which writes a partial file of a name of its own (removed if
the download raises, left if its process is killed), fetched by
``http_get`` and moved to the blob by ``_chmod_and_move``. ``http_get``
asks the stand-in hub from ``resume_size`` (a ``Range`` request: the
bytes before it are not sent again), counts them in its bar as its
``initial``, and checks the file's size as the real one does. The URL is
the stand-in hub's file; each request is recorded (``hub.http_get``) with
the byte it asked from."""

from __future__ import annotations

import os
import shutil
import time
import uuid
from pathlib import Path
from typing import Any

import _wfpy_stub as stub


def is_xet_available() -> bool:
    return False


def http_get(
    url: str,
    temp_file: Any,
    *,
    resume_size: int = 0,
    headers: dict[str, Any] | None = None,
    expected_size: int | None = None,
    displayed_filename: str | None = None,
    tqdm_class: Any = None,
    _nb_retries: int = 5,
    _tqdm_bar: Any = None,
) -> None:
    with open(url, "rb") as fp:
        fp.seek(resume_size)
        data = fp.read()
    stub.record("hub.http_get", url=os.path.basename(url), resume_size=resume_size, sent=len(data))
    bar = tqdm_class if callable(getattr(tqdm_class, "update", None)) else None
    if bar is not None and resume_size:
        bar.update(resume_size)  # the bar's ``initial``: written, not received
    seconds = stub.number("DOWNLOAD_S", 0)
    pieces = 10
    for index in range(pieces):
        piece = data[index * len(data) // pieces : (index + 1) * len(data) // pieces]
        temp_file.write(piece)
        temp_file.flush()
        if bar is not None:
            bar.update(len(piece))
            if callable(update_transfer := getattr(bar, "update_transfer", None)):
                update_transfer(len(piece))
        time.sleep(seconds / pieces)
        if index == 0:
            # A download that stalls: its first piece written, nothing more
            # until the test opens the gate (a test's, not the hub's).
            stub.gate("download-piece")
    new_resume_size = resume_size + len(data)
    if expected_size is not None and expected_size != new_resume_size:
        raise OSError(
            "Consistency check failed: file should be of size "
            f"{expected_size} but has size {new_resume_size} ({displayed_filename})."
        )


def _chmod_and_move(src: Path, dst: Path) -> None:
    shutil.move(str(src), str(dst))


def _download_to_tmp_and_move(
    incomplete_path: Path,
    destination_path: Path,
    url_to_download: str,
    headers: dict[str, str],
    expected_size: int | None,
    filename: str,
    force_download: bool,
    etag: str | None,
    xet_file_data: Any,
    tqdm_class: Any = None,
) -> None:
    if destination_path.exists() and not force_download:
        return
    tmp_path = incomplete_path.with_name(
        f"{incomplete_path.stem}.{uuid.uuid4().hex[:8]}.incomplete"
    )
    try:
        with tmp_path.open("wb") as f:
            http_get(
                url_to_download,
                f,
                headers=headers,
                expected_size=expected_size,
                tqdm_class=tqdm_class,
            )
        _chmod_and_move(tmp_path, destination_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()
