"""A stand-in for ``PIL.PngImagePlugin``: the text chunks of a PNG."""

from __future__ import annotations


class PngInfo:
    def __init__(self) -> None:
        self.text: dict[str, str] = {}

    def add_text(self, key: str, value: str, zip: bool = False) -> None:
        self.text[key] = value
