"""A stand-in for ``diffusers.pipelines.stable_audio``: Stable Audio's
projection model, a class of the pipeline's module, which its
model_index.json names under the library ``stable_audio``."""

from __future__ import annotations

from typing import Any


class _Config(dict):  # type: ignore[type-arg]
    """A config read as diffusers' ``FrozenDict`` is: by key or by name."""

    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError:
            raise AttributeError(name) from None


class StableAudioProjectionModel:
    def __init__(self, config: dict[str, Any] | None = None) -> None:
        self.config = _Config({"min_value": 0, "max_value": 512, **(config or {})})
