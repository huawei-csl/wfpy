"""A stand-in for ``diffusers.loaders``: SDXL's LoRA loader, which the
stand-in pipelines of SDXL take, as the real ones do.

A LoRA is a safetensors file whose header is read; its tensors are not. Its
keys of the UNet, kohya's (``lora_unet_``) or diffusers' (``unet.``), go into
the UNet, which the pipelines ``from_pipe`` makes share, so an adapter loaded
through one form is in every form; a key of a down (``lora_A``) matrix whose
second side is not the UNet's ``WFPY_STUB_UNET_FEATURES`` (640) does not fit,
and the load fails inside PyTorch's load of the state dict, the adapter taken
out again first, as peft does. A file with no key of the UNet loads nothing
and says so in a warning, as diffusers does. The UNet has
``WFPY_STUB_UNET_LAYERS`` (64) layers, ``down_blocks_1_attentions_0_proj_<i>``
by kohya's names: each of them that the file has weights for takes them (its
``lora_A`` holds the adapter, as peft's layers do), and the file's other
layers are left out with diffusers' warning of unexpected keys, the adapter
loaded in part, as the real library does with a LoRA of another model of
the family; a file none of whose layers the UNet has is refused by peft's
``NoMatchingPeftModuleError``. On a CUDA device an adapter
holds its tensors at the pipeline's dtype, which the stand-in allocator
counts. A call runs with the adapters that are set and on, and a picture's
green moves with their weights (``DiffusionPipeline._image``)."""

from __future__ import annotations

import importlib.util
import json
import logging
import os
import struct
import time
from typing import Any

import _wfpy_stub as stub
import torch

_logger = logging.getLogger("diffusers.loaders.peft")
_peft_utils_logger = logging.getLogger("diffusers.utils.peft_utils")
#: diffusers' words, as the drift check holds them.
_UNEXPECTED = "Loading adapter weights from state_dict led to unexpected keys found in the model:"

_ITEMSIZE = {"F64": 8, "F32": 4, "F16": 2, "BF16": 2, "I64": 8, "I32": 4, "I8": 1, "U8": 1}
_UNET_PREFIXES = ("lora_unet_", "unet.")
_TEXT_ENCODERS = (
    ("CLIPTextModel", ("lora_te1_", "lora_te_", "text_encoder.")),
    ("CLIPTextModelWithProjection", ("lora_te2_", "text_encoder_2.")),
)


def _header(path: str) -> dict[str, Any]:
    with open(path, "rb") as fp:
        (size,) = struct.unpack("<Q", fp.read(8))
        header: dict[str, Any] = json.loads(fp.read(size))
    header.pop("__metadata__", None)
    return header


class _Adapters:
    """The LoRA state of a UNet: the adapters loaded into it, the ones set
    for a call with their weights, and whether LoRAs are off."""

    def __init__(self) -> None:
        self.loaded: dict[str, Any] = {}
        self.active: dict[str, float] = {}
        self.disabled = False


def _no_keys(model_class_name: str, prefix: str) -> None:
    _logger.warning(
        f"No LoRA keys associated to {model_class_name} found with the {prefix=}. "
        "This is safe to ignore if LoRA state dict didn't originally have any "
        f"{model_class_name} related params. You can also try specifying `prefix=None` "
        "to resolve the warning. Otherwise, open an issue if you think it's unexpected: "
        "https://github.com/huggingface/diffusers/issues/new"
    )


def _require_peft() -> None:
    if importlib.util.find_spec("peft") is None:
        raise ValueError("PEFT backend is required for this method.")


def _layer(key: str) -> str:
    """The UNet layer a LoRA's key has weights for, by kohya's name."""
    for prefix in _UNET_PREFIXES:
        if key.startswith(prefix):
            key = key[len(prefix) :]
    for end in (".lora_down.weight", ".lora_up.weight", ".lora_A.weight", ".lora_B.weight"):
        if key.endswith(end):
            key = key[: -len(end)]
    if key.endswith(".alpha"):
        key = key[: -len(".alpha")]
    return key.replace(".", "_")


class StableDiffusionXLLoraLoaderMixin:
    unet: Any
    dtype: Any
    _device: str | None
    _lora_loadable_modules = ["unet", "text_encoder", "text_encoder_2"]

    def _adapters(self) -> _Adapters:
        state = getattr(self.unet, "_wfpy_adapters", None)
        if state is None:
            state = self.unet._wfpy_adapters = _Adapters()
        return state

    def load_lora_weights(
        self,
        pretrained_model_name_or_path_or_dict: Any,
        adapter_name: str | None = None,
        hotswap: bool = False,
        **kwargs: Any,
    ) -> None:
        _require_peft()
        folder = str(pretrained_model_name_or_path_or_dict)
        weight_name = kwargs.get("weight_name")
        stub.record(
            "pipe.load_lora",
            pipeline=type(self).__name__,
            folder=folder,
            adapter=adapter_name,
            **{
                k: kwargs[k]
                for k in ("weight_name", "use_safetensors", "local_files_only")
                if k in kwargs
            },
        )
        path = os.path.join(folder, str(weight_name)) if weight_name else folder
        if kwargs.get("use_safetensors") is not True:
            raise ValueError("the stand-in reads a LoRA only with use_safetensors=True")
        # A load as long as WFPY_STUB_LORA_LOAD_S says (0).
        time.sleep(stub.number("LORA_LOAD_S", 0))
        tensors = _header(path)
        if not all("lora" in key for key in tensors):
            raise ValueError(
                "Invalid LoRA checkpoint. Make sure all LoRA param names contain `'lora'` "
                "substring."
            )
        state = self._adapters()
        name = adapter_name or f"default_{len(state.loaded)}"
        unet = {k: v for k, v in tensors.items() if k.startswith(_UNET_PREFIXES)}
        if not unet:
            _no_keys("UNet2DConditionModel", "unet")
        for model_class_name, prefixes in _TEXT_ENCODERS:
            if not any(k.startswith(prefixes) for k in tensors):
                _no_keys(model_class_name, "text_encoder")
        if not unet:
            return
        # peft makes a LoRA layer of each layer of the file the UNet has; a
        # file none of whose layers it has is refused.
        layers = sorted({_layer(key) for key in unet})
        held = [layer for layer in layers if layer in self.unet.layers]
        if not held:
            from peft.utils.error import NoMatchingPeftModuleError

            not_found = {layer.replace("_", ".") for layer in layers}
            error: Exception = NoMatchingPeftModuleError(
                f"Target modules {not_found} not found in the base model. Please check the "
                "target modules and try again."
            )
            _logger.error(f"Loading {name} was unsuccessful with the following error: \n{error}")
            raise error
        features = int(stub.number("UNET_FEATURES", 640))
        itemsize = getattr(self.dtype, "itemsize", 4)
        numel = sum(_numel(v["shape"]) for v in unet.values())
        on_device = str(self._device or "").startswith("cuda")
        state.loaded[name] = {
            "keys": len(unet),
            "memory": torch.cuda._Memory(numel * itemsize / stub.MIB) if on_device else None,
        }
        for key, value in sorted(unet.items()):
            down = key.endswith((".lora_down.weight", ".lora_A.weight"))
            if down and _layer(key) in held and value["shape"][1] != features:
                # Injected, then the state dict refused: peft takes the
                # adapter out again and raises.
                del state.loaded[name]
                error = RuntimeError(
                    "Error(s) in loading state_dict for UNet2DConditionModel:\n\tsize mismatch "
                    f"for {key}: copying a param with shape torch.Size({value['shape']}) from "
                    "checkpoint, the shape in current model is torch.Size("
                    f"[{value['shape'][0]}, {features}])."
                )
                _logger.error(
                    f"Loading {name} was unsuccessful with the following error: \n{error}"
                )
                raise error
        # The layers of the file the UNet has take its weights; of the
        # others peft finds no place for the weights, and diffusers warns.
        for layer in held:
            self.unet.layers[layer].lora_A[name] = object()
        stub.record("pipe.lora_layers", adapter=name, held=len(held), layers=len(layers))
        lora_unexpected_keys = [
            f"{layer}.lora_{side}.weight"
            for layer in layers
            if layer not in self.unet.layers
            for side in ("A", "B")
        ]
        if lora_unexpected_keys:
            _peft_utils_logger.warning(f"{_UNEXPECTED} {', '.join(lora_unexpected_keys)}. ")
        state.active = {name: 1.0}
        state.disabled = False

    def get_list_adapters(self) -> dict[str, list[str]]:
        _require_peft()
        loaded = list(self._adapters().loaded)
        return {"unet": loaded} if loaded else {}

    def set_adapters(self, adapter_names: Any, adapter_weights: Any = None) -> None:
        _require_peft()
        names = [adapter_names] if isinstance(adapter_names, str) else list(adapter_names)
        if adapter_weights is None:
            weights = [1.0] * len(names)
        elif isinstance(adapter_weights, (int, float)):
            weights = [float(adapter_weights)] * len(names)
        else:
            weights = list(adapter_weights)
        if len(names) != len(weights):
            raise ValueError(
                f"Length of adapter names {len(names)} is not equal to the length of the weights "
                f"{len(weights)}"
            )
        state = self._adapters()
        all_adapters = set(state.loaded)
        missing_adapters = set(names) - all_adapters
        if len(missing_adapters) > 0:
            raise ValueError(
                f"Adapter name(s) {missing_adapters} not in the list of present adapters: "
                f"{all_adapters}."
            )
        stub.record("pipe.set_adapters", names=names, weights=weights)
        if stub.setting("LORAS_ON") == "fails":
            raise RuntimeError("the stand-in's LoRAs were not turned on")
        if stub.setting("LORAS_ON") == "memory":
            raise torch.OutOfMemoryError("CUDA out of memory.")
        # As peft's: it sets the adapters, and turns none on that is off.
        state.active = dict(zip(names, (float(w) for w in weights)))

    def enable_lora(self) -> None:
        _require_peft()
        stub.record("pipe.enable_lora")
        self._adapters().disabled = False

    def disable_lora(self) -> None:
        _require_peft()
        stub.record("pipe.disable_lora")
        self._adapters().disabled = True

    def delete_adapters(self, adapter_names: Any) -> None:
        _require_peft()
        names = [adapter_names] if isinstance(adapter_names, str) else list(adapter_names)
        stub.record("pipe.delete_adapters", names=names)
        state = self._adapters()
        for name in names:
            state.loaded.pop(name, None)
            if state.active.pop(name, None) is not None and not state.active and state.loaded:
                # peft activates the first of those that are left.
                state.active = {min(state.loaded): 1.0}
            for layer in self.unet.layers.values():
                layer.lora_A.pop(name, None)


def _numel(shape: list[int]) -> int:
    count = 1
    for side in shape:
        count *= int(side)
    return count


def _lora_weights(pipe: Any) -> dict[str, float]:
    """The adapters a call of ``pipe`` runs with, and their weights."""
    state = getattr(pipe.unet, "_wfpy_adapters", None)
    if state is None or state.disabled:
        return {}
    return {name: w for name, w in state.active.items() if name in state.loaded}
