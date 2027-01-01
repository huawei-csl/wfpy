"""A stand-in for diffusers 0.43: the pipelines the model host's diffusers
engine loads and calls, and a download into a Hugging Face cache laid out as
the hub lays it out (see ``_wfpy_stub``).

The hub is a folder, ``WFPY_STUB_REMOTE``: ``<org>--<name>/commit`` holds the
commit of the default branch, ``files/`` the repository's files, and a file
``gated`` makes the repository need the token ``WFPY_STUB_TOKEN``. As the
real hub does, a download writes the commit's file listing first, then each
file under a temporary name renamed once whole; a look into the cache
(``local_files_only``) finds a commit whose files are not all there
incomplete. ``WFPY_STUB_DOWNLOAD_S`` is the time each file takes, and
``WFPY_STUB_NETWORK=down`` fails a download as an unreachable hub does.

On a CUDA device a pipeline holds ``WFPY_STUB_WEIGHTS_MB`` once moved there,
and a call ``WFPY_STUB_CALL_MB`` and its decode ``WFPY_STUB_DECODE_MB`` for
each image of 64 by 64 pixels it makes, which the allocator of ``torch.cuda``
counts; on a Mac's MPS device, ``torch.mps``'s. ``WFPY_STUB_STEP_MB`` for
each such image is what a step takes while it runs, in
``WFPY_STUB_STEP_BLOCKS`` blocks (1 by default), given back to the
allocator before the step's callback, as a step's activations are; none by
default. The pipelines refuse what
the real ones refuse, the way they do: a
strength that leaves no step fails image to image inside PyTorch and
inpainting with a ValueError, a size that is not a multiple of 8 fails text
to image and inpainting in their check of the arguments, before any step,
and image to image makes the image smaller, and a decode after one an error
left with its VAE in float32 fails as SDXL's does. ``WFPY_STUB_DECODE_FAILS``
fails a decode, after the steps (``oom``, ``error`` or ``value``).

A pipeline has the scheduler its folder names, made from its configuration,
and the pipelines made with ``from_pipe`` share it, as the real ones do; a
call records the configuration of the scheduler it ran with. As SDXL's
pipelines, a call keeps its guidance, and ``do_classifier_free_guidance`` is
false at a guidance of 1 or below, or when the UNet takes the guidance as an
input (``WFPY_STUB_TIME_COND_PROJ_DIM``). An image a call makes spreads
around its colour, as a picture does, and is black and of one colour where
the numbers were not finite: Karras sigmas over flow sigmas, which a real
multistep scheduler turns into numbers that are not finite, or a prompt
that holds ``WFPY_STUB_NONFINITE``, which stands for a model overflowing in
float16 on some inputs.

SDXL's pipelines take a LoRA as the real ones do (``diffusers.loaders``): an
adapter goes into the UNet, which ``from_pipe`` shares, and a call records
the adapters it ran with, which move its picture's green by their weights.
The hub's downloads and the fetch of a file are the stand-in of
huggingface_hub's, which a download of a pipeline is built on here too.
"""

from __future__ import annotations

import builtins
import importlib.util
import json
import math
import os
import struct
import time
from typing import Any

import _wfpy_stub as stub
import torch
from huggingface_hub import _read, _repo, hf_hub_download, snapshot_download
from PIL import Image

from diffusers.loaders import StableDiffusionXLLoraLoaderMixin, _lora_weights
from diffusers.pipelines.stable_audio import StableAudioProjectionModel

# As diffusers 0.43.0's Wan modules: ftfy imported only where it is
# installed; ``WanPipeline`` checks it before its use, its image-to-video
# class does not (``pipeline_wan_i2v.py``'s ``basic_clean``), and fails at
# its first prompt without it (`driver.CLASS_PACKAGES`).
_FTFY_BROKEN: Exception | None = None
try:
    import ftfy
except Exception as _exc:  # noqa: BLE001 - present and broken: the lazy module's error
    import importlib.util as _util

    if _util.find_spec("ftfy") is not None:
        _FTFY_BROKEN = _exc


def _basic_clean(text: Any, guarded: bool) -> Any:
    if not isinstance(text, str):
        return text
    if not guarded:
        return ftfy.fix_text(text)
    import importlib.util

    return ftfy.fix_text(text) if importlib.util.find_spec("ftfy") else text

__version__ = "0.43.0+stub"

stub.noise("import")
# Each process that imports the library: a worker (the host imports none).
stub.record("diffusers.imported")

_WEIGHT_EXTS = (".safetensors", ".bin", ".pt", ".pth", ".ckpt", ".msgpack")


# ── The hub and its cache ────────────────────────────────────────────────


def _variant(name: str) -> str | None:
    stem = name.rsplit("/", 1)[-1][: -len(name.rsplit(".", 1)[-1]) - 1]
    parts = stem.split(".")
    return parts[1] if len(parts) > 1 else None


def _wanted(
    files: list[str], variant: str | None, use_safetensors: bool, refuse: bool = True
) -> list[str]:
    """The files of a pipeline a download fetches: every file but weights,
    and of each folder's weights, safetensors only when asked, of the variant
    where the folder has it. A folder with weights and no safetensors among
    them is refused, unless ``refuse`` is false (a look into the cache): its
    other weights are then the ones wanted."""
    folders: dict[str, list[str]] = {}
    for name in files:
        folders.setdefault(name.rsplit("/", 1)[0] if "/" in name else "", []).append(name)
    wanted: list[str] = []
    for names in folders.values():
        weights = [n for n in names if n.endswith(_WEIGHT_EXTS)]
        wanted += [n for n in names if n not in weights]
        if not weights:
            continue
        safe = [n for n in weights if n.endswith(".safetensors")]
        safe_only = use_safetensors and bool(safe or refuse)
        if safe_only and not safe:
            raise OSError(
                f"Could not find the necessary `safetensors` weights in {sorted(weights)} "
                f"(variant={variant})"
            )
        pool = safe if safe_only else weights
        chosen = [n for n in pool if _variant(n) == variant] if variant else []
        wanted += chosen or [n for n in pool if _variant(n) is None]
    return sorted(wanted)


def _download(
    model: str,
    revision: str | None,
    variant: str | None,
    safetensors: bool,
    token: Any,
    trust_remote_code: bool,
) -> str:
    if stub.setting("NETWORK") == "down":
        try:
            raise ConnectionError("[Errno 111] Connection refused")
        except ConnectionError as cause:
            raise OSError(
                f"Cannot load model {model}: the model is not fully cached locally and an error "
                "occurred while trying to fetch metadata from the Hub"
            ) from cause
    remote = os.path.join(stub.setting("REMOTE"), model.replace("/", "--"))
    if not os.path.isdir(remote):
        raise OSError(
            f"404 Client Error: Repository Not Found for url: https://huggingface.co/api/models/{model}"
        )
    # A gated repository's listing is anyone's (its ``model_info``); its
    # files are refused by the first fetch below, the hub's
    # ``GatedRepoError``, which diffusers 0.43 lets through as it is.
    root = os.path.join(remote, "files")
    files = sorted(
        os.path.relpath(os.path.join(folder, name), root).replace(os.sep, "/")
        for folder, _dirs, names in os.walk(root)
        for name in names
    )
    # As diffusers 0.43 (``DiffusionPipeline.download``): the model's
    # model_index.json fetched into the cache first, by the hub's
    # ``hf_hub_download`` as bound at diffusers' import (none of wfpy's
    # bars), before the snapshot's files are chosen; a dry run of the
    # snapshot after it leaves it there. The drift check holds the order.
    config_file = hf_hub_download(model, "model_index.json", revision=revision, token=token)
    stub.gate("index-fetched")
    with builtins.open(config_file, encoding="utf-8") as fp:
        pipeline = json.load(fp).get("_class_name")
    if isinstance(pipeline, list) and f"{pipeline[0]}.py" in files and not trust_remote_code:
        raise ValueError(
            f"The repository for {model} contains custom code in {pipeline[0]}.py which must be "
            "executed to correctly load the model. You can inspect the repository content at "
            f"https://hf.co/{model}/blob/main/{pipeline[0]}.py.\n"
            "Pass `trust_remote_code=True` to allow loading remote code modules."
        )
    wanted = _wanted(files, variant, safetensors)
    # As diffusers 0.43: the files chosen, then the hub's snapshot download
    # of them, by the name bound when diffusers was imported.
    return str(snapshot_download(model, revision=revision, token=token, allow_patterns=wanted))


def _cached(model: str, revision: str | None, variant: str | None) -> str:
    repo = _repo(model)
    commit = (
        revision
        if revision and len(revision) == 40
        else _read(os.path.join(repo, "refs", revision or "main"))
    )
    snapshot = os.path.join(repo, "snapshots", commit or "")
    if not commit or not os.path.isdir(snapshot):
        raise FileNotFoundError(
            "Cannot find an appropriate cached snapshot folder for the specified revision on the "
            "local disk and outgoing traffic has been disabled."
        )
    listing = _read(os.path.join(repo, "trees", f"{commit}.json"))
    if listing is not None:
        # The real look into the cache refuses nothing: weights that are not
        # safetensors, or code of the model's own, are found as they are.
        missing = [
            n
            for n in _wanted(json.loads(listing), variant, True, refuse=False)
            if not os.path.exists(os.path.join(snapshot, n))
        ]
        if missing:
            raise FileNotFoundError(
                f"The cached snapshot for '{model}' (revision '{revision}', commit {commit}) is "
                f"incomplete: {len(missing)} file(s) are missing ({', '.join(missing[:3])})."
            )
    return snapshot


# ── Components ───────────────────────────────────────────────────────────


class _VaeConfig:
    force_upcast = True


class _ProcessorConfig:
    def __init__(self, vae_scale_factor: int) -> None:
        self.vae_scale_factor = vae_scale_factor


class VaeImageProcessor:
    """Its config's scale factor is what a reference's sides are cut down to
    a multiple of (``get_default_height_width``)."""

    def __init__(self, vae_scale_factor: int = 8) -> None:
        self.config = _ProcessorConfig(vae_scale_factor)


class AutoencoderKL:
    """SDXL's VAE: in float16 it overflows, so a pipeline upcasts it to
    float32 for its decode and casts it back after (``config.force_upcast``)."""

    def __init__(self, dtype: Any = None) -> None:
        self.dtype = dtype or torch.float32
        self.config = _VaeConfig()
        self.use_tiling = False

    def enable_tiling(self) -> None:
        stub.record("vae.enable_tiling")
        self.use_tiling = True

    def disable_tiling(self) -> None:
        stub.record("vae.disable_tiling")
        self.use_tiling = False


class _UNetConfig:
    def __init__(self) -> None:
        # Set in a UNet distilled to take the guidance as an input (LCM's):
        # SDXL's pipelines then run no classifier-free guidance at any scale.
        dim = stub.setting("TIME_COND_PROJ_DIM")
        self.time_cond_proj_dim = int(dim) if dim else None


class _LoraLayer:
    """A layer peft has made a LoRA layer of: ``lora_A`` holds a matrix for
    each adapter whose file has weights for it."""

    def __init__(self) -> None:
        self.lora_A: dict[str, Any] = {}


class UNet2DConditionModel:
    def __init__(self) -> None:
        self.config = _UNetConfig()
        # Its layers a LoRA has weights for, by kohya's names: as many as
        # WFPY_STUB_UNET_LAYERS says (64), the stand-in LoRAs' first ones.
        count = int(stub.number("UNET_LAYERS", 64))
        self.layers = {
            f"down_blocks_1_attentions_0_proj_{index}": _LoraLayer() for index in range(count)
        }

    def named_modules(self) -> Any:
        yield "", self
        yield from self.layers.items()


# ── Schedulers ───────────────────────────────────────────────────────────


class _FrozenDict(dict):  # type: ignore[type-arg]
    """A scheduler's configuration: a dict whose keys are attributes too."""

    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError:
            raise AttributeError(name) from None


#: diffusers' KarrasDiffusionSchedulers: what each of these schedulers lists
#: as the schedulers it can be replaced by (``_compatibles``); LCM's lists
#: itself alone.
_KARRAS = [
    "DDIMScheduler",
    "DDPMScheduler",
    "PNDMScheduler",
    "LMSDiscreteScheduler",
    "EulerDiscreteScheduler",
    "HeunDiscreteScheduler",
    "EulerAncestralDiscreteScheduler",
    "DPMSolverMultistepScheduler",
    "DPMSolverSinglestepScheduler",
    "KDPM2DiscreteScheduler",
    "KDPM2AncestralDiscreteScheduler",
    "DEISMultistepScheduler",
    "UniPCMultistepScheduler",
    "DPMSolverSDEScheduler",
    "EDMEulerScheduler",
]


class ConfigMixin:
    """As diffusers': ``from_config`` makes an object of this class from
    another's configuration, the keyword arguments over it, and the keys
    this class does not take ignored."""

    _defaults: dict[str, Any] = {}

    def __init__(self, **values: Any) -> None:
        self.config = _FrozenDict(
            {
                "_class_name": type(self).__name__,
                **self._defaults,
                **{k: v for k, v in values.items() if k in self._defaults},
            }
        )

    @classmethod
    def from_config(
        cls, config: Any = None, return_unused_kwargs: bool = False, **kwargs: Any
    ) -> Any:
        merged = {**dict(config or {}), **kwargs}
        made = cls(**{k: v for k, v in merged.items() if k in cls._defaults})
        stub.record("scheduler.from_config", cls=cls.__name__, **dict(made.config))
        return made


class SchedulerMixin:
    """As diffusers': ``compatibles`` are the classes of ``_compatibles``
    that diffusers defines, and the scheduler's own."""

    _compatibles: list[str] = []

    @property
    def compatibles(self) -> list[Any]:
        names = set([type(self).__name__, *self._compatibles])
        return [globals()[name] for name in sorted(names) if name in globals()]


_COMMON = {
    "num_train_timesteps": 1000,
    "beta_start": 0.0001,
    "beta_end": 0.02,
    "beta_schedule": "linear",
    "prediction_type": "epsilon",
    "timestep_spacing": "linspace",
    "steps_offset": 0,
}


class EulerDiscreteScheduler(SchedulerMixin, ConfigMixin):
    _compatibles = _KARRAS
    _defaults = {**_COMMON, "use_karras_sigmas": False}


class EulerAncestralDiscreteScheduler(SchedulerMixin, ConfigMixin):
    _compatibles = _KARRAS
    _defaults = dict(_COMMON)


class HeunDiscreteScheduler(SchedulerMixin, ConfigMixin):
    _compatibles = _KARRAS
    _defaults = {**_COMMON, "use_karras_sigmas": False}


class DPMSolverMultistepScheduler(SchedulerMixin, ConfigMixin):
    _compatibles = _KARRAS
    _defaults = {
        **_COMMON,
        "solver_order": 2,
        "algorithm_type": "dpmsolver++",
        "use_karras_sigmas": False,
        "use_lu_lambdas": False,
        "use_exponential_sigmas": False,
        "use_beta_sigmas": False,
        "use_flow_sigmas": False,
        "flow_shift": 1.0,
        "use_dynamic_shifting": False,
    }


class UniPCMultistepScheduler(SchedulerMixin, ConfigMixin):
    _compatibles = _KARRAS
    _defaults = {
        **_COMMON,
        "solver_order": 2,
        "use_karras_sigmas": False,
        "use_exponential_sigmas": False,
        "use_beta_sigmas": False,
        "use_flow_sigmas": False,
        "flow_shift": 1.0,
        "use_dynamic_shifting": False,
    }


class DDIMScheduler(SchedulerMixin, ConfigMixin):
    _compatibles = _KARRAS
    _defaults = {**_COMMON, "clip_sample": True, "set_alpha_to_one": True}


class FlowMatchEulerDiscreteScheduler(SchedulerMixin, ConfigMixin):
    """FLUX's and Stable Diffusion 3's: it lists no other scheduler."""

    _compatibles: list[str] = []
    _defaults = {"num_train_timesteps": 1000, "shift": 1.0, "use_dynamic_shifting": False}


class EDMEulerScheduler(SchedulerMixin, ConfigMixin):
    """Playground v2.5's, an SDXL pipeline: it lists no other scheduler,
    and is not of flow matching."""

    _compatibles: list[str] = []
    _defaults = {"sigma_data": 0.5, "num_train_timesteps": 1000, "prediction_type": "epsilon"}


class LCMScheduler(SchedulerMixin, ConfigMixin):
    _compatibles: list[str] = []
    _defaults = {**_COMMON, "beta_start": 0.00085, "beta_end": 0.012}


# ── Pipelines ────────────────────────────────────────────────────────────


class _Output:
    def __init__(self, images: list[Any]) -> None:
        self.images = images


class DiffusionPipeline:
    def __init__(self, path: str = "", dtype: Any = None) -> None:
        self.path = path
        self.dtype = dtype or torch.float32
        self.vae = AutoencoderKL(self.dtype)
        self.unet = UNet2DConditionModel()
        #: The scheduler the model's folder names (``from_pretrained``).
        self.scheduler: Any = None
        # SDXL's: 2 ** (len(vae.config.block_out_channels) - 1).
        self.vae_scale_factor = 8
        self.image_processor = VaeImageProcessor(vae_scale_factor=self.vae_scale_factor)
        self._num_timesteps: int | None = None
        self._device: str | None = None
        #: The weights on the device (``WFPY_STUB_WEIGHTS_MB``), once moved
        #: there; they and the pipeline refer to each other, as a real
        #: pipeline and its hooks do, so only a collection frees them.
        self._weights: Any = None

    @classmethod
    def download(cls, pretrained_model_name: str, **kwargs: Any) -> str:
        kept = (
            "revision",
            "variant",
            "use_safetensors",
            "trust_remote_code",
            "token",
            "local_files_only",
            "custom_pipeline",
        )
        hub = {
            name: os.environ.get(f"HF_HUB_DISABLE_{name.upper()}")
            for name in ("implicit_token", "telemetry")
        }
        stub.record(
            "download",
            model=pretrained_model_name,
            disabled=hub,
            **{k: kwargs[k] for k in kept if k in kwargs},
        )
        # A look at the cache is the host's; a download, its download process's.
        stub.noise("look" if kwargs.get("local_files_only") else "fetch")
        revision, variant = kwargs.get("revision"), kwargs.get("variant")
        safetensors = kwargs.get("use_safetensors") is not False
        if kwargs.get("local_files_only"):
            return _cached(pretrained_model_name, revision, variant)
        return _download(
            pretrained_model_name,
            revision,
            variant,
            safetensors,
            kwargs.get("token"),
            bool(kwargs.get("trust_remote_code")),
        )

    @classmethod
    def from_pretrained(
        cls, pretrained_model_name_or_path: str, **kwargs: Any
    ) -> DiffusionPipeline:
        return AutoPipelineForText2Image.from_pretrained(pretrained_model_name_or_path, **kwargs)

    @classmethod
    def from_pipe(cls, pipeline: Any, **kwargs: Any) -> Any:
        """As diffusers': a pipeline of ``cls`` whose modules are
        ``pipeline``'s, the configuration values ``cls`` takes carried over,
        an optional module ``pipeline`` has not None."""
        stub.record("from_pipe", auto=cls.__name__, source=type(pipeline).__name__)
        made = cls.__new__(cls)
        made.__dict__.update(pipeline.__dict__)
        taken = dict(getattr(cls(), "config", None) or {})
        carried = dict(getattr(pipeline, "config", None) or {})
        made.config = _FrozenDict({k: carried.get(k, v) for k, v in taken.items()})
        for optional in ("image_encoder", "transformer_2"):
            if not hasattr(made, optional):
                setattr(made, optional, None)
        # Its last step, as 0.43.0's: ``dtype = ... or torch.float32`` and
        # ``new_pipeline.to(dtype=dtype)``, which casts the modules the two
        # pipelines share in place.
        made.to(dtype=kwargs.get("dtype") or torch.float32)
        return made

    @property
    def components(self) -> dict[str, Any]:
        """As diffusers': the modules its folder's model_index.json names,
        each the pipeline's own (None for one it has not)."""
        names = getattr(self, "_module_names", None) or ("vae", "transformer", "scheduler")
        return {name: getattr(self, name, None) for name in names}

    @classmethod
    def _from_folder(cls, path: str, dtype: Any) -> Any:
        """The pipeline ``_load`` makes of a model's folder."""
        return cls(path, dtype)

    def _modules(self) -> list[Any]:
        return [m for m in (getattr(self, n, None) for n in ("vae", "transformer")) if m]

    @property
    def _module_dtypes(self) -> dict[str, str]:
        """Each module's dtype, as the call records it."""
        return {
            name: repr(getattr(getattr(self, name), "dtype", None))
            for name in ("vae", "transformer")
            if getattr(self, name, None) is not None
        }

    def to(self, *args: Any, **kwargs: Any) -> DiffusionPipeline:
        device = args[0] if args else kwargs.get("device")
        if device is None and "dtype" in kwargs:
            # A cast: diffusers' ``to(dtype=...)`` runs ``module.to(...)`` on
            # every module, the modules another pipeline shares included.
            stub.record("pipe.to", pipeline=type(self).__name__, dtype=repr(kwargs["dtype"]))
            for module in self._modules():
                module.dtype = kwargs["dtype"]
            self.dtype = kwargs["dtype"]
            return self
        stub.record("pipe.to", pipeline=type(self).__name__, device=str(device))
        self._device = str(device)
        for module in self._modules():
            module._device = self._device
        if self._device.startswith("cuda"):
            self._weights = torch.cuda._Memory(stub.number("WEIGHTS_MB", 0))
            self._weights.owner = self
        elif self._device == "mps":
            self._weights = torch.mps._Memory(stub.number("WEIGHTS_MB", 0))
            self._weights.owner = self
        if stub.setting("OOM") == "load":
            # Part of the weights moved, as a real load out of memory leaves them.
            raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 GiB")
        return self

    def enable_model_cpu_offload(self, gpu_id: int | None = None, device: Any = None) -> None:
        stub.record("pipe.offload", kind="model", device=str(device))
        self._device = str(device)
        for module in self._modules():
            module._device = self._device

    def enable_sequential_cpu_offload(self, gpu_id: int | None = None, device: Any = None) -> None:
        stub.record("pipe.offload", kind="sequential", device=str(device))
        self._device = str(device)
        for module in self._modules():
            module._device = self._device

    def enable_group_offload(
        self,
        onload_device: Any,
        offload_device: Any = "cpu",
        offload_type: str = "block_level",
        num_blocks_per_group: int | None = None,
        non_blocking: bool = False,
        use_stream: bool = False,
        record_stream: bool = False,
        low_cpu_mem_usage: bool = False,
        offload_to_disk_path: str | None = None,
        exclude_modules: Any = None,
    ) -> None:
        stub.record("pipe.offload", kind="group", device=str(onload_device), type=offload_type)
        self._device = str(onload_device)
        for module in self._modules():
            module._device = self._device

    def set_progress_bar_config(self, **kwargs: Any) -> None:
        stub.record("pipe.progress_bar", pipeline=type(self).__name__, **kwargs)

    def _run(self, call: dict[str, Any]) -> _Output:
        generator = call.get("generator")
        generators = generator if isinstance(generator, list) else [generator]
        count = int(call.get("num_images_per_prompt") or 1)
        image, mask = call.get("image"), call.get("mask_image")
        scheduler = self.scheduler
        self._prompt = call.get("prompt")
        stub.record(
            "pipe.call",
            pipeline=type(self).__name__,
            scheduler=dict(scheduler.config) if scheduler is not None else None,
            prompt=call.get("prompt"),
            negative_prompt=call.get("negative_prompt"),
            height=call.get("height"),
            width=call.get("width"),
            steps=call.get("num_inference_steps"),
            guidance=call.get("guidance_scale"),
            guidance_rescale=call.get("guidance_rescale"),
            dropped=sorted(call.get("kwargs") or {}),
            strength=call.get("strength"),
            images=count,
            seeds=[g.seed for g in generators if g is not None],
            generator_devices=[g.device for g in generators if g is not None],
            image=[*image.size, image.mode] if image is not None else None,
            image_colour=list(image.colour) if image is not None else None,
            mask=[*mask.size, mask.mode] if mask is not None else None,
            output_type=call.get("output_type"),
            callback=call.get("callback_on_step_end") is not None,
            loras=_lora_weights(self) if hasattr(self, "load_lora_weights") else {},
        )
        stub.noise("call")
        if len(generators) != count:
            raise ValueError(
                f"You have passed a list of generators of length {len(generators)}, but "
                f"requested an effective batch size of {count}."
            )
        width = call.get("width") or (image.size[0] if image is not None else 64)
        height = call.get("height") or (image.size[1] if image is not None else 64)
        if "height" in call:
            # check_inputs of text to image and inpainting: SDXL's 8, written
            # as a number in its source.
            if height % 8 or width % 8:
                raise ValueError(
                    f"`height` and `width` have to be divisible by 8 but are {height} and {width}."
                )
        else:
            # Image to image: the reference cut down to the processor's factor.
            factor = self.image_processor.config.vae_scale_factor
            width, height = width - width % factor, height - height % factor
        strength = call.get("strength")
        if strength is not None and not 0 <= strength <= 1:
            raise ValueError(f"The value of strength should in [0.0, 1.0] but is {strength}")
        if "guidance_scale" in call:
            # Set once the arguments are checked, as SDXL's pipelines do; read
            # by do_classifier_free_guidance after the call.
            self._guidance_scale = call["guidance_scale"]
        # What the call allocates on the device while it runs:
        # WFPY_STUB_CALL_MB for each image of 64 by 64 pixels.
        tiles = count * width * height / (64 * 64)
        working = self._held(stub.number("CALL_MB", 0) * tiles)
        if stub.setting("OOM") == "generate":
            raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 20.00 MiB")
        steps = int(call.get("num_inference_steps") or 50)
        total = min(int(steps * strength), steps) if strength is not None else steps
        if total < 1:
            if mask is not None:
                raise ValueError(
                    "After adjusting the num_inference_steps by strength parameter: "
                    f"{strength}, the number of pipelinesteps is {total} which is < 1 and not "
                    "appropriate for this pipeline."
                )
            raise RuntimeError(
                "cannot reshape tensor of 0 elements into shape [0, -1, 1, 512] because the "
                "unspecified dimension size -1 can be any value and is ambiguous"
            )
        self._num_timesteps = total
        callback = call.get("callback_on_step_end")
        stub.gate("step")
        # Beside a build on another thread, a step reads its state.
        grey = stub.reads_build_state(type(self).__name__)
        for index in range(total):
            time.sleep(stub.number("STEP_S", 0))
            self._step(tiles)
            stub.record("pipe.step", step=index + 1)
            grey = stub.reads_build_state(type(self).__name__) or grey
            if callback is not None:
                callback(self, index, 1000 - index, {"latents": None})
        self._decode(width, height, tiles)
        del working
        images = [self._image(width, height, g, grey) for g in generators]
        # A pipeline that gives fewer than it was asked for.
        return _Output(images[: int(stub.number("IMAGES_AT_MOST", len(images)))])

    def _image(self, width: int, height: int, generator: Any, grey: bool = False) -> Any:
        """An image of the seed's colour whose values spread, as a picture's
        do; black and of one colour where the numbers were not finite: a
        multistep scheduler given Karras sigmas over flow sigmas (as a real
        one computes them), or a prompt that holds ``WFPY_STUB_NONFINITE`` (a
        model overflowing in float16 on some inputs), or the seed
        ``WFPY_STUB_NONFINITE_SEED`` (on some noise)."""
        config = self.scheduler.config if self.scheduler is not None else {}
        broken = bool(config.get("use_flow_sigmas") and config.get("use_karras_sigmas"))
        overflow = stub.setting("NONFINITE")
        broken = broken or stub.setting("NONFINITE_SEED") == str(generator.seed)
        if broken or (overflow and overflow in str(self._prompt)):
            return Image.new("RGB", (width, height), (0, 0, 0))
        if grey:
            # A call that read a build's state: grey, as LCM's scalings
            # overflowed in float16 make it, and not of one colour.
            image = Image.new("RGB", (width, height), (128, 128, 128))
            image.spread = 40
            return image
        # The adapters on move the green, by their weights: at a weight of 0
        # a picture is the one without them.
        moved = round(16 * sum(_lora_weights(self).values())) if hasattr(self, "unet") else 0
        green = max(0, min(255, 128 + moved))
        image = Image.new("RGB", (width, height), ((generator.seed or 0) % 256, green, 64))
        image.spread = 40
        return image

    def _step(self, tiles: float) -> None:
        """A step's activations: ``WFPY_STUB_STEP_MB`` for each tile, in
        ``WFPY_STUB_STEP_BLOCKS`` blocks, taken and given back within the
        step."""
        blocks = max(1, int(stub.number("STEP_BLOCKS", 1)))
        mb = stub.number("STEP_MB", 0) * tiles
        if mb:
            taken = [self._held(mb / blocks) for _ in range(blocks)]
            del taken

    def _held(self, mb: float) -> Any:
        """``mb`` MiB the call takes on its device while it runs: on CUDA, or
        on a Mac's MPS device, whose allocator keeps it in its cache once
        the call is done, as the real one does."""
        device = str(self._device or "")
        if not mb:
            return None
        if device.startswith("cuda"):
            return torch.cuda._Memory(mb)
        if device == "mps":
            return torch.mps._Memory(mb)
        return None

    def _decode(self, width: int, height: int, tiles: float) -> None:
        """SDXL's decode: the VAE upcast to float32 for it when it is in
        float16, and cast back after; one left in float32 by an error fails
        the next decode, whose latents are float16. ``WFPY_STUB_DECODE_FAILS``
        (``oom`` or ``error``) fails the decode of an image of more pixels
        than ``WFPY_STUB_DECODE_FAILS_ABOVE``."""
        vae = self.vae
        upcast = vae.dtype is torch.float16 and vae.config.force_upcast
        if upcast:
            vae.dtype = torch.float32
        elif vae.dtype is not self.dtype:
            raise RuntimeError("Input type (c10::Half) and bias type (float) should be the same")
        decoding = self._held(stub.number("DECODE_MB", 0) * tiles)
        fails = stub.setting("DECODE_FAILS")
        if fails and width * height > stub.number("DECODE_FAILS_ABOVE", 0):
            stub.record(
                "pipe.decode_failed",
                kind=fails,
                allocated_mb=torch.cuda.memory_allocated() // stub.MIB,
                reserved_mb=torch.cuda.memory_reserved() // stub.MIB,
            )
            if fails == "oom":
                raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 12.25 GiB")
            if fails == "value":
                raise ValueError("the stand-in's decode refused its latents")
            raise RuntimeError("the stand-in's decode failed")
        del decoding
        if upcast:
            vae.dtype = torch.float16
        stub.record("pipe.decoded", pipeline=type(self).__name__)


class StableDiffusionXLPipeline(StableDiffusionXLLoraLoaderMixin, DiffusionPipeline):
    @property
    def num_timesteps(self) -> int | None:
        return self._num_timesteps

    @property
    def guidance_scale(self) -> float:
        return self._guidance_scale

    @property
    def do_classifier_free_guidance(self) -> bool:
        return self._guidance_scale > 1 and self.unet.config.time_cond_proj_dim is None

    def __call__(
        self,
        prompt: Any = None,
        height: int | None = None,
        width: int | None = None,
        num_inference_steps: int = 50,
        guidance_scale: float = 5.0,
        negative_prompt: Any = None,
        num_images_per_prompt: int = 1,
        generator: Any = None,
        output_type: str = "pil",
        guidance_rescale: float = 0.0,
        callback_on_step_end: Any = None,
        callback_on_step_end_tensor_inputs: Any = None,
        **kwargs: Any,
    ) -> _Output:
        # As SDXL's: a keyword its call does not name is taken, and dropped.
        return self._run(locals())


class StableDiffusionXLImg2ImgPipeline(StableDiffusionXLLoraLoaderMixin, DiffusionPipeline):
    @property
    def num_timesteps(self) -> int | None:
        return self._num_timesteps

    @property
    def guidance_scale(self) -> float:
        return self._guidance_scale

    @property
    def do_classifier_free_guidance(self) -> bool:
        return self._guidance_scale > 1 and self.unet.config.time_cond_proj_dim is None

    def __call__(
        self,
        prompt: Any = None,
        image: Any = None,
        strength: float = 0.3,
        num_inference_steps: int = 50,
        guidance_scale: float = 5.0,
        negative_prompt: Any = None,
        num_images_per_prompt: int = 1,
        generator: Any = None,
        output_type: str = "pil",
        guidance_rescale: float = 0.0,
        callback_on_step_end: Any = None,
        callback_on_step_end_tensor_inputs: Any = None,
        **kwargs: Any,
    ) -> _Output:
        # As SDXL's: a keyword its call does not name is taken, and dropped.
        return self._run(locals())


class StableDiffusionXLInpaintPipeline(StableDiffusionXLLoraLoaderMixin, DiffusionPipeline):
    @property
    def num_timesteps(self) -> int | None:
        return self._num_timesteps

    @property
    def guidance_scale(self) -> float:
        return self._guidance_scale

    @property
    def do_classifier_free_guidance(self) -> bool:
        return self._guidance_scale > 1 and self.unet.config.time_cond_proj_dim is None

    def __call__(
        self,
        prompt: Any = None,
        image: Any = None,
        mask_image: Any = None,
        height: int | None = None,
        width: int | None = None,
        strength: float = 0.9999,
        num_inference_steps: int = 50,
        guidance_scale: float = 7.5,
        negative_prompt: Any = None,
        num_images_per_prompt: int = 1,
        generator: Any = None,
        output_type: str = "pil",
        guidance_rescale: float = 0.0,
        callback_on_step_end: Any = None,
        callback_on_step_end_tensor_inputs: Any = None,
        **kwargs: Any,
    ) -> _Output:
        # As SDXL's: a keyword its call does not name is taken, and dropped.
        return self._run(locals())


class StableDiffusionDiffEditPipeline(DiffusionPipeline):
    """DiffEdit's call, as diffusers 0.43.0's: its mask and its latents have
    a default of None in the signature, and the call raises where one is
    None."""

    def __call__(
        self,
        prompt: Any = None,
        mask_image: Any = None,
        image_latents: Any = None,
        inpaint_strength: float = 0.8,
        num_inference_steps: int = 50,
        guidance_scale: float = 7.5,
        negative_prompt: Any = None,
        num_images_per_prompt: int = 1,
        generator: Any = None,
        output_type: str = "pil",
        return_dict: bool = True,
        callback: Any = None,
        callback_steps: int = 1,
    ) -> _Output:
        call = dict(locals())
        if mask_image is None:
            raise ValueError(
                "`mask_image` input cannot be undefined. Use `generate_mask()` to compute "
                "`mask_image` from text prompts."
            )
        if image_latents is None:
            raise ValueError(
                "`image_latents` input cannot be undefined. Use `invert()` to compute "
                "`image_latents` from input images."
            )
        return self._run(call)


class MarigoldDepthPipeline(DiffusionPipeline):
    """Marigold's depth call, as diffusers 0.43.0's: a picture, no prompt."""

    def __call__(
        self,
        image: Any,
        num_inference_steps: int | None = None,
        ensemble_size: int = 1,
        processing_resolution: int | None = None,
        latents: Any = None,
        generator: Any = None,
        output_type: str = "np",
        return_dict: bool = True,
    ) -> _Output:
        return self._run(dict(locals()))


class CycleDiffusionPipeline(DiffusionPipeline):
    """Cycle diffusion's call, as diffusers 0.43.0's: it changes a picture
    (no auto pipeline makes one from text of it), and its ``source_prompt``
    has no default."""

    def __call__(
        self,
        prompt: str | list[str],
        source_prompt: str | list[str],
        image: Any = None,
        strength: float = 0.8,
        num_inference_steps: int | None = 50,
        guidance_scale: float | None = 7.5,
        source_guidance_scale: float | None = 1,
        num_images_per_prompt: int | None = 1,
        eta: float | None = 0.1,
        generator: Any = None,
        prompt_embeds: Any = None,
        output_type: str | None = "pil",
        return_dict: bool = True,
        callback: Any = None,
        callback_steps: int = 1,
    ) -> _Output:
        return self._run(dict(locals()))


class StubPipelineWithoutFactor(StableDiffusionXLPipeline):
    """A pipeline that checks its sides against 8 and says no factor of its
    own: wfpy cannot refuse a size before the call, and the pipeline does."""

    def __init__(self, path: str = "", dtype: Any = None) -> None:
        super().__init__(path, dtype)
        del self.vae_scale_factor, self.image_processor


class StubPipelineWithoutNegative(StableDiffusionXLPipeline):
    """A text-to-image pipeline whose call takes no negative prompt (as
    FLUX's took none before its ``true_cfg_scale``), and no keyword it does
    not name: an option the call does not take is refused at the call."""

    def __call__(
        self,
        prompt: Any = None,
        height: int | None = None,
        width: int | None = None,
        num_inference_steps: int = 50,
        guidance_scale: float = 5.0,
        num_images_per_prompt: int = 1,
        generator: Any = None,
        output_type: str = "pil",
        callback_on_step_end: Any = None,
        callback_on_step_end_tensor_inputs: Any = None,
    ) -> _Output:
        return self._run(locals())


class StubPipelineWithoutCallback(DiffusionPipeline):
    """A pipeline whose call cannot be stopped between its steps."""

    def __call__(
        self,
        prompt: Any = None,
        num_inference_steps: int = 50,
        num_images_per_prompt: int = 1,
        generator: Any = None,
        output_type: str = "pil",
    ) -> _Output:
        return self._run(locals())


class AutoPipelineForText2Image:
    @classmethod
    def from_pretrained(cls, pretrained_model_or_path: str, **kwargs: Any) -> DiffusionPipeline:
        stub.record("from_pretrained", path=str(pretrained_model_or_path), **kwargs)
        stub.noise("from_pretrained")
        with builtins.open(os.path.join(str(pretrained_model_or_path), "model_index.json")) as fp:
            index = json.load(fp)
        from diffusers.pipelines.auto_pipeline import (
            AUTO_TEXT2IMAGE_PIPELINES_MAPPING,
            _get_task_class,
        )

        # As diffusers': the class of the model's family, by its own look-up.
        pipeline = _get_task_class(AUTO_TEXT2IMAGE_PIPELINES_MAPPING, index.get("_class_name"))
        # Its modules built as diffusers builds them (``stub.building``).
        with stub.building(str(pretrained_model_or_path)):
            time.sleep(stub.number("LOAD_S", 0))
            made = pipeline(str(pretrained_model_or_path), kwargs.get("torch_dtype"))
        scheduler = index.get("scheduler") or [None, None]
        if scheduler[1] in globals():
            path = os.path.join(str(pretrained_model_or_path), "scheduler", "scheduler_config.json")
            with builtins.open(path, encoding="utf-8") as fp:
                made.scheduler = globals()[scheduler[1]].from_config(json.load(fp))
        return made


def _from_pipe(auto: str, pipeline: Any) -> DiffusionPipeline:
    stub.record("from_pipe", auto=auto, source=type(pipeline).__name__)
    from diffusers.pipelines import auto_pipeline

    mapping = (
        auto_pipeline.AUTO_IMAGE2IMAGE_PIPELINES_MAPPING
        if auto == "AutoPipelineForImage2Image"
        else auto_pipeline.AUTO_INPAINT_PIPELINES_MAPPING
    )
    made = auto_pipeline._get_task_class(mapping, type(pipeline).__name__)
    # As the real from_pipe: the components, and so the weights, are shared.
    other = made(pipeline.path, pipeline.dtype)
    other.vae, other._device, other._weights = pipeline.vae, pipeline._device, pipeline._weights
    other.unet, other.scheduler = pipeline.unet, pipeline.scheduler
    return other


class AutoPipelineForImage2Image:
    @classmethod
    def from_pipe(cls, pipeline: Any, **kwargs: Any) -> DiffusionPipeline:
        return _from_pipe(cls.__name__, pipeline)


class AutoPipelineForInpainting:
    @classmethod
    def from_pipe(cls, pipeline: Any, **kwargs: Any) -> DiffusionPipeline:
        return _from_pipe(cls.__name__, pipeline)


# ── Video ────────────────────────────────────────────────────────────────
#
# The video pipelines of diffusers 0.43 the engine loads by the class a
# model's model_index.json names, with the arguments their calls take: a
# frame count (``num_frames``, Sana Video's ``frames``), LTX's
# ``frame_rate``, CogVideoX's image to video's required ``image``. As the
# real ones, a call makes one video of PIL frames (``frames[0]``), whatever
# ``num_videos_per_prompt`` says on CogVideoX; a count the VAE does not
# make is changed without an error (CogVideoX floors the latent frames,
# Wan rounds down with a warning); the sides are checked against the number each pipeline's check
# of its inputs writes (8 for CogVideoX, whose true factor is 16; 16 for
# Wan; 32 for LTX and Sana). The decode holds ``WFPY_STUB_DECODE_MB`` for
# each 64 by 64 pixels of each latent frame, at most 16 such tiles at once
# when the VAE tiles; ``WFPY_STUB_UNTILED_DECODE=oom`` fails a decode that
# does not tile, as CogVideoX-2b's at its defaults on a GPU of 32 GB. A
# VAE decodes ``latent`` frames into as many frames as the real one: CogVideoX's
# two latent frames at a time (1 gives 1, 2m give 8m, 2m + 1 give 8m + 1),
# the others ``(latent - 1) * temporal + 1``. ``WFPY_STUB_VIDEO_FAILS`` fails a
# call of more than ``WFPY_STUB_VIDEO_FAILS_ABOVE`` frames: in its check, before
# a step (``before``, a ValueError), after its first step (``step``, a
# RuntimeError; ``step-value``, a ValueError) or in its decode (``decode``,
# ``decode-value``). ``WFPY_STUB_DECODE_S`` is a decode's time. A frame's
# colour moves with its index, as a picture that moves; with
# ``WFPY_STUB_STILL_VIDEO`` every frame is the same.


class _VideoVaeConfig:
    force_upcast = False


class _AutoencoderMixin:
    """diffusers' ``AutoencoderMixin``: every VAE has ``enable_tiling``,
    which raises on one that holds no ``use_tiling``."""

    def enable_tiling(self) -> None:
        if not hasattr(self, "use_tiling"):
            raise NotImplementedError(
                f"Tiling doesn't seem to be implemented for {self.__class__.__name__}."
            )
        stub.record("vae.enable_tiling", vae=type(self).__name__)
        self.use_tiling = True

    def disable_tiling(self) -> None:
        stub.record("vae.disable_tiling", vae=type(self).__name__)
        self.use_tiling = False

    def _frames_of(self, latent: int, temporal: int) -> int:
        """The frames its decode makes of ``latent`` latent frames."""
        return (latent - 1) * temporal + 1


class _VideoVae(_AutoencoderMixin):
    """A video VAE: tiling on and off, as AutoencoderMixin's (``use_tiling``)."""

    def __init__(self, dtype: Any = None) -> None:
        self.dtype = dtype or torch.float32
        self.config = _VideoVaeConfig()
        self.use_tiling = False


class AutoencoderKLCogVideoX(_VideoVae):
    #: Its decode's latent frames at a time: 2, the first 3 together when
    #: their count is odd (``_decode``).
    num_latent_frames_batch_size = 2

    def _frames_of(self, latent: int, temporal: int) -> int:
        """Each pair of latent frames decodes to 8 frames, the first three
        together to 9, one alone to 1 (measured on diffusers 0.43.0's VAE,
        tiled and not)."""
        if latent <= 1:
            return 1
        return 2 * temporal * (latent // 2) + latent % 2

    def enable_tiling(
        self,
        tile_sample_min_height: int | None = None,
        tile_sample_min_width: int | None = None,
        tile_overlap_factor_height: float | None = None,
        tile_overlap_factor_width: float | None = None,
    ) -> None:
        stub.record("vae.enable_tiling", vae=type(self).__name__)
        self.use_tiling = True


class AutoencoderKLWan(_VideoVae):
    def enable_tiling(
        self,
        tile_sample_min_height: int | None = None,
        tile_sample_min_width: int | None = None,
        tile_sample_stride_height: float | None = None,
        tile_sample_stride_width: float | None = None,
    ) -> None:
        stub.record("vae.enable_tiling", vae=type(self).__name__)
        self.use_tiling = True


class AutoencoderKLLTXVideo(_VideoVae):
    def enable_tiling(
        self,
        tile_sample_min_height: int | None = None,
        tile_sample_min_width: int | None = None,
        tile_sample_min_num_frames: int | None = None,
        tile_sample_stride_height: float | None = None,
        tile_sample_stride_width: float | None = None,
        tile_sample_stride_num_frames: int | None = None,
    ) -> None:
        stub.record("vae.enable_tiling", vae=type(self).__name__)
        self.use_tiling = True


class VideoProcessor(VaeImageProcessor):
    """Its config's scale factor is the VAE's spatial one: a reference is
    resized to the call's sides (``preprocess``)."""

    @staticmethod
    def classify_height_width_bin(height: int, width: int, ratios: dict) -> tuple[int, int]:
        """The size of ``ratios`` whose aspect is nearest, as diffusers'."""
        ar = float(height / width)
        closest_ratio = min(ratios.keys(), key=lambda ratio: abs(float(ratio) - ar))
        default_hw = ratios[closest_ratio]
        return int(default_hw[0]), int(default_hw[1])


class _TransformerConfig(_FrozenDict):
    pass


class _Transformer3D:
    """A video transformer: its configuration read from the model's
    ``transformer/config.json`` over the class's defaults."""

    _defaults: dict[str, Any] = {}

    def __init__(self, folder: str) -> None:
        values = dict(self._defaults)
        path = os.path.join(folder, "transformer", "config.json")
        if os.path.exists(path):
            with builtins.open(path, encoding="utf-8") as fp:
                values.update(json.load(fp))
        self.config = _TransformerConfig(values)
        self.dtype: Any = None


class AutoencoderKLTemporalDecoder(_VideoVae):
    pass


class UNetSpatioTemporalConditionModel(_Transformer3D):
    pass


class CogVideoXTransformer3DModel(_Transformer3D):
    _defaults = {
        "patch_size": 2,
        "patch_size_t": None,
        "sample_frames": 49,
        "sample_height": 60,
        "sample_width": 90,
    }


class WanTransformer3DModel(_Transformer3D):
    _defaults = {"patch_size": [1, 2, 2]}


class LTXVideoTransformer3DModel(_Transformer3D):
    _defaults = {"patch_size": 1, "patch_size_t": 1}


class SanaVideoTransformer3DModel(_Transformer3D):
    _defaults = {"patch_size": [1, 2, 2], "sample_size": 30}


class HunyuanVideo15Transformer3DModel(_Transformer3D):
    _defaults = {"patch_size": 1, "patch_size_t": 1}


class CogVideoXDDIMScheduler(SchedulerMixin, ConfigMixin):
    _compatibles = _KARRAS
    _defaults = {**_COMMON, "snr_shift_scale": 3.0, "rescale_betas_zero_snr": True}


class _VideoOutput:
    def __init__(self, frames: list[list[Any]]) -> None:
        self.frames = frames


class _VideoPipeline(DiffusionPipeline):
    """What the video stand-ins share. ``_vae`` and ``_transformer`` are the
    classes of their components; ``_spatial`` and ``_temporal`` their VAE's
    factors; ``_checked`` the number their check of the inputs writes."""

    _vae: Any = AutoencoderKLCogVideoX
    _transformer: Any = CogVideoXTransformer3DModel
    _spatial = 8
    _temporal = 4
    _checked = 8

    def __init__(self, path: str = "", dtype: Any = None) -> None:
        super().__init__(path, dtype)
        del self.unet, self.vae_scale_factor, self.image_processor
        self.vae = self._vae(self.dtype)
        # Its VAE's configuration, from the folder's vae/config.json.
        values: dict[str, Any] = {"force_upcast": False}
        vae_config = os.path.join(path, "vae", "config.json")
        if os.path.exists(vae_config):
            with builtins.open(vae_config, encoding="utf-8") as fp:
                values.update(json.load(fp))
        self.vae.config = _FrozenDict(values)
        self.transformer = self._transformer(path)
        self.transformer.dtype = self.dtype
        self.vae_scale_factor_spatial = self._spatial
        self.vae_scale_factor_temporal = self._temporal
        self.video_processor = VideoProcessor(vae_scale_factor=self._spatial)
        self._guidance_scale = 1.0

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path: str, **kwargs: Any) -> Any:
        return _load(cls, str(pretrained_model_name_or_path), kwargs)

    @property
    def num_timesteps(self) -> int | None:
        return self._num_timesteps

    @property
    def guidance_scale(self) -> float:
        return self._guidance_scale

    def _frames_made(self, asked: int) -> int:
        """The frames the pipeline makes of ``asked``: CogVideoX's
        ``latent_frames = (num_frames - 1) // vae_scale_factor_temporal + 1``,
        decoded by its VAE."""
        latent = (asked - 1) // self._temporal + 1
        return int(self.vae._frames_of(latent, self._temporal))

    def _video(
        self,
        call: dict[str, Any],
        frames: int,
        width: int,
        height: int,
        resized: tuple[int, int] | None = None,
    ) -> _VideoOutput:
        """Run a video call: record it, check its sides, its steps (each
        calling the callback), its decode, and the frames, of the seed's
        colour moving with their index (black where the numbers were not
        finite), resized to ``resized`` where the call binned its size."""
        generator = call.get("generator")
        image = call.get("image")
        self._prompt = call.get("prompt")
        stub.record(
            "pipe.call",
            pipeline=type(self).__name__,
            prompt=call.get("prompt"),
            negative_prompt=call.get("negative_prompt"),
            height=height,
            width=width,
            frames_asked=call.get("num_frames", call.get("frames")),
            frames=frames,
            frame_rate=call.get("frame_rate"),
            steps=call.get("num_inference_steps"),
            guidance=call.get("guidance_scale"),
            videos=call.get("num_videos_per_prompt"),
            seeds=[generator.seed] if generator is not None else [],
            image=[*image.size, image.mode] if image is not None else None,
            output_type=call.get("output_type"),
            callback=call.get("callback_on_step_end") is not None,
            tiling=getattr(self.vae, "use_tiling", False),
            binned=[width, height] if resized else None,
            scheduler=dict(self.scheduler.config) if self.scheduler is not None else None,
            dtypes=self._module_dtypes,
            dtype=repr(self.dtype),
            vae_dtype=repr(self.vae.dtype),
        )
        stub.gate_call()
        fails = stub.setting("VIDEO_FAILS")
        if not (fails and frames > stub.number("VIDEO_FAILS_ABOVE", 0)):
            fails = ""
        if fails == "before":
            raise ValueError("the stand-in's check refused the call")
        if height % self._checked or width % self._checked:
            raise ValueError(
                f"`height` and `width` have to be divisible by {self._checked} but are {height} "
                f"and {width}."
            )
        if "guidance_scale" in call:
            self._guidance_scale = call["guidance_scale"]
        latent = (frames - 1) // self._temporal + 1
        tiles = width * height / (64 * 64)
        working = self._held(stub.number("CALL_MB", 0) * tiles * latent / 8)
        if stub.setting("OOM") == "generate":
            raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 20.00 MiB")
        total = int(call.get("num_inference_steps") or 50)
        self._num_timesteps = total
        callback = call.get("callback_on_step_end")
        stub.gate("step")
        grey = stub.reads_build_state(type(self).__name__)
        for index in range(total):
            time.sleep(stub.number("STEP_S", 0))
            self._step(tiles * latent / 8)
            stub.record("pipe.step", step=index + 1)
            grey = stub.reads_build_state(type(self).__name__) or grey
            if callback is not None:
                callback(self, index, 1000 - index, {"latents": None})
            if fails in ("step", "step-value"):
                stub.record("pipe.failed", at="step", step=index + 1)
                if fails == "step-value":
                    raise ValueError("the stand-in's step refused its latents")
                raise RuntimeError("the stand-in's step failed")
        tiled = getattr(self.vae, "use_tiling", False)
        decoding = self._held(stub.number("DECODE_MB", 0) * (min(tiles, 16) if tiled else tiles))
        stub.record("pipe.decoding", pipeline=type(self).__name__)
        time.sleep(stub.number("DECODE_S", 0))
        if not tiled and stub.setting("UNTILED_DECODE") == "oom":
            raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 1.32 GiB")
        if fails in ("decode", "decode-value"):
            stub.record("pipe.failed", at="decode")
            if fails == "decode-value":
                raise ValueError("the stand-in's decode refused its latents")
            raise RuntimeError("the stand-in's decode failed")
        del decoding, working
        stub.record("pipe.decoded", pipeline=type(self).__name__, tiled=tiled)
        overflow = stub.setting("NONFINITE")
        black = bool(overflow and overflow in str(self._prompt))
        still = bool(stub.setting("STILL_VIDEO"))
        red = (generator.seed or 0) % 256 if generator else 0
        width, height = resized or (width, height)
        made = []
        for index in range(frames):
            moved = 0 if still else index % 64
            colour = (0, 0, 0) if black else (128, 128, 128) if grey else (red, 128 + moved, 64)
            frame = Image.new("RGB", (width, height), colour)
            frame.spread = 0 if black else 40
            made.append(frame)
        return _VideoOutput([made])


class CogVideoXPipeline(_VideoPipeline):
    def __call__(
        self,
        prompt: Any = None,
        negative_prompt: Any = None,
        height: int | None = None,
        width: int | None = None,
        num_frames: int | None = None,
        num_inference_steps: int = 50,
        timesteps: Any = None,
        guidance_scale: float = 6,
        use_dynamic_cfg: bool = False,
        num_videos_per_prompt: int = 1,
        eta: float = 0.0,
        generator: Any = None,
        latents: Any = None,
        prompt_embeds: Any = None,
        negative_prompt_embeds: Any = None,
        output_type: str = "pil",
        return_dict: bool = True,
        attention_kwargs: Any = None,
        callback_on_step_end: Any = None,
        callback_on_step_end_tensor_inputs: Any = None,
        max_sequence_length: int = 226,
    ) -> _VideoOutput:
        call = dict(locals())
        config = self.transformer.config
        height = height or config.sample_height * self.vae_scale_factor_spatial
        width = width or config.sample_width * self.vae_scale_factor_spatial
        num_frames = num_frames or config.sample_frames
        call.update(num_inference_steps=num_inference_steps, guidance_scale=guidance_scale)
        return self._video(call, self._frames_made(num_frames), width, height)


class CogVideoXImageToVideoPipeline(_VideoPipeline):
    def __call__(
        self,
        image: Any,
        prompt: Any = None,
        negative_prompt: Any = None,
        height: int | None = None,
        width: int | None = None,
        num_frames: int = 49,
        num_inference_steps: int = 50,
        timesteps: Any = None,
        guidance_scale: float = 6,
        use_dynamic_cfg: bool = False,
        num_videos_per_prompt: int = 1,
        eta: float = 0.0,
        generator: Any = None,
        latents: Any = None,
        prompt_embeds: Any = None,
        negative_prompt_embeds: Any = None,
        output_type: str = "pil",
        return_dict: bool = True,
        attention_kwargs: Any = None,
        callback_on_step_end: Any = None,
        callback_on_step_end_tensor_inputs: Any = None,
        max_sequence_length: int = 226,
    ) -> _VideoOutput:
        call = dict(locals())
        config = self.transformer.config
        height = height or config.sample_height * self.vae_scale_factor_spatial
        width = width or config.sample_width * self.vae_scale_factor_spatial
        call.update(num_inference_steps=num_inference_steps, guidance_scale=guidance_scale)
        return self._video(call, self._frames_made(num_frames), width, height)


class _WanSides:
    """What Wan's two pipelines share of a video's sides, as diffusers
    0.43.0: the VAE's spatial factor read from its config
    (``self.vae.config.scale_factor_spatial``, AutoencoderKLWan's default 8;
    Wan 2.2 TI2V-5B's VAE says 16), and the call's rounding of the sides
    down to multiples of that factor times the transformer's patch, with a
    warning only, after its check of 16."""

    vae: Any
    transformer: Any
    vae_scale_factor_spatial: int
    _checked: int

    @property
    def _spatial(self) -> int:
        return int(self.vae.config.get("scale_factor_spatial", 8))

    def _rounded(self, height: int, width: int) -> tuple[int, int]:
        if height % self._checked or width % self._checked:
            return height, width  # the check of 16 refuses it (``_video``)
        patch = self.transformer.config.get("patch_size", [1, 2, 2])
        h_multiple_of = self.vae_scale_factor_spatial * patch[1]
        w_multiple_of = self.vae_scale_factor_spatial * patch[2]
        calc_height = height // h_multiple_of * h_multiple_of
        calc_width = width // w_multiple_of * w_multiple_of
        if height != calc_height or width != calc_width:
            stub.record(
                "pipe.warning",
                text=f"`height` and `width` must be multiples of ({h_multiple_of}, "
                f"{w_multiple_of}) for proper patchification. Adjusting ({height}, {width}) -> "
                f"({calc_height}, {calc_width}).",
            )
        return calc_height, calc_width


class WanPipeline(_WanSides, _VideoPipeline):
    _vae = AutoencoderKLWan
    _transformer = WanTransformer3DModel
    _checked = 16

    @property
    def do_classifier_free_guidance(self) -> bool:
        return self._guidance_scale > 1.0

    def __call__(
        self,
        prompt: Any = None,
        negative_prompt: Any = None,
        height: int = 480,
        width: int = 832,
        num_frames: int = 81,
        num_inference_steps: int = 50,
        guidance_scale: float = 5.0,
        guidance_scale_2: float | None = None,
        num_videos_per_prompt: int = 1,
        generator: Any = None,
        latents: Any = None,
        prompt_embeds: Any = None,
        negative_prompt_embeds: Any = None,
        output_type: str = "np",
        return_dict: bool = True,
        attention_kwargs: Any = None,
        callback_on_step_end: Any = None,
        callback_on_step_end_tensor_inputs: Any = None,
        max_sequence_length: int = 512,
    ) -> _VideoOutput:
        prompt = _basic_clean(prompt, guarded=True)
        call = dict(locals())
        call.update(num_inference_steps=num_inference_steps, guidance_scale=guidance_scale)
        if num_frames % self.vae_scale_factor_temporal != 1:
            stub.record("pipe.warning", text="`num_frames - 1` has to be divisible by 4")
            num_frames = num_frames // self.vae_scale_factor_temporal * self._temporal + 1
        height, width = self._rounded(height, width)
        return self._video(call, max(num_frames, 1), width, height)


class SkyReelsV2Pipeline(WanPipeline):
    """SkyReels-V2's call, as diffusers 0.43.0's: text to video, its prompt
    cleaned by ftfy outside diffusers' check that it is installed."""

    def __call__(  # type: ignore[override]
        self,
        prompt: Any = None,
        negative_prompt: Any = None,
        height: int = 544,
        width: int = 960,
        num_frames: int = 97,
        num_inference_steps: int = 50,
        guidance_scale: float = 6.0,
        num_videos_per_prompt: int | None = 1,
        generator: Any = None,
        latents: Any = None,
        prompt_embeds: Any = None,
        negative_prompt_embeds: Any = None,
        output_type: str | None = "np",
        return_dict: bool = True,
        attention_kwargs: Any = None,
        callback_on_step_end: Any = None,
        callback_on_step_end_tensor_inputs: Any = None,
        max_sequence_length: int = 512,
    ) -> _VideoOutput:
        prompt = _basic_clean(prompt, guarded=False)
        return self._video(dict(locals()), num_frames, width, height)


class WanImageToVideoPipeline(_WanSides, _VideoPipeline):
    """Wan's image to video, as diffusers 0.43.0's: made by its constructor
    of a WanPipeline's modules and its config's ``expand_timesteps`` and
    ``boundary_ratio``, its optional image encoder None; its device and
    dtype are its modules'. A transformer with an
    ``image_dim`` is given the image encoder's embeddings (``encode_image``,
    which fails without one), and its first step gives the transformer
    ``z_dim`` channels with ``expand_timesteps``, ``2 * z_dim +
    scale_factor_temporal`` without, which a transformer of other
    ``in_channels`` refuses (a RuntimeError of its patch embedding)."""

    _vae = AutoencoderKLWan
    _transformer = WanTransformer3DModel
    _checked = 16

    def __init__(
        self,
        tokenizer: Any = None,
        text_encoder: Any = None,
        vae: Any = None,
        scheduler: Any = None,
        image_processor: Any = None,
        image_encoder: Any = None,
        transformer: Any = None,
        transformer_2: Any = None,
        boundary_ratio: float | None = None,
        expand_timesteps: bool = False,
    ) -> None:
        super().__init__("", getattr(transformer, "dtype", None))
        stub.record("pipe.made", pipeline=type(self).__name__, by="constructor")
        if vae is not None:
            self.vae = vae
            # Its spatial factor is the VAE's it is given.
            self.vae_scale_factor_spatial = self._spatial
            self.video_processor = VideoProcessor(vae_scale_factor=self._spatial)
        if transformer is not None:
            self.transformer = transformer
            self._device = getattr(transformer, "_device", None)
        self.tokenizer, self.text_encoder, self.scheduler = tokenizer, text_encoder, scheduler
        self.transformer_2 = transformer_2
        self.image_encoder = image_encoder
        self.image_processor = image_processor
        self.config = _FrozenDict(
            {"expand_timesteps": expand_timesteps, "boundary_ratio": boundary_ratio}
        )

    @classmethod
    def _from_folder(cls, path: str, dtype: Any) -> Any:
        made = cls.__new__(cls)
        _VideoPipeline.__init__(made, path, dtype)
        made.transformer_2 = None
        made.image_encoder = None
        return made

    @property
    def do_classifier_free_guidance(self) -> bool:
        return self._guidance_scale > 1.0

    def __call__(
        self,
        image: Any,
        prompt: Any = None,
        negative_prompt: Any = None,
        height: int = 480,
        width: int = 832,
        num_frames: int = 81,
        num_inference_steps: int = 50,
        guidance_scale: float = 5.0,
        guidance_scale_2: float | None = None,
        num_videos_per_prompt: int | None = 1,
        generator: Any = None,
        latents: Any = None,
        prompt_embeds: Any = None,
        negative_prompt_embeds: Any = None,
        image_embeds: Any = None,
        last_image: Any = None,
        output_type: str | None = "np",
        return_dict: bool = True,
        attention_kwargs: Any = None,
        callback_on_step_end: Any = None,
        callback_on_step_end_tensor_inputs: Any = None,
        max_sequence_length: int = 512,
    ) -> _VideoOutput:
        prompt = _basic_clean(prompt, guarded=False)
        call = dict(locals())
        call.update(num_inference_steps=num_inference_steps, guidance_scale=guidance_scale)
        config = self.transformer.config
        if config.get("image_dim") is not None and image_embeds is None:
            if self.image_encoder is None:
                raise AttributeError("'NoneType' object has no attribute 'parameters'")
        vae = self.vae.config
        z_dim = int(vae.get("z_dim", 16))
        expand = bool(self.config.get("expand_timesteps"))
        given = z_dim if expand else 2 * z_dim + int(vae.get("scale_factor_temporal", 4))
        channels = int(config.get("in_channels", 16))
        if channels != given:
            stub.record("pipe.failed", at="first step", given=given, channels=channels)
            raise RuntimeError(
                f"Given groups=1, weight of size [5120, {channels}, 1, 2, 2], expected input"
                f"[2, {given}, 21, 60, 104] to have {channels} channels, but got {given} "
                "channels instead"
            )
        if num_frames % self.vae_scale_factor_temporal != 1:
            stub.record("pipe.warning", text="`num_frames - 1` has to be divisible by 4")
            num_frames = num_frames // self.vae_scale_factor_temporal * self._temporal + 1
        height, width = self._rounded(height, width)
        stub.record("pipe.image_form", expand_timesteps=expand)
        return self._video(call, max(num_frames, 1), width, height)


class LTXPipeline(_VideoPipeline):
    """LTX's factors are its VAE's compression ratios: the pipeline has no
    ``vae_scale_factor_spatial``, and its video processor holds the 32."""

    _vae = AutoencoderKLLTXVideo
    _transformer = LTXVideoTransformer3DModel
    _spatial = 32
    _temporal = 8
    _checked = 32

    def __init__(self, path: str = "", dtype: Any = None) -> None:
        super().__init__(path, dtype)
        del self.vae_scale_factor_spatial, self.vae_scale_factor_temporal
        self.vae_spatial_compression_ratio = self._spatial
        self.vae_temporal_compression_ratio = self._temporal

    @property
    def do_classifier_free_guidance(self) -> bool:
        return self._guidance_scale > 1.0

    def __call__(
        self,
        prompt: Any = None,
        negative_prompt: Any = None,
        height: int = 512,
        width: int = 704,
        num_frames: int = 161,
        frame_rate: int = 25,
        num_inference_steps: int = 50,
        timesteps: Any = None,
        guidance_scale: float = 3,
        guidance_rescale: float = 0.0,
        num_videos_per_prompt: int | None = 1,
        generator: Any = None,
        latents: Any = None,
        prompt_embeds: Any = None,
        prompt_attention_mask: Any = None,
        negative_prompt_embeds: Any = None,
        negative_prompt_attention_mask: Any = None,
        decode_timestep: Any = 0.0,
        decode_noise_scale: Any = None,
        output_type: str = "pil",
        return_dict: bool = True,
        attention_kwargs: Any = None,
        callback_on_step_end: Any = None,
        callback_on_step_end_tensor_inputs: Any = None,
        max_sequence_length: int = 128,
    ) -> _VideoOutput:
        call = dict(locals())
        call.update(num_inference_steps=num_inference_steps, guidance_scale=guidance_scale)
        return self._video(call, self._frames_made(num_frames), width, height)


class _SoundingVideoOutput(_VideoOutput):
    """LTX-2's output (``LTX2PipelineOutput``): its frames and, beside them,
    the sound its vocoder made (a tensor of (batch, channels, samples))."""

    def __init__(self, frames: list[list[Any]], audio: Any) -> None:
        super().__init__(frames)
        self.audio = audio


class LTX2Pipeline(LTXPipeline):
    """LTX-2's call, as diffusers 0.43.0's where the engine reads it: an
    LTX video whose output carries the sound it made with the frames
    (``audio``, which the engine does not keep)."""

    _made = 0

    def __call__(  # type: ignore[override]
        self,
        prompt: Any = None,
        negative_prompt: Any = None,
        height: int = 512,
        width: int = 768,
        num_frames: Any = None,
        frame_rate: float = 24.0,
        num_inference_steps: int = 30,
        guidance_scale: float = 3.0,
        guidance_rescale: float = 0.0,
        num_videos_per_prompt: int = 1,
        generator: Any = None,
        latents: Any = None,
        output_type: str = "pil",
        return_dict: bool = True,
        callback_on_step_end: Any = None,
        callback_on_step_end_tensor_inputs: Any = None,
    ) -> _VideoOutput:
        call = dict(locals())
        call.update(num_inference_steps=num_inference_steps, guidance_scale=guidance_scale)
        made = self._video(call, self._frames_made(num_frames or 121), width, height)
        # ``WFPY_STUB_SILENT``: the calls of this process that give no sound.
        LTX2Pipeline._made += 1
        silent = str(LTX2Pipeline._made) in stub.setting("SILENT").split(",")
        return _SoundingVideoOutput(made.frames, None if silent else [[[0.0, 0.1]]])


class LTX2DFRTemporalRefinePipeline(LTXPipeline):
    """LTX-2's second pass over the latents of its first, as diffusers
    0.43.0's: the four it starts from have a default of None in its call's
    signature, and its call raises where one is None."""

    def __call__(  # type: ignore[override]
        self,
        prompt: Any = None,
        latents: Any = None,
        keyframes_latents: Any = None,
        keyframe_positions: Any = None,
        audio_latents: Any = None,
        height: int = 704,
        width: int = 1216,
        num_frames: int = 121,
        frame_rate: float = 24.0,
        generator: Any = None,
        output_type: str = "pil",
        return_dict: bool = True,
        callback_on_step_end: Any = None,
        callback_on_step_end_tensor_inputs: Any = None,
    ) -> _VideoOutput:
        call = dict(locals())
        if (
            latents is None
            or keyframes_latents is None
            or keyframe_positions is None
            or audio_latents is None
        ):
            raise ValueError(
                "`latents`, `keyframes_latents`, `keyframe_positions`, and `audio_latents` are "
                "required. They come from the previous DFR pass (`return_dict=True`)."
            )
        call.update(num_inference_steps=3, guidance_scale=1.0)
        return self._video(call, self._frames_made(num_frames), width, height)


class WanAnimatePipeline(_WanSides, _VideoPipeline):
    """Wan 2.2 Animate's call, as diffusers 0.43.0's: two videos of the
    person it moves have no default."""

    def __call__(
        self,
        image: Any,
        pose_video: Any,
        face_video: Any,
        background_video: Any = None,
        mask_video: Any = None,
        prompt: Any = None,
        negative_prompt: Any = None,
        height: int = 720,
        width: int = 1280,
        segment_frame_length: int = 77,
        num_inference_steps: int = 20,
        guidance_scale: float = 1.0,
        num_videos_per_prompt: int | None = 1,
        generator: Any = None,
        output_type: str | None = "np",
        return_dict: bool = True,
        callback_on_step_end: Any = None,
        callback_on_step_end_tensor_inputs: Any = None,
    ) -> _VideoOutput:
        return self._video(dict(locals()), segment_frame_length, width, height)


class SanaVideoPipeline(_VideoPipeline):
    """Sana Video's call takes its frame count as ``frames``."""

    _vae = AutoencoderKLWan
    _transformer = SanaVideoTransformer3DModel
    _checked = 32

    @property
    def do_classifier_free_guidance(self) -> bool:
        return self._guidance_scale > 1.0

    def __call__(
        self,
        prompt: Any = None,
        negative_prompt: str = "",
        num_inference_steps: int = 50,
        timesteps: Any = None,
        sigmas: Any = None,
        guidance_scale: float = 6.0,
        num_videos_per_prompt: int | None = 1,
        height: int = 480,
        width: int = 832,
        frames: int = 81,
        eta: float = 0.0,
        generator: Any = None,
        latents: Any = None,
        prompt_embeds: Any = None,
        prompt_attention_mask: Any = None,
        negative_prompt_embeds: Any = None,
        negative_prompt_attention_mask: Any = None,
        output_type: str = "pil",
        return_dict: bool = True,
        clean_caption: bool = False,
        use_resolution_binning: bool = True,
        attention_kwargs: Any = None,
        callback_on_step_end: Any = None,
        callback_on_step_end_tensor_inputs: Any = None,
        max_sequence_length: int = 300,
        complex_human_instruction: Any = None,
    ) -> _VideoOutput:
        call = dict(locals())
        call.update(num_inference_steps=num_inference_steps, guidance_scale=guidance_scale)
        resized = None
        if use_resolution_binning:
            # As the real call: the size of its table nearest in aspect is
            # made and checked, and the frames resized back to the size asked.
            if self.transformer.config.sample_size != 30:
                raise ValueError("Invalid sample size")
            resized = (width, height)
            height, width = self.video_processor.classify_height_width_bin(
                height, width, ratios=_ASPECT_RATIO_480_BIN
            )
        return self._video(call, self._frames_made(frames), width, height, resized)


#: Sana Video's 480p table (``pipelines/sana_video/pipeline_sana_video.py``).
_ASPECT_RATIO_480_BIN = {
    "0.5": [448.0, 896.0],
    "0.57": [480.0, 832.0],
    "0.68": [528.0, 768.0],
    "0.78": [560.0, 720.0],
    "1.0": [624.0, 624.0],
    "1.13": [672.0, 592.0],
    "1.29": [720.0, 560.0],
    "1.46": [768.0, 528.0],
    "1.67": [816.0, 496.0],
    "1.75": [832.0, 480.0],
    "2.0": [896.0, 448.0],
}


class StableVideoDiffusionPipeline(_VideoPipeline):
    """A video pipeline whose call takes no prompt: an image alone."""

    _vae = AutoencoderKLTemporalDecoder
    _transformer = UNetSpatioTemporalConditionModel

    def __call__(
        self,
        image: Any,
        height: int = 576,
        width: int = 1024,
        num_frames: int | None = None,
        num_inference_steps: int = 25,
        sigmas: Any = None,
        min_guidance_scale: float = 1.0,
        max_guidance_scale: float = 3.0,
        fps: int = 7,
        motion_bucket_id: int = 127,
        noise_aug_strength: float = 0.02,
        decode_chunk_size: int | None = None,
        num_videos_per_prompt: int | None = 1,
        generator: Any = None,
        latents: Any = None,
        output_type: str | None = "pil",
        callback_on_step_end: Any = None,
        callback_on_step_end_tensor_inputs: Any = None,
        return_dict: bool = True,
    ) -> _VideoOutput:
        call = dict(locals())
        return self._video(call, self._frames_made(num_frames or 25), width, height)


class HunyuanVideo15Pipeline(_VideoPipeline):
    """A video pipeline whose call takes no ``callback_on_step_end``."""

    _transformer = HunyuanVideo15Transformer3DModel

    def __call__(
        self,
        prompt: Any = None,
        negative_prompt: Any = None,
        height: int | None = None,
        width: int | None = None,
        num_frames: int = 121,
        num_inference_steps: int = 50,
        sigmas: Any = None,
        num_videos_per_prompt: int | None = 1,
        generator: Any = None,
        latents: Any = None,
        output_type: str = "np",
        return_dict: bool = True,
        attention_kwargs: Any = None,
    ) -> _VideoOutput:
        call = dict(locals())
        return self._video(call, self._frames_made(num_frames), width or 848, height or 480)


class AutoencoderOobleck(_AutoencoderMixin):
    """Stable Audio's VAE: its ``sampling_rate`` and ``hop_length`` (the
    product of its ``downsampling_ratios``), from its config, as the
    library's ``__init__`` sets them."""

    def __init__(self, dtype: Any = None, config: dict[str, Any] | None = None) -> None:
        values = {"sampling_rate": 44100, "downsampling_ratios": [2, 4, 4, 8, 8],
                  "audio_channels": 2, **(config or {})}  # fmt: skip
        self.dtype = dtype or torch.float32
        self.config = _FrozenDict(values)
        self.sampling_rate = int(values["sampling_rate"])
        self.hop_length = int(math.prod(values["downsampling_ratios"]))


class StableAudioDiTModel:
    def __init__(self, dtype: Any = None, config: dict[str, Any] | None = None) -> None:
        self.dtype = dtype or torch.float32
        self.config = _FrozenDict({"sample_size": 1024, **(config or {})})


class AudioPipelineOutput:
    def __init__(self, audios: Any) -> None:
        self.audios = audios


class _Waveform:
    """One waveform of a call's ``audios``, (channels, samples), as a
    tensor answers what the engine asks of it: its shape, ``numel``,
    ``detach``, ``float``, ``cpu``, ``isfinite``/``all``, ``abs``/``max``,
    ``clamp``, a product, ``round`` (half to even, as ``torch.round``),
    ``to`` a dtype, ``T``, ``contiguous`` and ``numpy`` (an array whose
    ``astype("<i2")`` gives its bytes in C order). Nothing else of a tensor
    is answered, so a new call of the engine fails here first."""

    def __init__(self, rows: list[list[Any]], dtype: str = "float32") -> None:
        self._rows = rows
        self._dtype = dtype
        self.shape = (len(rows), len(rows[0]) if rows else 0)

    def _map(self, how: Any, dtype: str | None = None) -> _Waveform:
        return _Waveform([[how(v) for v in row] for row in self._rows], dtype or self._dtype)

    def numel(self) -> int:
        return self.shape[0] * self.shape[1]

    def dim(self) -> int:
        return 2

    def detach(self) -> _Waveform:
        return self

    def float(self) -> _Waveform:
        return self._map(float, "float32")

    def cpu(self) -> _Waveform:
        stub.writes()
        return self

    def isfinite(self) -> _Waveform:
        return self._map(math.isfinite, "bool")

    def all(self) -> bool:
        return all(v for row in self._rows for v in row)

    def abs(self) -> _Waveform:
        return self._map(abs)

    def max(self) -> float:
        return max(v for row in self._rows for v in row)

    def clamp(self, low: float, high: float) -> _Waveform:
        return self._map(lambda v: low if v < low else high if v > high else v)

    def __mul__(self, other: float) -> _Waveform:
        return self._map(lambda v: v * other)

    def round(self) -> _Waveform:
        return self._map(lambda v: float(round(v)))

    def to(self, dtype: Any) -> _Waveform:
        if str(getattr(dtype, "name", dtype)) != "int16":
            raise TypeError(f"the stand-in waveform is not cast to {dtype!r}")
        return self._map(lambda v: max(-32768, min(32767, int(v))), "int16")

    @property
    def T(self) -> _Waveform:  # noqa: N802 - the tensor's name
        return _Waveform([list(col) for col in zip(*self._rows)], self._dtype)

    def contiguous(self) -> _Waveform:
        return self

    def numpy(self) -> _Array:
        if self._dtype != "int16":
            raise TypeError("the stand-in waveform gives numpy() of int16 only")
        return _Array([v for row in self._rows for v in row])


class _Array:
    """``numpy()`` of a waveform cast to int16: ``astype("<i2")`` and
    ``tobytes``, in C order."""

    def __init__(self, flat: list[int]) -> None:
        self._flat = flat

    def astype(self, code: str, copy: bool = True) -> _Array:
        if code != "<i2":
            raise TypeError(f"the stand-in array is not cast to {code!r}")
        return self

    def tobytes(self) -> bytes:
        return struct.pack(f"<{len(self._flat)}h", *self._flat)


class _Waveforms(list):  # type: ignore[type-arg]
    """A call's ``audios``: (batch, channels, samples)."""


class StableAudio3InpaintPipeline(DiffusionPipeline):
    """Stable Audio 3's inpainting call, as diffusers 0.43.0's: the sound it
    changes has a default of None, and the call raises where it is None."""

    def __call__(
        self,
        prompt: Any = None,
        duration: float = 10.0,
        audio: Any = None,
        mask: Any = None,
        mask_start_seconds: Any = None,
        mask_end_seconds: Any = None,
        num_inference_steps: int | None = None,
        num_waveforms_per_prompt: int = 1,
        generator: Any = None,
        return_dict: bool = True,
        callback_on_step_end: Any = None,
        callback_on_step_end_tensor_inputs: Any = None,
        output_type: str = "pt",
    ) -> Any:
        if audio is None:
            raise ValueError(
                "`audio` (reference waveform) is required for inpainting. Use "
                "`StableAudio3Pipeline` for plain text-to-audio generation."
            )
        raise NotImplementedError("the stand-in makes no sound of a sound")


class StableAudio3AudioToAudioPipeline(DiffusionPipeline):
    """Stable Audio 3's audio-to-audio call, as diffusers 0.43.0's: as the
    inpainting one's, it raises where its sound is None."""

    def __call__(
        self,
        prompt: Any = None,
        duration: float = 10.0,
        audio: Any = None,
        init_noise_level: float = 1.0,
        num_inference_steps: int | None = None,
        num_waveforms_per_prompt: int = 1,
        generator: Any = None,
        return_dict: bool = True,
        callback_on_step_end: Any = None,
        callback_on_step_end_tensor_inputs: Any = None,
        output_type: str = "pt",
    ) -> Any:
        if audio is None:
            raise ValueError(
                "`audio` (reference waveform) is required. Use `StableAudio3Pipeline` for "
                "plain text-to-audio generation."
            )
        raise NotImplementedError("the stand-in makes no sound of a sound")


class StableAudioPipeline(DiffusionPipeline):
    """Stable Audio Open's pipeline, as diffusers 0.43.0's: its call's
    signature (the older ``callback`` and ``callback_steps``, no
    ``callback_on_step_end``), its longest sound (the transformer's
    ``sample_size`` times the VAE's ``hop_length``, over its
    ``sampling_rate``), its checks of the length and their words, a
    ``callback`` after each step, and ``audios`` of (1, channels, samples)
    cut from ``audio_start_in_s`` to ``audio_end_in_s``. The sound is a
    sine of a pitch from the seed, one a channel; ``WFPY_STUB_SOUND`` makes
    it ``nan``, ``silent`` or ``known`` (0.25, 0.5, 2.0 over and over, the
    second channel negated)."""

    @classmethod
    def _from_folder(cls, path: str, dtype: Any) -> Any:
        made = cls.__new__(cls)
        DiffusionPipeline.__init__(made, path, dtype)
        del made.unet, made.vae_scale_factor, made.image_processor

        def config(part: str) -> dict[str, Any]:
            name = os.path.join(path, part, "config.json")
            if not os.path.exists(name):
                return {}
            with builtins.open(name, encoding="utf-8") as fp:
                read: dict[str, Any] = json.load(fp)
                return read

        made.vae = AutoencoderOobleck(made.dtype, config("vae"))
        made.transformer = StableAudioDiTModel(made.dtype, config("transformer"))
        made.projection_model = StableAudioProjectionModel(config("projection_model"))
        return made

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path: str, **kwargs: Any) -> Any:
        return _load(cls, str(pretrained_model_name_or_path), kwargs)

    def __call__(
        self,
        prompt: Any = None,
        audio_end_in_s: float | None = None,
        audio_start_in_s: float | None = 0.0,
        num_inference_steps: int = 100,
        guidance_scale: float = 7.0,
        negative_prompt: Any = None,
        num_waveforms_per_prompt: int | None = 1,
        eta: float = 0.0,
        generator: Any = None,
        latents: Any = None,
        initial_audio_waveforms: Any = None,
        initial_audio_sampling_rate: Any = None,
        prompt_embeds: Any = None,
        negative_prompt_embeds: Any = None,
        attention_mask: Any = None,
        negative_attention_mask: Any = None,
        return_dict: bool = True,
        callback: Any = None,
        callback_steps: int | None = 1,
        output_type: str | None = "pt",
    ) -> Any:
        start = float(audio_start_in_s or 0.0)
        downsample_ratio = self.vae.hop_length
        max_audio_length_in_s = (
            self.transformer.config.sample_size * downsample_ratio / self.vae.config.sampling_rate
        )
        if audio_end_in_s is None:
            audio_end_in_s = max_audio_length_in_s
        stub.record(
            "pipe.call",
            pipeline=type(self).__name__,
            prompt=prompt,
            negative_prompt=negative_prompt,
            seconds=audio_end_in_s,
            steps=num_inference_steps,
            guidance=guidance_scale,
            waveforms=num_waveforms_per_prompt,
            seeds=[generator.seed] if generator is not None else [],
            output_type=output_type,
            callback=callback is not None,
            callback_steps=callback_steps,
            dtype=repr(self.dtype),
        )
        stub.gate_call()
        if audio_end_in_s - start > max_audio_length_in_s:
            raise ValueError(
                f"The total audio length requested ({audio_end_in_s - start}s) is longer than "
                f"the model maximum possible length ({max_audio_length_in_s}). Make sure that "
                f"'audio_end_in_s-audio_start_in_s<={max_audio_length_in_s}'."
            )
        low, high = self.projection_model.config.min_value, self.projection_model.config.max_value
        if audio_end_in_s < start:
            raise ValueError(
                f"`audio_end_in_s={audio_end_in_s}' must be higher than "
                f"'audio_start_in_s={start}` but "
            )
        if audio_end_in_s < low or audio_end_in_s > high:
            raise ValueError(
                f"`audio_end_in_s` must be greater than or equal to {low}, and lower than or "
                f"equal to {high} but is {audio_end_in_s}."
            )
        if callback_steps is None or not isinstance(callback_steps, int) or callback_steps <= 0:
            raise ValueError(
                f"`callback_steps` has to be a positive integer but is {callback_steps} of type"
                f" {type(callback_steps)}."
            )
        rate = int(self.vae.config.sampling_rate)
        waveform_start = int(start * rate)
        waveform_end = int(audio_end_in_s * rate)
        working = self._held(stub.number("CALL_MB", 0))
        if stub.setting("OOM") == "generate":
            raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 20.00 MiB")
        stub.gate("step")
        for index in range(int(num_inference_steps)):
            time.sleep(stub.number("STEP_S", 0))
            self._step(1)
            stub.record("pipe.step", step=index + 1)
            if callback is not None and index % callback_steps == 0:
                callback(index, 1000 - index, None)
        stub.record("pipe.decoding", pipeline=type(self).__name__)
        time.sleep(stub.number("DECODE_S", 0))
        del working
        seed = generator.seed if generator is not None else 0
        pitch = 220.0 + (int(seed or 0) * 7919) % 661
        count = int(self.vae.config.get("audio_channels", 2))
        kind = stub.setting("SOUND")
        if kind == "value":
            raise ValueError("the decode of the sound failed")
        length = max(0, waveform_end - waveform_start)
        rows = []
        for channel in range(count):
            if kind == "nan":
                rows.append([float("nan")] * length)
            elif kind == "silent":
                rows.append([0.0] * length)
            elif kind == "known":
                # Known samples, one past the full scale: the writer's order
                # and its clamp are read back from the file.
                sign = 1 if channel == 0 else -1
                rows.append([sign * (0.25, 0.5, 2.0)[i % 3] for i in range(length)])
            else:
                step = 2 * math.pi * pitch * (1 + channel / 100) / rate
                rows.append([0.5 * math.sin(step * (waveform_start + i)) for i in range(length)])
        audio = _Waveforms([_Waveform(rows)])
        if not return_dict:
            return (audio,)
        return AudioPipelineOutput(audios=audio)


#: Whether torchsde is found, as diffusers' ``is_torchsde_available`` reads
#: it: without it, its schedulers are the library's stand-ins
#: (``utils/dummy_torch_and_torchsde_objects.py``), whose every use raises.
_TORCHSDE = importlib.util.find_spec("torchsde") is not None


def _requires_torchsde(name: str) -> None:
    if not _TORCHSDE:
        raise ImportError(
            f"\n{name} requires the torchsde library but it was not found in your environment. "
            "You can install it with pip: `pip install torchsde`\n"
        )


class CosineDPMSolverMultistepScheduler(SchedulerMixin, ConfigMixin):
    """Stable Audio Open's: a stand-in of the library's without torchsde."""

    _compatibles: list[str] = []
    _defaults = {"sigma_min": 0.3, "sigma_max": 500, "sigma_data": 1.0, "solver_order": 2,
                 "prediction_type": "v_prediction", "num_train_timesteps": 1000}  # fmt: skip

    def __init__(self, **kwargs: Any) -> None:
        _requires_torchsde(type(self).__name__)
        super().__init__(**kwargs)

    @classmethod
    def from_config(
        cls, config: Any = None, return_unused_kwargs: bool = False, **kwargs: Any
    ) -> Any:
        _requires_torchsde(cls.__name__)
        return super().from_config(config, return_unused_kwargs, **kwargs)


class DPMSolverSDEScheduler(CosineDPMSolverMultistepScheduler):
    _defaults = {"num_train_timesteps": 1000}


class _NoTilingVae(_AutoencoderMixin):
    """A VAE that cannot tile: it holds no ``use_tiling``, and its
    ``enable_tiling`` (the mixin's) raises, as a real one's does."""

    def __init__(self, dtype: Any = None) -> None:
        self.dtype = dtype or torch.float32
        self.config = _VideoVaeConfig()

    def _frames_of(self, latent: int, temporal: int) -> int:
        return AutoencoderKLCogVideoX._frames_of(self, latent, temporal)


class StubVideoPipelineWithoutTiling(CogVideoXPipeline):
    """A CogVideoX whose VAE cannot tile."""

    _vae = _NoTilingVae


def _load(cls: Any, path: str, kwargs: dict[str, Any]) -> Any:
    """Make ``cls`` of the model at ``path``, its scheduler the one its folder
    names, as diffusers' ``from_pretrained`` of a pipeline's class does."""
    stub.record("from_pretrained", path=path, pipeline=cls.__name__, **kwargs)
    stub.noise("from_pretrained")
    with builtins.open(os.path.join(path, "model_index.json")) as fp:
        index = json.load(fp)
    # A dtype by part, as diffusers' from_pretrained reads it: each part at
    # its own, a part the dict does not name at the default, and float32
    # without a default (``dtype.get(name, dtype.get("default", torch.float32))``).
    dtype = kwargs.get("torch_dtype")
    parts = dtype if isinstance(dtype, dict) else {}
    default = parts.get("default", torch.float32) if isinstance(dtype, dict) else dtype
    with stub.building(path):
        time.sleep(stub.number("LOAD_S", 0))
        made = cls._from_folder(path, default)
    made._module_names = [k for k, v in index.items() if isinstance(v, list)]
    if "vae" in parts:
        made.vae.dtype = parts["vae"]
    # Its configuration: the values of model_index.json that are not modules.
    made.config = _FrozenDict(
        {k: v for k, v in index.items() if not isinstance(v, list) and not k.startswith("_")}
    )
    scheduler = index.get("scheduler") or [None, None]
    if scheduler[1] in globals():
        config = os.path.join(path, "scheduler", "scheduler_config.json")
        with builtins.open(config, encoding="utf-8") as fp:
            made.scheduler = globals()[scheduler[1]].from_config(json.load(fp))
    return made


# A package present but broken at its import: the library finds its spec
# (``is_ftfy_available``), and each module that imports it raises at its
# first use, through the lazy module (``utils/import_utils.py``'s
# ``_LazyModule._get_module``, whose words the drift check holds).
_LAZY_MODULES = {
    "WanPipeline": "pipelines.wan.pipeline_wan",
    "WanImageToVideoPipeline": "pipelines.wan.pipeline_wan_i2v",
}
if _FTFY_BROKEN is not None:
    for _name in _LAZY_MODULES:
        globals().pop(_name, None)

    def __getattr__(name: str) -> Any:
        if name in _LAZY_MODULES:
            raise RuntimeError(
                f"Failed to import diffusers.{_LAZY_MODULES[name]} because of the following "
                f"error (look up to see its traceback):\n{_FTFY_BROKEN}"
            )
        raise AttributeError(f"module diffusers has no attribute {name}")
