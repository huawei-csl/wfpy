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
counts. The pipelines refuse what the real ones refuse, the way they do: a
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
import json
import os
import time
from typing import Any

import _wfpy_stub as stub
import torch
from huggingface_hub import _fetch, _read, _repo
from PIL import Image

from diffusers.loaders import StableDiffusionXLLoraLoaderMixin, _lora_weights

__version__ = "0.43.0+stub"

stub.noise("import")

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
    if os.path.exists(os.path.join(remote, "gated")) and token != stub.setting("TOKEN"):
        raise OSError(f"401 Client Error: Access to model {model} is restricted")
    commit = _read(os.path.join(remote, "commit")) or "0" * 40
    root = os.path.join(remote, "files")
    files = sorted(
        os.path.relpath(os.path.join(folder, name), root).replace(os.sep, "/")
        for folder, _dirs, names in os.walk(root)
        for name in names
    )
    with builtins.open(os.path.join(root, "model_index.json"), encoding="utf-8") as fp:
        pipeline = json.load(fp).get("_class_name")
    if isinstance(pipeline, list) and f"{pipeline[0]}.py" in files and not trust_remote_code:
        raise ValueError(
            f"The repository for {model} contains custom code in {pipeline[0]}.py which must be "
            "executed to correctly load the model. You can inspect the repository content at "
            f"https://hf.co/{model}/blob/main/{pipeline[0]}.py.\n"
            "Pass `trust_remote_code=True` to allow loading remote code modules."
        )
    wanted = _wanted(files, variant, safetensors)
    repo = _repo(model)
    for folder in ("refs", "trees", "blobs", os.path.join("snapshots", commit)):
        os.makedirs(os.path.join(repo, folder), exist_ok=True)
    if not revision:
        with builtins.open(os.path.join(repo, "refs", "main"), "w", encoding="utf-8") as fp:
            fp.write(commit)
    with builtins.open(os.path.join(repo, "trees", f"{commit}.json"), "w", encoding="utf-8") as fp:
        json.dump(files, fp)
    stub.record("download.files", model=model, files=wanted)
    per_file = stub.number("DOWNLOAD_S", 0)
    for name in wanted:
        target = os.path.join(repo, "snapshots", commit, name)
        if os.path.exists(target):
            continue
        with builtins.open(os.path.join(root, name), "rb") as fp:
            data = fp.read()
        _fetch(repo, data, target, per_file)
    return os.path.join(repo, "snapshots", commit)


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

    def enable_tiling(self) -> None:
        stub.record("vae.enable_tiling")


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
        "use_flow_sigmas": False,
        "flow_shift": 1.0,
    }


class UniPCMultistepScheduler(SchedulerMixin, ConfigMixin):
    _compatibles = _KARRAS
    _defaults = {
        **_COMMON,
        "solver_order": 2,
        "use_karras_sigmas": False,
        "use_flow_sigmas": False,
        "flow_shift": 1.0,
    }


class DDIMScheduler(SchedulerMixin, ConfigMixin):
    _compatibles = _KARRAS
    _defaults = {**_COMMON, "clip_sample": True, "set_alpha_to_one": True}


class FlowMatchEulerDiscreteScheduler(SchedulerMixin, ConfigMixin):
    """FLUX's and Stable Diffusion 3's: it lists no other scheduler."""

    _compatibles: list[str] = []
    _defaults = {"num_train_timesteps": 1000, "shift": 1.0}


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

    def to(self, *args: Any, **kwargs: Any) -> DiffusionPipeline:
        device = args[0] if args else kwargs.get("device")
        stub.record("pipe.to", pipeline=type(self).__name__, device=str(device))
        self._device = str(device)
        if self._device.startswith("cuda"):
            self._weights = torch.cuda._Memory(stub.number("WEIGHTS_MB", 0))
            self._weights.owner = self
        if stub.setting("OOM") == "load":
            # Part of the weights moved, as a real load out of memory leaves them.
            raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 GiB")
        return self

    def enable_model_cpu_offload(self, gpu_id: int | None = None, device: Any = None) -> None:
        stub.record("pipe.offload", kind="model", device=str(device))
        self._device = str(device)

    def enable_sequential_cpu_offload(self, gpu_id: int | None = None, device: Any = None) -> None:
        stub.record("pipe.offload", kind="sequential", device=str(device))
        self._device = str(device)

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
        for index in range(total):
            time.sleep(stub.number("STEP_S", 0))
            stub.record("pipe.step", step=index + 1)
            if callback is not None:
                callback(self, index, 1000 - index, {"latents": None})
        self._decode(width, height, tiles)
        del working
        images = [self._image(width, height, g) for g in generators]
        return _Output(images)

    def _image(self, width: int, height: int, generator: Any) -> Any:
        """An image of the seed's colour whose values spread, as a picture's
        do; black and of one colour where the numbers were not finite: a
        multistep scheduler given Karras sigmas over flow sigmas (as a real
        one computes them), or a prompt that holds ``WFPY_STUB_NONFINITE`` (a
        model overflowing in float16 on some inputs)."""
        config = self.scheduler.config if self.scheduler is not None else {}
        broken = bool(config.get("use_flow_sigmas") and config.get("use_karras_sigmas"))
        overflow = stub.setting("NONFINITE")
        if broken or (overflow and overflow in str(self._prompt)):
            return Image.new("RGB", (width, height), (0, 0, 0))
        # The adapters on move the green, by their weights: at a weight of 0
        # a picture is the one without them.
        moved = round(16 * sum(_lora_weights(self).values())) if hasattr(self, "unet") else 0
        green = max(0, min(255, 128 + moved))
        image = Image.new("RGB", (width, height), ((generator.seed or 0) % 256, green, 64))
        image.spread = 40
        return image

    def _held(self, mb: float) -> Any:
        on_device = str(self._device or "").startswith("cuda")
        return torch.cuda._Memory(mb) if on_device and mb else None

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


class StubPipelineWithoutFactor(StableDiffusionXLPipeline):
    """A pipeline that checks its sides against 8 and says no factor of its
    own: wfpy cannot refuse a size before the call, and the pipeline does."""

    def __init__(self, path: str = "", dtype: Any = None) -> None:
        super().__init__(path, dtype)
        del self.vae_scale_factor, self.image_processor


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


_TEXT2IMAGE = {
    "StableDiffusionXLPipeline": StableDiffusionXLPipeline,
    "StubPipelineWithoutCallback": StubPipelineWithoutCallback,
    "StubPipelineWithoutFactor": StubPipelineWithoutFactor,
}
_FROM_PIPE = {
    "AutoPipelineForImage2Image": {"StableDiffusionXLPipeline": StableDiffusionXLImg2ImgPipeline},
    "AutoPipelineForInpainting": {"StableDiffusionXLPipeline": StableDiffusionXLInpaintPipeline},
}


class AutoPipelineForText2Image:
    @classmethod
    def from_pretrained(cls, pretrained_model_or_path: str, **kwargs: Any) -> DiffusionPipeline:
        stub.record("from_pretrained", path=str(pretrained_model_or_path), **kwargs)
        stub.noise("from_pretrained")
        time.sleep(stub.number("LOAD_S", 0))
        with builtins.open(os.path.join(str(pretrained_model_or_path), "model_index.json")) as fp:
            index = json.load(fp)
        name = index.get("_class_name")
        pipeline = _TEXT2IMAGE.get(name)
        if pipeline is None:
            raise ValueError(f"AutoPipeline can't find a pipeline linked to {name} for None")
        made = pipeline(str(pretrained_model_or_path), kwargs.get("torch_dtype"))
        scheduler = index.get("scheduler") or [None, None]
        if scheduler[1] in globals():
            path = os.path.join(str(pretrained_model_or_path), "scheduler", "scheduler_config.json")
            with builtins.open(path, encoding="utf-8") as fp:
                made.scheduler = globals()[scheduler[1]].from_config(json.load(fp))
        return made


def _from_pipe(auto: str, pipeline: Any) -> DiffusionPipeline:
    stub.record("from_pipe", auto=auto, source=type(pipeline).__name__)
    made = _FROM_PIPE[auto].get(type(pipeline).__name__)
    if made is None:
        raise ValueError(f"AutoPipeline can't find a pipeline linked to {type(pipeline).__name__}")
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
