"""The driver of Hugging Face diffusers: the engine wfpy brings itself.

`_model_host.py` loads this file by its path (`_driver`) and gives it its own
names as `_host`, before it runs it: an error class, a helper or a table of the
host is one object in both. It is run by the interpreter of a host, where wfpy
need not be installed: at its top it imports the standard library only, it
holds to the syntax of Python 3.10, and diffusers, PyTorch and the hub's
library are imported when they are first used.
"""

from __future__ import annotations

import hashlib
import importlib.util
import inspect as python_inspect
import json
import logging
import math
import os
import re
import shutil
import struct
import sys
import tempfile
import threading
import time
import traceback
from typing import TYPE_CHECKING, Any, Callable

if TYPE_CHECKING:
    from wfpy import _model_host as _host

#: The names of the host file this one reads, each the host's own object.
AUDIO_EXTS = _host.AUDIO_EXTS
Cancelled = _host.Cancelled
_check_sound_writer = _host._check_sound_writer
Engine = _host.Engine
FolderEngine = _host.FolderEngine
_lora_asked = _host._lora_asked
no_network_said = _host.no_network_said
_first_line = _host._first_line
_found = _host._found
Host = _host.Host
HostError = _host.HostError
hub_cache_of = _host.hub_cache_of
_index_only = _host._index_only
HUB_PARTIALS = _host.HUB_PARTIALS
IMAGE_EXTS = _host.IMAGE_EXTS
InParts = _host.InParts
Job = _host.Job
_lora_label = _host._lora_label
_lora_name = _host._lora_name
_MIB = _host._MIB
_model_label = _host._model_label
_no_ffmpeg = _host._no_ffmpeg
NOT_IN_CACHE = _host.NOT_IN_CACHE
_oom_message = _host._oom_message
_oom_types = _host._oom_types
PartialFiles = _host.PartialFiles
_pip = _host._pip
PULL_NOTE = _host.PULL_NOTE
_repo_folder = _host._repo_folder
Request = _host.Request
SILENT = _host.SILENT
_Sound = _host._Sound
_sound_samples = _host._sound_samples
_start_of = _host._start_of
_this_python = _host._this_python
_torch_device = _host._torch_device
VIDEO_EXTS = _host.VIDEO_EXTS
_write_sound = _host._write_sound

#: The kinds of agent and their outputs' extensions, as
#: ``_generation_runtime.KINDS`` says them (this file imports nothing of
#: wfpy; `tests/test_agent_transports_feature.py` holds the two equal).
KIND_EXTS = {"image": IMAGE_EXTS, "video": VIDEO_EXTS, "audio": AUDIO_EXTS}
#: How often a download process tells its host what it has written.
DOWNLOAD_SAMPLE_S = 0.5
#: The hash check of a continued file (`_matches`) reads 8 MiB at a time.
#: ``WFPY_HASH_BYTES_PER_S`` reads it no faster than that, in blocks of a
#: quarter of a second: a slow disk, for the tests of a long check.
HASH_BLOCK = 8 * 1024 * 1024
#: The suffix of a partial file of wfpy's own, beside the blob it will be
#: (``blobs/<etag>.wfpy-partial``): a model's file that a download stopped
#: or killed in flight, which the next download goes on from (`_continued`).
#: Never the hub's ``*.incomplete``, which every end of a download removes.
PARTIAL_SUFFIX = ".wfpy-partial"


def _size(options: dict[str, Any], default: tuple[int, int]) -> tuple[int, int]:
    text = options.get("size")
    if not text:
        return default
    width, _, height = str(text).partition("x")
    return int(width), int(height)


# ── The diffusers engine ─────────────────────────────────────────────────

#: What the diffusers engine imports, as modules and as the distributions a
#: message names: a host that lacks one says which.
_DIFFUSERS_NEEDS = (
    ("torch", "torch"),
    ("diffusers", "diffusers"),
    ("transformers", "transformers"),
    ("accelerate", "accelerate"),
    ("safetensors", "safetensors"),
    ("PIL", "Pillow"),
)
#: An image generation's form, by the roles of its image inputs; the forms
#: other than text to image are made from the loaded pipeline by these auto
#: pipelines of diffusers, with ``from_pipe``, which shares its weights.
_FORMS = {
    frozenset(): "text-to-image",
    frozenset({"reference"}): "image-to-image",
    frozenset({"reference", "mask"}): "inpainting",
}
_FROM_PIPE = {
    "image-to-image": "AutoPipelineForImage2Image",
    "inpainting": "AutoPipelineForInpainting",
}
#: The options the engine maps onto an image pipeline's call (``extra``: its
#: arguments as written), and the sampler.
_IMAGE_OPTIONS = ("size", "steps", "guidance", "strength", "sampler", "shift", "extra")
#: The options the engine maps onto a video pipeline's call, the frame rate
#: of the file, and the VAE's tiling of the call (on unless the agent turns
#: it off). A video model takes no sampler of wfpy's table (``_NO_SAMPLER``).
_VIDEO_OPTIONS = (
    "size", "steps", "guidance", "frames", "fps", "strength", "vae_tiling", "shift", "extra"
)  # fmt: skip
#: Why a video agent takes no ``sampler``: refused by the decorator as by the
#: host, in these words.
_NO_SAMPLER = (
    "a video model takes no sampler of wfpy's table in this version: Wan's, LTX's and Sana's "
    "schedulers are of flow matching, and CogVideoX's shifts its noise schedule "
    "(snr_shift_scale), which every scheduler of the table drops"
)
#: Why a video agent takes no ``loras``: refused by the decorator as by the
#: host, in these words.
_NO_VIDEO_LORA = (
    "the engine loads LoRAs into image models only in this version: its check that a LoRA is "
    "taken whole (the layers its file has weights for, counted against the layers that took "
    "it) is held to image pipelines, and to no video model's transformer"
)
#: The frame rate a family's video is made to be played at, where the
#: agent gives no ``fps`` and the call takes no ``frame_rate``: the rate
#: diffusers 0.43.0's own example of the pipeline writes its video at (the
#: file and line of each, under ``src/diffusers/pipelines/``). A call that
#: takes ``frame_rate`` (LTX) is given the file's rate, its own default 25
#: when the agent gives none.
FAMILY_FPS = {
    "CogVideoXPipeline": 8,  # cogvideo/pipeline_cogvideox.py:63
    "CogVideoXImageToVideoPipeline": 8,  # cogvideo/pipeline_cogvideox_image2video.py:62
    "WanPipeline": 16,  # wan/pipeline_wan.py:73
    "WanImageToVideoPipeline": 16,  # wan/pipeline_wan_i2v.py:91
    "SanaVideoPipeline": 16,  # sana_video/pipeline_sana_video.py:121
    "Kandinsky5T2VPipeline": 24,  # kandinsky5/pipeline_kandinsky.py:93
    "MotifVideoPipeline": 24,  # motif_video/pipeline_motif_video.py:69
}
#: The frame rate of a video file of any other pipeline, when the agent
#: gives no ``fps``: wfpy's own, said as such on the run's line.
DEFAULT_FPS = 8
#: A GIF holds each frame's time in hundredths of a second, which Pillow
#: truncates (``int(duration / 10)``), and ``export_to_gif`` gives it
#: ``1000 // fps`` ms: no rate above 100 can be held.
GIF_MAX_FPS = 100
#: What transformers needs to read a tokenizer that ships only a
#: SentencePiece file (``spiece.model``, ``tokenizer.model``) and no
#: ``tokenizer.json``: T5's, CogVideoX's.
_SENTENCEPIECE_NEEDS = (("sentencepiece", "sentencepiece"), ("google.protobuf", "protobuf"))
#: The arguments of a call the engine sets itself, or would, which
#: ``options["extra"]`` may not give (``_generation_runtime.OWNED_ARGUMENTS``
#: refuses them when the class is made).
_OWNED_ARGUMENTS = (
    "prompt",
    "negative_prompt",
    "width",
    "height",
    "num_inference_steps",
    "guidance_scale",
    "strength",
    "image",
    "mask_image",
    "num_images_per_prompt",
    "generator",
    "output_type",
    "return_dict",
    "callback_on_step_end",
    "callback_on_step_end_tensor_inputs",
    "callback",
    "callback_steps",
    "num_frames",
    "frames",
    "frame_rate",
    "num_videos_per_prompt",
    "num_waveforms_per_prompt",
    "audio_end_in_s",
    "audio_length_in_s",
    "audio_duration_s",
    "audio_duration",
    "duration",
)
#: Arguments of a video call the engine sets itself and an image call may
#: take: Sana Video's ``use_resolution_binning`` is false, so that the size
#: made is the size asked (with it, the call makes the nearest size of its
#: own table and resizes the frames back).
_VIDEO_OWNED_ARGUMENTS = ("use_resolution_binning",)
#: The samplers of ``options["sampler"]`` (``_generation_runtime.SAMPLERS``
#: holds the same names): a scheduler class of diffusers, made for one call
#: from the configuration of the pipeline's own scheduler with these values
#: set over it. A value an entry does not set is the model's own.
SAMPLERS: dict[str, tuple[str, dict[str, Any]]] = {
    "euler": ("EulerDiscreteScheduler", {"use_karras_sigmas": False}),
    "euler-a": ("EulerAncestralDiscreteScheduler", {}),
    "heun": ("HeunDiscreteScheduler", {"use_karras_sigmas": False}),
    "dpm++-2m": (
        "DPMSolverMultistepScheduler",
        {"algorithm_type": "dpmsolver++", "solver_order": 2, "use_karras_sigmas": False},
    ),
    "dpm++-2m-karras": (
        "DPMSolverMultistepScheduler",
        {"algorithm_type": "dpmsolver++", "solver_order": 2, "use_karras_sigmas": True},
    ),
    "dpm++-2m-sde": (
        "DPMSolverMultistepScheduler",
        {"algorithm_type": "sde-dpmsolver++", "solver_order": 2, "use_karras_sigmas": False},
    ),
    "dpm++-2m-sde-karras": (
        "DPMSolverMultistepScheduler",
        {"algorithm_type": "sde-dpmsolver++", "solver_order": 2, "use_karras_sigmas": True},
    ),
    "unipc": ("UniPCMultistepScheduler", {"use_karras_sigmas": False}),
    "ddim": ("DDIMScheduler", {}),
    "lcm": ("LCMScheduler", {}),
}
#: The files a component's weights may be in. Only safetensors are read; a
#: component with weights in another of these only is refused.
_WEIGHT_EXTS = (".safetensors", ".bin", ".pt", ".pth", ".ckpt", ".msgpack", ".h5", ".onnx", ".gguf")
_OFFLOADS = ("none", "model", "sequential", "group")
#: The parts of a pipeline class that a table may load at a dtype of their
#: own (``dtype = { default = "bfloat16", vae = "float32" }``), each with
#: the lines of the libraries' code that cast what goes into that part to its
#: dtype and what comes out of it to the next part's, as diffusers 0.43.0 and
#: transformers 5.27.1 write them (module, line): only there does a part at
#: another dtype run. diffusers gives each part its own dtype at the load
#: (``dtype.get(name, dtype.get("default", torch.float32))``), but a
#: pipeline that does not cast between its parts fails at the first call
#: (SDXL's decode, on CUDA) or casts the part back (SDXL's on ``mps``). Every
#: other class, and every other part of these, takes the model's one dtype.
#: The drift check holds each line to the library.
PART_DTYPES: dict[str, dict[str, tuple[tuple[str, str], ...]]] = {
    "WanPipeline": {
        "vae": (
            (
                "diffusers.pipelines.wan.pipeline_wan",
                "latents = latents.to(get_module_execution_device(self.vae), dtype=self.vae.dtype)",
            ),
        ),
    },
    "WanImageToVideoPipeline": {
        "vae": (
            (
                "diffusers.pipelines.wan.pipeline_wan_i2v",
                "video_condition = video_condition.to(device=get_module_execution_device(self.vae)"
                ", dtype=self.vae.dtype)",
            ),
            (
                "diffusers.pipelines.wan.pipeline_wan_i2v",
                "latents = latents.to(device=get_module_execution_device(self.vae), "
                "dtype=self.vae.dtype)",
            ),
        ),
        "image_encoder": (
            (
                "transformers.models.clip.modeling_clip",
                "patch_embeds = self.patch_embedding(pixel_values.to(dtype=target_dtype))",
            ),
            (
                "diffusers.pipelines.wan.pipeline_wan_i2v",
                "image_embeds = image_embeds.to(transformer_dtype)",
            ),
        ),
    },
}


class DiffusersModel:
    """A loaded pipeline, and those made from it with ``from_pipe``, which
    share its weights and so its lock (``Loaded.call_lock``). A video model
    is one pipeline, the class its ``model_index.json`` names (``video``)."""

    def __init__(
        self,
        host: Any,
        label: str,
        device: str,
        dtype: str,
        offload: str,
        pipe: Any,
        weights_mb: int,
        notes: list[str],
        kind: str = "image",
        dtype_parts: dict[str, str] | None = None,
    ) -> None:
        self.host = host
        self.label = label
        self.device = device
        self.dtype = dtype
        #: The parts the table loads at a dtype of their own (`PART_DTYPES`).
        self.dtype_parts = dict(dtype_parts or {})
        self.offload = offload
        self.kind = kind
        #: The form of the pipeline loaded: the others are made from it.
        self.base = "video" if kind == "video" else "text-to-image"
        self.pipelines: dict[str, Any] = {self.base: pipe}
        self.weights_mb = weights_mb
        #: The weights the model keeps on the device between its calls: none
        #: with an offload, which keeps them in the CPU's memory.
        self.device_weights_mb = weights_mb if offload == "none" else 0
        #: The most memory one of its generations allocated on the device over
        #: what was allocated before it (CUDA only); None before the first.
        self.call_mb: int | None = None
        self.notes = notes
        #: The LoRAs loaded into it, by adapter name (``_adapter_name``): the
        #: table's name, the file and its memory. They stay, turned off,
        #: between the calls that run with them; they go with the model.
        self.adapters: dict[str, dict[str, Any]] = {}

    def pipeline(self, diffusers: Any, form: str) -> Any:
        """The pipeline of ``form``, made from the loaded one at its first
        use; under the model's lock."""
        if form not in self.pipelines:
            if self.kind == "video":
                # image-to-video, of a model whose class takes no image.
                made = _image_form_of(diffusers, self.pipelines[self.base], self.label)
            else:
                auto = getattr(diffusers, _FROM_PIPE[form])
                try:
                    made = auto.from_pipe(self.pipelines[self.base])
                except ValueError as exc:
                    raise HostError(
                        "unsupported-pipeline",
                        f"{self.label}: diffusers makes no {form} pipeline from "
                        f"{type(self.pipelines[self.base]).__name__}: {exc}",
                    ) from None
            _check_cancellable(made, self.label)
            made.set_progress_bar_config(disable=True)
            self.pipelines[form] = made
        return self.pipelines[form]

    def describe(self, packages: dict[str, str]) -> dict[str, Any]:
        return {
            "pipeline": type(self.pipelines[self.base]).__name__,
            "weightsMb": self.weights_mb,
            "device": self.device,
            "dtype": self.dtype,
            "dtypeParts": self.dtype_parts,
            "offload": self.offload,
            "packages": packages,
            "notes": self.notes,
        }


class DiffusersEngine(FolderEngine):
    """Hugging Face diffusers image pipelines: text to image through
    ``AutoPipelineForText2Image``, and image to image and inpainting made
    from the loaded pipeline with ``from_pipe``.

    Its packages are imported at its first use, so that a host on an
    interpreter without them answers ``engine-missing`` with what it lacks. A
    load reads safetensors only, never runs code that comes with a model, and
    never downloads unless the request allows it; a download runs in a
    process of its own (``_download_main``), which a cancel ends."""

    name = "diffusers"

    def __init__(self) -> None:
        super().__init__(os.path.dirname(os.path.abspath(__file__)))
        self._guard = threading.Lock()
        self._diffusers: Any = None
        self.packages: dict[str, str] = {}
        #: This file, whose functions the calls of `FolderEngine` go to.
        self._module = sys.modules[__name__]

    # The packages and the device ------------------------------------------

    def torch(self) -> Any:
        return self._torch

    def start(self, host: Any) -> None:
        """A worker's start: PyTorch and diffusers imported before its first
        request, so that its load's time is the load's. A look imports them
        where it needs them, which one of a model that is not here does not."""
        if getattr(host, "looks", False):
            self._packages_there(host)
        else:
            self._modules(host)

    def _packages_there(self, host: Host) -> None:
        missing = [dist for module, dist in _DIFFUSERS_NEEDS if not _found(module)]
        if missing:
            raise HostError("engine-missing", _missing_message(host, missing))

    def room_device(self, host: Host) -> tuple[Any, str]:
        self._modules(host)  # its worker may have been started for a look
        return super().room_device(host)

    def _said(self, function: str, exc: BaseException) -> HostError:
        # Its errors are the host's own already, with their pieces.
        return exc if isinstance(exc, HostError) else super()._said(function, exc)

    def _modules(self, host: Host) -> tuple[Any, Any]:
        with self._guard:
            if self._torch is None:
                self._packages_there(host)
                try:
                    torch = importlib.import_module("torch")
                    diffusers = importlib.import_module("diffusers")
                except Exception as exc:  # noqa: BLE001 - a broken install says why
                    traceback.print_exc()
                    said = InParts(
                        ("", f"host '{host.name}' ({sys.executable}): "),
                        ("reason", "the diffusers engine cannot start: the packages of the "
                         "diffusers engine are installed and do not import: "
                         f"{type(exc).__name__}: {exc}"),
                        case="does-not-import", python=_this_python(),
                    )  # fmt: skip
                    raise HostError("engine-missing", said) from None
                if host.threads:
                    torch.set_num_threads(int(host.threads))
                self.packages = {
                    "torch": str(getattr(torch, "__version__", "")),
                    "diffusers": str(getattr(diffusers, "__version__", "")),
                }
                self._torch, self._diffusers = torch, diffusers
            return self._torch, self._diffusers

    # The cache and the download -------------------------------------------

    def _cached(self, request: dict[str, Any]) -> tuple[str | None, str]:
        """The model's folder in the Hugging Face cache, whole, or None and
        why not. Nothing is downloaded: ``local_files_only``."""
        kwargs = _hub_kwargs(request, token=False)
        try:
            folder = str(
                self._diffusers.DiffusionPipeline.download(
                    str(request.get("model")), local_files_only=True, **kwargs
                )
            )
        except Exception as exc:  # noqa: BLE001 - not cached, or not safe: said either way
            code, message = _download_failure(exc)
            if code == "unsafe-model":
                raise HostError(code, f"{_model_label(request)}: {message}") from None
            return None, _not_cached_said(exc, request)
        try:
            missing = _missing_weights(folder, _model_index(folder, _model_label(request)))
        except HostError as exc:
            return None, exc.message
        if missing:
            only = _index_only(_repo_folder(_hub_cache(), str(request.get("model"))))
            lacks = ", ".join(map(_plain, missing))
            return None, only or f"the copy in the cache lacks the weights of {lacks}"
        # Whole: a note of a download that did not finish is no longer true.
        _drop_pull_note(_hub_cache(), request)
        return folder, ""

    def _folder(self, request: dict[str, Any], job: Job) -> str:
        """The folder to load: a folder ``model`` names, or the model's in
        the cache, downloaded first if it is not there and the request
        allows it."""
        model = str(request.get("model") or "")
        label = _model_label(request)
        if os.path.isabs(model):
            if not os.path.isdir(model):
                raise HostError("failed", f"this host has no folder {model}")
            return model
        folder, why = self._cached(request)
        if folder is None:
            if not request.get("download"):
                raise HostError(
                    "not-cached",
                    f"{label} is not in the Hugging Face cache of host '{job.host.name}' "
                    f"({_hub_cache()}): {why}",
                )
            self._download(request, job)
            folder, why = self._cached(request)
            if folder is None:
                raise HostError(
                    "download-failed",
                    f"the cache of host '{job.host.name}' still lacks {label} after its "
                    f"download: {why}",
                )
        return folder

    def _download(self, request: dict[str, Any], job: Job) -> None:
        """Download the model, or the LoRA, of a load into the cache, by this
        file's `fetch`: a cancel ends it at once."""
        lora = request.get("kind") == "lora"
        asked = self._asked({**request, "table": {
            "revision": request.get("revision"), "variant": request.get("variant"),
        }})  # fmt: skip
        if lora:
            asked.update(_lora_asked(request))
        cache = hub_cache_of(os.environ)
        self._fetch(asked, job, "lora" if lora else "model", _not_here(cache, request, "-"))

    def _fetch(
        self, asked: dict[str, Any], job: Job, what: str, found: dict[str, Any], dry: bool = False,
        sizes: bool = False,
    ) -> dict[str, Any]:
        """As every engine's, but for what its host may forbid, said before
        the download begins."""
        if no_network_said(os.environ):
            request, lora = _in_a_loads_words({**asked, "what": what}), what == "lora"
            of, label = "LoRA" if lora else "model", self._called(asked, what)["label"]
            offline = os.environ["HF_HUB_OFFLINE"]
            raise HostError(
                "download-failed",
                f"HF_HUB_OFFLINE={offline} in the environment of host '{job.host.name}' forbids "
                f"the download of the {of} {label}: remove it from the host's environment, or "
                f"copy the {of}'s folder of the Hugging Face cache from a machine that has it",
                lora=_lora_name(request) if lora else None,
            )
        answer: dict[str, Any] = super()._fetch(asked, job, what, found, dry, sizes)
        return answer

    def _called(self, asked: dict[str, Any], what: str) -> dict[str, Any]:
        """By its repository, with the revision and the variant or the file;
        and its download is the ``hub``'s, said as one."""
        request = _in_a_loads_words({**asked, "what": what})
        label = _lora_label(request) if what == "lora" else _model_label(request)
        return {"label": label, "hub": True}

    def _not_fetched(self, asked: dict[str, Any], what: str, why: str) -> str:
        named = self._called(asked, what)["label"]
        if what == "lora":
            named = f"LoRA '{asked['name']}' ({named})"
        why = _because("" if why == NOT_IN_CACHE else why)
        return f"the Hugging Face cache still lacks {named} after its download{why}"

    # LoRAs: their files ----------------------------------------------------

    def _lora_file(self, lora: dict[str, Any]) -> tuple[str | None, str]:
        """The safetensors file of a LoRA, or None and why it is not there: a
        file or a folder ``model`` names, or the file in the Hugging Face
        cache, the one ``weightName`` names or else the only one at the
        top of the repository. Nothing is downloaded (``local_files_only``)."""
        model = str(lora.get("model") or "")
        weight = lora.get("weightName") or None
        if os.path.isabs(model):
            if os.path.isfile(model):
                if not model.endswith(".safetensors"):
                    raise HostError(
                        "unsafe-model",
                        f"LoRA '{_lora_name(lora)}' is not a .safetensors file, and wfpy reads no "
                        f"other kind of weights: {model}",
                        lora=_lora_name(lora),
                    )
                return model, ""
            if not os.path.isdir(model):
                raise HostError(
                    "failed",
                    f"this host has no file or folder for LoRA '{_lora_name(lora)}': {model}",
                    lora=_lora_name(lora),
                )
            return _lora_in(model, weight, lora), ""
        hub = importlib.import_module("huggingface_hub")
        revision = lora.get("revision") or None
        try:
            if weight:
                path = hub.hf_hub_download(
                    model, str(weight), revision=revision, local_files_only=True, token=False
                )
                _drop_pull_note(_hub_cache(), {**lora, "kind": "lora"})
                return str(path), ""
            # The patterns of the download: the hub's look into its cache
            # checks the files of the repository's listing they leave.
            folder = hub.snapshot_download(
                model, revision=revision, local_files_only=True, token=False, **_LORA_PATTERNS
            )
        except Exception as exc:  # noqa: BLE001 - not in the cache: said by the caller
            return None, _not_cached_why(exc, model, revision)
        if not _top_safetensors(str(folder)):
            return None, "the copy in the cache holds no .safetensors file at its top"
        # Whole: a note of a download of it that did not finish is no longer true.
        _drop_pull_note(_hub_cache(), {**lora, "kind": "lora"})
        return _lora_in(str(folder), None, lora), ""

    def loras_missing(self, request: dict[str, Any], host: Host) -> bool:
        self._modules(host)
        return any(self._lora_file(lora)[0] is None for lora in request.get("loras") or [])

    def fetch_loras(self, request: dict[str, Any], job: Job) -> None:
        self._modules(job.host)
        for lora in request.get("loras") or []:
            path, why = self._lora_file(lora)
            if path is not None:
                continue
            name, label = _lora_name(lora), _lora_label(lora)
            if not lora.get("download"):
                raise HostError(
                    "not-cached",
                    f"LoRA '{name}' ({label}) is not in the Hugging Face cache of host "
                    f"'{job.host.name}' ({_hub_cache()}){_because(why)}",
                    lora=name,
                )
            self._download({**lora, "kind": "lora"}, job)
            path, why = self._lora_file(lora)
            if path is None:
                raise HostError(
                    "download-failed",
                    f"the cache of host '{job.host.name}' still lacks LoRA '{name}' ({label}) "
                    f"after its download{_because(why)}",
                    lora=name,
                )

    def pull(self, request: dict[str, Any], job: Job) -> dict[str, Any]:
        return {**super().pull(request, job), "cache": hub_cache_of(os.environ)}

    def _discard(self, asked: dict[str, Any], door: Any) -> dict[str, Any]:
        """With what the download that did not finish had, and wanted."""
        request = _in_a_loads_words(asked)
        kept = _unfinished(hub_cache_of(os.environ), request, any_revision=True)
        return {**super()._discard(asked, door), "discarded": kept}

    # Loading ----------------------------------------------------------------

    def load(self, request: dict[str, Any], job: Job) -> Any:
        host = job.host
        if self._torch is None:
            # Its process was started for a look that needed no library.
            job.send("starting")
            began = time.monotonic()
            self._modules(host)
            self.start_s = time.monotonic() - began
        job.send("building")
        torch, diffusers = self._modules(host)
        label = _model_label(request)
        name = str(request.get("name") or request.get("model") or "")
        kind = str(request.get("kind") or "image")
        if kind not in KIND_EXTS:
            raise HostError("bad-request", f"kind {kind!r} is none of {', '.join(KIND_EXTS)}")
        device = _torch_device(torch, host)
        offload = str(request.get("offload") or "none")
        if offload not in _OFFLOADS:
            raise HostError("bad-request", f"offload {offload!r} is none of {', '.join(_OFFLOADS)}")
        if offload != "none" and not device.startswith("cuda"):
            raise HostError(
                "bad-options",
                f"{label}: offload = {offload!r} needs a CUDA GPU, and host '{host.name}' runs "
                f'on {device}. Set offload = "none" in [models.{name}], or name a CUDA host '
                "for it",
            )
        dtype_name = _dtype_name(str(request.get("dtype") or "auto"), device)
        folder = self._folder(request, job)
        index = _model_index(folder, label)
        _import_classes(diffusers, request, str(index.get("_class_name")), label, host.name)
        components = _check_folder(folder, index, label, diffusers)
        # The class the model names: a video agent loads it, and an image
        # agent is told when it names a video pipeline (no weight read yet).
        named = getattr(diffusers, str(index.get("_class_name")))
        task = str(request.get("task") or "")
        if task not in HUB_TASKS or HUB_TASKS[task][1] != kind:
            task = {"image": "text-to-image", "audio": "text-to-audio"}.get(kind, IMAGE_TO_VIDEO)
        _check_class(diffusers, named.__name__, task, label)
        _check_reference(diffusers, request, folder, index, label)
        _check_packages(host, request, named.__name__, label, index)
        parts = _part_dtypes(request, device, named.__name__, components, label)
        _check_tokenizers(host, folder, index, label)
        variant = str(request.get("variant") or "") or None
        weights_mb = _weights_mb(
            folder, components, variant, _DTYPE_BYTES[dtype_name], _part_bytes(parts)
        )
        if offload == "none":
            # A model with an offload keeps its weights off the device. The
            # room is made, or the load refused, before any weight is read.
            host.make_room(job, weights_mb, torch=torch, device=device)
        if job.cancel.cancelled.is_set():
            raise Cancelled()
        torch_dtype: Any = getattr(torch, dtype_name)
        if parts:
            # diffusers loads a part the dict does not name at float32: the
            # default is always given.
            torch_dtype = {
                "default": torch_dtype,
                **{part: getattr(torch, dtype) for part, dtype in parts.items()},
            }
        kwargs: dict[str, Any] = {
            "torch_dtype": torch_dtype,
            "use_safetensors": True,
            "local_files_only": True,
            "trust_remote_code": False,
        }
        if variant:
            kwargs["variant"] = variant
        # Out of memory is said by the worker (``_load_in_the_worker``).
        passed: tuple[type[BaseException], ...] = (HostError, *_oom_types(torch))
        notes: list[str] = []
        pipe: Any = None
        failed: HostError | None = None
        try:
            if kind in ("video", "audio"):
                pipe = named.from_pretrained(folder, **kwargs)
            else:
                pipe = diffusers.AutoPipelineForText2Image.from_pretrained(folder, **kwargs)
            if kind == "audio":
                _check_sound_cancellable(pipe, label)
            else:
                _check_cancellable(pipe, label)
            pipe.set_progress_bar_config(disable=True)
            if offload == "none":
                pipe.to(device)
            elif offload == "model":
                pipe.enable_model_cpu_offload(device=device)
            elif offload == "sequential":
                pipe.enable_sequential_cpu_offload(device=device)
            else:
                pipe.enable_group_offload(
                    onload_device=torch.device(device), offload_type="leaf_level"
                )
            if request.get("vaeTiling"):
                vae: Any = getattr(pipe, "vae", None)
                if _tiles(vae):
                    vae.enable_tiling()
                else:
                    notes.append(
                        f"vae_tiling: {type(pipe).__name__} has no VAE that tiles; it is not tiled"
                    )
        except passed:
            raise
        except ValueError as exc:
            if kind == "image":
                # AutoPipelineForText2Image knows no text-to-image class for it.
                failed = HostError(
                    "unsupported-pipeline",
                    f"{label}: diffusers has no text-to-image pipeline for it: {exc}",
                )
            else:
                traceback.print_exc()
                failed = HostError("failed", f"{label}: the load raised ValueError: {exc}")
        except Exception as exc:  # noqa: BLE001 - said, once the memory is given back
            traceback.print_exc()
            failed = HostError("failed", f"{label}: the load raised {type(exc).__name__}: {exc}")
        if failed is not None:
            # Here, once the handler has ended: the error's traceback held
            # the load's frames, and the tensors in them, which the worker
            # then gives back to the device.
            pipe = None
            raise failed
        return DiffusersModel(
            host, label, device, dtype_name, offload, pipe, weights_mb, notes, kind, parts
        )

    def describe(self, model: Any) -> dict[str, Any]:
        described: dict[str, Any] = model.describe(self.packages)
        if self.start_s:
            described["engineStartMs"] = int(self.start_s * 1000)
            self.start_s = 0.0
        return described

    # Generating -------------------------------------------------------------

    def generate(
        self,
        model: Any,
        request: dict[str, Any],
        cancel: Request,
        on_step: Callable[[int, int], None],
    ) -> dict[str, Any]:
        if model.kind == "video":
            return self._generate_video(model, request, cancel, on_step)
        if model.kind == "audio":
            return self._generate_audio(model, request, cancel, on_step)
        torch = self._torch
        inputs = {str(role): str(path) for role, path in (request.get("inputs") or {}).items()}
        form = _FORMS.get(frozenset(inputs))
        if form is None:
            raise HostError(
                "bad-options",
                "the diffusers engine takes a reference image, or a reference and a mask, as its "
                f"image inputs, not {', '.join(sorted(inputs))}",
            )
        options = dict(request.get("options") or {})
        unknown = sorted(set(options) - set(_IMAGE_OPTIONS))
        if unknown:
            raise HostError(
                "bad-options",
                f"the diffusers engine takes no option {', '.join(unknown)} for an image; it "
                f"takes {', '.join(_IMAGE_OPTIONS)}",
            )
        outputs = list(request.get("outputs") or [])
        pipe = model.pipeline(self._diffusers, form)
        pil = importlib.import_module("PIL.Image")
        ops = importlib.import_module("PIL.ImageOps")
        images = {role: _open_image(pil, ops, role, path) for role, path in inputs.items()}
        call = _call_arguments(pipe, request, options, images, outputs, model.device, torch)
        _check_size(pipe, options)
        _check_strength(pipe, call, options)
        # A sampler of wfpy's table, or the model's own scheduler with the
        # shift asked: the one a flow-matching model refuses, the other is
        # refused by any other, so that at most one is made.
        # The shift first: it refuses every scheduler that is not flow
        # matching, and `_sampler` every one that is, so at most one is made
        # and neither option is dropped without a word.
        shifted = _shifted(pipe, options)
        sampler = _sampler(self._diffusers, pipe, options) or shifted
        # The LoRAs: each loaded into the model at its first call, kept,
        # turned on for this call at its weight, and off again after it.
        loras = list(request.get("loras") or [])
        files = [self._lora_path(model, lora) for lora in loras]
        _refuse_a_file_named_twice(loras, files)
        attached = [self._attach(model, pipe, lora, path) for lora, path in zip(loras, files)]
        made = [info for _, info in attached if info is not None]
        stepped = [False]

        def step_end(pipeline: Any, step: int, timestep: Any, tensors: dict[str, Any]) -> Any:
            # Called by the pipeline after each step: a cancelled request ends
            # here, before the decode an interrupt flag would still run.
            stepped[0] = True
            total = getattr(pipeline, "num_timesteps", None) or call.get("num_inference_steps") or 0
            on_step(int(step) + 1, int(total))
            return tensors

        call["callback_on_step_end"] = step_end
        oom = _oom_types(torch)
        name = type(pipe).__name__
        failed: HostError | None = None
        # The sampler is this call's: the model's own scheduler is back after
        # it, whether it ends, is cancelled or raises.
        own = pipe.scheduler if sampler is not None else None
        if attached:
            # On just before the call, whose finally turns them off; a
            # failure to turn them on turns them off itself.
            _turn_on(pipe, [adapter for adapter, _ in attached], loras)
        try:
            if sampler is not None:
                pipe.scheduler = sampler
            result = pipe(**call)
        except (Cancelled, HostError):
            # The engine's own cancel, at the end of a step, before the
            # decode: the pipeline is called again as it is (a cancel and
            # then a generation, on a real model: tests/manual).
            raise
        except oom as exc:
            # Said by the worker (``_generate_in_the_worker``).
            _not_called_again(exc)
            raise
        except ValueError as exc:
            if stepped[0]:
                failed = HostError("failed", f"{name} raised ValueError: {exc}", untrusted=True)
            else:
                # Before its first step, a pipeline refuses the options it
                # cannot run: diffusers checks its arguments before any
                # module runs (check_inputs), and the steps a strength
                # leaves after the prompt's encoding, which changes nothing
                # of the model. The model stays loaded: were it left in a
                # bad state all the same, its next call would fail with
                # another error, which releases it.
                failed = HostError("bad-options", f"{name} refused the options: {exc}")
        except Exception as exc:  # noqa: BLE001 - the pipeline is not called again
            traceback.print_exc()
            said = f"{name} raised {type(exc).__name__}: {exc}"
            failed = HostError("failed", said, untrusted=True)
        finally:
            if sampler is not None:
                pipe.scheduler = own
            if attached:
                # Off again, whether the call ended, was cancelled or raised:
                # the next call on the model, of any form, runs without them.
                _turn_off(pipe)
        if failed is not None:
            # Raised once the handler has ended, so that the error, whose
            # traceback holds the call's frames and the tensors in them, is
            # gone when the host releases the model.
            raise failed
        pictures = list(getattr(result, "images", None) or [])
        if len(pictures) != len(outputs):
            raise HostError(
                "failed",
                f"{type(pipe).__name__} made {len(pictures)} images for {len(outputs)} outputs",
            )
        for output, image in zip(outputs, pictures):
            _check_not_blank(image, output, options, model, name)
        steps = getattr(pipe, "num_timesteps", None) or call.get("num_inference_steps")
        png = importlib.import_module("PIL.PngImagePlugin")
        written = [
            _save_image(png, image, output, request, options, model.label, form, steps)
            for output, image in zip(outputs, pictures)
        ]
        reply: dict[str, Any] = {
            "outputs": written,
            "steps": steps,
            "pipeline": name,
        }
        if loras:
            reply["loras"] = [
                {"name": _lora_name(lora), "weight": float(lora.get("weight", 1.0))}
                for lora in loras
            ]
        if made:
            reply["adaptersLoaded"] = made
        unused = _negative_prompt_unused(pipe, request)
        if unused is not None:
            reply["negativePromptUnused"] = unused
        return reply

    def _generate_video(
        self,
        model: DiffusersModel,
        request: dict[str, Any],
        cancel: Request,
        on_step: Callable[[int, int], None],
    ) -> dict[str, Any]:
        """A video for each output port, each a call of the pipeline the model
        names, with the port's seed: text to video, or image to video from
        the reference where the pipeline's call takes an image. A cancel ends
        the generation at the end of a step, or between two ports."""
        torch = self._torch
        inputs = {str(role): str(path) for role, path in (request.get("inputs") or {}).items()}
        pipe = model.pipelines[model.base]
        if set(inputs) - {"reference"}:
            raise HostError(
                "bad-options",
                "the diffusers engine takes one image input for a video, its reference (the first "
                f"frame of an image-to-video model), not {', '.join(sorted(inputs))}",
            )
        if inputs and "image" not in _call_parameters(pipe):
            # A text-to-video model given a reference: its image-to-video
            # form, made of the same modules where its configs allow it.
            pipe = model.pipeline(self._diffusers, "image-to-video")
        name = type(pipe).__name__
        params = _call_parameters(pipe)
        image = params.get("image")
        if image is not None and image.default is python_inspect.Parameter.empty and not inputs:
            raise HostError(
                "bad-options",
                f"{name} makes a video from an image: give the agent an image input, the video's "
                "first frame",
            )
        if request.get("loras"):
            raise HostError(
                "bad-options", f"{_NO_VIDEO_LORA}: remove options['loras'] from the video agent"
            )
        options = dict(request.get("options") or {})
        if "sampler" in options:
            raise HostError("bad-options", f"{_NO_SAMPLER}: remove options['sampler']")
        unknown = sorted(set(options) - set(_VIDEO_OPTIONS))
        if unknown:
            raise HostError(
                "bad-options",
                f"the diffusers engine takes no option {', '.join(unknown)} for a video; it "
                f"takes {', '.join(_VIDEO_OPTIONS)}",
            )
        outputs = list(request.get("outputs") or [])
        if any(str(o.get("ext") or "").lower() == ".mp4" for o in outputs):
            _check_mp4_writer(model.host)
        utils = importlib.import_module("diffusers.utils")
        pil = importlib.import_module("PIL.Image")
        ops = importlib.import_module("PIL.ImageOps")
        images = {role: _open_image(pil, ops, role, path) for role, path in inputs.items()}
        # Every call is made, and so checked, before the first runs.
        calls = [
            _video_call(pipe, request, options, images, output, model.device, torch)
            for output in outputs
        ]
        _check_size(pipe, options, "frames")
        vae = getattr(pipe, "vae", None)
        tiles = _tiles(vae)
        wanted = bool(options.get("vae_tiling", True))
        if wanted and not tiles and "vae_tiling" in options:
            raise HostError(
                "bad-options",
                f"{name} has no VAE that tiles: remove options['vae_tiling']",
            )
        tiled = wanted and tiles
        oom = _oom_types(torch)
        count = len(outputs)
        written: list[dict[str, Any]] = []
        sound_dropped = False
        steps: Any = None
        # The VAE's tiling and the shift's scheduler are this call's: the
        # load's state is back after it.
        held = bool(getattr(vae, "use_tiling", False)) if tiles else False
        shifted = _shifted(pipe, options)
        own = pipe.scheduler if shifted is not None else None
        try:
            _set_tiling(vae, tiles, tiled, name)
            if shifted is not None:
                pipe.scheduler = shifted
            for index, (output, (call, fps, origin)) in enumerate(zip(outputs, calls)):
                if cancel.cancelled.is_set():
                    # Between two ports, as at the end of a step.
                    raise Cancelled()
                began = time.monotonic()
                stepped = [False]

                def step_end(
                    pipeline: Any,
                    step: int,
                    timestep: Any,
                    tensors: dict[str, Any],
                    index: int = index,
                    call: dict[str, Any] = call,
                    stepped: list[bool] = stepped,
                ) -> Any:
                    stepped[0] = True
                    total = int(
                        getattr(pipeline, "num_timesteps", None)
                        or call.get("num_inference_steps")
                        or 0
                    )
                    on_step(index * total + int(step) + 1, total * count)
                    return tensors

                call["callback_on_step_end"] = step_end
                failed: HostError | None = None
                try:
                    result = pipe(**call)
                except (Cancelled, HostError):
                    raise
                except oom as exc:
                    _not_called_again(exc)
                    raise
                except ValueError as exc:
                    if stepped[0]:
                        failed = HostError(
                            "failed", f"{name} raised ValueError: {exc}", untrusted=True
                        )
                    else:
                        failed = HostError("bad-options", f"{name} refused the options: {exc}")
                except Exception as exc:  # noqa: BLE001 - the pipeline is not called again
                    traceback.print_exc()
                    said = f"{name} raised {type(exc).__name__}: {exc}"
                    failed = HostError("failed", said, untrusted=True)
                if failed is not None:
                    # Raised once the handler has ended (the traceback holds
                    # the call's frames and the tensors in them).
                    raise failed
                frames = list((getattr(result, "frames", None) or [[]])[0])
                if getattr(result, "audio", None) is not None:
                    # LTX-2's call gives the sound it made with the video
                    # (`LTX2PipelineOutput.audio`): not kept, and said.
                    sound_dropped = True
                del result
                if not frames:
                    raise HostError("failed", f"{name} made no frame for output {output['port']!r}")
                _check_not_blank_video(frames, output, model, name)
                steps = getattr(pipe, "num_timesteps", None) or call.get("num_inference_steps")
                item = _write_video(utils, pil, frames, output, fps)
                item["fpsFrom"] = origin
                item["ms"] = int((time.monotonic() - began) * 1000)
                written.append(item)
                del frames
        except BaseException:
            # A generation that ends without its every video delivers none:
            # the files of the ports before are taken away.
            for item in written:
                try:
                    os.remove(item["path"])
                except OSError:
                    pass
            raise
        finally:
            _set_tiling(vae, tiles, held, name)
            if shifted is not None:
                pipe.scheduler = own
        agent = (request.get("parameters") or {}).get("instance") or request.get("label")
        reply: dict[str, Any] = {
            **(
                {"soundDropped": {"pipeline": name, "said": _sound_dropped(name, f"{agent}'s")}}
                if sound_dropped
                else {}
            ),
            "outputs": written,
            "steps": steps,
            "pipeline": name,
            "vaeTiling": tiled,
        }
        if not tiles and wanted:
            reply["notes"] = [f"vae_tiling: {name} has no VAE that tiles; it was not tiled"]
        asked = options.get("frames")
        if asked is not None and any(item["framesMade"] != asked for item in written):
            reply["framesAsked"] = int(asked)
            rule = _frames_rule(pipe)
            if rule:
                reply["framesRule"] = rule
        unused = _negative_prompt_unused(pipe, request, calls[0][0] if calls else None)
        if unused is not None:
            reply["negativePromptUnused"] = unused
        return reply

    def _generate_audio(
        self,
        model: DiffusersModel,
        request: dict[str, Any],
        cancel: Request,
        on_step: Callable[[int, int], None],
    ) -> dict[str, Any]:
        """A sound for each output port, each a call of the pipeline the model
        names with the port's seed (``num_waveforms_per_prompt`` 1): its
        length ``options["seconds"]`` (the pipeline's own where not given),
        written from the waveform the call gives at the rate its VAE says.
        A cancel ends it at the end of a step (the call's ``callback``), or
        between two ports; a port's file is written only once every check of
        its sound has passed, and none is left if the generation ends early."""
        torch = self._torch
        pipe = model.pipelines[model.base]
        name = type(pipe).__name__
        if request.get("inputs"):
            raise HostError(
                "bad-options",
                f"{name} makes a sound from text: an audio agent takes no image input",
            )
        if request.get("loras"):
            raise HostError(
                "bad-options", "a sound model takes no LoRA in this version of wfpy: remove "
                "options['loras'] from the audio agent",
            )  # fmt: skip
        options = dict(request.get("options") or {})
        unknown = sorted(set(options) - set(_AUDIO_OPTIONS))
        if unknown:
            raise HostError(
                "bad-options",
                f"the diffusers engine takes no option {', '.join(unknown)} for a sound; it "
                f"takes {', '.join(_AUDIO_OPTIONS)}",
            )
        outputs = list(request.get("outputs") or [])
        _check_sound_writer(model.host, outputs)
        # Every call is made, and so checked, before the first runs.
        calls = [
            _audio_call(pipe, request, options, output, model.device, torch) for output in outputs
        ]
        _check_sound_length(pipe, name, options)
        rate = _sampling_rate(pipe)
        # The shift's scheduler is this generation's: the model's own comes
        # back after it, however it ends.
        shifted = _shifted(pipe, options)
        own = pipe.scheduler if shifted is not None else None
        if shifted is not None:
            pipe.scheduler = shifted
        oom = _oom_types(torch)
        count = len(outputs)
        written: list[dict[str, Any]] = []
        steps: Any = None
        try:
            for index, (output, call) in enumerate(zip(outputs, calls)):
                if cancel.cancelled.is_set():
                    raise Cancelled()
                began = time.monotonic()
                stepped = [False]
                total = int(
                    call.get("num_inference_steps") or _default_of(pipe, "num_inference_steps") or 0
                )

                def callback(
                    step: int,
                    timestep: Any,
                    latents: Any,
                    index: int = index,
                    total: int = total,
                    stepped: list[bool] = stepped,
                ) -> None:
                    # The pipeline's older callback, after each step: a
                    # cancel raises here, before the decode.
                    stepped[0] = True
                    on_step(index * total + int(step) + 1, total * count)

                if "callback_on_step_end" in _call_parameters(pipe):

                    def step_end(
                        pipeline: Any, step: int, timestep: Any, tensors: dict[str, Any],
                        callback: Any = callback,
                    ) -> Any:  # fmt: skip
                        callback(step, timestep, None)
                        return tensors

                    call["callback_on_step_end"] = step_end
                else:
                    call["callback"] = callback
                    call["callback_steps"] = 1
                failed: HostError | None = None
                try:
                    result = pipe(**call)
                except (Cancelled, HostError):
                    raise
                except oom as exc:
                    _not_called_again(exc)
                    raise
                except ValueError as exc:
                    if stepped[0]:
                        failed = HostError(
                            "failed", f"{name} raised ValueError: {exc}", untrusted=True
                        )
                    else:
                        failed = HostError("bad-options", f"{name} refused the options: {exc}")
                except Exception as exc:  # noqa: BLE001 - the pipeline is not called again
                    traceback.print_exc()
                    said = f"{name} raised {type(exc).__name__}: {exc}"
                    failed = HostError("failed", said, untrusted=True)
                if failed is not None:
                    raise failed
                audios = getattr(result, "audios", None)
                del result
                if audios is None or len(audios) < 1:
                    raise HostError("failed", f"{name} made no sound for output {output['port']!r}")
                sound = _sound_samples(audios[0], output, name, torch)
                del audios
                _check_sound(sound, output, model, name, rate)
                steps = getattr(pipe, "num_timesteps", None) or total or None
                item = _write_sound(
                    sound, rate, output, request, options, model.label, steps,
                    cancel.cancelled.is_set,
                )  # fmt: skip
                item["ms"] = int((time.monotonic() - began) * 1000)
                written.append(item)
                del sound
        except BaseException:
            # A generation that ends without its every sound delivers none.
            for item in written:
                try:
                    os.remove(item["path"])
                except OSError:
                    pass
            raise
        finally:
            if shifted is not None:
                pipe.scheduler = own
        reply: dict[str, Any] = {"outputs": written, "steps": steps, "pipeline": name}
        unused = _negative_prompt_unused(pipe, request, calls[0] if calls else None)
        if unused is not None:
            reply["negativePromptUnused"] = unused
        return reply

    def release(self, model: Any) -> None:
        model.pipelines.clear()
        model.adapters.clear()

    def _lora_path(self, model: DiffusersModel, lora: dict[str, Any]) -> str:
        """The file of a call's LoRA, checked before any is loaded."""
        name, label = _lora_name(lora), _lora_label(lora)
        weight = lora.get("weight", 1.0)
        if isinstance(weight, bool) or not isinstance(weight, (int, float)):
            raise HostError("bad-request", f"LoRA '{name}': a weight is a number, not {weight!r}")
        path, why = self._lora_file(lora)
        if path is None:
            # Fetched by the load, and gone since.
            raise HostError(
                "not-cached",
                f"LoRA '{name}' ({label}) is not in the Hugging Face cache of host "
                f"'{model.host.name}' ({_hub_cache()}){_because(why)}",
                lora=name,
            )
        return path

    def _attach(
        self, model: DiffusersModel, pipe: Any, lora: dict[str, Any], path: str
    ) -> tuple[str, dict[str, Any] | None]:
        """The adapter name of a LoRA in ``model``, loaded first if it is not
        (under the model's lock: the generation holds it), and what its load
        took, or None when it was loaded already. The adapter goes into the
        modules the model's pipelines share (``from_pipe``), so one load
        serves every form. A LoRA that does not fit the model, whole, is
        refused (``lora-mismatch``), the model kept without it."""
        torch = self._torch
        started = time.monotonic()
        name, label = _lora_name(lora), _lora_label(lora)
        adapter = _adapter_name(path)
        if adapter in model.adapters:
            return adapter, None
        if not callable(getattr(pipe, "load_lora_weights", None)):
            raise HostError(
                "unsupported-pipeline",
                f"{type(pipe).__name__} takes no LoRA: diffusers has no LoRA loader for it; "
                "remove options['loras']",
                lora=name,
            )
        if importlib.util.find_spec("peft") is None:
            lacks = InParts(
                ("", f"host '{model.host.name}' ({sys.executable}): "),
                ("reason", "diffusers loads a LoRA through peft, which is not installed for this "
                 "interpreter"),
                ("", ": "),
                ("fix", "install peft (wfpy is tested with peft 0.22) in it, or remove "
                 "options['loras']"),
                case="lora", packages=["peft"], python=_this_python(), command=_pip(["peft"]),
            )  # fmt: skip
            raise HostError("engine-missing", lacks)
        mb = _tensor_bytes(path, _DTYPE_BYTES.get(model.dtype, 4)) // _MIB
        table = _name_of(model)
        if model.offload == "none":
            # Inside the model's own generation: an idle model may be
            # released for it, and none is waited for.
            model.host.make_room(
                None,
                mb,
                torch=torch,
                device=model.device,
                owner=model,
                what=f"loading LoRA '{name}' into '{table}'",
                advice="Remove the LoRA from options['loras'], or give the host more memory.",
            )
        said = _LibraryWarnings()
        failed: HostError | None = None
        try:
            with said:
                pipe.load_lora_weights(
                    os.path.dirname(path),
                    weight_name=os.path.basename(path),
                    adapter_name=adapter,
                    use_safetensors=True,
                    local_files_only=True,
                )
        except _oom_types(torch) as exc:
            failed = HostError(
                "out-of-memory",
                _oom_message(model.host, model.device, "loading a LoRA into", table, exc, model),
                untrusted=True,
                lora=name,
            )
        except Exception as exc:  # noqa: BLE001 - the library's refusal of the file
            traceback.print_exc()
            if type(exc).__name__ == "NoMatchingPeftModuleError":
                # Its message lists every layer of the file.
                why = (
                    f"none of the {_lora_layers(path) or 'named'} layers it has weights for is "
                    "in the model (peft's NoMatchingPeftModuleError), so it is a LoRA of "
                    "another kind of model"
                )
            else:
                why = f"diffusers refused it with {type(exc).__name__}: {_refusal(exc)}"
            failed = HostError(
                "lora-mismatch",
                f"LoRA '{name}' does not fit model '{table}' ({type(pipe).__name__}): "
                f"{why.rstrip('.')}. "
                f"The LoRA is {label}",
                lora=name,
            )
        if failed is None and _holds(pipe, adapter):
            # Every layer the file has weights for must have taken them:
            # diffusers loads the layers whose names the model has, and only
            # warns of the others (a LoRA of another model of the family).
            layers = _lora_layers(path)
            placed = _layers_holding(pipe, adapter)
            if placed < layers or said.unplaced or said.unfilled:
                failed = HostError(
                    "lora-mismatch",
                    f"LoRA '{name}' does not fit model '{table}' ({type(pipe).__name__}) whole: "
                    f"{_placed(placed, layers, said)}, so it would act in part; it is a LoRA of "
                    f"another model. The LoRA is {label}",
                    lora=name,
                )
        elif failed is None:
            failed = HostError(
                "lora-mismatch",
                f"LoRA '{name}' does not fit model '{table}' "
                f"({type(pipe).__name__}): no layer of the model takes a weight of it"
                + (
                    f" (diffusers found no key of its {' or '.join(said.parts)})"
                    if said.parts
                    else ""
                )
                + f", so it is a LoRA of another kind of model. The LoRA is {label}",
                lora=name,
            )
        if failed is not None:
            # diffusers takes out what it put in of an adapter it could not
            # load; what another of the model's parts took is taken out here.
            # The model is kept, as it was, unless that fails too.
            try:
                if _holds(pipe, adapter):
                    pipe.delete_adapters([adapter])
                if model.adapters:
                    # The ones loaded before stay off, whatever the load and
                    # its undoing set.
                    pipe.disable_lora()
            except Exception:  # noqa: BLE001 - said by the error raised
                traceback.print_exc()
                failed.untrusted = True
            if not failed.untrusted:
                failed.message = (
                    failed.message.rstrip(".") + ". The model is kept, without the LoRA"
                )
            raise failed
        _turn_off(pipe)
        model.adapters[adapter] = {"name": name, "path": path, "mb": mb}
        model.weights_mb += mb
        if model.offload == "none":
            model.device_weights_mb += mb
        # The model's own from now on, not what this generation adds.
        model.host.measure_from_now()
        load_ms = int((time.monotonic() - started) * 1000)
        return adapter, {"name": name, "loadMs": max(1, load_ms), "weightsMb": mb}

    def estimate(self, request: dict[str, Any], host: Host) -> dict[str, Any]:
        """The weights a load would put on the device, read from the files of
        the model in the cache at the dtype it would load at, as the load's
        own check reads them: nothing is loaded, and nothing downloaded."""
        label = _model_label(request)
        try:
            torch, _ = self._modules(host)
            device = _torch_device(torch, host)
            model = str(request.get("model") or "")
            if os.path.isabs(model):
                if not os.path.isdir(model):
                    return {"weightsMb": None, "why": f"the folder {model} does not exist"}
                folder: str | None = model
            else:
                folder, why = self._cached(request)
                if folder is None:
                    return {
                        "weightsMb": None,
                        "cached": False,
                        "why": f"not in the host's Hugging Face cache ({why})",
                    }
            index = _model_index(str(folder), label)
            _check_reference(self._diffusers, request, str(folder), index, label)
            _check_packages(host, request, str(index.get("_class_name")), label, index)
            dtype = _dtype_name(str(request.get("dtype") or "auto"), device)
            components = list(_components(index))
            parts = _part_dtypes(
                request, device, str(index.get("_class_name")), components, label
            )
        except HostError as exc:
            return {"weightsMb": None, "why": exc.message}
        variant = str(request.get("variant") or "") or None
        weights = _weights_mb(
            str(folder), components, variant, _DTYPE_BYTES[dtype], _part_bytes(parts)
        )
        said = {"weightsMb": weights, "cached": True, "device": device, "dtype": dtype}
        if parts:
            said["dtypeParts"] = parts
        return said


def _missing_message(host: Host, missing: list[str]) -> InParts:
    version = ".".join(str(part) for part in sys.version_info[:2])
    names = ", ".join(missing)
    are = "is" if len(missing) == 1 else "are"
    who = f"host '{host.name}' ({sys.executable}, Python {version}): "
    where = f"[hosts.{host.name}] python ="
    if sys.version_info < (3, 11):
        # Nothing to install here helps: the Python is the reason.
        return InParts(
            ("", who),
            ("reason", "the diffusers engine needs Python 3.11 or newer, and this host runs on "
             f"Python {version}, without {names}."),
            ("", " "),
            ("fix", f"Name, in {where}, an interpreter of Python 3.11 or newer with diffusers "
             "and the PyTorch build for this GPU"),
            case="python-too-old", packages=missing, python=_this_python(),
        )  # fmt: skip
    return InParts(
        ("", who),
        ("reason", f"the diffusers engine needs {names}, which {are} not installed for this "
         "interpreter."),
        ("", " "),
        ("fix", f"Name an interpreter with diffusers and the PyTorch build for this GPU in {where} "
         "(Python 3.11 or newer), or install them for this one: PyTorch from "
         "https://pytorch.org, then wfpy[local] (or diffusers transformers accelerate "
         "safetensors Pillow, where wfpy is not installed)"),
        case="libraries", packages=missing, python=_this_python(),
        # Which PyTorch depends on the GPU: no one line installs it.
        command=None if "torch" in missing else _pip(missing),
    )  # fmt: skip


def _part_refusal(pipeline: str, part: str, name: str) -> str:
    """Why ``part`` of a pipeline of the class ``pipeline`` takes no dtype
    of its own (`PART_DTYPES`), and what the table writes instead."""
    takes = sorted(PART_DTYPES.get(pipeline, {}))
    can = (
        f"of its parts only {', '.join(takes)} can have a dtype of its own"
        if takes
        else "none of its parts can have a dtype of its own"
    )
    return (
        f"the table sets a dtype for the part '{part}', but this model cannot run that part "
        f"at a dtype of its own. Give the model one dtype instead (dtype = \"bfloat16\" in "
        f"[models.{name}]). Detail: {pipeline} does not cast between its {part} and the next "
        f"part, so a part at another dtype fails at the first call or is cast back; {can}."
    )


def _part_dtypes(
    request: dict[str, Any],
    device: str,
    pipeline: str,
    components: list[str] | None,
    label: str,
) -> dict[str, str]:
    """The dtype of each part the table's ``dtype`` names beside its
    ``default`` (``dtypeParts``), resolved for ``device``; refused
    (``bad-options``), before any weight is read, for a part the pipeline
    has not (``components``, where known) or one its class does not cast to
    (`PART_DTYPES`)."""
    parts = request.get("dtypeParts") or {}
    if not isinstance(parts, dict):
        raise HostError("bad-request", "dtypeParts is not an object")
    name = str(request.get("name") or request.get("model") or "")
    resolved: dict[str, str] = {}
    for part, value in sorted(parts.items()):
        if components is not None and part not in components:
            raise HostError(
                "bad-options",
                f"{label}: the table sets a dtype for the part {part!r}, but this model has no "
                f"part {part!r}. Its parts are: {', '.join(sorted(components))}.",
            )
        if part not in PART_DTYPES.get(pipeline, {}):
            raise HostError("bad-options", f"{label}: {_part_refusal(pipeline, part, name)}")
        resolved[part] = _dtype_name(str(value), device)
    return resolved


def _dtype_name(dtype: str, device: str) -> str:
    """The table's dtype; ``auto`` is float32 on the CPU and float16 on a GPU."""
    if dtype == "auto":
        return "float32" if device == "cpu" else "float16"
    if dtype not in _DTYPE_BYTES:
        raise HostError(
            "bad-request", f"dtype {dtype!r} is none of auto, {', '.join(_DTYPE_BYTES)}"
        )
    return dtype


def _hub_kwargs(request: dict[str, Any], *, token: Any) -> dict[str, Any]:
    """What a look into the cache or a download is asked with: safetensors
    only, no code of the model's own, and a token only when given."""
    kwargs: dict[str, Any] = {
        "revision": request.get("revision") or None,
        "use_safetensors": True,
        "trust_remote_code": False,
        "token": token,
    }
    if request.get("variant"):
        kwargs["variant"] = request.get("variant")
    return kwargs


#: What diffusers 0.43 says when it refuses a model for wfpy's own reasons:
#: weights that are not all safetensors (``use_safetensors=True``), and code
#: of the model's own (``trust_remote_code=False``). Matched as they are
#: written, since a message of the hub may name a safetensors file for
#: another reason (an incomplete snapshot lists the files it lacks).
_NO_SAFETENSORS = "Could not find the necessary `safetensors` weights"
_REMOTE_CODE = "Pass `trust_remote_code=True`"


def _download_failure(
    exc: BaseException, request: dict[str, Any] | None = None
) -> tuple[str, str | InParts]:
    """The error code and message of a failed download or look into the
    cache: a model without safetensors weights, or one that asks for code of
    its own, is unsafe; a gated one whose files the hub refused is
    ``no-access``, in words that say what to do (`gated_said`); anything
    else is the download's failure, with what caused it (the network's
    error, which diffusers chains)."""
    text = f"{type(exc).__name__}: {exc}"
    if request is not None and _gated(exc):
        said = gated_said(str(request.get("model")), request.get("tokenEnv"), request=request)
        return "no-access", said.with_detail(_first_line(exc))
    cause = exc.__cause__ or exc.__context__
    if cause is not None and str(cause) and str(cause) not in text:
        text += f" (because of {type(cause).__name__}: {cause})"
    if _NO_SAFETENSORS in str(exc):
        return (
            "unsafe-model",
            "the model has no safetensors weights for each of its parts, and wfpy reads no other: "
            + text,
        )
    if _REMOTE_CODE in str(exc):
        return (
            "unsafe-model",
            f"the model asks to run code of its own, which wfpy never does: {text}",
        )
    return "download-failed", f"the download failed: {text}"


#: The files of a LoRA's repository a download fetches when its table names
#: no ``weight_name``: the .safetensors files at its top, which the engine
#: chooses among (``_lora_in``).
_LORA_PATTERNS: dict[str, Any] = {"allow_patterns": ["*.safetensors"], "ignore_patterns": ["*/*"]}


def _not_cached_said(exc: BaseException, request: dict[str, Any]) -> str:
    """Why a model is not in the cache, in wfpy's words, the same as the
    check's fast path where the library found it so: the hub's own text
    ("outgoing traffic has been disabled ... pass 'local_files_only=False'")
    is advice to the code that called it, which a person cannot follow.
    An error of another kind (a name the hub refuses) is said as it is."""
    model = str(request.get("model") or "")
    if not isinstance(exc, FileNotFoundError):
        return f"{type(exc).__name__}: {_first_line(exc)}"
    incomplete = re.search(r"\bis incomplete: (.+)", _first_line(exc))
    if incomplete:
        # The hub's listing of the snapshot names files it lacks (its
        # ``IncompleteSnapshotError``): a download that did not finish.
        return f"the copy in the cache is incomplete: {incomplete.group(1)}"
    folder = _repo_folder(_hub_cache(), model)
    if not os.path.isdir(folder):
        return f"the cache has no folder of it ({folder})"
    other = _not_cached_why(exc, model, request.get("revision"), "model's")
    return other or f"the cache has no copy of this revision of it ({folder})"


def _not_cached_why(exc: BaseException, model: str, revision: Any, whose: str = "LoRA's") -> str:
    """What a message adds to "not in the cache" for a LoRA the hub's look
    into its cache did not find: nothing when the cache has no copy of its
    repository (the hub's own words say only that it looked offline), the
    revisions the cache holds when it has another, and the hub's error
    when the look failed for another reason (a name the hub refuses)."""
    if not isinstance(exc, FileNotFoundError):
        return f"{type(exc).__name__}: {_first_line(exc)}"
    repo = _repo_folder(_hub_cache(), model)
    try:
        snapshots = sorted(os.listdir(os.path.join(repo, "snapshots")))
    except OSError:
        return ""
    ref = str(revision) if revision else "main"
    try:
        with open(os.path.join(repo, "refs", ref), encoding="utf-8") as named:
            commit = named.read().strip()
    except (OSError, ValueError):
        commit = ""
    if not snapshots or ref in snapshots or commit in snapshots:
        # The revision asked is the one held, without the file (a download
        # that did not finish): nothing to add.
        return ""
    held = ", ".join(name[:7] for name in snapshots)
    wanted = str(revision)[:7] if revision else "main"
    return (
        f"it holds revision {held} of {model}, not {wanted}: name the revision it holds in "
        f"the {whose} table, or pull this one"
    )


def _because(why: str) -> str:
    return f": {why}" if why else ""


def _top_safetensors(folder: str) -> list[str]:
    try:
        names = sorted(os.listdir(folder))
    except OSError:
        return []
    return [
        n for n in names if n.endswith(".safetensors") and os.path.isfile(os.path.join(folder, n))
    ]


def _lora_in(folder: str, weight: Any, lora: dict[str, Any]) -> str:
    """The LoRA's file in ``folder``: ``weight``, or the only .safetensors
    file at its top; refused when there is none or several to choose among."""
    name = _lora_name(lora)
    if weight:
        path = os.path.join(folder, str(weight))
        if not os.path.isfile(path):
            raise HostError("failed", f"LoRA '{name}' has no file {weight} in {folder}", lora=name)
        return path
    safe = _top_safetensors(folder)
    if len(safe) == 1:
        return os.path.join(folder, safe[0])
    if safe:
        raise HostError(
            "bad-options",
            f"LoRA '{name}' has {len(safe)} .safetensors files at its top ({', '.join(safe)}). "
            f"Name one with weight_name in its [loras.{name}] table. They are in {folder}",
            lora=name,
        )
    others = [n for n in sorted(os.listdir(folder)) if n.endswith(_WEIGHT_EXTS)]
    if others:
        raise HostError(
            "unsafe-model",
            f"LoRA '{name}' has no .safetensors file, and wfpy reads no other kind of weights. "
            f"{folder} holds {', '.join(others)}",
            lora=name,
        )
    raise HostError(
        "failed",
        f"LoRA '{name}' has no .safetensors file at its top. Name its file with weight_name in "
        f"its [loras.{name}] table. The folder is {folder}",
        lora=name,
    )


def _name_of(model: DiffusersModel) -> str:
    for entry in model.host.loaded_entries():
        if entry.model is model:
            return str(entry.name)
    return model.label


def _hub_cache() -> str:
    """The Hugging Face cache this host reads and downloads into, as the hub
    finds it (``HF_HUB_CACHE``, ``HF_HOME``); diffusers needs the hub, so it
    is there once the engine's packages are."""
    constants = importlib.import_module("huggingface_hub.constants")
    return str(constants.HF_HUB_CACHE)


def _read_ref(repo: str, ref: str) -> str | None:
    try:
        with open(os.path.join(repo, "refs", ref), encoding="utf-8") as fp:
            return fp.read().strip()
    except (OSError, ValueError):
        return None


def _folder_size(folder: str) -> tuple[int, int]:
    count = size = 0
    for root, _dirs, names in os.walk(folder, followlinks=True):
        for name in names:
            try:
                size += os.stat(os.path.join(root, name)).st_size
                count += 1
            except OSError:
                pass
    return count, size


def _last_json(out: bytes) -> dict[str, Any]:
    for line in reversed(out.decode("utf-8", "replace").splitlines()):
        try:
            answer = json.loads(line)
        except ValueError:
            continue
        if isinstance(answer, dict):
            return answer
    return {}


def _plain(text: Any) -> str:
    """A name a model's files give (a class, a library, a component, a file
    name), as an error says it: as written where every character prints,
    else with its escapes shown (``repr``), so that no control sequence of
    a publisher's reaches a terminal through wfpy's words."""
    text = str(text)
    return text if text.isprintable() else repr(text)


def _model_index(folder: str, label: str, where: str | None = None) -> dict[str, Any]:
    """A model's ``model_index.json``, refused (``failed``) where none can be
    read or it is not an object; ``where`` names the folder in the words
    (``inspect`` reads a repository's through a folder of its own)."""
    where = where or folder
    try:
        with open(os.path.join(folder, "model_index.json"), encoding="utf-8") as fp:
            index = json.load(fp)
    except (OSError, ValueError, RecursionError) as exc:
        why = "it nests deeper than JSON is read" if isinstance(exc, RecursionError) else exc
        raise HostError(
            "failed", f"{label}: no model_index.json can be read in {where}: {why}"
        ) from None
    if not isinstance(index, dict):
        raise HostError("failed", f"{label}: model_index.json is not an object, in {where}")
    return index


def _components(index: dict[str, Any]) -> dict[str, tuple[Any, Any]]:
    """The components a pipeline's ``model_index.json`` lists, each with its
    library and class; ``[null, null]`` is a component left out."""
    found = {}
    for key, value in index.items():
        if key.startswith("_") or not isinstance(value, list) or len(value) != 2:
            continue
        if value[0] is None and value[1] is None:
            continue
        found[key] = (value[0], value[1])
    return found


#: The files of each component of a model, by its folder's name: None for
#: a component with no folder. A folder's on the disk (`_listing_of`), or a
#: repository's on the hub (`_hub_listing`), so that one check reads both.
Listing = Callable[[str], "list[str] | None"]


def _listing_of(folder: str) -> Listing:
    def names(component: str) -> list[str] | None:
        try:
            return os.listdir(os.path.join(folder, component))
        except OSError:
            return None

    return names


def _weights_among(names: list[str] | None) -> tuple[list[str], list[str]]:
    """A component's safetensors files, and its weight files of other kinds."""
    safe = sorted(n for n in names or [] if n.endswith(".safetensors"))
    other = sorted(
        n for n in names or [] if n.endswith(_WEIGHT_EXTS) and not n.endswith(".safetensors")
    )
    return safe, other


def _weights_of(folder: str, component: str) -> tuple[list[str], list[str]]:
    """A component's safetensors files, and its weight files of other kinds."""
    return _weights_among(_listing_of(folder)(component))


def _is_model(folder: str, component: str) -> bool:
    """A component with a ``config.json`` is a model, which has weights; a
    scheduler, a tokenizer or a feature extractor has its own config file."""
    return os.path.isfile(os.path.join(folder, component, "config.json"))


def _missing_weights(folder: str, index: dict[str, Any]) -> list[str]:
    """The components of the folder that are not all there: a folder that is
    missing, or a model's without a weight file. A download stopped before
    its end leaves such a folder."""
    return _missing_among(_listing_of(folder), index)


def _missing_among(listing: Listing, index: dict[str, Any]) -> list[str]:
    missing = []
    for component in _components(index):
        names = listing(component)
        if names is None:
            missing.append(component)
        elif "config.json" in names and not any(_weights_among(names)):
            missing.append(component)
    return missing


def _check_folder(folder: str, index: dict[str, Any], label: str, diffusers: Any) -> list[str]:
    """Refuse a model wfpy would not load as it is (``unsafe-model``): one
    whose pipeline or components are classes that diffusers and transformers
    do not define, which only code of the model's own would, or one with
    weights that are not safetensors (`_not_safetensors`: pickle's, which
    can run code, or another kind wfpy does not read). A model whose
    parts are not all there is not loaded either. The components to load."""
    return _check_listing(_listing_of(folder), index, label, diffusers, folder)


def _check_listing(
    listing: Listing, index: dict[str, Any], label: str, diffusers: Any, where: str
) -> list[str]:
    """`_check_folder` of a model's files as ``listing`` gives them: those of
    a folder, or of a repository on the hub (``wfpy models inspect``), whose
    weights are not fetched to be checked; ``where`` names it."""
    components = _check_classes(index, label, diffusers)
    unsafe = []
    files: list[str] = []
    for component in components:
        safe, other = _weights_among(listing(component))
        if other and not safe:
            unsafe.append(f"{_plain(component)} ({', '.join(_plain(o) for o in other)})")
            files += other
    if unsafe:
        raise HostError(
            "unsafe-model",
            f"{label}: the weights of {'; '.join(unsafe)} are not safetensors"
            + _not_safetensors(files),
        )
    missing = _missing_among(listing, index)
    if missing:
        raise HostError(
            "failed",
            f"{label}: weights are missing for {', '.join(map(_plain, missing))}, in {where}",
        )
    return list(components)


#: The weight files only pickle reads (PyTorch's, and a pickle file), by
#: their extension; and the other kinds a weight file's extension names.
_PICKLE_EXTS = (".bin", ".pt", ".pth", ".ckpt", ".pkl")
_OTHER_KINDS = {".gguf": "GGUF", ".onnx": "ONNX", ".msgpack": "Flax", ".h5": "Keras HDF5"}


def _not_safetensors(files: list[str]) -> str:
    """Why weights that are not safetensors are refused, from what they
    are: pickle's, which can run code as it reads them; or another kind,
    named where the extension says it, which wfpy does not read either."""
    pickled = [f for f in files if f.endswith(_PICKLE_EXTS)]
    kinds = sorted(
        {kind for f in files for ext, kind in _OTHER_KINDS.items() if f.endswith(ext)}
    )
    said = ", and wfpy reads safetensors and no other kind"
    if kinds:
        said = f" but {' and '.join(kinds)}" + said
    if pickled:
        said += (
            ", since only pickle reads them"
            if len(pickled) == len(files)
            else f"; only pickle reads {', '.join(map(_plain, pickled))}"
        )
    return said


def _check_classes(index: dict[str, Any], label: str, diffusers: Any) -> dict[str, tuple[Any, Any]]:
    """The part of `_check_folder` that reads ``model_index.json`` alone:
    the pipeline and each component a class that diffusers or transformers
    defines (``unsafe-model``). The components."""
    pipeline = index.get("_class_name")
    version = getattr(diffusers, "__version__", "")
    if not isinstance(pipeline, str) or not isinstance(getattr(diffusers, pipeline, None), type):
        raise HostError(
            "unsafe-model",
            f"{label}: diffusers {version} has no pipeline {pipeline!r}, which the model's "
            "model_index.json names. wfpy runs no code that comes with a model "
            "(trust_remote_code is never set)",
        )
    components = _components(index)
    for component, (library, cls) in components.items():
        known = isinstance(library, str) and (
            library in ("diffusers", "transformers") or _pipeline_module(library)
        )
        if not known or (
            library == "diffusers" and not isinstance(getattr(diffusers, str(cls), None), type)
        ):
            raise HostError(
                "unsafe-model",
                f"{label}: neither diffusers nor transformers has {_plain(f'{library}.{cls}')}, "
                f"which the model's model_index.json names for {_plain(component)}. wfpy runs no "
                "code that comes with a model (trust_remote_code is never set)",
            )
    return components


def _pipeline_module(library: str) -> bool:
    """Whether ``library`` names a module of ``diffusers.pipelines``, as a
    component of a pipeline that diffusers defines may (a safety checker of
    ``stable_diffusion``)."""
    if not re.fullmatch(r"[A-Za-z_]\w*", library):
        return False
    try:
        return importlib.util.find_spec(f"diffusers.pipelines.{library}") is not None
    except (ImportError, ValueError):
        return False


def _variant_of(name: str) -> str | None:
    """The variant a weight file is of: ``fp16`` of
    ``diffusion_pytorch_model.fp16.safetensors``, its shards included."""
    stem = re.sub(r"-\d{5}-of-\d{5}", "", name[: -len(".safetensors")])
    parts = stem.split(".")
    return parts[1] if len(parts) > 1 else None


def _weights_mb(
    folder: str,
    components: list[str],
    variant: str | None,
    itemsize: int,
    parts: dict[str, int] | None = None,
) -> int:
    """The memory the weights a load reads take once loaded, in MiB: their
    tensors' sizes, from each safetensors header, at the loaded dtype, a
    part's own where ``parts`` gives it (its bytes an element)."""
    total = 0
    for component in components:
        safe, _ = _weights_of(folder, component)
        size = (parts or {}).get(component, itemsize)
        for name in _chosen_weights(safe, variant):
            total += _tensor_bytes(os.path.join(folder, component, name), size)
    return int(round(total / _MIB))


def _part_bytes(parts: dict[str, str]) -> dict[str, int]:
    """The bytes an element of each part's dtype."""
    return {part: _DTYPE_BYTES[dtype] for part, dtype in parts.items()}


def _chosen_weights(safe: list[str], variant: str | None) -> list[str]:
    """The safetensors files of a component a load reads: the variant's,
    where it has them, else those of no variant."""
    chosen = [n for n in safe if _variant_of(n) == variant] if variant else []
    return chosen or [n for n in safe if _variant_of(n) is None]


#: The bytes of one element of each floating type a safetensors header
#: names, and of each dtype a table may ask for.
_FLOAT_BYTES = {"F64": 8, "F32": 4, "F16": 2, "BF16": 2}
_DTYPE_BYTES = {"float32": 4, "float16": 2, "bfloat16": 2}
_HEADER_LIMIT = 100 * _MIB


def _safetensors_header(path: str) -> dict[str, Any]:
    """A safetensors file's header, its ``__metadata__`` left out."""
    with open(path, "rb") as fp:
        (length,) = struct.unpack("<Q", fp.read(8))
        if length > _HEADER_LIMIT:
            raise ValueError(f"a header of {length} bytes")
        header = json.loads(fp.read(length))
    if not isinstance(header, dict):
        raise ValueError("a header that is not a JSON object")
    header.pop("__metadata__", None)
    return header


#: The ends of the key of a LoRA's down matrix, one for each layer it has
#: weights for, in the forms diffusers reads: kohya's, diffusers' older one
#: and peft's.
_DOWN_KEYS = (".lora_down.weight", ".lora.down.weight", ".lora_A.weight")


def _lora_layers(path: str) -> int:
    """How many layers a LoRA file has weights for: its down matrices. 0
    for a file of another form (LoKr, LoHa), which only diffusers' warnings
    then speak for."""
    try:
        return sum(1 for key in _safetensors_header(path) if key.endswith(_DOWN_KEYS))
    except (OSError, ValueError, struct.error):
        return 0


def _tensor_bytes(path: str, itemsize: int) -> int:
    """The bytes of a safetensors file's tensors at ``itemsize`` bytes an
    element for the floating ones; the file's size where its header cannot
    be read."""
    try:
        return _header_bytes(_safetensors_header(path), itemsize)
    except (OSError, ValueError, KeyError, TypeError, struct.error):
        try:
            return os.path.getsize(path)
        except OSError:
            return 0


def _header_bytes(header: dict[str, Any], itemsize: int) -> int:
    """The bytes of the tensors a safetensors header lists (``dtype``,
    ``data_offsets``) once loaded at ``itemsize`` bytes an element for the
    floating ones: what a load counts of a file in the cache and
    ``inspect`` of a file on the hub."""
    total = 0
    for tensor in header.values():
        start, end = tensor["data_offsets"]
        stored = _FLOAT_BYTES.get(tensor["dtype"])
        total += (end - start) * itemsize // stored if stored else end - start
    return int(total)


def _not_called_again(exc: Any) -> None:
    """Mark an out-of-memory error the pipeline's own call raised, as a
    ``HostError`` is (``untrusted``): the host releases the model. One raised
    elsewhere in a generation (an output's writing) says nothing of the
    pipeline, and the model is kept."""
    exc.untrusted = True


class ClassRefused(HostError):
    """A load's refusal of the class a model names, for what an agent asks
    of it (`_check_class`), with what a check says of it: its ``kind``
    (``inputs``, ``task``) and its facts (``refusedAtLoadParts``), the
    ``case`` first."""

    def __init__(self, message: str, case: str, kind: str = "task", **facts: Any) -> None:
        super().__init__("unsupported-pipeline", message)
        self.kind = kind
        self.facts: dict[str, Any] = {"case": case, **facts}


def _check_cancellable(pipe: Any, label: str) -> None:
    """Refuse a pipeline that cannot be cancelled between its steps: its
    call takes no ``callback_on_step_end``."""
    if "callback_on_step_end" not in _call_parameters(pipe):
        raise ClassRefused(
            f"{label}: {_class_name(pipe)} takes no callback_on_step_end, so a generation "
            "could not be cancelled between its steps, and wfpy runs only pipelines that can be",
            "not-cancellable",
        )


def _check_sound_cancellable(pipe: Any, label: str) -> None:
    """Refuse a sound pipeline that cannot be cancelled between its steps:
    its call takes neither ``callback_on_step_end`` nor the older
    ``callback`` with ``callback_steps`` (Stable Audio's, AudioLDM's)."""
    params = _call_parameters(pipe)
    if "callback_on_step_end" in params or ("callback" in params and "callback_steps" in params):
        return
    raise ClassRefused(
        f"{label}: wfpy cannot run this model: it could not be stopped part way through a "
        f"sound. Choose another sound model. Detail: the call of {_class_name(pipe)} takes "
        "neither callback_on_step_end nor callback with callback_steps",
        "not-cancellable",
    )


def _call_parameters(pipe: Any) -> Any:
    """The parameters of a pipeline's call, of a pipeline or of its class;
    none where they cannot be read."""
    try:
        return python_inspect.signature(pipe.__call__).parameters
    except (TypeError, ValueError):
        return {}


def _class_name(pipe: Any) -> str:
    return pipe.__name__ if isinstance(pipe, type) else type(pipe).__name__


#: The arguments of a video pipeline's call that take the frame count:
#: ``frames`` is Sana Video's.
_FRAME_ARGUMENTS = ("num_frames", "frames")


def _makes_frames(pipe: Any) -> bool:
    """Whether a pipeline (or its class) makes videos: its call takes a
    frame count."""
    params = _call_parameters(pipe)
    return any(arg in params for arg in _FRAME_ARGUMENTS)


#: The arguments of a sound pipeline's call that take its length in
#: seconds (``options["seconds"]``): Stable Audio's ``audio_end_in_s``,
#: AudioLDM's and MusicLDM's ``audio_length_in_s``, LongCat's
#: ``audio_duration_s``, ACE-Step's ``audio_duration``, Stable Audio 3's
#: ``duration``. The drift check holds each to a class of diffusers.
_SECONDS_ARGUMENTS = (
    "audio_end_in_s",
    "audio_length_in_s",
    "audio_duration_s",
    "audio_duration",
    "duration",
)


def _makes_sound(pipe: Any) -> bool:
    """Whether a pipeline (or its class) makes sounds: its call takes a
    length in seconds, and no frame count."""
    params = _call_parameters(pipe)
    return not _makes_frames(pipe) and any(arg in params for arg in _SECONDS_ARGUMENTS)


def _medium_of(named: Any) -> str:
    """What a pipeline class makes: ``video``, ``audio`` or ``image``."""
    return "video" if _makes_frames(named) else "audio" if _makes_sound(named) else "image"


def _check_kind(named: Any, kind: str, label: str) -> None:
    """Refuse (``unsupported-pipeline``) the class a model names for an
    agent of ``kind``: it must make what the agent's output ports are, and
    a video or a sound agent's, whose call is its own, must take what an
    agent gives (`_check_inputs_given`) and be cancellable between its
    steps. An image agent's call is the auto class's (`_check_class`)."""
    makes = _medium_of(named)
    if makes != kind:
        if kind == "audio":
            what = "a video model" if makes == "video" else "an image model"
            said = (
                f"the agent's output ports are sounds, but this is {what} ({named.__name__}). "
                f"Give the agent a sound model, or output ports of {makes}s."
            )
        elif makes == "audio":
            said = (
                f"the model is a sound model ({named.__name__}), and the agent's output ports are "
                f"{kind}s: give the agent audio output ports ({', '.join(AUDIO_EXTS)})"
            )
        elif makes == "video":
            said = (
                f"the model is a video model ({named.__name__}), and the agent's output ports are "
                "images: give the agent video output ports (.mp4, .gif)"
            )
        else:
            said = (
                f"{_class_name(named)} makes images, not videos (its call takes no "
                "num_frames): give the agent image output ports, or name a video model"
            )
        raise ClassRefused(f"{label}: {said}", "makes", makes=makes)
    if kind == "image":
        return
    _check_inputs_given(named, _class_name(named), label)
    if kind == "audio":
        _check_sound_cancellable(named, label)
    else:
        _check_cancellable(named, label)


def _check_class(diffusers: Any, name: str, task: str, label: str) -> Any:
    """The one rule of the class ``name`` a model names, for an agent of
    ``task`` (`HUB_TASKS`: what it makes, and from what): the class its call
    is, or `ClassRefused`. No weight and no config is read, so the load, the
    check of the cache, the look on the hub before a download
    (`refused_before_load`), ``inspect`` and ``search`` all ask it. An image
    agent's model is loaded by diffusers' auto class for text to image, and
    its form for a picture made by ``from_pipe``: a class without one is
    refused. A picture given to a video class whose call takes none is
    another rule's (`_reference_refused`), which reads the model's configs."""
    named = getattr(diffusers, name)
    kind = HUB_TASKS[task][1]
    if kind != "image" and _medium_of(named) == "image":
        if _auto_class(diffusers, "text-to-image", name) is None:
            # Nothing says that it makes images: a video class whose call
            # takes no frame count (Wan Animate) is read so too.
            _check_inputs_given(named, name, label)
            raise ClassRefused(
                f"{label}: {name} makes no {kind} in a way wfpy knows (its call takes no "
                f"{'length in seconds' if kind == 'audio' else 'num_frames'}): name another model",
                "makes",
                makes=None,
            )
    _check_kind(named, kind, label)
    if kind == "video":
        image = _call_parameters(named).get("image")
        if (
            task == "text-to-video"
            and image is not None
            and image.default is python_inspect.Parameter.empty
        ):
            raise ClassRefused(
                f"{label}: {name} makes a video from an image: give the agent an image input, "
                "the video's first frame",
                "needs-picture",
            )
        return named
    if kind != "image":
        return named
    made = _auto_class(diffusers, "text-to-image", name)
    _check_inputs_given(made or named, name, label)
    if made is None:
        raise ClassRefused(
            f"{label}: diffusers has no text-to-image pipeline for it ({name})",
            "not-text-to-image",
            fromPicture="image" in _call_parameters(named),
        )
    _check_cancellable(made, label)
    if task != "text-to-image":
        formed = _auto_class(diffusers, task, made.__name__)
        if formed is None:
            raise ClassRefused(
                f"{label}: diffusers has no {task} pipeline for {made.__name__}, "
                f"which an agent with {_FORM_INPUTS[task]} makes of it",
                "no-such-form",
                form=task,
            )
        made = formed
    return made


def _own_task(named: Any) -> str:
    """The task a class is asked where no agent asks one (``models list
    --check``, a pull): what it makes, from what its call must be given."""
    makes = _medium_of(named)
    if makes != "video":
        return "text-to-audio" if makes == "audio" else "text-to-image"
    image = _call_parameters(named).get("image")
    needs = image is not None and image.default is python_inspect.Parameter.empty
    return IMAGE_TO_VIDEO if needs else "text-to-video"


#: The arguments of a pipeline's call that an agent of wfpy can give: its
#: prompt, its reference picture, and its mask.
_GIVEN_ARGUMENTS = ("prompt", "image", "mask_image")

#: What the signature of a class's call does not say, and no other rule of
#: the load refuses: the call has a default for the argument and raises where
#: it is None, whatever else it is given (the library's line is beside the
#: entry), so that it would fail after every weight is read. All else is read
#: from the library itself (`_check_class`). The drift check holds the table
#: to the source of each class's call and its ``check_inputs``
#: (`tests/manual/check_real_model.py`, `_never_given_hold`).
NEVER_GIVEN: dict[str, tuple[str, ...]] = {
    # `if latents is None or keyframes_latents is None or keyframe_positions
    # is None or audio_latents is None: raise ValueError`
    "LTX2DFRTemporalRefinePipeline": ("latents", "keyframes_latents", "audio_latents"),
    # `if audio is None: raise ValueError`
    "StableAudio3AudioToAudioPipeline": ("audio",),
    "StableAudio3InpaintPipeline": ("audio",),
}

#: What a class whose call takes no ``prompt`` is for, where its name says
#: it: words for the person only, no rule (`_check_inputs_given` reads the
#: call).
WHAT_IT_DOES: dict[str, str] = {
    "LDMSuperResolutionPipeline": "It enlarges a picture.",
    "LTX2LatentUpsamplePipeline": "It enlarges a video.",
    "LTXLatentUpsamplePipeline": "It enlarges a video.",
    "MarigoldDepthPipeline": "It measures the depth in a picture.",
    "MarigoldIntrinsicsPipeline": "It separates a picture into its materials and its light.",
    "MarigoldNormalsPipeline": "It finds which way each surface in a picture faces.",
    "RePaintPipeline": "It repaints a part of a picture.",
    "ShapEImg2ImgPipeline": "It makes a 3D object from a picture.",
    "StableDiffusionImageVariationPipeline": "It makes variations of a picture.",
    "StableVideoDiffusionPipeline": "It makes a video from a picture alone.",
    "UnCLIPImageVariationPipeline": "It makes variations of a picture.",
    "VersatileDiffusionImageVariationPipeline": "It makes variations of a picture.",
}


def listed(names: Any) -> str:
    """Names as a person reads them: ``'a'``, ``'a' and 'b'``, ``'a', 'b'
    and 'c'``."""
    quoted = [f"'{name}'" for name in names]
    return " and ".join([", ".join(quoted[:-1]), quoted[-1]] if len(quoted) > 1 else quoted)


def _check_inputs_given(called: Any, name: str, label: str) -> None:
    """Refuse a model whose call, of the class ``called``, needs an input
    no agent gives (`_arguments_never_given`), or takes no prompt, which
    wfpy's call always gives; ``name`` is the class the model names."""
    needs = _arguments_never_given(called)
    if needs:
        only = "a sound model only a prompt" if _makes_sound(called) else (
            "a model only a prompt, a picture or a mask"
        )  # fmt: skip
        said = f"This model needs {listed(needs)}. wfpy's diffusers engine can give {only}."
        case, detail = "never-given", f"{name}'s call raises without {listed(needs)}"
    elif "prompt" not in _call_parameters(called):
        said = "This model takes no prompt, and a wfpy agent always gives one."
        said = f"{said} {WHAT_IT_DOES.get(name, '')}".rstrip()
        case, detail = "no-prompt", f"{name}'s call takes no prompt"
    else:
        return
    raise ClassRefused(
        f"{label}: {said} Choose another model. Detail: {detail}.",
        case, "inputs", reason=said, arguments=needs,
    )  # fmt: skip


def _arguments_never_given(called: Any) -> list[str]:
    """The arguments a class's call cannot do without and that no agent of
    wfpy gives: those its signature has no default for (Cosmos 2.5
    Transfer's ``controls``, Lucy Edit's ``video``), and those of
    `NEVER_GIVEN`; such a call fails at once, after every weight is read. A
    sound agent gives a prompt alone. ``options["extra"]`` gives a call
    text, numbers and lists of them (`_extra_gives`), so an argument of such
    a type is not counted, but of a class that takes a ``prompt`` only: any
    other fails whatever ``extra`` says."""
    given = ("prompt",) if _makes_sound(called) else _GIVEN_ARGUMENTS
    params = _call_parameters(called)
    needs = [
        name
        for name, param in params.items()
        if name != "self"
        and param.kind not in (param.VAR_POSITIONAL, param.VAR_KEYWORD)
        and param.default is python_inspect.Parameter.empty
        and name not in given
        and not ("prompt" in params and _extra_gives(param.annotation))
    ]
    return [*needs, *(a for a in NEVER_GIVEN.get(_class_name(called), ()) if a not in needs)]


def _extra_gives(annotation: Any) -> bool:
    """Whether ``options["extra"]`` can carry an argument of this type:
    text, a number, or a list of them, as JSON has them."""
    if annotation is python_inspect.Parameter.empty:
        return False
    text = annotation
    if not isinstance(annotation, str):
        text = python_inspect.formatannotation(annotation)
    text = re.sub(r"typing\.|\s|'|\"", "", text).replace("List[", "list[")
    text = re.sub(r"^Optional\[(.*)\]$|^Union\[(.*)\]$", lambda m: m[1] or m[2], text)
    simple = r"(str|int|float|bool)"
    one = rf"({simple}|list\[{simple}\]|list\[list\[{simple}\]\])"
    return re.search(rf"(^|[|,]){one}($|[|,])", text) is not None


def _check_tokenizers(
    host: Host, folder: str, index: dict[str, Any], label: str, listing: Listing | None = None
) -> None:
    """Refuse (``engine-missing``), before any weight is read, a model with a
    tokenizer that ships only a SentencePiece file (``spiece.model`` and no
    ``tokenizer.json``: T5's, as CogVideoX's) on an interpreter without the
    packages transformers reads such a file through. transformers would say
    that ``tiktoken`` is required, after a fallback it takes when it cannot
    read the file, which names neither of them."""
    names_of = listing or _listing_of(folder)
    for component, (_library, cls) in _components(index).items():
        if "Tokenizer" not in str(cls):
            continue
        names = names_of(component)
        if names is None:
            continue
        pieces = sorted(n for n in names if n.endswith(".model"))
        if "tokenizer.json" in names or not pieces:
            continue
        missing = [dist for module, dist in _SENTENCEPIECE_NEEDS if not _found(module)]
        if not missing:
            continue
        are = "is" if len(missing) == 1 else "are"
        said = InParts(
            ("", f"{label}: "),
            ("reason", f"this host cannot read the model's tokenizer: its {component} is a "
             f"SentencePiece file ({component}/{pieces[0]}) with no tokenizer.json, which "
             f"transformers reads only through {' and '.join(missing)}; "
             f"{'it' if len(missing) == 1 else 'they'} {are} not installed for the interpreter of "
             f"host '{host.name}' ({sys.executable})"),
            ("", ": "),
            ("fix", f"install wfpy[local] in it (or {' '.join(missing)}, where wfpy is not "
             "installed)"),
            case="tokenizer", packages=missing, python=_this_python(), command=_pip(missing),
        )  # fmt: skip
        raise HostError("engine-missing", said)


#: Pillow's modes of a 16-bit greyscale image (a 16-bit PNG), each value from
#: 0 to 65535. Converted as they are, every value above 255 is white.
_16_BIT_MODES = ("I;16", "I;16L", "I;16B", "I;16N")


def _open_image(pil: Any, ops: Any, role: str, path: str) -> Any:
    """An input image as it is shown, in the mode the pipeline takes: its
    EXIF orientation applied (a camera stores a portrait as a landscape and
    an orientation), and a 16-bit greyscale image scaled to 8 bits
    (``_to_8_bits``). An image whose white wfpy cannot know is refused."""
    try:
        with pil.open(path) as stored:
            image = ops.exif_transpose(stored)
            if image.mode in (*_16_BIT_MODES, "I", "F"):
                image = _to_8_bits(image, role, path)
            return image.convert("L" if role == "mask" else "RGB")
    except HostError:
        raise
    except Exception as exc:  # noqa: BLE001 - whatever the library says of the file
        raise HostError(
            "bad-input",
            f"the {role} image cannot be read as an image: {path}. Detail: "
            f"{type(exc).__name__}: {exc}",
        ) from None


def _to_8_bits(image: Any, role: str, path: str) -> Any:
    """A greyscale image of more than 8 bits, scaled to 0..255 from 0..65535:
    one of the 16-bit modes, or mode ``I`` (32-bit integers, which a 16-bit
    PNG opens in with some versions of Pillow) when its values are within
    0..65535. Mode ``I`` with values outside that range, and mode ``F``
    (floating point, white at 1.0 in one file and at 255 in another), are
    refused (``bad-input``): read as they are, they would be black or white."""
    convert = "save it as an 8-bit or 16-bit greyscale image, or as RGB"
    if image.mode == "F":
        low, high = image.getextrema()
        raise HostError(
            "bad-input",
            f"the {role} image is of floating-point values (Pillow's mode F, here from {low:g} "
            f"to {high:g}), and wfpy cannot know which value is white: {convert}. The image is "
            f"{path}",
        )
    if image.mode != "I":
        image = image.convert("I")
    low, high = image.getextrema()
    if low < 0 or high > 65535:
        raise HostError(
            "bad-input",
            f"the {role} image is of 32-bit integers from {low} to {high} (Pillow's mode I), "
            "beyond the 0 to 65535 of a 16-bit image, and wfpy cannot know which value is white: "
            f"{convert}. The image is {path}",
        )
    return image.point(lambda value: value * (255 / 65535))


def _size_factor(pipe: Any) -> int:
    """The number a pipeline's sides are multiples of: its image and video
    processors' scale factors (16 for FLUX, whose latents are packed two by
    two; 32 for LTX, which names its VAE's factor no other way), and its
    VAE's scale factor (``vae_scale_factor``, a video pipeline's
    ``vae_scale_factor_spatial``) times its transformer's spatial patch where
    it has one: an int (2 for Stable Diffusion 3, CogVideoX and HunyuanVideo)
    or a list of the time's and the two sides' (Wan's ``[1, 2, 2]``, a list
    as its ``config.json`` gives it, or a tuple). 8 for SDXL, 16 for
    CogVideoX and Wan, 1 for a pipeline that says none."""
    factors = [1]
    for name in ("image_processor", "video_processor"):
        processor = getattr(getattr(pipe, name, None), "config", None)
        factors.append(getattr(processor, "vae_scale_factor", None) or 1)
    vae = getattr(pipe, "vae_scale_factor", None) or getattr(pipe, "vae_scale_factor_spatial", None)
    denoiser = getattr(pipe, "transformer", None) or getattr(pipe, "unet", None)
    patch = getattr(getattr(denoiser, "config", None), "patch_size", None)
    if isinstance(patch, (list, tuple)):
        # The time's patch first, then the sides': the sides' alone count.
        sides = [p for p in patch[-2:] if isinstance(p, int) and p > 0]
        patch = math.lcm(*sides) if sides else None
    if isinstance(vae, int) and vae > 0:
        factors.append(vae * (patch if isinstance(patch, int) and patch > 0 else 1))
    factor = 1
    for value in factors:
        if isinstance(value, int) and value > 0:
            factor = math.lcm(factor, value)
    return factor


def _check_size(pipe: Any, options: dict[str, Any], made: str = "images") -> None:
    """Refuse (``bad-options``) a size whose sides are not multiples of the
    pipeline's factor, before the pipeline is called: text to image and
    inpainting refuse it in their check of the arguments, and image to image
    makes an image smaller than the size asked for; a video pipeline would
    refuse it, or crop its latents."""
    if not options.get("size"):
        return
    width, height = _size(options, (0, 0))
    factor = _size_factor(pipe)
    if width % factor == 0 and height % factor == 0:
        return
    takes = " or ".join(_sides_taken(width, height, factor))
    raise HostError(
        "bad-options",
        f"{type(pipe).__name__} makes {made} whose width and height divide by {factor}, and "
        f"size = {width}x{height} does not: give {takes}",
    )


def _check_strength(pipe: Any, call: dict[str, Any], options: dict[str, Any]) -> None:
    """Refuse (``bad-options``) an image-to-image or inpainting call that
    would run none of its steps, before the pipeline is called: it runs
    ``int(steps * strength)`` of them, and with none, image to image fails
    inside PyTorch and inpainting refuses once it has encoded the image."""
    params = python_inspect.signature(pipe.__call__).parameters
    if "strength" not in params:
        return
    name = type(pipe).__name__
    strength = call.get("strength", params["strength"].default)
    if "num_inference_steps" in call:
        steps = call["num_inference_steps"]
    elif "num_inference_steps" in params:
        steps = params["num_inference_steps"].default
    else:
        return
    if not isinstance(strength, (int, float)) or not isinstance(steps, int):
        return
    if not 0 < strength <= 1:
        raise HostError(
            "bad-options", f"{name} takes a strength above 0 and at most 1, not {strength:g}"
        )
    if int(steps * strength) >= 1:
        return
    least = max(1, int(1 / strength))
    while int(least * strength) < 1:
        least += 1
    default = f" ({name}'s default)"
    steps_said = f"steps = {steps}" + ("" if "steps" in options else default)
    strength_said = f"strength = {strength:g}" + ("" if "strength" in options else default)
    raise HostError(
        "bad-options",
        f"{name} runs int(steps * strength) of its steps, and {steps_said} at {strength_said} "
        f"runs none: give steps = {least} or more at that strength, or a higher strength",
    )


def _call_arguments(
    pipe: Any,
    request: dict[str, Any],
    options: dict[str, Any],
    images: dict[str, Any],
    outputs: list[dict[str, Any]],
    device: str,
    torch: Any,
) -> dict[str, Any]:
    """A pipeline call from a request, by the call's signature: an option the
    call does not take is refused (``bad-options``), never dropped."""
    params = python_inspect.signature(pipe.__call__).parameters
    name = type(pipe).__name__
    call: dict[str, Any] = {"prompt": str(request.get("prompt") or "")}

    def put(arg: str, value: Any, given_by: str) -> None:
        if arg not in params:
            raise HostError("bad-options", f"{name} takes no {arg}, which {given_by} gives")
        call[arg] = value

    if request.get("negativePrompt") is not None:
        put("negative_prompt", str(request["negativePrompt"]), "the negative prompt")
    size = _size(options, (0, 0)) if options.get("size") else None
    if size is not None:
        if "height" in params and "width" in params:
            call["width"], call["height"] = size
        else:
            # An image-to-image call makes an image of its reference's size.
            for role in images:
                images[role] = images[role].resize(size)
    elif "mask" in images and "height" in params:
        # Inpainting would make an image of the model's own size: it keeps
        # the reference's, to the multiple of the pipeline's factor below it.
        width, height = images["reference"].size
        factor = _size_factor(pipe)
        call["width"], call["height"] = width - width % factor, height - height % factor
    if "steps" in options:
        put("num_inference_steps", int(options["steps"]), "options['steps']")
    if "guidance" in options:
        put("guidance_scale", float(options["guidance"]), "options['guidance']")
    if "strength" in options:
        put("strength", float(options["strength"]), "options['strength']")
    if "reference" in images:
        put("image", images["reference"], "a reference image")
    if "mask" in images:
        put("mask_image", images["mask"], "a mask")
    put("num_images_per_prompt", len(outputs), "a firing's outputs")
    generators = [
        torch.Generator(device=device).manual_seed(int(output["seed"])) for output in outputs
    ]
    put("generator", generators, "the seeds")
    put("output_type", "pil", "the files")
    _put_extra(call, params, name, options)
    return call


def _put_extra(call: dict[str, Any], params: Any, name: str, options: dict[str, Any]) -> None:
    """options['extra']: arguments given as written, each one the call names
    (a call's **kwargs would take any name, and SDXL's drops those it does
    not know), and none the engine sets itself."""
    named = {arg for arg, p in params.items() if p.kind not in (p.VAR_KEYWORD, p.VAR_POSITIONAL)}
    for arg, value in dict(options.get("extra") or {}).items():
        if arg in call or arg in _OWNED_ARGUMENTS:
            raise HostError(
                "bad-options", f"options['extra'] gives {arg}, which the engine sets itself"
            )
        if arg not in named:
            raise HostError("bad-options", f"{name} takes no {arg}, which options['extra'] gives")
        call[arg] = value


def _video_call(
    pipe: Any,
    request: dict[str, Any],
    options: dict[str, Any],
    images: dict[str, Any],
    output: dict[str, Any],
    device: str,
    torch: Any,
) -> tuple[dict[str, Any], int, str]:
    """The call of a video pipeline that makes one output, by the call's
    signature, the frame rate of its file, and what gave that rate: the
    agent's ``fps`` (``agent``), the call's own ``frame_rate`` (``call``),
    the family's example (``family``, ``FAMILY_FPS``) or wfpy (``wfpy``,
    ``DEFAULT_FPS``). One call makes one video: a
    call's ``num_videos_per_prompt`` is 1 (CogVideoX's call sets it to 1
    whatever it is given), and each output port is a call of its own, with
    its own seed. An option the call does not take is refused."""
    params = _call_parameters(pipe)
    name = type(pipe).__name__
    call: dict[str, Any] = {"prompt": str(request.get("prompt") or "")}

    def put(arg: str, value: Any, given_by: str) -> None:
        if arg not in params:
            raise HostError("bad-options", f"{name} takes no {arg}, which {given_by} gives")
        call[arg] = value

    if request.get("negativePrompt") is not None:
        put("negative_prompt", str(request["negativePrompt"]), "the negative prompt")
    if options.get("size"):
        call["width"], call["height"] = _size(options, (0, 0))
    if "frames" in options:
        arg = next(a for a in _FRAME_ARGUMENTS if a in params)
        call[arg] = int(options["frames"])
    rate = params.get("frame_rate")
    if "fps" in options:
        fps, origin = int(options["fps"]), "agent"
        if rate is not None:
            call["frame_rate"] = fps
    elif rate is not None and isinstance(rate.default, int) and rate.default > 0:
        fps, origin = rate.default, "call"
    elif name in FAMILY_FPS:
        fps, origin = FAMILY_FPS[name], "family"
    else:
        fps, origin = DEFAULT_FPS, "wfpy"
    if str(output.get("ext") or "").lower() == ".gif" and fps > GIF_MAX_FPS:
        raise HostError(
            "bad-options",
            f"a .gif holds a frame's time in hundredths of a second, so no rate above "
            f"{GIF_MAX_FPS} fps, and options['fps'] is {fps}: give a lower fps, or the output "
            "port the extension .mp4",
        )
    if "steps" in options:
        put("num_inference_steps", int(options["steps"]), "options['steps']")
    if "guidance" in options:
        put("guidance_scale", float(options["guidance"]), "options['guidance']")
    if "strength" in options:
        put("strength", float(options["strength"]), "options['strength']")
    if "reference" in images:
        put("image", images["reference"], "a reference image")
    if "num_videos_per_prompt" in params:
        call["num_videos_per_prompt"] = 1
    call["generator"] = torch.Generator(device=device).manual_seed(int(output["seed"]))
    put("output_type", "pil", "the files")
    for arg in _VIDEO_OWNED_ARGUMENTS:
        if arg in dict(options.get("extra") or {}):
            raise HostError(
                "bad-options", f"options['extra'] gives {arg}, which the engine sets itself"
            )
    if "use_resolution_binning" in params:
        # Sana Video's: false, so that the size made is the size asked, and
        # the engine's own check of the size is the one that speaks.
        call["use_resolution_binning"] = False
    _put_extra(call, params, name, options)
    return call, fps, origin


#: The options the engine maps onto a sound pipeline's call.
_AUDIO_OPTIONS = ("seconds", "steps", "guidance", "shift", "extra")
#: The longest sound a request may ask of a port, in seconds: a bound on
#: what one generation writes (`SOUND_MAX_BYTES` holds the file's), far
#: above any model's own (Stable Audio Open's is 47.55 s).
SOUND_MAX_SECONDS = 600


def _audio_call(
    pipe: Any,
    request: dict[str, Any],
    options: dict[str, Any],
    output: dict[str, Any],
    device: str,
    torch: Any,
) -> dict[str, Any]:
    """The call of a sound pipeline that makes one output, by the call's
    signature: its length in seconds under the argument its class takes
    (`_SECONDS_ARGUMENTS`; the pipeline's own length where the agent gives
    none), steps, guidance, the negative prompt, one waveform, its own
    seed. An option the call does not take is refused."""
    params = _call_parameters(pipe)
    name = type(pipe).__name__
    call: dict[str, Any] = {"prompt": str(request.get("prompt") or "")}

    def put(arg: str, value: Any, given_by: str) -> None:
        if arg not in params:
            raise HostError("bad-options", f"{name} takes no {arg}, which {given_by} gives")
        call[arg] = value

    if request.get("negativePrompt") is not None:
        put("negative_prompt", str(request["negativePrompt"]), "the negative prompt")
    if "seconds" in options:
        seconds = float(options["seconds"])
        if not 0 < seconds <= SOUND_MAX_SECONDS:
            raise HostError(
                "bad-options",
                f"the agent asks for {seconds:g} seconds of sound (options['seconds']). wfpy "
                f"makes more than 0 and at most {SOUND_MAX_SECONDS}. Ask for "
                f"{SOUND_MAX_SECONDS} or less.",
            )
        arg = next(a for a in _SECONDS_ARGUMENTS if a in params)
        call[arg] = seconds
    if "steps" in options:
        put("num_inference_steps", int(options["steps"]), "options['steps']")
    if "guidance" in options:
        put("guidance_scale", float(options["guidance"]), "options['guidance']")
    if "num_waveforms_per_prompt" in params:
        call["num_waveforms_per_prompt"] = 1
    call["generator"] = torch.Generator(device=device).manual_seed(int(output["seed"]))
    if "output_type" in params:
        # A tensor: its samples scaled and interleaved by PyTorch (`_sound_samples`).
        call["output_type"] = "pt"
    _put_extra(call, params, name, options)
    return call


def _check_sound_length(pipe: Any, name: str, options: dict[str, Any]) -> None:
    """Refuse (``bad-options``), before the call, a length past the model's
    longest sound (`longest_sound`, from the loaded pipeline's configs): the
    pipeline would refuse it in its own words."""
    if "seconds" not in options:
        return

    def configs() -> tuple[Any, list[Any], Any]:
        transformer = getattr(pipe, "transformer", None)
        vae = getattr(pipe, "vae", None)
        return None, [getattr(transformer, "config", None) or {}], getattr(vae, "config", {})

    try:
        longest = longest_sound(name, configs)
    except ConfigNotRead:
        return
    seconds = float(options["seconds"])
    if longest is not None and seconds > longest[0]:
        most = _seconds_said(longest[0])
        raise HostError(
            "bad-options",
            f"the model makes at most {most} seconds of sound, and the agent asks for "
            f"{seconds:g} (options['seconds']). Ask for {most} or less. Detail: {longest[1]}",
        )


def _default_of(pipe: Any, arg: str) -> Any:
    """The default of an argument of a pipeline's call, or None."""
    param = _call_parameters(pipe).get(arg)
    if param is None or param.default is python_inspect.Parameter.empty:
        return None
    return param.default


def _sampling_rate(pipe: Any) -> int:
    """The rate of a sound pipeline's waveforms: its VAE's (Stable Audio's
    ``AutoencoderOobleck.sampling_rate``, its config's), else its vocoder's
    (AudioLDM's)."""
    for part in ("vae", "vocoder"):
        module = getattr(pipe, part, None)
        if module is None:
            continue
        rate = getattr(module, "sampling_rate", None)
        if rate is None:
            config = getattr(module, "config", None)
            rate = getattr(config, "sampling_rate", None)
            if rate is None and isinstance(config, dict):
                rate = config.get("sampling_rate")
        if isinstance(rate, int) and rate > 0:
            return rate
    raise HostError(
        "unsupported-pipeline",
        f"{type(pipe).__name__} says no sampling rate (its vae's or vocoder's sampling_rate), so "
        "its sound could not be written",
    )


def _check_sound(sound: _Sound, output: dict[str, Any], model: Any, name: str, rate: int) -> None:
    """Refuse (``blank-output``) a sound whose samples are not finite (the
    model broke down at its dtype) or are all silent (a prompt or seed
    that gives nothing, or the same breakdown where the pipeline makes zeros
    of it). The model is kept; nothing is written."""
    if sound.finite and sound.loudest > SILENT:
        return
    table = _name_of(model)
    port = output.get("port")
    dtype = _dtype_of(model)
    detail = (
        f"Detail: {name} made {sound.channels} channels of {sound.length / rate:g} s at {rate} "
        f"Hz, the loudest sample {sound.loudest:g}, at {dtype}"
    )
    if not sound.finite:
        cure = (
            f'Set dtype = "float32" in [models.{table}].'
            if dtype != "float32"
            else "Try another prompt or seed."
        )
        said = f"the model broke down at {dtype} for output {port!r}, so nothing was saved. {cure}"
    else:
        said = f"the model made only silence for output {port!r}, so nothing was saved. "
        said += "Try another prompt or seed."
        if dtype != "float32":
            said += f' If it happens every time, set dtype = "float32" in [models.{table}].'
    raise HostError("blank-output", f"{said} The model stays loaded. {detail}")


def _frames_rule(pipe: Any) -> str | None:
    """Which frame counts a video pipeline gives back as asked, in words a
    user can plan with, where it holds for every count; None where wfpy
    knows no such rule. CogVideoX's: its call makes ``(n - 1) // 4 + 1``
    latent frames of ``n`` asked, and its VAE decodes them two at a time,
    the first three together when their count is odd
    (``AutoencoderKLCogVideoX._decode``, ``num_latent_frames_batch_size``):
    1 latent frame gives 1 frame, and 2m give 8m and 2m + 1 give 8m + 1,
    tiled or not (measured on the VAE of diffusers 0.43.0). So 1, 8, 9, 16,
    17, ... come back as asked, and 5 gives 8, 10 gives 9, 13 gives 16."""
    vae = getattr(pipe, "vae", None)
    wan = _wan_frames_rule(type(pipe).__name__, getattr(vae, "config", None) or {})
    if wan is not None:
        return wan
    if (
        type(vae).__name__ == "AutoencoderKLCogVideoX"
        and getattr(vae, "num_latent_frames_batch_size", None) == 2
        and getattr(pipe, "vae_scale_factor_temporal", None) == 4
    ):
        return (
            f"{type(pipe).__name__} gives back as asked a count that is a multiple of 8 or one "
            "more (1, 8, 9, 16, 17, ..., 48, 49), and changes any other"
        )
    return None


#: The pipelines whose call rounds a frame count that is not ``t * k + 1``
#: to ``n // t * t + 1``, ``t`` their VAE's ``scale_factor_temporal``
#: (``pipeline_wan.py`` and ``pipeline_wan_i2v.py`` of diffusers 0.43.0,
#: whose line the drift check holds); the VAE decodes ``k + 1`` latent
#: frames to ``t * k + 1`` frames.
ROUNDS_FRAMES = ("WanPipeline", "WanImageToVideoPipeline")


def _wan_frames_rule(pipeline: str, vae: Any) -> str | None:
    """`_frames_rule` of a pipeline of `ROUNDS_FRAMES`, from its VAE's
    config alone (which ``inspect`` reads on the hub), or None."""
    if pipeline not in ROUNDS_FRAMES:
        return None
    try:
        t = _config_number(vae, "scale_factor_temporal", "VAE's")
    except ConfigNotRead:
        return None
    if t < 1:
        return None
    counts = ", ".join(str(t * k + 1) for k in range(4))
    return (
        f"{pipeline} gives back as asked a count that is {t} times a whole number plus one "
        f"({counts}, ..., {t * 20 + 1}), and makes n // {t} * {t} + 1 of any other"
    )


def _sides_taken(width: int, height: int, factor: int) -> list[str]:
    """The two sizes nearest ``width`` x ``height`` whose sides are
    multiples of ``factor``: each side down, and each side up; one where
    they are the same."""

    def down(side: int) -> int:
        return max(factor, side - side % factor)

    def up(side: int) -> int:
        return side + (-side) % factor

    return list(dict.fromkeys((f"{down(width)}x{down(height)}", f"{up(width)}x{up(height)}")))


def wan_size_factor(pipeline: Any, transformers: list[Any], vae: Any) -> int | None:
    """The number a video's sides must be multiples of for a pipeline of
    `ROUNDS_FRAMES`, from its configs alone (which ``inspect`` reads on the
    hub), as the call computes it (``pipeline_wan.py``: the VAE's
    ``scale_factor_spatial`` times the transformer's patch on each side;
    it rounds any other size down, with a warning only). 16 for Wan 2.1 and
    Wan 2.2 A14B, 32 for Wan 2.2 TI2V-5B, whose VAE's factor is 16. None
    where a config is not read as the library reads it."""
    if pipeline not in ROUNDS_FRAMES or not transformers:
        return None
    try:
        spatial = _config_number(vae, "scale_factor_spatial", "VAE's")
    except ConfigNotRead:
        return None
    patch = _config_value(transformers[0], "patch_size")
    if not isinstance(patch, (list, tuple)) or len(patch) != 3:
        return None
    sides = [p for p in patch[1:] if isinstance(p, int) and not isinstance(p, bool) and p > 0]
    if spatial < 1 or len(sides) != 2:
        return None
    return spatial * math.lcm(*sides)


#: A video pipeline whose call takes no image, and the class of its family
#: that makes a video from a reference out of the same modules
#: (`_made_of_its_modules`), where the model's configs say that class can run its
#: weights (`_image_form_refused`). diffusers' auto mapping of image to
#: video names Wan's ``wan-i2v``, not ``wan``, so its look-up does not join
#: the two (``AUTO_IMAGE2VIDEO_PIPELINES_MAPPING``).
VIDEO_IMAGE_FORMS = {"WanPipeline": "WanImageToVideoPipeline"}
#: The packages a pipeline class uses outside diffusers' guard of them, as
#: (module, distribution) pairs: its module imports the package only where
#: it is installed (``if is_ftfy_available(): import ftfy``), and a function
#: of the module the class calls for every prompt uses it unguarded, so a
#: host without it loads the whole model and then fails at its first
#: prompt (``NameError: name 'ftfy' is not defined``; Wan 2.2's
#: ``WanImageToVideoPipeline``, where ``WanPipeline`` guards the same call).
#: The drift check holds each entry to the library's unguarded use and
#: every such class of the library to an entry
#: (``tests/manual/check_real_model.py``, ``_unguarded_packages``).
#: The packages of `CLASS_PACKAGES` a pipeline makes an object of when it is
#: made, not at a prompt: Cosmos's ``CosmosSafetyChecker``, which a pipeline's
#: ``__init__`` builds when it is given none, and which diffusers replaces,
#: without ``cosmos_guardrail``, by a class whose ``__init__`` raises
#: ImportError. The drift check reads it (`_unguarded_packages`'s second
#: reading).
MADE_AT_THE_LOAD = {"cosmos_guardrail": "CosmosSafetyChecker"}
#: What such a package fetches itself when its object is made, which wfpy
#: neither shows nor bounds: read in cosmos_guardrail 0.3.2's source
#: (``CosmosSafetyChecker.__init__``: ``Blocklist`` and ``RetinaFaceFilter``
#: call ``huggingface_hub.snapshot_download``, ``Qwen3Guard`` calls
#: ``from_pretrained``), said by the refusal so that "install it" is not
#: taken for the end of it.
FETCHES_AT_THE_LOAD = {
    "cosmos_guardrail": (
        "Installed, cosmos_guardrail downloads models of its own from the hub when the "
        "pipeline is made (nvidia/Cosmos-1.0-Guardrail, whose face filter is a .pth file it "
        "reads with torch.load, and Qwen/Qwen3Guard-Gen-0.6B), which wfpy neither shows nor "
        "bounds, outside its rule of safetensors only."
    )
}
_FTFY: tuple[tuple[str, str], ...] = (("ftfy", "ftfy"),)
_COSMOS_GUARDRAIL: tuple[tuple[str, str], ...] = (("cosmos_guardrail", "cosmos_guardrail"),)
CLASS_PACKAGES: dict[str, tuple[tuple[str, str], ...]] = {
    name: _FTFY
    for name in (
        "ChronoEditPipeline",
        "HeliosPipeline",
        "HeliosPyramidPipeline",
        "PRXPipeline",
        "PRXPixelPipeline",
        "SkyReelsV2DiffusionForcingImageToVideoPipeline",
        "SkyReelsV2DiffusionForcingPipeline",
        "SkyReelsV2ImageToVideoPipeline",
        "SkyReelsV2Pipeline",
        "WanImageToVideoPipeline",
        "WanVACEPipeline",
        "WanVideoToVideoPipeline",
    )
} | {
    # Each builds its safety checker at its start where the model's folder
    # gives none: the library's stand-in of `CosmosSafetyChecker` without
    # cosmos_guardrail raises ImportError there, once every weight is read.
    name: _COSMOS_GUARDRAIL
    for name in (
        "Cosmos2TextToImagePipeline",
        "Cosmos2VideoToWorldPipeline",
        "Cosmos2_5_PredictBasePipeline",
        "Cosmos3OmniPipeline",
        "CosmosTextToWorldPipeline",
        "CosmosVideoToWorldPipeline",
    )
}


#: The components a model's ``model_index.json`` may name whose class
#: diffusers guards behind a package: without it, the library's class is a
#: stand-in that raises ``ImportError`` when the load makes it
#: (``utils/dummy_torch_and_torchsde_objects.py``), after the parts before
#: it are read. Stable Audio Open's scheduler is one. Said before the load,
#: and before a download, as `CLASS_PACKAGES` is; the drift check holds each
#: entry to the library's stand-in and its backends.
COMPONENT_PACKAGES: dict[str, tuple[tuple[str, str], ...]] = {
    "CosineDPMSolverMultistepScheduler": (("torchsde", "torchsde"),),
    "DPMSolverSDEScheduler": (("torchsde", "torchsde"),),
}


def _component_classes(index: Any) -> list[str]:
    """The classes of the components a ``model_index.json`` names that
    `COMPONENT_PACKAGES` holds."""
    if not isinstance(index, dict):
        return []
    named = {
        value[1]
        for value in index.values()
        if isinstance(value, list) and len(value) == 2 and isinstance(value[1], str)
    }
    return sorted(named & set(COMPONENT_PACKAGES))


def _packages_of(cls: str) -> tuple[tuple[str, str], ...]:
    """What a pipeline class (`CLASS_PACKAGES`) or a component's class
    (`COMPONENT_PACKAGES`) needs beyond the engine's packages."""
    return CLASS_PACKAGES.get(cls, ()) or COMPONENT_PACKAGES.get(cls, ())


def _classes_loaded(request: dict[str, Any], name: str) -> list[str]:
    """The pipeline classes a load of ``request`` makes of a model whose
    class is ``name``: its own, and its image-to-video form where an agent
    gives it a reference."""
    forms = list(request.get("forms") or [])
    if IMAGE_TO_VIDEO in forms and name in VIDEO_IMAGE_FORMS:
        return [name, VIDEO_IMAGE_FORMS[name]]
    return [name]


def packages_needed(
    request: dict[str, Any], name: str, index: Any = None
) -> list[dict[str, str]]:
    """What the classes a load of ``request`` makes of a model of the class
    ``name`` need beyond the engine's packages (`CLASS_PACKAGES`), and the
    components its ``index`` names (`COMPONENT_PACKAGES`): one ``{"class",
    "module", "package"}`` each."""
    return [
        {"class": cls, "module": module, "package": dist}
        for cls in _classes_loaded(request, name) + _component_classes(index)
        for module, dist in _packages_of(cls)
    ]


def packages_refused(
    classes: list[str], label: str, host_name: str, purpose: str = ""
) -> InParts | None:
    """Why a load that makes ``classes`` on this interpreter, host
    ``host_name``'s, would fail at its first prompt for a package one of
    them calls unguarded (`CLASS_PACKAGES`), with the line that installs it;
    None where nothing is missing. The standard library only."""
    facts = packages_lacking(classes, host_name)
    if facts is None:
        return None
    dists = facts["packages"]
    named = " and ".join(f"'{d}'" for d in dists)
    return InParts(
        ("", f"{label}: "),
        ("reason", f"model host '{host_name}' is missing the Python "
         f"package{'s' if len(dists) > 1 else ''} {named}, which this model needs{purpose}."),
        ("", " "),
        ("fix", f"Install it with: {facts['install']}"),
        ("", "  Detail: "),
        ("detail", facts["detail"]),
        case=facts["case"], packages=dists, python=_this_python(), command=facts["install"],
    )  # fmt: skip


def packages_lacking(classes: list[str], host_name: str) -> dict[str, Any] | None:
    """The facts of `packages_refused` (``refusedAtLoadParts``): the
    packages missing, the host, the line that installs them, and the detail
    (which class calls them, outside diffusers' check)."""
    missing = [
        {"class": cls, "package": dist}
        for cls in classes
        for module, dist in _packages_of(cls)
        if not _found(module)
    ]
    if not missing:
        return None
    dists = sorted({n["package"] for n in missing})
    classes = sorted({n["class"] for n in missing})
    are = "is" if len(dists) == 1 else "are"
    at_load = sorted({d for d in dists if d in MADE_AT_THE_LOAD})
    parts = [n for n in missing if n["class"] in COMPONENT_PACKAGES]
    of_parts = sorted({n["package"] for n in parts})
    at_prompt = [d for d in dists if d not in MADE_AT_THE_LOAD and d not in of_parts]
    why = []
    if at_prompt:
        users = sorted({n["class"] for n in missing if n["package"] in at_prompt})
        why.append(
            f"{' and '.join(users)} calls {' and '.join(at_prompt)} at every prompt without "
            "checking that it is installed, so the model would load and then fail at its "
            "first prompt."
        )
    if at_load:
        users = sorted({n["class"] for n in missing if n["package"] in at_load})
        why.append(
            f"{' and '.join(users)} makes {' and '.join(at_load)}'s "
            f"{' and '.join(MADE_AT_THE_LOAD[d] for d in at_load)} when the pipeline is made; "
            "without the package, diffusers gives a stand-in of that class that raises "
            "ImportError there, so the load would read every weight and then fail."
        )
        why += [FETCHES_AT_THE_LOAD[d] for d in at_load if d in FETCHES_AT_THE_LOAD]
    if parts:
        # A component's class: the library's stand-in raises at the load.
        users = sorted({n["class"] for n in parts})
        it = "it" if of_parts == dists else " and ".join(of_parts)
        why.append(
            f"The model's {' and '.join(users)} needs {it}, and without it diffusers makes a "
            "stand-in of that class that raises ImportError at the load."
        )
    return {
        "case": "package",
        "packages": dists,
        "host": host_name,
        "python": sys.executable,
        "install": _pip(dists),
        "fix": f"Install it in the Python of model host '{host_name}'.",
        "detail": f"{' and '.join(dists)} {are} not installed for {sys.executable}. "
        + " ".join(why),
        **(
            {"fetches": " ".join(FETCHES_AT_THE_LOAD[d] for d in at_load)}
            if any(d in FETCHES_AT_THE_LOAD for d in at_load)
            else {}
        ),
    }


#: What a model's image-to-video form needs a package for, as said.
_TO_VIDEO_FROM_A_PICTURE = " to make video from a picture"


def _import_classes(
    diffusers: Any, request: dict[str, Any], name: str, label: str, host_name: str
) -> None:
    """Refuse (``engine-missing``), before any weight is read, a load whose
    classes the library cannot import: its own, and its image-to-video form
    where an agent gives it a picture (`_classes_loaded`). A package present
    but broken at its import passes a look at its spec (`_found`), and the
    library's lazy module raises at the class's first use: the form's at the
    first generation, after the load. Each class is one module of the
    library, imported here once."""
    for cls in _classes_loaded(request, name):
        try:
            getattr(diffusers, cls, None)
        except Exception as exc:  # noqa: BLE001 - the library's words, said
            purpose = " make video from a picture" if cls != name else " load"
            said = InParts(
                ("", f"{label}: "),
                ("reason", f"this model cannot{purpose} on model host '{host_name}': the library "
                 "could not import its code."),
                ("", " "),
                ("fix", "A Python package of that host may be broken; reinstall it."),
                ("", " Detail: "),
                ("detail", f"diffusers.{cls} raised {type(exc).__name__}: "
                 f"{_start_of(' '.join(str(exc).split()), 500)}"),
                case="does-not-import", python=_this_python(),
            )  # fmt: skip
            raise HostError("engine-missing", said) from None


def _check_packages(
    host: Host, request: dict[str, Any], name: str, label: str, index: Any = None
) -> None:
    """Refuse (``engine-missing``), before any weight is read, a load or an
    estimate whose classes call a package this interpreter lacks, or whose
    components' classes need one (`COMPONENT_PACKAGES`)."""
    said = packages_refused([name, *_component_classes(index)], label, host.name)
    for form in _classes_loaded(request, name)[1:]:
        said = said or packages_refused([form], label, host.name, _TO_VIDEO_FROM_A_PICTURE)
    if said is not None:
        raise HostError("engine-missing", said)


#: The defaults of the configs `_image_form_refused` reads, as diffusers
#: 0.43.0 writes them (``WanTransformer3DModel.__init__``'s ``in_channels``
#: and ``image_dim``, ``AutoencoderKLWan.__init__``'s ``z_dim`` and
#: ``scale_factor_temporal``, ``WanImageToVideoPipeline.__init__``'s
#: ``expand_timesteps``): a config that leaves one out has the default. The
#: drift check holds them to the library.
WAN_CONFIG_DEFAULTS = {
    "in_channels": 16,
    "image_dim": None,
    "z_dim": 16,
    "scale_factor_temporal": 4,
    "scale_factor_spatial": 8,
    "patch_size": (1, 2, 2),
    "expand_timesteps": False,
}


def _config_value(config: Any, key: str) -> Any:
    """``key`` of a configuration (a dict, or an object of attributes), the
    library's default where it has none."""
    if isinstance(config, dict):
        value = config.get(key, WAN_CONFIG_DEFAULTS[key])
    else:
        value = getattr(config, key, WAN_CONFIG_DEFAULTS[key])
    return WAN_CONFIG_DEFAULTS[key] if value is None and key != "image_dim" else value


class ConfigNotRead(ValueError):
    """A config value `_image_form_refused` reads that is not of the type
    the library reads it as: ``inspect`` says it does not know, a
    generation refuses the form."""


def _config_number(config: Any, key: str, where: str) -> int:
    value = _config_value(config, key)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigNotRead(f"its {where} {key} is not a whole number ({value!r})")
    return value


def _image_form_refused(
    form: str, pipeline: Any, transformers: list[Any], vae: Any
) -> str | None:
    """Why ``form`` (`VIDEO_IMAGE_FORMS`) cannot run the weights of a
    text-to-video model, from the model's configs alone (the pipeline's
    ``model_index.json``, each transformer's and the VAE's
    ``config.json``); None where it can. WanImageToVideoPipeline
    (``pipeline_wan_i2v.py``, diffusers 0.43.0): with ``expand_timesteps``
    (Wan 2.2's TI2V) the reference's latents take the first latent frame's
    place, and the transformer takes the VAE's ``z_dim`` channels as a
    text-to-video one does (``prepare_latents``, the loop's
    ``latent_model_input``); without it the transformer is given the
    latents, the first frame's mask and the reference's latents together,
    ``2 * z_dim + scale_factor_temporal`` channels, which a text-to-video
    transformer of ``z_dim`` does not take. A transformer with an
    ``image_dim`` is given the embeddings of an image encoder, which a
    text-to-video model has not (``encode_image``). Each transformer
    (Wan 2.2 A14B's second, ``transformer_2``, is given the same input) is
    held to it. A value not of the type the library reads raises
    `ConfigNotRead`."""
    if form != "WanImageToVideoPipeline":
        return f"the engine knows no rule of {form}"
    z_dim = _config_number(vae, "z_dim", "VAE's")
    expand = _config_value(pipeline, "expand_timesteps")
    if not isinstance(expand, bool):
        raise ConfigNotRead("its model_index.json's expand_timesteps is not true or false")
    wanted = z_dim if expand else 2 * z_dim + _config_number(vae, "scale_factor_temporal", "VAE's")
    for number, transformer in enumerate(transformers):
        which = "transformer" if number == 0 else f"transformer_{number + 1}"
        if _config_value(transformer, "image_dim") is not None:
            return (
                f"its {which} takes an image encoder's embeddings (image_dim), and the model "
                "has no image encoder"
            )
        channels = _config_number(transformer, "in_channels", f"{which}'s")
        if channels != wanted:
            how = (
                "the latents with the reference's in the first frame's place (expand_timesteps)"
                if expand
                else "the latents, the first frame's mask and the reference's latents "
                "(its model_index.json sets no expand_timesteps)"
            )
            return f"its {which} takes {channels} channels, and {form} gives it {wanted}: {how}"
    return None


#: The form a request names (``forms``) for an agent that gives a video
#: model a reference image.
IMAGE_TO_VIDEO = "image-to-video"


def _reference_refused(
    diffusers: Any, name: str, configs: Callable[[], tuple[Any, list[Any], Any]]
) -> str | None:
    """The one rule of a reference given to a video model of the class
    ``name``: None where its call takes an image, or where its family's
    image-to-video class runs its weights by its configs (`configs`, read
    only then: the loaded pipeline's, its folder's, or the hub's); else why
    not. Asked by the generation, the load, the estimate, the check of the
    cache (a run's check before it starts, ``models needed``, ``list
    --check``) and ``inspect``. A config of another type raises
    `ConfigNotRead`."""
    named = getattr(diffusers, name, None) if diffusers is not None else None
    if named is not None and "image" in _call_parameters(named):
        return None
    form = VIDEO_IMAGE_FORMS.get(name)
    if form is None:
        return f"the engine makes no image-to-video form of {name}"
    return _image_form_refused(form, *configs())


def _reference_detail(label: str, name: str, why: str) -> str:
    """The technical facts of a reference a model cannot take."""
    return f"{label}: {name} takes no input image, and {why}"


def _reference_refusal(label: str, name: str, why: str, agent: bool = True) -> HostError:
    """A load refused for a reference image its model cannot take, or
    (``agent`` false, ``inspect``'s form) a model that makes no video from
    a picture: the person's words first, the facts after."""
    said = (
        "this model makes video from text only, but the agent gives it a picture. Use "
        "a model that makes video from a picture, or remove the agent's picture input."
        if agent
        else "this model makes video from text only: it cannot make video from a picture."
    )
    return HostError(
        "unsupported-pipeline", f"{label}: {said} Detail: {name} takes no input image, and {why}"
    )


def _folder_configs(folder: str, index: dict[str, Any]) -> tuple[Any, list[Any], Any]:
    """The configs `_image_form_refused` reads, from a model's folder: its
    ``model_index.json`` (read already), each transformer's ``config.json``
    and the VAE's; no weight is read. One not there, or not a JSON object,
    raises `ConfigNotRead`."""
    names = []
    for component in ("transformer", "transformer_2"):
        entry = index.get(component)
        if entry is None:
            continue
        if not isinstance(entry, list) or len(entry) != 2:
            raise ConfigNotRead(
                f"its model_index.json's {component} is not a [library, class] pair"
            )
        if entry[0] is not None:
            names.append(component)
    read: dict[str, Any] = {}
    for component in [*names, "vae"]:
        path = os.path.join(folder, component, "config.json")
        try:
            with open(path, encoding="utf-8") as fp:
                value = json.load(fp)
        except (OSError, ValueError) as exc:
            raise ConfigNotRead(f"its {component}/config.json was not read: {exc}") from None
        if not isinstance(value, dict):
            raise ConfigNotRead(f"its {component}/config.json is not a JSON object")
        read[component] = value
    return index, [read[c] for c in names], read["vae"]


class Refusals(dict):  # type: ignore[type-arg]
    """What `refused_before_load` found: each kind's detail, the load's
    words (``refusedAtLoad``), and in ``parts`` each kind's facts
    (``refusedAtLoadParts``: ``case`` and what wfpy builds its plain words
    from: a package and its install line, a part and the parts that take a
    dtype)."""

    def __init__(self) -> None:
        super().__init__()
        self.parts: dict[str, dict[str, Any]] = {}

    def add(self, kind: str, message: str, **facts: Any) -> None:
        """``message`` the load's words; ``facts`` its parts, whose
        ``detail`` (the technical facts alone) is, where not given, what
        the message says after ``Detail:``, or the message."""
        self[kind] = message
        detail = facts.pop("detail", None) or message.partition(" Detail: ")[2] or message
        self.parts[kind] = {"detail": detail, **facts}


#: The pipelines whose longest sound their configs say, and the defaults the
#: library gives a value a config leaves out (``StableAudioDiTModel``'s
#: ``sample_size``, ``AutoencoderOobleck``'s ``downsampling_ratios`` and
#: ``sampling_rate``; the drift check holds them and the pipeline's line).
LONGEST_SOUND_FROM = ("StableAudioPipeline",)
SOUND_CONFIG_DEFAULTS = {
    "sample_size": 1024,
    "downsampling_ratios": (2, 4, 4, 8, 8),
    "sampling_rate": 44100,
}


def longest_sound(
    pipeline: str, configs: Callable[[], tuple[Any, list[Any], Any]]
) -> tuple[float, str] | None:
    """The longest sound a pipeline of `LONGEST_SOUND_FROM` makes, in
    seconds, from its configs alone, as its call computes it
    (``pipeline_stable_audio.py``: the transformer's ``sample_size`` times
    the VAE's hop length, the product of its ``downsampling_ratios``, over
    its ``sampling_rate``), with the detail that says so; None for another
    class. A value of another type raises `ConfigNotRead`."""
    if pipeline not in LONGEST_SOUND_FROM:
        return None
    _index, transformers, vae = configs()
    if not transformers:
        raise ConfigNotRead("it has no transformer config")

    def value(config: Any, key: str) -> Any:
        got = config.get(key) if isinstance(config, dict) else getattr(config, key, None)
        return SOUND_CONFIG_DEFAULTS[key] if got is None else got

    size = value(transformers[0], "sample_size")
    ratios = value(vae, "downsampling_ratios")
    rate = value(vae, "sampling_rate")
    numbers = [size, rate, *(ratios if isinstance(ratios, (list, tuple)) else [None])]
    if not all(isinstance(n, int) and not isinstance(n, bool) and n > 0 for n in numbers):
        raise ConfigNotRead("its sample_size, downsampling_ratios or sampling_rate is not read")
    hop = math.prod(ratios)
    return size * hop / rate, (
        f"its transformer's sample_size {size} times its VAE's hop length {hop}, over its "
        f"sampling rate {rate}"
    )


def _seconds_said(seconds: float) -> str:
    """A length as the person reads it: cut, never rounded up, to 0.01 s."""
    return f"{math.floor(seconds * 100) / 100:g}"


def refused_before_load(
    diffusers: Any,
    request: dict[str, Any],
    index: dict[str, Any],
    configs: Callable[[], tuple[Any, list[Any], Any]],
    label: str,
    host_name: str | None = None,
    runs: list[str] | None = None,
) -> Refusals | None:
    """What a load of ``request`` would refuse of the model whose
    ``model_index.json`` is ``index``, before any weight is read, by the
    load's own rules: a dtype by part (`_part_dtypes`), as ``dtype``, a
    reference its class cannot take (`_reference_refused`, on ``configs``),
    as ``image-to-video``, and a package a class it makes calls unguarded
    and this interpreter lacks (`packages_refused`), as ``packages``, the
    rule of its class for what each agent asks of it (`_check_class`, the
    request's ``tasks`` by agent; where none is named, its own task), as
    ``inputs`` (an input its call needs and no agent gives, or a call that
    takes no prompt) or ``task`` (every other), a video's size it does not
    make (`wan_size_factor`), as ``size``, and a sound longer than it makes
    (`longest_sound`), as ``length``; each with the load's words.
    ``host_name`` is the host's whose interpreter this is; without it
    (wfpy's own look), None where a class needs a package, which only the
    host's interpreter can say. Without
    ``diffusers`` (the host's look or wfpy's, no library imported), None
    where the answer needs the library: a reference asked of a class
    `VIDEO_IMAGE_FORMS` does not name (with ``formsWhereNamed``, as ``list
    --check`` asks, such a class is not asked), and a task that ``runs``,
    what the model's note says its class runs, does not hold
    (`_tasks_known`). The standard library only."""
    said = Refusals()
    name = str(index.get("_class_name"))
    components = list(_components(index))
    try:
        _part_dtypes(request, "cpu", name, components, label)
    except HostError as exc:
        parts = sorted(request.get("dtypeParts") or {})
        takes = sorted(PART_DTYPES.get(name, {}))
        absent = [p for p in parts if p not in components]
        if absent:
            said.add("dtype", exc.message, case="no-such-part", part=absent[0],
                     parts=sorted(components))  # fmt: skip
        else:
            part = next((p for p in parts if p not in takes), parts[0] if parts else "")
            said.add("dtype", exc.message, case="part-takes-no-dtype", part=part, takes=takes,
                     dtype=str((request.get("dtypeParts") or {}).get(part) or ""))  # fmt: skip
    if diffusers is not None:
        _class_refusals(said, diffusers, index, request, label)
        if "task" in said:
            return said
    elif not _tasks_known(request, runs):
        return None
    sizes = request.get("frameSizes")
    if isinstance(sizes, dict) and sizes and name in ROUNDS_FRAMES:
        try:
            read = configs()
            factor = wan_size_factor(name, read[1], read[2])
        except (ConfigNotRead, HostError):
            factor = None
        off = {}
        for agent, size in sorted(sizes.items()):
            width, _, height = str(size).partition("x")
            if factor and width.isdigit() and height.isdigit():
                if int(width) % factor or int(height) % factor:
                    off[str(agent)] = (int(width), int(height))
        if factor and off:
            said.add(
                "size",
                f"{label}: {name} makes videos whose width and height divide by {factor}; "
                + "; ".join(f"{a!r} asks for {w}x{h}" for a, (w, h) in off.items()),
                case="not-a-multiple", multiple=factor,
                asked={a: f"{w}x{h}" for a, (w, h) in off.items()},
                takes={a: _sides_taken(w, h, factor) for a, (w, h) in off.items()},
            )  # fmt: skip
    if packages_needed(request, name, index):
        if host_name is None:
            return None
        # The model's own class and its components: every load of it; its
        # image-to-video form, an agent that gives it a reference (below).
        own = [name, *_component_classes(index)]
        lacking = packages_lacking(own, host_name)
        if lacking is not None:
            said.add("packages", str(packages_refused(own, label, host_name) or ""), **lacking)
    lengths = request.get("seconds")
    if isinstance(lengths, dict) and lengths:
        try:
            longest = longest_sound(name, configs)
        except ConfigNotRead:
            longest = None
        over = {str(a): float(s) for a, s in lengths.items() if longest and float(s) > longest[0]}
        if longest is not None and over:
            most, detail = longest
            asked = ", ".join(f"{a!r} {s:g}" for a, s in sorted(over.items()))
            said.add(
                "length",
                f"{label}: the model makes at most {_seconds_said(most)} seconds of sound, and "
                f"options['seconds'] asks for more ({asked}). Detail: {detail}",
                case="too-long", longest=_seconds_said(most), asked=over, detail=detail,
            )  # fmt: skip
    if IMAGE_TO_VIDEO not in list(request.get("forms") or []):
        return said
    if name not in VIDEO_IMAGE_FORMS:
        if request.get("formsWhereNamed"):
            return said
        if diffusers is None:
            return None
        named = getattr(diffusers, name, None)
        if named is None or not _makes_frames(named):
            return said  # not a video model: its kind is the load's to refuse
    case = "no-image"
    try:
        why = _reference_refused(diffusers, name, configs)
    except ConfigNotRead as exc:
        case = "unread"
        why = f"its configs do not say whether its image-to-video form runs its weights: {exc}"
    if why is not None:
        said.add(IMAGE_TO_VIDEO, _reference_detail(label, name, why), case=case)
    elif host_name is not None and name in VIDEO_IMAGE_FORMS:
        form = VIDEO_IMAGE_FORMS[name]
        lacking = packages_lacking([form], host_name)
        if lacking is not None:
            refusal = packages_refused([form], label, host_name, _TO_VIDEO_FROM_A_PICTURE)
            said.add(IMAGE_TO_VIDEO, str(refusal or ""), **lacking)
    return said


def _class_refusals(
    said: Refusals, diffusers: Any, index: dict[str, Any], request: dict[str, Any], label: str
) -> None:
    """Into ``said``, what the load's rule of the model's class refuses of
    what each agent asks of it (`_check_class`): ``inputs``, of any agent,
    or ``task``, with each refused agent's own facts (``agents``)."""
    name = str(index.get("_class_name"))
    tasks = {str(a): str(t) for a, t in (request.get("tasks") or {}).items() if t in HUB_TASKS}
    if tasks:
        try:
            _check_classes(index, label, diffusers)
        except HostError as exc:
            said.add("task", exc.message, case="no-such-class",
                     agents={agent: {"case": "no-such-class"} for agent in tasks})  # fmt: skip
            return
    elif not isinstance(getattr(diffusers, name, None), type):
        return  # the look at its files says so
    refused: dict[str, dict[str, Any]] = {}
    first = ""
    for agent, task in sorted(tasks.items()) or [("", _own_task(getattr(diffusers, name)))]:
        try:
            _check_class(diffusers, name, task, label)
        except ClassRefused as exc:
            if exc.kind == "inputs":
                said.add("inputs", exc.message, **exc.facts)
                return
            first = first or exc.message
            refused[agent] = {**exc.facts, "task": task}
    if refused:
        facts = next(iter(refused.values()))
        said.add("task", first, case=facts["case"], agents=refused if tasks else {},
                 **{k: v for k, v in facts.items() if k != "case"})  # fmt: skip


def _tasks_known(request: dict[str, Any], runs: list[str] | None) -> bool:
    """Whether a look without the library can say that the class of a model
    runs what is asked of it: ``runs`` is what an earlier look of the same
    files refused nothing of (the ``answered`` of a look), None where there was
    none. A model of which nothing is known, with no agent named (``list
    --check`` of a folder), is left to a run's check and to the load."""
    tasks = {str(task) for task in (request.get("tasks") or {}).values()}
    return tasks <= set(runs or ()) and runs != []


# ── The look (docs/proposals/engines.md, "`look`") ──────────────────────


def look(request: dict[str, Any], job: Any) -> dict[str, Any]:
    """Whether a model or a LoRA is in the cache, whole, and what a load of the
    model would refuse of the agents' ``asks``, before any weight is read. The
    standard library says it where it can; PyTorch and diffusers are imported
    only for the rest. With ``remote``, in the download process, the hub is
    asked of what is not here."""
    asked = _in_a_loads_words(request)
    if request["remote"]:
        return _look_on_the_hub(asked, request, job)
    cache = hub_cache_of(os.environ)
    if request["what"] == "lora":
        path, why = job._engine._lora_file(asked)
        if path is None:
            repo = _repo_folder(cache, asked["model"])
            if not why and not os.path.isdir(repo):
                why = f"the cache has no folder of it ({repo})"
            return _not_here(cache, asked, why or NOT_IN_CACHE)
        return {"file": path, "files": [path, *_ref_file(cache, asked)]}
    engine, host, label = job._engine, job._host, _model_label(asked)
    named = str(asked["name"])  # a refusal is of a table, which a person knows by its name
    folder = request["folder"]
    if folder is None:
        repo = _repo_folder(cache, asked["model"])
        why = None
        if not os.path.isdir(repo):
            why = f"the cache has no folder of it ({repo})"
        elif _read_ref(repo, str(asked["revision"] or "main")):
            why = _index_only(repo)  # else the library says which revision it holds
        if why is None:
            engine._modules(host)
            folder, why = engine._cached(asked)
        if folder is None:
            return _not_here(cache, asked, why)
        index = _model_index(folder, label)
        _check_folder(folder, index, label, engine._diffusers)
    else:
        index = _model_index(folder, label)
    _check_tokenizers(host, folder, index, label)

    def configs() -> tuple[Any, list[Any], Any]:
        return _folder_configs(folder, index)

    refused = None
    if engine._diffusers is None:
        # What the library said of the asks that were answered of this folder
        # holds: it is asked only of a task that is new.
        runs = [_task_of(request["kind"], ask["inputs"]) for ask in request.get("answered") or []]
        refused = refused_before_load(None, asked, index, configs, named, host.name, runs or None)
    if refused is None:
        engine._modules(host)
        refused = refused_before_load(engine._diffusers, asked, index, configs, named, host.name)
    here = [folder] if not os.path.isabs(asked["model"]) else []
    return {
        "folder": folder,
        "files": _rests_on(folder, asked, index) + (_ref_file(cache, asked) if here else []),
        "refusals": _refusals_said(refused or Refusals(), request),
    }


def fetch(request: dict[str, Any], job: Any) -> str:
    """Download a model or a LoRA into the Hugging Face cache, by the hub's own
    library. What a stop keeps is wfpy's partial files (`_continued`), which
    the next download goes on from."""
    asked = _in_a_loads_words(request)
    job.partials(_repo_folder(hub_cache_of(os.environ), asked["model"]), remove=HUB_PARTIALS)

    def keeps(partial: str) -> None:
        # Each by its name: its folder has those of the repository's other
        # downloads, another LoRA's or the model's.
        job.partials(os.path.dirname(partial), keep=os.path.basename(partial))

    path: str = _hub_download(asked, job._fetching.send, keeps)["path"]
    return path


def discard(request: dict[str, Any], job: Any) -> dict[str, int]:
    """Remove what the downloads of a model or a LoRA that did not finish kept
    (their partial files, their notes), of every revision, for a download
    nobody will go on with; refused while one of its files is being fetched."""
    label = job._engine._called(request, request["what"])["label"]
    if request["what"] == "lora":
        label = f"LoRA {label}"
    kept = _drop_kept(hub_cache_of(os.environ), _in_a_loads_words(request), label) or {}
    return {"files": kept.get("partialsKept", 0), "bytes": kept.get("bytesKept", 0)}


def _drop_kept(cache: str, asked: dict[str, Any], label: str) -> dict[str, Any] | None:
    """What the downloads that did not finish had kept (`_unfinished`), now
    removed: of this model, or of this LoRA, alone."""
    busy = _partials_in_flight(cache, asked)
    if busy:
        raise HostError(
            "in-flight",
            f"{label}: a download of it is in flight ({busy[0]} is being fetched): "
            "nothing removed. Stop that pull, or let it finish, then discard",
        )
    # Every note of the model, each partial removed under its file's
    # lock (a pull that takes it after the look above keeps its own).
    kept = _unfinished(cache, asked, any_revision=True)
    busy = _drop_pull_note(cache, asked, any_revision=True)
    if busy:
        raise HostError(
            "in-flight",
            f"{label}: a download of it began while it was discarded ({busy[0]} is "
            "being fetched): that file and its note left. Stop that pull, or let it "
            "finish, then discard",
        )
    return kept


def search(request: dict[str, Any], job: Any) -> dict[str, Any]:
    """The hub's diffusers models for the words and the task."""
    return _hub_search(job._engine, request, job._host)


def inspect(request: dict[str, Any], job: Any) -> dict[str, Any]:
    """One repository of the hub: its facts, and what a load of it says."""
    dtype = request["table"].get("dtype")
    asked = {
        **_in_a_loads_words({**request, "what": "model"}),
        "dtype": dtype.get("default") if isinstance(dtype, dict) else dtype,
    }
    if request["prefer_variant"]:
        # The variant is a wish: it is taken where the repository has it.
        asked.update(preferVariant=asked["variant"], variant=None)
    return _hub_inspect(job._engine, asked, job._host)


def _task_of(kind: str, inputs: Any) -> str:
    """What an agent asks of its model in one word (`HUB_TASKS`): what the
    model is to make, and from what."""
    if kind == "audio":
        return "text-to-audio"
    if kind == "video":
        return IMAGE_TO_VIDEO if "reference" in inputs else "text-to-video"
    if "mask" in inputs:
        return "inpainting"
    return "image-to-image" if "reference" in inputs else "text-to-image"


def _in_a_loads_words(request: dict[str, Any]) -> dict[str, Any]:
    """What a look is asked, in the words of a load's request, and what the
    agents ask by agent (`refused_before_load`). Where no agent is named
    (``wfpy models list --check``) a reference is asked only of a class whose
    image-to-video form is made of it."""
    if request["what"] == "lora":
        return {
            "kind": "lora", "name": request["name"], "model": request["model"],
            "revision": request.get("revision"), "weightName": request.get("weight_name"),
            "tokenEnv": request["token"],
        }  # fmt: skip
    table, kind = request["table"], request["kind"]
    dtype = table.get("dtype")
    asks = {ask["agent"]: ask for ask in request["asks"] if ask["agent"] is not None}
    sizes, lengths = {}, {}
    for agent, ask in asks.items():
        options = ask["options"]
        sides = re.fullmatch(r"\s*(\d+)\s*x\s*(\d+)\s*", str(options.get("size") or ""))
        if kind == "video" and sides is not None:
            sizes[agent] = f"{int(sides[1])}x{int(sides[2])}"
        if kind == "audio" and options.get("seconds") is not None:
            lengths[agent] = float(options["seconds"])
    of_a_picture = kind == "video" and any("reference" in ask["inputs"] for ask in asks.values())
    return {
        "name": request["name"], "model": request["model"], "tokenEnv": request["token"],
        "revision": table.get("revision"), "variant": table.get("variant"),
        "dtypeParts": {k: v for k, v in dtype.items() if k != "default"}
        if isinstance(dtype, dict) else {},
        "forms": [IMAGE_TO_VIDEO] if of_a_picture or not asks else [],
        "formsWhereNamed": not asks,
        "tasks": {agent: _task_of(kind, ask["inputs"]) for agent, ask in asks.items()},
        "frameSizes": sizes, "seconds": lengths,
    }  # fmt: skip


def _not_here(cache: str, asked: dict[str, Any], why: str) -> dict[str, Any]:
    """The answer of a look for what is not in the cache, with what a download
    that did not finish left there."""
    said: dict[str, Any] = {
        "why": why,
        "partials": {"folder": cache, "remove": HUB_PARTIALS},
    }
    left = _unfinished(cache, asked)
    if left is not None:
        said["unfinished"] = {
            "bytes": left["bytesHave"], "of": left["bytesTotal"], "files": left["filesHave"],
            "of_files": left["filesTotal"], "no_size": left["sizesUnknown"],
            "kept_files": left["partialsKept"], "kept_bytes": left["bytesKept"],
            **({"since": left["startedAt"]} if left["startedAt"] else {}),
        }  # fmt: skip
    return said


def _ref_file(cache: str, asked: dict[str, Any]) -> list[str]:
    """The small file of the cache that says which commit the model's branch
    is; none for a commit."""
    repo = _repo_folder(cache, asked["model"])
    path = os.path.join(repo, "refs", str(asked["revision"] or "main"))
    return [path] if os.path.isfile(path) else []


def _rests_on(folder: str, asked: dict[str, Any], index: dict[str, Any]) -> list[str]:
    """What says that a model is here, and would load: its files, diffusers,
    whose classes it names, and the packages those call unguarded."""
    files = [
        os.path.join(root, name)
        for root, _dirs, names in os.walk(os.path.abspath(folder), followlinks=True)
        for name in sorted(names)
    ]
    needed = packages_needed(asked, str(index.get("_class_name")), index)
    for module in dict.fromkeys(["diffusers", *(need["module"] for need in needed)]):
        spec = importlib.util.find_spec(module)
        if spec is not None and spec.origin and os.path.isfile(spec.origin):
            files.append(os.path.abspath(spec.origin))
    return files


def _look_on_the_hub(asked: dict[str, Any], request: dict[str, Any], job: Any) -> dict[str, Any]:
    """In the download process: what a download of a model or a LoRA that is not
    in the cache would fetch, and what a load of the model would refuse, from its
    repository's index and configs. No weight is fetched. Of a model with no
    folder in the cache everything goes through a cache of its own: the look of
    diffusers writes ``model_index.json``, which would leave a folder of the
    model that reads as a copy that lacks its weights."""
    engine, host, label = job._engine, job._host, _model_label(asked)
    if not os.path.isdir(_repo_folder(hub_cache_of(os.environ), asked["model"])):
        os.environ["HF_HUB_CACHE"] = job.scratch()
    sizes_alone = request["what"] == "lora" or not request["kind"]
    judge = None if sizes_alone else _hub_refusals(asked, host, label)
    # Before diffusers is imported, whose download it has stop at the plan.
    planned = None
    if request["sizes"]:
        planned = _hub_download({**asked, "dryRun": True}, lambda line: None).get("planned")
    said: dict[str, Any] = {"why": "it is not in the cache"}
    if planned and planned.get("filesTotal") is not None:
        size = None if planned.get("sizesUnknown") else planned.get("bytesTotal")
        said["to_fetch"] = {"files": planned["filesTotal"], "bytes": size}
    if judge is not None:
        engine._modules(host)
        said["refusals"] = _refusals_said(judge(engine._diffusers), request)
    return said


# ── What a look refuses, in plain words ──────────────────────────────────

#: What a model makes, and the file types of the ports an agent makes it at.
_MAKES = {
    "image": ("pictures", ".png, .jpg or .webp"),
    "video": ("videos", ".mp4 or .gif"),
    "audio": ("sounds", ".wav, .flac, .mp3 or .ogg"),
}


def _refusals_said(refused: Refusals, request: dict[str, Any]) -> list[dict[str, Any]]:
    """Each refusal as a person reads it, one an agent where it is an agent's:
    what is wrong (``reason``, after wfpy's words of who), what to do (``fix``),
    a command that does it or that checks another model, and the load's own words
    (``detail``, ``message``)."""
    name = str(request["name"])
    asks = {ask["agent"]: ask for ask in request["asks"] if ask["agent"] is not None}
    said: list[dict[str, Any]] = []
    cannot = f"The model '{name}' cannot load."

    def one(kind: str, agent: Any, reason: str, fix: str, head: str = "", **more: Any) -> None:
        facts = refused.parts[kind]
        said.append({
            "kind": kind, "agent": agent, "reason": reason, "fix": fix, **more,
            **({"head": head} if head and not asks else {}),
            "detail": str(facts["detail"]), "message": refused[kind],
            "code": _LOADS_CODE.get(kind, "bad-options"),
        })  # fmt: skip

    giving = [agent for agent, ask in asks.items() if "reference" in ask["inputs"]] or [None]
    nobody = f"An agent that gives the model '{name}' a picture cannot use it."
    for kind in refused:
        facts = refused.parts[kind]
        case = facts.get("case")
        if case == "package":
            dists = list(facts["packages"])
            named = " and ".join(f"'{dist}'" for dist in dists)
            them = "them" if len(dists) > 1 else "it"
            install = facts["install"]
            missing = (
                f"The model host '{facts['host']}' is missing the Python "
                f"package{'s' if len(dists) > 1 else ''} {named}, which this model needs"
            )
            if kind == IMAGE_TO_VIDEO:
                for agent in giving:
                    whose = f"of '{agent}'" if agent else "of such an agent"
                    one(kind, agent, f"{missing} to make video from a picture.",
                        f"Install {them}, or remove the picture input {whose}.", nobody,
                        command=install)  # fmt: skip
                continue
            fix = f"Install {them} with: {install}"
            if facts.get("fetches"):
                # Said before the command, which ends the line: what is copied
                # from it is the command alone.
                fix = (
                    "This package downloads more models by itself the first time, and wfpy "
                    f"cannot show that download. To install it: {install}"
                )
            one(kind, None, f"{missing}.", fix, cannot, command=install)
        elif kind == IMAGE_TO_VIDEO:
            check = "wfpy models inspect <org/name> --task image-to-video"
            for agent in giving:
                whose = f"'{agent}'" if agent else "such an agent"
                gives = f", and '{agent}' gives it a picture" if agent else ""
                if case == "unread":
                    reason = (
                        "wfpy could not read whether this model can make video from a "
                        f"picture{gives}."
                    )
                    fix = f"Check that the model's files are whole, or give {whose} another model."
                else:
                    reason = f"This model makes video from text only{gives}."
                    fix = (
                        f"Give {whose} a model that makes video from a picture, or remove its "
                        "picture input."
                    )
                one(kind, agent, reason, fix, nobody, check=check)
        elif kind == "dtype":
            part, table = facts["part"], f"[models.{name}]"
            if case == "no-such-part":
                reason = f"Its table sets a dtype for a part '{part}', which it has not."
                fix = f"In dtype of {table}, name only its parts: {', '.join(facts['parts'])}."
            else:
                at = f"in {facts['dtype']}" if facts["dtype"] else "at a dtype of its own"
                reason = f"It cannot load its part '{part}' {at}."
                fix = f'Give the model one dtype (dtype = "bfloat16" in {table})'
                if facts["takes"]:
                    fix += f", or set a dtype of its own only for {', '.join(facts['takes'])}"
                fix += "."
            one(kind, None, reason, fix)
        elif kind == "inputs":
            one(kind, None, str(facts["reason"]), "Choose another model.", cannot)
        elif kind == "task":
            for agent, asked_of in sorted((facts.get("agents") or {}).items()) or [(None, facts)]:
                reason, fix, to_check = _task_said(asked_of, agent)
                one(kind, agent, reason, fix, cannot, check=to_check)
        elif kind == "size":
            multiple = facts["multiple"]
            for agent, size in sorted(facts["asked"].items()):
                one(kind, agent,
                    f"This model makes videos whose width and height divide by {multiple}, and "
                    f"'{agent}' asks for {size}.",
                    f"Use {' or '.join(facts['takes'][agent])} in options['size'] of "
                    f"'{agent}'.")  # fmt: skip
        elif kind == "length":
            most = facts["longest"]
            for agent, seconds in sorted(facts["asked"].items()):
                one(kind, agent,
                    f"This model makes at most {most} seconds of sound, and '{agent}' asks for "
                    f"{seconds:g}.",
                    f"Ask for {most} seconds or less in options['seconds'] of '{agent}'."
                )  # fmt: skip
    return said


#: The code a load refuses each kind with.
_LOADS_CODE = {"packages": "engine-missing", IMAGE_TO_VIDEO: "unsupported-pipeline",
               "inputs": "unsupported-pipeline", "task": "unsupported-pipeline"}  # fmt: skip


def _task_said(facts: dict[str, Any], agent: str | None) -> tuple[str, str, str | None]:
    """Why a model's class does not do what an agent asks of it
    (`driver._check_class`), what to do, and the command that checks
    another model: what the model is for first, then the agent."""
    case, task = facts.get("case"), str(facts.get("task") or "")
    who = f"'{agent}'" if agent is not None else "the agent"
    check = f"wfpy models inspect <org/name> --task {task}" if task in HUB_TASKS else None
    if case == "makes":
        wanted, _ = _MAKES["image" if task == "inpainting" else task.rpartition("-")[2]]
        if facts.get("makes") is None:
            return (
                f"wfpy cannot make {wanted} with this model.",
                f"Give {who} a model that makes {wanted}.",
                check,
            )
        makes, exts = _MAKES[str(facts.get("makes"))]
        return (
            f"This model makes {makes}, and the outputs of {who} are {wanted}.",
            f"Give {who} a model that makes {wanted}, or make its outputs {makes} ({exts}).",
            check,
        )
    if case == "needs-picture":
        return (
            f"This model makes a video from a picture, and {who} gives it none.",
            f"Give {who} a picture input, or a model that makes video from text.",
            check,
        )
    if case == "not-text-to-image" and agent is None:
        return (
            "wfpy cannot make a picture, a video or a sound with this model.",
            "Choose another model.",
            None,
        )
    if case == "not-text-to-image":
        return (
            "This model can only change a picture. wfpy needs one that can also make a picture "
            "from text."
            if facts.get("fromPicture")
            else "This model does not make pictures from text, and wfpy needs one that does.",
            f"Give {who} a model that makes pictures from text.",
            "wfpy models inspect <org/name> --task text-to-image",
        )
    if case == "no-such-form":
        mask = facts.get("form") == "inpainting"
        cannot = "repaint a part of a picture" if mask else "start from a picture"
        given = "a picture and a mask" if mask else "a picture"
        remove = "mask" if mask else "picture"
        return (
            f"This model cannot {cannot}, and {who} gives it {given}.",
            f"Give {who} a model that can, or remove its {remove} input.",
            check,
        )
    if case == "not-cancellable":
        return (
            "wfpy runs only models it can stop part way through, and it cannot stop this one.",
            "Choose another model.",
            check,
        )
    return (
        "The diffusers library of its model host does not have the code this model needs, and "
        "wfpy runs no code that comes with a model.",
        "Choose another model, or install a newer diffusers in the Python of the model host.",
        check,
    )


def _check_reference(
    diffusers: Any, request: dict[str, Any], folder: str, index: dict[str, Any], label: str
) -> None:
    """Refuse (``unsupported-pipeline``), before any weight is read, a load
    or an estimate whose request names the image-to-video form (an agent
    that gives a reference) of a video model the rule refuses."""
    if IMAGE_TO_VIDEO not in list(request.get("forms") or []):
        return
    name = str(index.get("_class_name"))
    named = getattr(diffusers, name, None)
    if named is None or not _makes_frames(named):
        return
    try:
        why = _reference_refused(diffusers, name, lambda: _folder_configs(folder, index))
    except ConfigNotRead as exc:
        why = f"its configs do not say whether its image-to-video form runs its weights: {exc}"
    if why is not None:
        raise _reference_refusal(label, name, why)


def _image_form_of(diffusers: Any, pipe: Any, label: str) -> Any:
    """The image-to-video form of a loaded text-to-video pipeline, made of
    its modules (shared, `_made_of_its_modules`), or ``unsupported-pipeline``
    in words where the model's configs say its family's form cannot run
    its weights, or it has none."""
    name = type(pipe).__name__
    form = VIDEO_IMAGE_FORMS.get(name)
    try:
        why = _reference_refused(diffusers, name, lambda: _pipe_configs(pipe))
    except ConfigNotRead as exc:
        why = f"its configs do not say whether {form} runs its weights: {exc}"
    if form is None or why is not None:
        raise _reference_refusal(label, name, why or f"no {form} is made of it")
    try:
        made = _made_of_its_modules(getattr(diffusers, form), pipe)
    except (TypeError, ValueError) as exc:
        raise HostError(
            "unsupported-pipeline", f"{label}: diffusers makes no {form} from {name}: {exc}"
        ) from None
    return made


def _pipe_configs(pipe: Any) -> tuple[Any, list[Any], Any]:
    """The configs `_image_form_refused` reads, of a loaded pipeline."""
    return (
        getattr(pipe, "config", {}),
        [
            getattr(t, "config", {})
            for t in (getattr(pipe, "transformer", None), getattr(pipe, "transformer_2", None))
            if t is not None
        ],
        getattr(getattr(pipe, "vae", None), "config", {}),
    )


def _made_of_its_modules(cls: Any, pipe: Any) -> Any:
    """``cls`` made by its constructor of ``pipe``'s modules and of the
    values of ``pipe``'s configuration its constructor takes, an optional
    module ``pipe`` has not left at its default: what diffusers'
    ``DiffusionPipeline.from_pipe`` passes the constructor, without that
    method's last step, ``new_pipeline.to(dtype=dtype)``, which casts the
    modules the two pipelines share in place, to float32 where no dtype is
    given (a loaded float16 model's weights doubled), and with a dtype
    given, the parameters a load keeps in float32 too. The auto pipelines'
    ``from_pipe`` of an image model's forms makes no such cast."""
    components = dict(getattr(pipe, "components", None) or {})
    config = dict(getattr(pipe, "config", None) or {})
    optional = set(getattr(cls, "_optional_components", None) or ())
    given: dict[str, Any] = {}
    for name, parameter in python_inspect.signature(cls.__init__).parameters.items():
        if name == "self" or parameter.kind in (parameter.VAR_POSITIONAL, parameter.VAR_KEYWORD):
            continue
        if name in components:
            given[name] = components[name]
        elif name in optional:
            continue
        elif name in config:
            given[name] = config[name]
        elif f"_{name}" in config:
            given[name] = config[f"_{name}"]
        elif parameter.default is parameter.empty:
            raise ValueError(f"{cls.__name__} needs {name}, which {type(pipe).__name__} has not")
    return cls(**given)


#: What writing an .mp4 needs (``diffusers.utils.export_to_video``), as the
#: modules and the distributions a message names.
_MP4_NEEDS = (("imageio", "imageio"), ("imageio_ffmpeg", "imageio-ffmpeg"))


def _check_mp4_writer(host: Host) -> None:
    """Refuse (``engine-missing``), before any step, an .mp4 output on an
    interpreter that cannot write one: ``export_to_video`` falls back to
    OpenCV without imageio, and raises after the generation with imageio
    but without imageio-ffmpeg (``AttributeError: Found an existing imageio
    backend ...``)."""
    missing = [dist for module, dist in _MP4_NEEDS if not _found(module)]
    if not missing:
        try:
            importlib.import_module("imageio_ffmpeg").get_ffmpeg_exe()
            return
        except Exception as exc:  # noqa: BLE001 - said as the detail
            why = f"{type(exc).__name__}: {_first_line(exc)}"
        cannot = f"model host '{host.name}' cannot write an .mp4 file"
        instead = "give the output port the extension .gif"
        raise HostError("engine-missing", _no_ffmpeg(cannot, instead, why))
    are = "is" if len(missing) == 1 else "are"
    said = InParts(
        ("", f"host '{host.name}' ({sys.executable}): "),
        ("reason", "this host cannot write the video: an .mp4 file is written through imageio's "
         f"ffmpeg, and it needs {' and '.join(missing)}, which {are} not installed for this "
         "interpreter"),
        ("", ": "),
        ("fix", "install wfpy[video] in it (or imageio imageio-ffmpeg, where wfpy is not "
         "installed), or give the output port the extension .gif"),
        case="video-writer", packages=missing, python=_this_python(), command=_pip(missing),
    )  # fmt: skip
    raise HostError("engine-missing", said)


#: The components a video pipeline's index names that make sound with its
#: frames (LTX-2's ``audio_vae`` and ``vocoder``): its call gives the sound
#: beside the frames, which a video agent does not keep.
VIDEO_SOUND_PARTS = ("audio_vae", "vocoder")


def _sound_dropped(pipeline: str, whose: str = "its") -> str:
    """The words of a video model that makes sound with its frames, which a
    video agent does not keep: said by the run's line (``whose`` the
    agent's name, once a run) and by ``inspect``."""
    return (
        f"this model makes sound with its video, but a video agent keeps only the picture, so "
        f"{whose} .mp4 has no sound. Detail: {pipeline} gives its sound as `audio`, which wfpy "
        "does not write."
    )


def _write_video(
    utils: Any, pil: Any, frames: list[Any], output: dict[str, Any], fps: int
) -> dict[str, Any]:
    """Write one video at the path the request gives, in the format of its
    extension: an .mp4 through diffusers' ``export_to_video`` (imageio's
    ffmpeg, libx264), a .gif through ``export_to_gif`` (Pillow). Its
    figures are the file's: a GIF's frame count is read back (Pillow merges
    a frame equal to the one before it, its time added to that one's), and
    its rate is the one its frame time in hundredths of a second gives
    (``export_to_gif`` writes ``1000 // fps`` ms, which Pillow truncates)."""
    path = str(output["path"])
    width, height = frames[0].size
    item: dict[str, Any] = {
        "port": output.get("port"),
        "path": path,
        "width": width,
        "height": height,
        "frames": len(frames),
        "framesMade": len(frames),
        "fps": fps,
        "seed": int(output["seed"]),
    }
    if os.path.splitext(path)[1].lower() == ".mp4":
        utils.export_to_video(frames, path, fps=fps)
        item["seconds"] = round(len(frames) / fps, 3)
        return item
    utils.export_to_gif(frames, path, fps=fps)
    with pil.open(path) as held:
        item["frames"] = int(getattr(held, "n_frames", 1))
    centis = int((1000 // fps) / 10)
    if centis * 10 * fps != 1000:
        item["fileFps"] = round(100 / centis, 2)
    # A merged frame's time is the one's before it: the length is all of them.
    item["seconds"] = round(len(frames) * centis / 100, 3)
    return item


#: diffusers' warning of a model part a LoRA has no key of
#: (``diffusers.loaders.peft``), held to the library by the drift check.
_NO_KEYS = re.compile(r"No LoRA keys associated to (\w+) found with the prefix=")


def _adapter_name(path: str) -> str:
    """The name a LoRA's adapter has in a model: of its file, resolved, so
    that two tables that name one file share one adapter, and a name that
    peft takes (no dot)."""
    digest = hashlib.sha1(os.path.realpath(path).encode("utf-8")).hexdigest()
    return f"wfpy_{digest[:16]}"


def _holds(pipe: Any, adapter: str) -> bool:
    """Whether a part of the pipeline holds the adapter."""
    listed = pipe.get_list_adapters() or {}
    return any(adapter in names for names in listed.values())


def _layers_holding(pipe: Any, adapter: str) -> int:
    """How many layers of the pipeline's parts took weights of the adapter:
    peft's LoRA layers, whose ``lora_A`` holds a matrix for each adapter."""
    parts = getattr(pipe, "_lora_loadable_modules", None) or ()
    count = 0
    for part in parts:
        named = getattr(getattr(pipe, part, None), "named_modules", None)
        if not callable(named):
            continue
        for _, module in named():
            held = getattr(module, "lora_A", None)
            if held is not None and adapter in held:
                count += 1
    return count


def _placed(placed: int, layers: int, said: _LibraryWarnings) -> str:
    """How much of a LoRA a model took, in words: its layers that found a
    layer of the model, and what diffusers said of the others."""
    if layers:
        text = f"{placed} of the {layers} layers it has weights for are in the model"
    else:
        text = f"{placed} layers of the model took weights of it"
    if said.unplaced:
        text += f", and diffusers found no place for the weights of {said.unplaced}"
    if said.unfilled:
        text += f", and {said.unfilled} layers it made had no weights in the file"
    return text


def _refuse_a_file_named_twice(loras: list[dict[str, Any]], files: list[str]) -> None:
    """Refuse (``bad-options``) a call that names one LoRA file twice: its
    adapter is one, and diffusers would give it the last weight twice."""
    seen: dict[str, int] = {}
    for index, path in enumerate(files):
        real = os.path.realpath(path)
        if real in seen:
            first = seen[real]
            one, two = loras[first], loras[index]
            same = path if files[first] == path else f"{files[first]} and {path}"
            raise HostError(
                "bad-options",
                f"options['loras'] names one LoRA file twice: '{_lora_name(one)}' "
                f"({_lora_label(one)}) and '{_lora_name(two)}' ({_lora_label(two)}) are both "
                f"{same}, one adapter in the model; name it once, with the weight wanted",
                lora=_lora_name(two),
            )
        seen[real] = index


def _refusal(exc: BaseException) -> str:
    """The library's refusal of a LoRA: its first line, and the first that
    names the sizes of a layer that does not fit (PyTorch's load of a state
    dict lists one line for each)."""
    lines = [line.strip() for line in str(exc).strip().splitlines() if line.strip()]
    if not lines:
        return type(exc).__name__
    sizes = [line for line in lines[1:] if line.startswith("size mismatch")]
    head = _start_of(lines[0], _REFUSAL_CHARS)
    if not sizes:
        return head
    more = f" (and {len(sizes) - 1} more)" if len(sizes) > 1 else ""
    return f"{head} {sizes[0]}{more}"


#: The most of a line of the library's refusal a message quotes.
_REFUSAL_CHARS = 400


def _turn_on(pipe: Any, adapters: list[str], loras: list[dict[str, Any]]) -> None:
    """The call's LoRAs on, each at its weight, and no other: under the
    model's lock, before the call."""
    weights = [float(lora.get("weight", 1.0)) for lora in loras]
    try:
        pipe.set_adapters(adapters, weights)
        pipe.enable_lora()
    except Exception as exc:  # noqa: BLE001 - the pipeline is not called again
        traceback.print_exc()
        _turn_off(pipe)
        raise HostError(
            "failed",
            f"{type(pipe).__name__} could not turn its LoRAs on: {type(exc).__name__}: {exc}",
            untrusted=True,
        ) from None


def _turn_off(pipe: Any) -> None:
    """Every LoRA of the model off: the state between its calls, in which a
    call without LoRAs runs as on a model that never had one."""
    try:
        pipe.disable_lora()
    except Exception as exc:  # noqa: BLE001 - a pipeline left with a LoRA on is not trusted
        traceback.print_exc()
        raise HostError(
            "failed",
            f"{type(pipe).__name__} could not turn its LoRAs off: {type(exc).__name__}: {exc}",
            untrusted=True,
        ) from None


#: diffusers' warning of the weights of a LoRA it found no layer for, and
#: of the layers it made that the file had no weights for
#: (``diffusers.utils.peft_utils``), held to the library by the drift check.
_UNEXPECTED = "Loading adapter weights from state_dict led to unexpected keys found in the model:"
_MISSING = "Loading adapter weights from state_dict led to missing keys in the model:"


def _layers_named(text: str) -> int:
    """The layers a list of peft's keys (``<layer>.lora_A.weight, ...``)
    names."""
    layers = set()
    for key in text.split(","):
        key = key.strip().rstrip(". ")
        for mark in (".lora_", ".lokr_"):
            if mark in key:
                layers.add(key.split(mark, 1)[0])
                break
    return len(layers)


class _LibraryWarnings(logging.Handler):
    """What diffusers warns of while it loads a LoRA: the model parts it
    found no key of (``No LoRA keys associated to <class> found ...``), for
    the message of one it loads into nothing, and the layers of the file it
    found no place for, or made and found no weights for, for one it would
    load in part. diffusers' own level is lowered to its warnings for the
    load (``DIFFUSERS_VERBOSITY=error`` would hide them), and put back."""

    def __init__(self) -> None:
        super().__init__(logging.WARNING)
        self.parts: list[str] = []
        self.unplaced = 0
        self.unfilled = 0
        self._thread = threading.get_ident()

    def emit(self, record: logging.LogRecord) -> None:
        if record.thread != self._thread:
            return  # another load, into another model
        text = record.getMessage()
        found = _NO_KEYS.match(text)
        if found and found.group(1) not in self.parts:
            self.parts.append(found.group(1))
        if text.startswith(_UNEXPECTED):
            unexpected, _, missing = text[len(_UNEXPECTED) :].partition(_MISSING)
            self.unplaced += _layers_named(unexpected)
            self.unfilled += _layers_named(missing)
        elif text.startswith(_MISSING):
            self.unfilled += _layers_named(text[len(_MISSING) :])

    def __enter__(self) -> _LibraryWarnings:
        logger = logging.getLogger("diffusers")
        with _WARNINGS_LOCK:
            if not _WARNINGS_HELD:
                _WARNINGS_HELD.append(logger.level)
                if logger.getEffectiveLevel() > logging.WARNING:
                    logger.setLevel(logging.WARNING)
            else:
                _WARNINGS_HELD.append(_WARNINGS_HELD[0])
        logger.addHandler(self)
        return self

    def __exit__(self, *exc: Any) -> None:
        logger = logging.getLogger("diffusers")
        logger.removeHandler(self)
        with _WARNINGS_LOCK:
            level = _WARNINGS_HELD.pop()
            if not _WARNINGS_HELD:
                logger.setLevel(level)


#: The level diffusers' logger had before the first load of a LoRA that is
#: still running, one entry a load: the last to end puts it back.
_WARNINGS_LOCK = threading.Lock()
_WARNINGS_HELD: list[int] = []


def _dtype_said(default: str, parts: dict[str, str]) -> str:
    """A model's dtypes as the run's lines say them: ``float16``, or
    ``bfloat16, vae at float32``."""
    if not parts:
        return default
    return default + "".join(f", {part} at {dtype}" for part, dtype in sorted(parts.items()))


def _dtype_of(model: Any) -> str:
    """A loaded model's dtypes, said (`_dtype_said`)."""
    return _dtype_said(str(model.dtype), dict(getattr(model, "dtype_parts", None) or {}))


def _parts_hint(model: Any, pipeline: str) -> str:
    """Where the pipeline takes a dtype for a part (`PART_DTYPES`), the
    part a blank output's words can name: the model's one dtype is the cure
    otherwise."""
    takes = sorted(PART_DTYPES.get(pipeline, {}))
    if not takes:
        return ""
    example = f'dtype = {{ default = "{model.dtype}", {takes[-1]} = "float32" }}'
    return f", or only a part of it ({', '.join(takes)}), as in {example}"


def _check_not_blank(
    image: Any, output: dict[str, Any], options: dict[str, Any], model: Any, pipeline: str
) -> None:
    """Refuse (``blank-output``) an image of one colour, every pixel the same
    value in each band (Pillow's ``getextrema``, one pass in C): what a
    pipeline makes, without an error, of numbers that were not finite. The
    pipeline did not raise, so the model is kept; nothing is written."""
    extrema = image.getextrema()
    bands = extrema if isinstance(extrema[0], tuple) else (extrema,)
    if any(low != high for low, high in bands):
        return
    value = ", ".join(str(low) for low, _ in bands)
    table = _name_of(model)
    given = [f"options['{key}']" for key in ("sampler", "extra") if options.get(key)]
    suits = " or ".join(given) if given else "an option of the agent"
    raise HostError(
        "blank-output",
        f"{pipeline} made an image of one colour for output {output.get('port')!r} (every pixel "
        f"{value}), and it was not delivered. Either the model's numbers were not finite at "
        f'{_dtype_of(model)}: set dtype = "float32" (or "bfloat16", where the device runs it) '
        f"in [models.{table}]{_parts_hint(model, pipeline)}; or {suits} does not suit the "
        "model: remove it. The model stays loaded",
    )


#: The pipelines that decide inside their call whether they run
#: classifier-free guidance, by ``do_classifier_free_guidance = guidance_scale
#: > 1.0``, and have no attribute that says it: CogVideoX's and Stable
#: Audio's (the drift check holds the line in each).
_GUIDED_ABOVE_ONE = ("CogVideoX", "StableAudio")


def _tiles(vae: Any) -> bool:
    """Whether a VAE tiles: it holds ``use_tiling``. Every VAE of diffusers
    has ``enable_tiling`` (``AutoencoderMixin``'s), which raises
    ``NotImplementedError`` on one that does not."""
    return (
        vae is not None
        and hasattr(vae, "use_tiling")
        and callable(getattr(vae, "enable_tiling", None))
        and callable(getattr(vae, "disable_tiling", None))
    )


def _set_tiling(vae: Any, tiles: bool, on: bool, name: str) -> None:
    """Turn a VAE's tiling on or off, where it tiles; an error of it is said
    as the VAE's, and the pipeline has not been called."""
    if not tiles:
        return
    try:
        if on:
            vae.enable_tiling()
        else:
            vae.disable_tiling()
    except Exception as exc:  # noqa: BLE001 - said, with its type
        raise HostError(
            "failed",
            f"{name}'s VAE ({type(vae).__name__}) refused to turn its tiling "
            f"{'on' if on else 'off'}: {type(exc).__name__}: {exc}",
        ) from None


def _check_not_blank_video(
    frames: list[Any], output: dict[str, Any], model: Any, name: str
) -> None:
    """Refuse (``blank-output``) a video whose every frame is of one colour:
    what a pipeline makes, without an error, of numbers that were not
    finite. The pipeline did not raise, so the model is kept; nothing is
    written."""
    for frame in frames:
        extrema = frame.getextrema()
        bands = extrema if isinstance(extrema[0], tuple) else (extrema,)
        if any(low != high for low, high in bands):
            return
    extrema = frames[0].getextrema()
    bands = extrema if isinstance(extrema[0], tuple) else (extrema,)
    value = ", ".join(str(low) for low, _ in bands)
    table = _name_of(model)
    raise HostError(
        "blank-output",
        f"{name} made a video whose {len(frames)} frames are each of one colour for output "
        f"{output.get('port')!r} (the first every pixel {value}), and it was not delivered: the "
        f"model's numbers were not finite at {_dtype_of(model)}; set dtype = \"float32\" (or "
        f'"bfloat16", where the device runs it) in [models.{table}]{_parts_hint(model, name)}. '
        "The model stays loaded",
    )


def _sampler(diffusers: Any, pipe: Any, options: dict[str, Any]) -> Any:
    """The scheduler of ``options["sampler"]`` for one call of ``pipe``, or
    None without the option: the entry's class of ``SAMPLERS``, made from
    the configuration of the pipeline's own scheduler with the entry's values
    over it. Refused (``bad-options``), before any step: every sampler on a
    flow-matching model (``_flow_matching``), whose settings the table's
    entries would break, and a class the pipeline's scheduler does not list
    among its ``compatibles``, with the samplers of the table it takes."""
    chosen = options.get("sampler")
    if chosen is None:
        return None
    name = type(pipe).__name__
    entry = SAMPLERS.get(str(chosen))
    if entry is None:
        raise HostError(
            "bad-options", f"no sampler {chosen!r}; the samplers are {', '.join(SAMPLERS)}"
        )
    own = getattr(pipe, "scheduler", None)
    compatibles = getattr(own, "compatibles", None)
    if own is None or compatibles is None:
        raise HostError(
            "bad-options",
            f"{name} has no scheduler that lists the schedulers it can be replaced by, so it "
            "takes no sampler: remove options['sampler']",
        )
    flow = _flow_matching(own)
    if flow:
        raise HostError(
            "bad-options",
            f"{name} runs a flow-matching model ({type(own).__name__} with {flow}), and a "
            f"flow-matching model takes no sampler of wfpy's table, {chosen!r} included: it "
            "runs with its own scheduler; remove options['sampler']",
        )
    listed = {getattr(cls, "__name__", "") for cls in compatibles}
    if _LCM_FROM in listed:
        # LCM's scheduler lists no other, and none lists it; diffusers makes
        # it from a discrete-time diffusion model's scheduler for an LCM
        # LoRA (LCMScheduler.from_config(pipe.scheduler.config)), and it
        # gives Vega and SDXL base a picture, a poor one at 4 steps without
        # such a LoRA.
        listed.add("LCMScheduler")
    if entry[0] not in listed:
        taken = [key for key, (cls, _) in SAMPLERS.items() if cls in listed]
        raise HostError(
            "bad-options",
            f"{name} runs {type(own).__name__}, and sampler {chosen!r} ({entry[0]}) is not "
            f"among the schedulers it can be replaced by; the samplers this model takes are "
            f"{', '.join(taken) or 'none'}",
        )
    return getattr(diffusers, entry[0]).from_config(own.config, **entry[1])


#: The schedulers whose configuration a flow ``shift`` is read from, by
#: class: the key it is read as, whether the scheduler reads it only with
#: ``use_flow_sigmas`` true, and the library's line that reads it, which the
#: drift check holds. A scheduler with ``use_dynamic_shifting`` shifts by the
#: picture's size (``mu``, which the pipeline computes) and reads none.
SHIFTS: dict[str, tuple[str, bool, tuple[str, str]]] = {
    "FlowMatchEulerDiscreteScheduler": (
        "shift",
        False,
        (
            "diffusers.schedulers.scheduling_flow_match_euler_discrete",
            "sigmas = self.shift * sigmas / (1 + (self.shift - 1) * sigmas)",
        ),
    ),
    "UniPCMultistepScheduler": (
        "flow_shift",
        True,
        (
            "diffusers.schedulers.scheduling_unipc_multistep",
            "sigmas = self.config.flow_shift * sigmas / (1 + (self.config.flow_shift - 1) * "
            "sigmas)",
        ),
    ),
    "DPMSolverMultistepScheduler": (
        "flow_shift",
        True,
        (
            "diffusers.schedulers.scheduling_dpmsolver_multistep",
            "sigmas = np.flip(self.config.flow_shift * sigmas / (1 + (self.config.flow_shift - 1) "
            "* sigmas))[:-1].copy()",
        ),
    ),
}


#: The flags of a scheduler's config that its ``set_timesteps`` reads before
#: ``use_flow_sigmas``, each a branch that then reads no ``flow_shift``
#: (diffusers 0.43.0; the drift check holds the order).
SHIFT_BEFORE: dict[str, tuple[str, ...]] = {
    "UniPCMultistepScheduler": (
        "use_karras_sigmas", "use_exponential_sigmas", "use_beta_sigmas"
    ),
    "DPMSolverMultistepScheduler": (
        "use_karras_sigmas", "use_lu_lambdas", "use_exponential_sigmas", "use_beta_sigmas"
    ),
}  # fmt: skip


def _shift_refused(cls: str, config: Any) -> str | None:
    """Why a scheduler of the class ``cls`` and the configuration ``config``
    reads no ``shift`` (`SHIFTS`), or None where it reads one."""
    entry = SHIFTS.get(cls)
    if entry is None:
        return (
            f"it runs {cls}, which reads no flow shift; a shift is read by "
            "FlowMatchEulerDiscreteScheduler, and by UniPCMultistepScheduler and "
            "DPMSolverMultistepScheduler with use_flow_sigmas"
        )
    try:
        sigmas, dynamic = config.get("use_flow_sigmas"), config.get("use_dynamic_shifting")
    except AttributeError:
        return f"its {cls} has no configuration wfpy reads"
    if entry[1] and sigmas is not True:
        return f"it runs {cls} without use_flow_sigmas, which then reads no flow_shift"
    # Read before use_flow_sigmas by `set_timesteps` (`SHIFT_BEFORE`), so
    # that flow_shift is then not read.
    before = [flag for flag in SHIFT_BEFORE.get(cls, ()) if config.get(flag) is True]
    if before:
        return (
            f"its {cls} sets {' and '.join(before)}, which its set_timesteps reads before "
            "use_flow_sigmas, and then reads no flow_shift"
        )
    if dynamic is True:
        return (
            f"its {cls} sets use_dynamic_shifting: it shifts by the picture's size (mu), which "
            "the pipeline computes, and reads no shift"
        )
    return None


def _shifted(pipe: Any, options: dict[str, Any]) -> Any:
    """The scheduler of ``options["shift"]`` for one call of ``pipe``, or
    None without the option: the pipeline's own, made again from its
    configuration with the shift under the key its class reads (`SHIFTS`).
    Refused (``bad-options``), before any step, where the scheduler reads
    none, and for a shift that is not more than 0."""
    if options.get("shift") is None:
        return None
    value = options["shift"]
    name = type(pipe).__name__
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not value > 0:
        raise HostError("bad-options", f"shift must be a number more than 0, not {value!r}")
    own: Any = getattr(pipe, "scheduler", None)
    cls = type(own).__name__
    why = (
        _shift_refused(cls, getattr(own, "config", None) or {})
        if own is not None
        else "it has no scheduler"
    )
    if why is not None:
        raise HostError(
            "bad-options",
            f"this model cannot take options['shift']: its noise schedule has no shift to set. "
            f"Remove options['shift'] from the agent. Detail: {name} takes no shift: {why}.",
        )
    return type(own).from_config(own.config, **{SHIFTS[cls][0]: float(value)})


#: A scheduler that lists this one as compatible is of the discrete-time
#: diffusion models (diffusers' KarrasDiffusionSchedulers), which take
#: ``lcm`` too.
_LCM_FROM = "EulerDiscreteScheduler"
#: The schedulers of diffusers 0.43 that are flow matching by their class:
#: ``FlowMatchEulerDiscreteScheduler``, ``FlowMatchHeunDiscreteScheduler``,
#: ``FlowMatchLCMScheduler``, ``FlowMapEulerDiscreteScheduler``.
_FLOW_CLASSES = ("FlowMatch", "FlowMap")


def _flow_matching(scheduler: Any) -> str:
    """What says that ``scheduler`` runs a flow-matching model, or "": a
    flow-match class, or a configuration with ``prediction_type`` =
    ``"flow_prediction"`` or ``use_flow_sigmas`` true (diffusers' multistep
    schedulers, as Sana's ``DPMSolverMultistepScheduler`` is configured)."""
    cls = type(scheduler).__name__
    if cls.startswith(_FLOW_CLASSES):
        return "a flow-match scheduler class"
    config = getattr(scheduler, "config", None) or {}
    try:
        prediction = config.get("prediction_type")
        sigmas = config.get("use_flow_sigmas")
    except AttributeError:
        return ""
    if prediction == "flow_prediction":
        return "prediction_type = 'flow_prediction'"
    if sigmas is True:
        return "use_flow_sigmas = true"
    return ""


def _negative_prompt_unused(
    pipe: Any, request: dict[str, Any], call: dict[str, Any] | None = None
) -> dict[str, Any] | None:
    """What the reply says when a call was sent a negative prompt and ran
    without classifier-free guidance, which a diffusers pipeline needs to use
    it and turns off without a word (at a guidance of 1 or below, on SDXL).
    Read from the pipeline after its call (``do_classifier_free_guidance``,
    which diffusers sets from the call's guidance and the model); for a
    pipeline of ``_GUIDED_ABOVE_ONE``, which decides it inside its call
    (``guidance_scale > 1.0``), from ``call``'s guidance or the call's
    default. Another pipeline without that attribute is not said to have
    dropped anything."""
    if not str(request.get("negativePrompt") or "").strip():
        return None
    try:
        guided = getattr(pipe, "do_classifier_free_guidance", None)
        guidance = getattr(pipe, "guidance_scale", None)
    except Exception:  # noqa: BLE001 - a property of the pipeline's own: nothing is said
        return None
    if guided is None and call is not None and type(pipe).__name__.startswith(_GUIDED_ABOVE_ONE):
        given = call.get("guidance_scale")
        if given is None:
            default = _call_parameters(pipe).get("guidance_scale")
            given = getattr(default, "default", None)
        if isinstance(given, (int, float)) and not isinstance(given, bool):
            guidance = float(given)
            guided = guidance > 1.0
    if guided is not False:
        return None
    unused: dict[str, Any] = {"pipeline": type(pipe).__name__}
    if isinstance(guidance, (int, float)) and not isinstance(guidance, bool):
        unused["guidance"] = float(guidance)
    return unused


def _save_image(
    png: Any,
    image: Any,
    output: dict[str, Any],
    request: dict[str, Any],
    options: dict[str, Any],
    label: str,
    form: str,
    steps: Any,
) -> dict[str, Any]:
    """Write one image at the path the request gives, in the format of its
    extension; a PNG carries the generation's parameters."""
    path = str(output["path"])
    if os.path.splitext(path)[1].lower() == ".png":
        facts = {
            "model": label,
            "form": form,
            "prompt": request.get("prompt", ""),
            "negativePrompt": request.get("negativePrompt"),
            "seed": int(output["seed"]),
            "steps": steps,
            "port": output.get("port"),
            **{
                key: options[key]
                for key in ("size", "guidance", "strength", "sampler", "extra")
                if key in options
            },
            **(
                {"loras": [_lora_fact(lora) for lora in request["loras"]]}
                if request.get("loras")
                else {}
            ),
            **(request.get("parameters") or {}),
        }
        info = png.PngInfo()
        info.add_text("parameters", json.dumps(facts, sort_keys=True))
        image.save(path, pnginfo=info)
    else:
        image.save(path)
    width, height = image.size
    return {"port": output.get("port"), "path": path, "width": width, "height": height, "frames": 1}


def _lora_fact(lora: dict[str, Any]) -> dict[str, Any]:
    """A LoRA as a PNG's parameters say it: its name, where it is from, its
    weight."""
    fact = {"name": _lora_name(lora), "model": lora.get("model"), "weight": lora.get("weight")}
    for key in ("revision", "weightName"):
        if lora.get(key):
            fact[key] = lora[key]
    return fact


def _hub_download(
    request: dict[str, Any],
    send: Callable[[dict[str, Any]], None],
    keeps: Callable[[str], None] = lambda partial: None,
) -> dict[str, Any]:
    """In the download process: a model's or a LoRA's files from the Hugging
    Face hub into its cache, and their ``path``; with ``dryRun`` what it would
    fetch (``planned``), and nothing fetched. How far it is goes to ``send``,
    and each partial file a stop leaves for the next download to ``keeps``."""
    tally: _Tally | None = None
    try:
        # Its bars would fill the host's stderr with carriage returns: the
        # events say how far the download is instead.
        os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
        if os.environ.get("WFPY_DOWNLOAD_XET") != "1":
            # A model's or a LoRA's files over plain HTTP, which a download goes on
            # from (`_continued`); the Xet downloader keeps nothing of a
            # file it did not finish (hf_xet 1.8.2: chunk cache 0 bytes).
            os.environ["HF_HUB_DISABLE_XET"] = "1"
        # The hub first, and its snapshot download made one that says what
        # it will fetch, before diffusers binds it by name at its import.
        hub = importlib.import_module("huggingface_hub")
        tally = _Tally(request, send, keeps)
        setattr(hub, "snapshot_download", tally.planned(hub.snapshot_download))  # noqa: B010
        _install_continuation(tally)
        diffusers = importlib.import_module("diffusers")
        tally.start(_hub_cache())
        token_env = request.get("tokenEnv")
        # No token unless the table names the variable that holds one.
        token = os.environ.get(str(token_env)) if token_env else False
        if request.get("kind") == "lora":
            # A LoRA: its one file, or the .safetensors files at the top of
            # its repository, which the engine chooses among.
            revision = request.get("revision") or None
            if request.get("weightName"):
                path = tally.planned(hub.hf_hub_download)(
                    str(request.get("model")),
                    str(request["weightName"]),
                    revision=revision,
                    token=token,
                )
            else:
                path = hub.snapshot_download(
                    str(request.get("model")), revision=revision, token=token, **_LORA_PATTERNS
                )
        else:
            path = diffusers.DiffusionPipeline.download(
                str(request.get("model")), **_hub_kwargs(request, token=token)
            )
        return {"path": str(path)}
    except _PlannedOnly:
        # A dry look: what the download would fetch, and nothing fetched.
        return {"path": "", "planned": tally.state() if tally else None}
    except BaseException as exc:  # noqa: BLE001 - said to the host, whatever it is
        traceback.print_exc()
        raise HostError(*_download_failure(exc, request)) from None
    finally:
        try:
            # The last state: the host's figures at the end are the download's
            # whole.
            if tally is not None:
                tally.stop()
        except (OSError, ValueError):
            pass  # the host is gone: no one reads them


def _blob_bytes(folder: str) -> int:
    """The bytes under a repository's ``blobs`` folder, files being written
    included: what a download has fetched so far. A whole file can be a link
    to the cache's shared store (huggingface_hub 2.8), and counts as the file
    it links to."""
    total = 0
    try:
        with os.scandir(folder) as entries:
            for entry in entries:
                try:
                    if entry.is_file():
                        total += entry.stat().st_size
                except OSError:
                    pass
    except OSError:
        return 0
    return total


class _PlannedOnly(BaseException):
    """A dry look's end, once the hub has said what it would fetch (or that
    it cannot say): a ``BaseException``, so that no library's ``except
    Exception`` goes on to the download."""


class _Tally:
    """What a download process will fetch and has written, said to its host
    as a ``progress`` line every ``DOWNLOAD_SAMPLE_S`` once known.

    What it will fetch is the hub's own answer, asked before the download by
    the same call with ``dry_run=True`` (huggingface_hub 1.x and 2.x): each
    file, its size where the hub gives one, and whether it is in the cache.
    What it has written is counted by the progress bars the hub is given
    (``tqdm_class``, ``_bar_class``): a snapshot's bar of the bytes written,
    to which each file's download adds its size and its bytes, or a single
    file's own bar. A hub without ``dry_run`` or ``tqdm_class`` is called
    as it is, and the host then says what it can see on disk."""

    def __init__(
        self,
        request: dict[str, Any],
        send: Callable[[dict[str, Any]], None],
        keeps: Callable[[str], None] = lambda partial: None,
    ) -> None:
        self.request = request
        self.send, self.keeps = send, keeps
        self.lock = threading.Lock()
        self.files: dict[str, dict[str, Any]] = {}
        self.bars: list[Any] = []
        self.bar = _bar_class(self)
        self.cache = ""
        self.noted = False
        self.started_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        self._stopped = threading.Event()
        self._last: dict[str, Any] | None = None
        self._last_checks: dict[str, Any] | None = None
        #: The bytes of the model's files in the cache as the download began.
        self.before = 0
        #: This download's partial files, by file name (`partial`): what
        #: its own note lists.
        self.partials: dict[str, dict[str, Any]] = {}
        #: The partial files the notes of the downloads before of the same
        #: revision and variant list, by file name: what this one goes on
        #: from (a partial is its blob's: one of another revision is never
        #: this download's).
        self.earlier: dict[str, dict[str, Any]] = {}
        #: This download's note, a file of its own: no two downloads write
        #: one note.
        #: (``WFPY_PULL_NOTE_TOKEN`` names it for a test that must know it.)
        token = os.environ.get("WFPY_PULL_NOTE_TOKEN") or os.urandom(8).hex()
        self.note_name = f"wfpy-pull.{token}.json"
        #: The bytes kept of each file in flight, by name.
        self.kept: dict[str, int] = {}
        #: The kept bytes the bars were given as their start (``initial``).
        self.resumed = 0
        self.restarted: list[dict[str, str]] = []
        #: A dry look (``wfpy models needed --sizes``): the plan, and no
        #: byte fetched nor note written after it.
        self.dry = bool(request.get("dryRun"))
        #: The bytes of continued files held to their hash so far (`_matches`),
        #: all files together, and the file being held now: a long check
        #: at the end of a large file is said, and is progress.
        self.checked = 0
        self.checking: dict[str, Any] | None = None

    def planned(self, download: Callable[..., Any]) -> Callable[..., Any]:
        """``download`` (the hub's ``snapshot_download`` or
        ``hf_hub_download``), asked first what it will fetch, then called
        with the tally's progress bars; as it is where the hub cannot be
        asked, and for a look into the cache."""
        try:
            parameters = python_inspect.signature(download).parameters
        except (TypeError, ValueError):
            parameters = {}  # type: ignore[assignment]
        if "dry_run" not in parameters or "tqdm_class" not in parameters:
            if self.dry:
                # A hub that cannot be asked: a dry look fetches nothing.
                def unasked(*args: Any, **kwargs: Any) -> Any:
                    if kwargs.get("local_files_only"):
                        return download(*args, **kwargs)
                    raise _PlannedOnly()

                return unasked
            return download

        def planned_download(*args: Any, **kwargs: Any) -> Any:
            if kwargs.get("local_files_only") or kwargs.get("dry_run") or kwargs.get("tqdm_class"):
                return download(*args, **kwargs)
            try:
                plan = download(*args, **{**kwargs, "dry_run": True})
            except Exception:  # noqa: BLE001 - the download that follows says it
                plan = None
            if plan is not None:
                self.plan(plan if isinstance(plan, list) else [plan])
            if self.dry:
                raise _PlannedOnly()  # what it would fetch, or None: unknown
            return download(*args, **{**kwargs, "tqdm_class": self.bar})

        planned_download.__wrapped__ = download  # type: ignore[attr-defined]
        return planned_download

    def plan(self, infos: list[Any]) -> None:
        """The files of a download (the hub's ``DryRunFileInfo``), added to
        those of the downloads before it in this process (a pipeline whose
        card names another repository)."""
        with self.lock:
            for info in infos:
                path = str(getattr(info, "local_path", "") or "")
                size = getattr(info, "file_size", None)
                name = str(getattr(info, "filename", ""))
                cached = bool(getattr(info, "is_cached", False))
                self.files[path or str(len(self.files))] = {
                    "name": name,
                    "bytes": int(size) if isinstance(size, int) else None,
                    "cached": cached,
                    "path": path,
                }
                last = self.earlier.get(name)
                if last is not None and not cached and name not in self.kept:
                    try:
                        held = os.path.getsize(last["path"])
                    except OSError:
                        held = 0
                    # A part longer than the file is no part of it.
                    if size is None or not isinstance(size, int) or held <= size:
                        self.kept[name] = held
            too_large = self._past_http_bound()
        if too_large is not None:
            name, size, bound = too_large
            raise OSError(
                f"{name} is {size:,} bytes, past the {bound:,} the hub library fetches over plain "
                "HTTP, which wfpy's downloads use so that a stopped one goes on; set "
                "WFPY_DOWNLOAD_XET=1 in the host's env to fetch it by Xet (a stopped download "
                "then starts its files in flight over)"
            )
        self._say()

    def _past_http_bound(self) -> tuple[str, int, int] | None:
        """A file to fetch over plain HTTP from its start whose size is past
        the hub's bound for it (``MAX_HTTP_DOWNLOAD_SIZE``, 50 GB in 2.8),
        which ``http_get`` refuses at its first byte: (name, size, bound)."""
        if os.environ.get("HF_HUB_DISABLE_XET") != "1":
            return None
        constants = sys.modules.get("huggingface_hub.constants")
        bound = getattr(constants, "MAX_HTTP_DOWNLOAD_SIZE", None)
        if not isinstance(bound, int):
            return None
        for f in self.files.values():
            if f["cached"] or not isinstance(f["bytes"], int) or self.kept.get(f["name"]):
                continue
            if f["bytes"] > bound:
                return f["name"], f["bytes"], bound
        return None

    def start(self, cache: str) -> None:
        self.cache = cache
        self.before = _blob_bytes(self._blobs())
        notes = _pull_notes(cache, self.request)
        for entry in _notes_partials(cache, notes):
            self.earlier[entry["name"]] = entry
            self.keeps(entry["path"])
        threading.Thread(target=self._sample, name="download-tally", daemon=True).start()

    def _blobs(self) -> str:
        return os.path.join(_repo_folder(self.cache, str(self.request.get("model"))), "blobs")

    def partial(self, name: str, path: str, size: int | None, kept: int, resumed: int) -> None:
        """A file the download fetches into wfpy's partial file ``path``,
        ``kept`` bytes of it there already. A partial of the same file that
        an earlier download of this revision and variant kept under another
        etag (the file changed on the server) is removed, unless a download
        fetches it now (`_unlink_unless_locked`), and said. The note is
        written again."""
        with self.lock:
            last = self.earlier.pop(name, None)
            self.partials[name] = {"name": name, "path": path, "bytes": size}
            self.kept[name] = kept
            self.resumed += resumed
        if last is not None and last["path"] != path and os.path.lexists(last["path"]):
            if _unlink_unless_locked(self.cache, str(self.request.get("model")), last["path"]):
                self.say_restarted(
                    name, "changed on the server since the last download: fetched from its start"
                )
        self.note(again=True)
        self.keeps(path)

    def no_bar_from(self, had: int) -> None:
        """Kept bytes no bar was given as its start (the hub asked a range
        and made no bar: the server had no byte past them)."""
        with self.lock:
            self.resumed -= had

    def from_its_start(self, name: str, had: int, why: str) -> None:
        """A file whose kept bytes were given up (``had`` of them, which the
        bars were given as their start: the server sent the whole file),
        said in ``restarted``."""
        with self.lock:
            self.kept[name] = 0
            self.resumed -= had
        self.say_restarted(name, why)

    def partial_done(self, name: str) -> None:
        with self.lock:
            self.partials.pop(name, None)
        self.note(again=True)

    def say_restarted(self, name: str, why: str) -> None:
        with self.lock:
            self.restarted.append({"name": name, "why": why})

    def stop(self) -> None:
        self._stopped.set()
        self._say()

    def _sample(self) -> None:
        while not self._stopped.wait(DOWNLOAD_SAMPLE_S):
            self._say()

    def _say(self) -> None:
        state = self.state()
        if state is None:
            # A hub that gives no plan: the bytes written are those on disk,
            # and the hash check of a continued file is said all the same,
            # since no byte arrives during it and the client counts it as
            # progress (`bytesChecked`).
            if not self.cache or self.dry:
                return
            written = max(0, _blob_bytes(self._blobs()) - self.before)
            checks = {"written": written, **(self.checks() or {})}
            if checks != self._last_checks:
                self._last_checks = checks
                try:
                    self.send({"check": checks})
                except (OSError, ValueError):
                    pass
            return
        if state == self._last:
            return
        self._last = state
        self.note()
        try:
            self.send({"progress": state})
        except (OSError, ValueError):
            pass

    def state(self) -> dict[str, Any] | None:
        with self.lock:
            if not self.files:
                return None
            files = list(self.files.values())
            written = sum(bar.n for bar in self.bars if bar.counts == "written") - self.resumed
            received = sum(bar.n for bar in self.bars if bar.counts == "received")
            kept = {name: n for name, n in self.kept.items() if n}
            restarted = list(self.restarted)
            in_flight = [entry["path"] for entry in self.partials.values()]
            checked = self.checked
            checking = dict(self.checking) if self.checking else None
        left = [f for f in files if not f["cached"] and not os.path.lexists(f["path"])]
        largest = max(left, key=lambda f: f["bytes"] or -1, default=None)
        return {
            "filesTotal": len(files),
            "filesCached": sum(1 for f in files if f["cached"]),
            "filesDone": len(files) - len(left),
            "bytesTotal": sum(f["bytes"] or 0 for f in files),
            "sizesUnknown": sum(1 for f in files if f["bytes"] is None),
            "bytesCached": sum(f["bytes"] or 0 for f in files if f["cached"]),
            "written": int(written),
            "received": int(received),
            "bytesKept": sum(kept.values()),
            "partialsKept": len(kept),
            "inFlight": sum(_size_of(path) or 0 for path in in_flight),
            "restarted": restarted,
            "largestLeft": (
                {"name": largest["name"], "bytes": largest["bytes"]} if largest else None
            ),
            "checked": checked,
            "checking": checking,
        }

    def check(self, name: str, size: int) -> Callable[[int], None]:
        """A continued file ``name`` of ``size`` bytes being held to its hash:
        the count `_matches` calls after each block it read."""
        with self.lock:
            self.checking = {"name": name, "bytes": size, "bytesChecked": 0}

        def read(n: int) -> None:
            with self.lock:
                self.checked += n
                if self.checking is not None:
                    self.checking["bytesChecked"] += n

        return read

    def checked_all(self) -> None:
        with self.lock:
            self.checking = None

    def checks(self) -> dict[str, Any] | None:
        """The hash checks so far (``checked``, ``checking``), or None before
        the first: what is said of them where the hub gave no plan."""
        with self.lock:
            if not self.checked and self.checking is None:
                return None
            return {
                "checked": self.checked,
                "checking": dict(self.checking) if self.checking else None,
            }

    def note(self, again: bool = False) -> None:
        """Write the note of this download in the model's folder of the
        cache, once that folder is the hub's (it has made it for its first
        file), and ``again`` when its partial files change: a model's, never
        a LoRA's. Written beside and renamed; a note that cannot be written
        leaves the download as it is."""
        if (self.noted and not again) or not self.cache or self.dry:
            return
        folder = _repo_folder(self.cache, str(self.request.get("model")))
        if not os.path.isdir(folder):
            return
        with self.lock:
            # diffusers fetches the model's model_index.json before the
            # snapshot's plan: a folder that holds only it is not a download
            # that did not finish, and a note with no plan and no partial
            # file would make it one ("0 MB of 0 MB here").
            nothing = not self.files and not self.partials
        if nothing:
            if self.noted:
                try:
                    os.unlink(os.path.join(folder, self.note_name))
                except OSError:
                    pass
                self.noted = False
            return
        self.noted = True
        with self.lock:
            files = [
                {
                    "name": f["name"],
                    "bytes": f["bytes"],
                    "path": os.path.relpath(f["path"], folder) if f["path"] else "",
                }
                for f in self.files.values()
            ]
            partials = [
                {"name": p["name"], "path": os.path.relpath(p["path"], folder), "bytes": p["bytes"]}
                for p in self.partials.values()
            ]
        note = {
            "v": 1,
            "model": self.request.get("model"),
            "revision": self.request.get("revision"),
            "variant": self.request.get("variant"),
            # A LoRA's note names what a LoRA's pull names: its file too.
            **(
                {"kind": "lora", "weightName": self.request.get("weightName")}
                if self.request.get("kind") == "lora"
                else {}
            ),
            "startedAt": self.started_at,
            "files": files,
            "partials": partials,
        }
        beside = os.path.join(folder, f".{self.note_name}.tmp")
        try:
            with open(beside, "w", encoding="utf-8") as fp:
                json.dump(note, fp)
            os.replace(beside, os.path.join(folder, self.note_name))
        except OSError:
            try:
                os.unlink(beside)
            except OSError:
                pass


#: The arguments of the hub's ``file_download._download_to_tmp_and_move``
#: (huggingface_hub 2.8) that `_continued` takes in its place.
_TMP_AND_MOVE = (
    "incomplete_path",
    "destination_path",
    "url_to_download",
    "headers",
    "expected_size",
    "filename",
    "force_download",
    "etag",
    "xet_file_data",
)


def _install_continuation(tally: _Tally) -> bool:
    """Put `_continued` in place of the hub's ``_download_to_tmp_and_move``,
    which its download into the cache calls by its module's name; False,
    and the hub as it is, where the hub has not the calls it takes."""
    try:
        hub_file = importlib.import_module("huggingface_hub.file_download")
        original = getattr(hub_file, "_download_to_tmp_and_move")  # noqa: B009
        http_get = getattr(hub_file, "http_get")  # noqa: B009
        move = getattr(hub_file, "_chmod_and_move")  # noqa: B009
        if not set(_TMP_AND_MOVE) <= set(python_inspect.signature(original).parameters):
            return False
        if "resume_size" not in python_inspect.signature(http_get).parameters:
            return False
    except (ImportError, AttributeError, TypeError, ValueError):
        return False
    continued = _continued(hub_file, original, http_get, move, tally)
    setattr(hub_file, "_download_to_tmp_and_move", continued)  # noqa: B010
    return True


def _continued(
    hub_file: Any, original: Any, http_get: Any, move: Any, tally: _Tally
) -> Callable[..., None]:
    """The hub's download of one file into the cache, with a partial file
    of wfpy's (``<blob>.wfpy-partial``) in place of its own: opened to
    append, the bytes it holds asked of the server no more (``http_get``'s
    ``resume_size``, a ``Range`` request; a server that answers the whole
    file has it written again from its start), kept at any end but the
    file's, and moved to the blob once whole. A file that went on is held
    to the hub's size and, where the ``etag`` is one, its SHA-256 or git
    hash before it becomes a blob; one that does not match is fetched again
    from its start, once, and said. The Xet downloader, where it is in use,
    is called as the hub calls it."""

    def download(
        incomplete_path: Any,
        destination_path: Any,
        url_to_download: str,
        headers: dict[str, str],
        expected_size: int | None,
        filename: str,
        force_download: bool,
        etag: str | None,
        xet_file_data: Any,
        tqdm_class: Any = None,
    ) -> None:
        xet = getattr(hub_file, "is_xet_available", lambda: False)
        if xet_file_data is not None and xet():
            original(
                incomplete_path=incomplete_path,
                destination_path=destination_path,
                url_to_download=url_to_download,
                headers=headers,
                expected_size=expected_size,
                filename=filename,
                force_download=force_download,
                etag=etag,
                xet_file_data=xet_file_data,
                tqdm_class=tqdm_class,
            )
            return
        destination = str(destination_path)
        if os.path.exists(destination) and not force_download:
            return
        partial = destination + PARTIAL_SUFFIX
        kept = _size_of(partial)
        given_up = None
        if kept and not _hashed(etag):
            given_up = "the hub gives no hash to hold the part kept to"
        elif kept and expected_size is not None and kept > expected_size:
            given_up = "the part kept is longer than the file"
        if kept and (force_download or given_up):
            _unlink(partial)
            if given_up and not force_download:
                tally.say_restarted(filename, f"{given_up}: fetched from its start")
            kept = 0
        _check_space(hub_file, expected_size, kept, destination)
        went_on = kept > 0
        for attempt in (1, 2):
            have = _size_of(partial)
            resumed = have if expected_size is None or have < expected_size else 0
            tally.partial(filename, partial, expected_size, have if attempt == 1 else 0, resumed)
            if expected_size is None or have < expected_size:
                with open(partial, "ab") as raw:
                    out = _Truncations(raw)
                    try:
                        http_get(
                            url_to_download,
                            out,
                            resume_size=have,
                            headers=headers,
                            expected_size=expected_size,
                            displayed_filename=filename,
                            tqdm_class=tqdm_class,
                        )
                    except Exception as exc:
                        # 416: the part kept is all there is (a size the
                        # hub did not give); its hash says whether it is.
                        if not (have and _status_of(exc) == 416):
                            raise
                        tally.no_bar_from(resumed)  # the hub made no bar
                if out.truncated and have:
                    # The server sent the whole file, not the bytes after
                    # the part kept: the hub wrote it again from its start.
                    tally.from_its_start(
                        filename,
                        resumed,
                        "the server sent the whole file, not the bytes after the part kept: "
                        "fetched from its start",
                    )
            if not went_on:
                break
            # The whole file is read for its hash, a long time for a large
            # one: said, so that a download stopped by no byte arriving is
            # not stopped for it (`_progress_fields`' ``bytesChecked``).
            try:
                same = _matches(
                    partial, expected_size, etag, tally.check(filename, _size_of(partial))
                )
            finally:
                tally.checked_all()
            if same:
                break
            if attempt == 2:
                raise OSError(
                    f"{filename}: fetched again from its start, and still not the file the hub "
                    "names (its size or its hash)"
                )
            tally.say_restarted(
                filename,
                "the part kept from the last download is not the file the hub names: fetched "
                "again from its start",
            )
            _unlink(partial)
        # The hub's own move (its permissions, its rename), given paths as it
        # is given them.
        move(type(destination_path)(partial), destination_path)
        tally.partial_done(filename)

    download.__wrapped__ = original  # type: ignore[attr-defined]
    return download


def _size_of(path: str) -> int:
    try:
        return os.path.getsize(path)
    except OSError:
        return 0


def _unlink(path: str) -> None:
    try:
        os.unlink(path)
    except OSError:
        pass


def _hashed(etag: str | None) -> bool:
    """Whether an ``etag`` is a hash a file can be held to (`_matches`): a
    file's SHA-256 or its git blob hash. A mirror may give neither."""
    tag = (etag or "").strip('"').lower()
    return bool(re.fullmatch(r"[0-9a-f]{64}|[0-9a-f]{40}", tag))


def _status_of(exc: BaseException) -> int | None:
    """The HTTP status of the hub's error, where it has a response."""
    status = getattr(getattr(exc, "response", None), "status_code", None)
    return status if isinstance(status, int) else None


class _Truncations:
    """A partial file as ``http_get`` is given it, which notes a truncate:
    the hub's answer to a server that sent the whole file for a ``Range``."""

    def __init__(self, raw: Any) -> None:
        self._raw = raw
        self.truncated = False

    def truncate(self, *args: Any) -> int:
        self.truncated = True
        return int(self._raw.truncate(*args))

    def __getattr__(self, name: str) -> Any:
        return getattr(self._raw, name)


def _check_space(hub_file: Any, size: int | None, kept: int, destination: str) -> None:
    """The hub's warning of too little disk space for a file
    (``_check_disk_space``, which its own download into the cache gives and
    `_continued` takes the place of), for what is left of it."""
    import pathlib

    check = getattr(hub_file, "_check_disk_space", None)
    if size is None or not callable(check):
        return
    try:
        check(size - kept, pathlib.Path(destination).parent)
    except Exception:  # noqa: BLE001 - a warning only, as the hub's
        pass


def _matches(
    path: str, size: int | None, etag: str | None, read: Callable[[int], None] | None = None
) -> bool:
    """Whether the file ``path`` is the one the hub names: its size, and
    its SHA-256 (a large file's ``etag``) or its git blob hash (a small
    file's), where the ``etag`` is one of those; ``read`` is told the bytes
    of each block hashed."""
    have = _size_of(path)
    if size is not None and have != size:
        return False
    tag = (etag or "").strip('"').lower()
    if re.fullmatch(r"[0-9a-f]{64}", tag):
        digest = hashlib.sha256()
    elif re.fullmatch(r"[0-9a-f]{40}", tag):
        digest = hashlib.sha1()  # noqa: S324 - git's own hash of a blob
        digest.update(b"blob %d\0" % have)
    else:
        return True
    rate = float(os.environ.get("WFPY_HASH_BYTES_PER_S") or 0)
    size_of_block = max(1, int(rate / 4)) if rate > 0 else HASH_BLOCK
    with open(path, "rb") as fp:
        for block in iter(lambda: fp.read(size_of_block), b""):
            digest.update(block)
            if read is not None:
                read(len(block))
            if rate > 0:
                time.sleep(len(block) / rate)
    return digest.hexdigest() == tag


def _bar_class(tally: _Tally) -> type:
    """The progress bar a download process gives the hub (``tqdm_class``):
    it draws nothing and counts. The hub makes one with ``unit="B"`` for the
    bytes written (a snapshot's ``Reconstructing ...``, a file's own) and
    one for the bytes its Xet downloader receives (``Downloading bytes``,
    ``<file>: downloading bytes``), and one for the files done, which is not
    counted here: a file is done when its link in the snapshot is there."""

    def _nothing(*args: Any, **kwargs: Any) -> None:
        return None

    class Bar:
        def __init__(self, iterable: Any = None, *args: Any, **kwargs: Any) -> None:
            self.iterable = iterable
            self.total = kwargs.get("total")
            self.n = kwargs.get("initial") or 0
            self.desc = str(kwargs.get("desc") or "")
            self.unit = kwargs.get("unit")
            self.counts: str | None = None
            if self.unit == "B":
                self.counts = "received" if "downloading bytes" in self.desc.lower() else "written"
                with tally.lock:
                    tally.bars.append(self)

        def update(self, n: Any = 1) -> None:
            with tally.lock:
                self.n += n or 0

        def __iter__(self) -> Any:
            return iter(self.iterable or ())

        def __enter__(self) -> Any:
            return self

        def __exit__(self, *exc: Any) -> None:
            return None

        @property
        def format_dict(self) -> dict[str, Any]:
            return {"n": self.n, "total": self.total, "rate": None, "elapsed": 0}

        def __getattr__(self, name: str) -> Any:
            # A method of tqdm's that draws (refresh, close, set_postfix_str,
            # set_description, ...): nothing to draw.
            if name.startswith("__"):
                raise AttributeError(name)
            return _nothing

    return Bar


def _is_note_name(name: str) -> bool:
    """A file name of a note of wfpy's: each download writes one of its own,
    ``wfpy-pull.<hex>.json`` (`_Tally.note_name`); ``wfpy-pull.json`` is the
    one name of the notes before, read as one of them."""
    if name == PULL_NOTE:
        return True
    head, _, rest = name.partition(".")
    token, _, ext = rest.partition(".")
    return (
        head == PULL_NOTE[: -len(".json")]
        and ext == "json"
        and 8 <= len(token) <= 32
        and all(c in "0123456789abcdef" for c in token)
    )


def _pull_notes(
    cache: str, request: dict[str, Any], any_revision: bool = False
) -> list[tuple[str, dict[str, Any]]]:
    """The notes of wfpy's downloads of the model ``request`` names, in its
    folder of the cache, each a file of its download's (path, note), the
    newest last: those of the same revision and variant, or with
    ``any_revision`` every one of the model; a LoRA's (``kind``) apart from
    a model's, and each of its own weight file (``weightName``). A note that does not read as
    one (`_note_files`), another program's or a hand edit, is no note."""
    folder = _repo_folder(cache, str(request.get("model")))
    try:
        names = [n for n in os.listdir(folder) if _is_note_name(n)]
    except OSError:
        return []
    found = []
    for name in names:
        path = os.path.join(folder, name)
        try:
            with open(path, encoding="utf-8") as fp:
                note = json.load(fp)
            when = os.path.getmtime(path)
        except (OSError, ValueError):
            continue
        if not isinstance(note, dict) or _note_files(note.get("files")) is None:
            continue
        if _note_partials(note.get("partials")) is None:
            continue
        # A LoRA's note is of its weight file, whatever the revision (a
        # model's and a snapshot LoRA's have none).
        keys: tuple[str, ...] = ("model", "weightName")
        if not any_revision:
            keys += ("revision", "variant")
        if any((note.get(key) or None) != (request.get(key) or None) for key in keys):
            continue
        # A LoRA's notes and a model's are of two pulls, whatever the names.
        if (note.get("kind") == "lora") != (request.get("kind") == "lora"):
            continue
        found.append((when, path, note))
    return [(path, note) for _when, path, note in sorted(found, key=lambda f: (f[0], f[1]))]


def _pull_note(cache: str, request: dict[str, Any]) -> dict[str, Any] | None:
    """The newest note of the model's revision and variant (`_pull_notes`)."""
    notes = _pull_notes(cache, request)
    return notes[-1][1] if notes else None


def _notes_partials(cache: str, notes: list[tuple[str, dict[str, Any]]]) -> list[dict[str, Any]]:
    """The partial files the notes list, each once (by its path), with the
    path made the cache's."""
    seen: dict[str, dict[str, Any]] = {}
    for path, note in notes:
        folder = os.path.dirname(path)
        for partial in _note_partials(note.get("partials")) or []:
            where = os.path.join(folder, partial["path"])
            seen.setdefault(where, {**partial, "path": where})
    return list(seen.values())


def _unlink_unless_locked(cache: str, model: str, path: str) -> bool:
    """Remove wfpy's partial file ``path`` unless a download is fetching its
    file now, in any process: holding the hub's own lock of that file
    (``<cache>/.locks/<repo>/<etag>.lock``, the ``flock`` of its
    ``filelock``) across the removal, taken without a wait, so that no
    download takes it between the look and the removal. False, and the
    file left, where the lock is another's. Where ``flock`` is not
    (Windows) the file is removed unchecked."""
    try:
        import fcntl
    except ImportError:
        _unlink(path)
        return True
    etag = os.path.basename(path)[: -len(PARTIAL_SUFFIX)]
    locks = os.path.join(cache, ".locks", os.path.basename(_repo_folder(cache, model)))
    try:
        os.makedirs(locks, exist_ok=True)
        fd = os.open(os.path.join(locks, f"{etag}.lock"), os.O_RDWR | os.O_CREAT, 0o664)
    except OSError:
        return False
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            return False
        _unlink(path)
        return True
    finally:
        os.close(fd)  # the lock goes with the descriptor


def _note_files(files: Any) -> list[dict[str, Any]] | None:
    """A note's files, each a name, a size (an int, or None where the hub
    gave none) and a path inside the model's folder (relative, and no
    ``..`` leaves it); None when one does not read so."""
    if not isinstance(files, list):
        return None
    read = []
    for entry in files:
        if not isinstance(entry, dict):
            return None
        size, path = entry.get("bytes"), entry.get("path", "")
        if size is not None and (isinstance(size, bool) or not isinstance(size, int)):
            return None
        if not isinstance(path, str) or os.path.isabs(path):
            return None
        if path and os.path.normpath(path).split(os.sep)[0] == os.pardir:
            return None
        read.append({"name": str(entry.get("name") or ""), "bytes": size, "path": path})
    return read


def _note_partials(partials: Any) -> list[dict[str, Any]] | None:
    """A note's partial files of wfpy's, each a name, a size and a path
    inside the model's folder that ends in `PARTIAL_SUFFIX`; None when one
    does not read so (no list: none)."""
    if partials is None:
        return []
    read = _note_files(partials)
    if read is None or any(not p["path"].endswith(PARTIAL_SUFFIX) for p in read):
        return None
    return read


def _unfinished(
    cache: str, request: dict[str, Any], any_revision: bool = False
) -> dict[str, Any] | None:
    """What the cache holds of what wfpy's downloads that did not finish
    wanted: read from the cache now, the notes saying only what was wanted
    and when (the newest's files and start; the partial files of every
    note of the revision and variant, or with ``any_revision`` of the
    model, each once)."""
    notes = _pull_notes(cache, request, any_revision)
    if not notes:
        return None
    folder, note = os.path.dirname(notes[-1][0]), notes[-1][1]
    files = _note_files(note.get("files")) or []
    kept = [_size_of(p["path"]) for p in _notes_partials(cache, notes)]
    have = [f for f in files if f["path"] and os.path.exists(os.path.join(folder, f["path"]))]
    started = note.get("startedAt")
    return {
        "filesTotal": len(files),
        "filesHave": len(have),
        "bytesTotal": sum(f["bytes"] or 0 for f in files),
        "bytesHave": sum(f["bytes"] or 0 for f in have),
        "sizesUnknown": sum(1 for f in files if f["bytes"] is None),
        "startedAt": started if isinstance(started, str) else None,
        "partialsKept": sum(1 for n in kept if n),
        "bytesKept": sum(kept),
    }


def _partials_in_flight(cache: str, request: dict[str, Any]) -> list[str]:
    """The files of the model's notes' partials (every revision's) that a
    download is fetching now, in any process: the hub holds its lock of the
    file (``<cache>/.locks/<repo>/<etag>.lock``, ``filelock``'s ``flock``)
    while it downloads it, so a lock this process cannot take at once is a
    download in flight. Where ``flock`` is not (Windows) nothing is found."""
    partials = _notes_partials(cache, _pull_notes(cache, request, any_revision=True))
    try:
        import fcntl
    except ImportError:
        return []
    busy = []
    repo = os.path.basename(_repo_folder(cache, str(request.get("model"))))
    for partial in partials:
        etag = os.path.basename(partial["path"])[: -len(PARTIAL_SUFFIX)]
        lock = os.path.join(cache, ".locks", repo, f"{etag}.lock")
        try:
            fd = os.open(lock, os.O_RDWR)
        except OSError:
            continue  # no lock file: no download has it
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(fd, fcntl.LOCK_UN)
        except OSError:
            busy.append(partial["name"])
        finally:
            os.close(fd)
    return busy


def _drop_pull_note(cache: str, request: dict[str, Any], any_revision: bool = False) -> list[str]:
    """Remove the notes of wfpy's downloads of the model ``request`` names
    and the partial files they list: those of its revision and variant, now
    whole (another's whole copy does not make them true), or with
    ``any_revision`` every one (``--discard``). A partial file whose file a
    download is fetching now is left (`_unlink_unless_locked`), with every
    note that lists it; the names of those files."""
    model = str(request.get("model"))
    busy: list[str] = []
    for path, note in _pull_notes(cache, request, any_revision):
        folder = os.path.dirname(path)
        left = [
            p["name"]
            for p in _note_partials(note.get("partials")) or []
            if not _unlink_unless_locked(cache, model, os.path.join(folder, p["path"]))
        ]
        if left:
            busy += left
        else:
            _unlink(path)
    return busy


# ── A model of the hub, asked about (``wfpy models search``, ``inspect``) ──
#
# What a person needs to choose a model before any weight is fetched: the
# hub's listing, and one repository's facts, read by the hub's library in a
# worker of their own, and the load's own checks (`_check_classes`,
# `_check_listing`, `_check_tokenizers`, `_check_kind`, and the class that
# ``AutoPipelineForText2Image`` and ``from_pipe`` would make, by diffusers'
# own `_get_task_class`) applied to ``model_index.json`` and the
# repository's file listing as the hub gives them. Nothing is written into
# the person's cache here: a small file (``model_index.json``, the card) is
# read through a cache of its own, removed after (`_hub_file`); what a pull
# would fetch is the dry look of ``models needed --sizes`` (`_dry_look`), a
# download process that fetches no weight. The token is the library's to
# find, as for a download: wfpy gives none.

#: The forms ``wfpy models search --task`` takes, each with the hub's
#: pipeline tag its models are listed under and the kind of agent that runs
#: it. An image-to-image or inpainting agent loads a text-to-image model and
#: makes its form with ``from_pipe`` (`_FROM_PIPE`): its models are listed
#: as text to image.
HUB_TASKS = {
    "text-to-image": ("text-to-image", "image"),
    "image-to-image": ("text-to-image", "image"),
    "inpainting": ("text-to-image", "image"),
    "text-to-video": ("text-to-video", "video"),
    "image-to-video": ("image-to-video", "video"),
    "text-to-audio": ("text-to-audio", "audio"),
}
#: The mapping of diffusers' ``auto_pipeline`` each auto pipeline of the
#: engine makes its class by: ``AutoPipelineForText2Image.from_pretrained``
#: for a load, and ``from_pipe`` of the others (`_FROM_PIPE`).
_AUTO_MAPPINGS = {
    "text-to-image": "AUTO_TEXT2IMAGE_PIPELINES_MAPPING",
    "image-to-image": "AUTO_IMAGE2IMAGE_PIPELINES_MAPPING",
    "inpainting": "AUTO_INPAINT_PIPELINES_MAPPING",
}
#: What an image agent of each form made by ``from_pipe`` is given.
_FORM_INPUTS = {
    "image-to-image": "a reference image",
    "inpainting": "a reference image and a mask",
}
#: The bytes of a model's card ``inspect`` gives; the rest is cut.
CARD_BYTES = 20_000
#: The most bytes of a card, or of a ``model_index.json``, ``inspect``
#: fetches, by the size the hub lists: a larger one is not fetched.
HUB_FILE_MOST = 1_000_000
#: The most rows a search gives.
SEARCH_MOST = 100
#: How long the hub's listing (``search``) and its facts of one repository
#: (``inspect``) are waited for, each.
LISTING_S = 30.0
INFO_S = 30.0
#: The most weight files at the top of a repository with no
#: ``model_index.json`` whose header ``inspect`` reads to tell a LoRA.
LORA_FILES_MOST = 8
#: A variant's name as ``inspect`` says it, from a weight file's name.
_VARIANT_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,31}")
#: How long ``inspect`` reads the headers of a model's weight files on the
#: hub, in all, and each; and the most files it reads. Past either, the
#: memory is counted from the files' sizes, and says so.
HEADERS_S = 60.0
HEADER_S = 10.0
HEADERS_MOST = 64
#: What a search asks the hub of each model it lists.
_LISTED = [
    "cardData",
    "siblings",
    "downloads",
    "likes",
    "lastModified",
    "gated",
    "pipeline_tag",
    "library_name",
    "config",
    "tags",
]
#: The names, in a hub error's classes, of a hub that could not be reached:
#: httpx's (the hub's client) and the standard library's.
_UNREACHED = (
    "OfflineModeIsEnabled",
    "ConnectError",
    "ConnectTimeout",
    "ReadTimeout",
    "WriteTimeout",
    "PoolTimeout",
    "TimeoutException",
    "NetworkError",
    "TransportError",
    "ConnectionError",
    "TimeoutError",
)


def _class_names(exc: BaseException) -> list[str]:
    return [cls.__name__ for cls in type(exc).__mro__]


def _gated(exc: BaseException | None) -> bool:
    """Whether the hub refused a gated repository's file (its 401 without a
    token, its 403 with the token of an account that did not accept the
    model's conditions): a ``GatedRepoError`` in the error or what it was
    raised from (diffusers chains the hub's error under its own)."""
    seen = 0
    while exc is not None and seen < 8:
        if "GatedRepoError" in _class_names(exc):
            return True
        exc = exc.__cause__ or exc.__context__
        seen += 1
    return False


def gated_said(
    model: str, token_env: Any, option: bool = False, request: dict[str, Any] | None = None
) -> InParts:
    """What a person reads when the hub refused a gated model's files: the
    model first, then what to do, in the order it is done; with ``option``,
    the variable is named by ``--token-env`` (``inspect``, ``search``), else
    by the table of the request (a LoRA's ``[loras.<name>]``, a model's
    ``[models.<name>]``). The token's value is never said, only the name of
    the variable that holds it."""
    page = f"https://huggingface.co/{model}"
    lora = (request or {}).get("kind") == "lora"
    table_name = (request or {}).get("name")
    kind = "loras" if lora else "models"
    table = f"[{kind}.{table_name}]" if table_name else f"the {'LoRA' if lora else 'model'}'s table"
    if token_env:
        return InParts(
            ("reason", f"The hub refused the token in {token_env} for the model {model}. The "
             "account that token belongs to has not accepted the model's licence, or the token "
             "cannot read it."),
            ("", " "),
            ("fix", f"Open {page} while signed in as that account, and accept the licence. Then "
             "try again."),
            page=page,
        )  # fmt: skip
    name = (
        "give its name to --token-env: --token-env HF_TOKEN"
        if option
        else f'name that variable in {table}: token_env = "HF_TOKEN"'
    )
    return InParts(
        ("reason", f"The model {model} is gated: the hub gives its files only to an account that "
         "accepted its licence, and wfpy sent no token."),
        ("", " "),
        ("fix", f"Open {page} while signed in, and accept the licence. Then make a read token at "
         "https://huggingface.co/settings/tokens, put it in a variable of the host's environment "
         f"(HF_TOKEN, for example), and {name}."),
        page=page,
    )  # fmt: skip


def _hub_token(request: dict[str, Any], host: Any, label: str) -> Any:
    """The token ``inspect`` gives the hub, as a pull does: the value of the
    variable ``tokenEnv`` names (``--token-env``, a table's ``token_env``),
    else ``False``, none: a token in ``HF_TOKEN`` or the hub's token file is
    never sent."""
    token_env = request.get("tokenEnv")
    if not token_env:
        return False
    value = os.environ.get(str(token_env))
    if not value:
        raise HostError(
            "bad-options",
            f"{label}: --token-env names {token_env}, which is not set in the environment of "
            f"host '{host.name}': set it there (the environment wfpy runs in, or the host's "
            f"env), or leave --token-env out",
        )
    return value


def _hub_failure(
    exc: BaseException, what: str, host: Any, request: dict[str, Any] | None = None
) -> HostError:
    """A question to the hub that failed, as an error the person reads in
    one line: ``hub-unreachable`` (offline, no network, a timeout),
    ``no-access`` (a gated repository whose files the hub refused, said
    before the no such repository its error class derives from),
    ``not-on-the-hub`` (no such repository or revision, which is what the
    hub says of a private one too), else ``failed`` with the hub's words."""
    names = _class_names(exc)
    first = _first_line(exc)
    if _gated(exc):
        model = str((request or {}).get("model") or what)
        token_env = (request or {}).get("tokenEnv")
        # `search` and `inspect` ask: the variable is named by --token-env.
        said = gated_said(model, token_env, option=True)
        return HostError("no-access", said.with_detail(first))
    if "OfflineModeIsEnabled" in names:
        return HostError(
            "hub-unreachable",
            f"{what}: the hub is not asked, since HF_HUB_OFFLINE is set for host "
            f"'{host.name}': unset it to ask the hub",
        )
    if "RevisionNotFoundError" in names:
        return HostError("not-on-the-hub", f"{what}: the hub has no such revision ({first})")
    if "RepositoryNotFoundError" in names:
        return HostError(
            "not-on-the-hub",
            f"{what}: the hub has no such repository, or none this machine may see ({first})",
        )
    if any(name in _UNREACHED for name in names) or (
        "LocalEntryNotFoundError" in names and exc.__cause__ is not None
    ):
        return HostError("hub-unreachable", f"{what}: the hub could not be reached: {first}")
    return HostError("failed", f"{what}: the hub answered {type(exc).__name__}: {first}")


def _bounded(call: Callable[[], Any], seconds: float, bound: str, what: str) -> Any:
    """``call()``, waited for ``seconds`` at most, on a thread of its own:
    the hub library's listing takes no timeout. Past it, ``hub-unreachable``
    naming the bound; the thread is left to the question's process, which
    ends with the question."""
    done: dict[str, Any] = {}
    ended = threading.Event()

    def run() -> None:
        try:
            done["value"] = call()
        except BaseException as exc:  # noqa: BLE001 - raised on the caller's thread
            done["error"] = exc
        finally:
            ended.set()

    threading.Thread(target=run, name=f"wfpy-hub-{bound}", daemon=True).start()
    if not ended.wait(seconds):
        raise HostError(
            "hub-unreachable", f"{what}: the hub did not answer within {bound} = {seconds:g} s"
        )
    if "error" in done:
        raise done["error"]
    return done.get("value")


def _keep_off_xet() -> None:
    """A question's reads over plain HTTP: the Xet downloader's chunk cache
    is in the person's ``HF_HOME``, and nothing of a search or an inspect
    is left there. Set before the hub's library is imported in the
    question's process, and on its constants where it was."""
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    constants = sys.modules.get("huggingface_hub.constants")
    if constants is not None and hasattr(constants, "HF_HUB_DISABLE_XET"):
        setattr(constants, "HF_HUB_DISABLE_XET", True)  # noqa: B010 - the library's module


def _sibling_names(info: Any) -> list[str] | None:
    """The files the hub lists of a repository, or None where it gave no
    list."""
    siblings = getattr(info, "siblings", None)
    if siblings is None:
        return None
    names = []
    for sibling in siblings:
        name = sibling.get("rfilename") if isinstance(sibling, dict) else None
        name = name or getattr(sibling, "rfilename", None)
        if isinstance(name, str):
            names.append(name)
    return names


def _no_index(label: str) -> str:
    """The load's words for a repository with no ``model_index.json``
    (`_model_index`)."""
    return f"{label}: no model_index.json can be read in the repository: it has none"


def _auto_class(diffusers: Any, form: str, name: str) -> Any:
    """The class diffusers' auto pipeline of ``form`` makes of a pipeline
    of the class ``name``, by its own `_get_task_class`; None where it has
    none (where the load, or ``from_pipe``, raises ValueError)."""
    auto = importlib.import_module("diffusers.pipelines.auto_pipeline")
    mapping = getattr(auto, _AUTO_MAPPINGS[form])
    made = auto._get_task_class(mapping, name, False)
    return made if isinstance(made, type) else None


def _form_verdict(
    diffusers: Any,
    name: Any,
    form: str,
    label: str,
    configs: Callable[[], tuple[Any, list[Any], Any] | str] | None = None,
) -> dict[str, Any]:
    """Whether the engine runs a pipeline of the class ``name`` for an agent
    of ``form``, by the load's checks of the class (no weight read): the
    class it would call, and its call's arguments, where it does. A
    text-to-video class whose family has an image-to-video form
    (`VIDEO_IMAGE_FORMS`) runs image to video where the model's configs say
    so: ``configs`` gives them (the pipeline's, each transformer's, the
    VAE's), or why they were not read; without them (a search's row) the
    verdict is ``unknown``."""
    try:
        _check_classes({"_class_name": name}, label, diffusers)
        named = getattr(diffusers, str(name))
        called = _check_class(diffusers, named.__name__, form, label)
        if form == "image-to-video" and "image" not in _call_parameters(named):
            made_of = VIDEO_IMAGE_FORMS.get(named.__name__)
            if made_of is None:
                why = _reference_refused(diffusers, named.__name__, lambda: ({}, [], {}))
                raise _reference_refusal(label, named.__name__, str(why), agent=False)
            read = configs() if configs is not None else "inspect reads them"
            if isinstance(read, str):
                return {
                    "verdict": "unknown",
                    "reason": f"{named.__name__} takes no image; {made_of}, made of its "
                    f"modules, runs its weights where its configs say so: {read}",
                    "class": made_of,
                }
            try:
                configs_read = read
                why = _reference_refused(diffusers, named.__name__, lambda: configs_read)
            except ConfigNotRead as exc:
                return {
                    "verdict": "unknown",
                    "reason": f"{named.__name__} takes no image; {made_of}, made of its "
                    f"modules, runs its weights where its configs say so, and {exc}",
                    "class": made_of,
                }
            if why is not None:
                raise _reference_refusal(label, named.__name__, why, agent=False)
            called = getattr(diffusers, made_of)
    except HostError as exc:
        return {"verdict": "refused", "code": exc.code, "reason": exc.message}
    params = _call_parameters(called)
    taken = sorted(
        arg
        for arg, p in params.items()
        if arg != "self" and p.kind not in (p.VAR_KEYWORD, p.VAR_POSITIONAL)
    )
    return {"verdict": "runs", "class": called.__name__, "callParameters": taken}


def _hub_listing(files: list[str]) -> Listing:
    """`Listing` of a repository's files as the hub lists them."""
    folders: dict[str, list[str]] = {}
    for path in files:
        if "/" in path:
            folder, name = path.split("/", 1)
            if "/" not in name:
                folders.setdefault(folder, []).append(name)

    def names(component: str) -> list[str] | None:
        return folders.get(component)

    return names


def _hub_file(
    hub: Any, model: str, name: str, revision: str, most: int | None, token: Any
) -> bytes:
    """A small file of a repository, read through a cache of its own,
    removed after: none of it is left in the person's cache, where a
    model's folder with no weights would read as a model not whole."""
    folder = tempfile.mkdtemp(prefix="wfpy-hub-")
    try:
        path = hub.hf_hub_download(
            model, name, revision=revision, cache_dir=folder, token=token
        )
        with open(path, "rb") as fp:
            return fp.read() if most is None else fp.read(most + 1)
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def _hub_configs(
    hub: Any, model: str, revision: str, token: Any, index: dict[str, Any], sizes: dict[str, Any]
) -> tuple[Any, list[Any], Any] | str:
    """The configs `_image_form_refused` reads of a repository: its
    ``model_index.json`` (read already), each transformer's ``config.json``
    and the VAE's, each read through a cache of its own as ``model_index.json``
    is; or why they were not read."""
    names = []
    for component in ("transformer", "transformer_2"):
        entry = index.get(component)
        if entry is None:
            continue
        if not isinstance(entry, list) or len(entry) != 2:
            return f"its model_index.json's {component} is not a [library, class] pair"
        if entry[0] is not None:
            names.append(component)
    read: dict[str, Any] = {}
    for component in [*names, "vae"]:
        path = f"{component}/config.json"
        size = sizes.get(path)
        if path not in sizes:
            return f"the repository has no {path}"
        if not isinstance(size, int) or size > HUB_FILE_MOST:
            return (
                f"its {path} is not within the HUB_FILE_MOST = {HUB_FILE_MOST} bytes inspect "
                "fetches"
            )
        try:
            value = json.loads(_hub_file(hub, model, path, revision, HUB_FILE_MOST, token))
        except Exception as exc:  # noqa: BLE001 - not read, said
            return f"its {path} was not read: {_first_line(exc)}"
        if not isinstance(value, dict):
            return f"its {path} is not a JSON object"
        read[component] = value
    return index, [read[c] for c in names], read["vae"]


def _hub_shift(
    hub: Any, model: str, revision: str, token: Any, index: dict[str, Any], sizes: dict[str, Any]
) -> dict[str, Any]:
    """Whether the repository's scheduler reads ``options["shift"]``, from its
    ``scheduler/scheduler_config.json`` on the hub: ``takes`` with the key
    its class reads and the value its config gives (the library's default,
    1.0, where it gives none), ``refused`` with why, or ``unknown`` with
    why it was not read."""
    entry = index.get("scheduler")
    if not isinstance(entry, list) or len(entry) != 2 or not isinstance(entry[1], str):
        return {"verdict": "unknown", "reason": "its model_index.json names no scheduler class"}
    cls = entry[1]
    if cls not in SHIFTS:
        return {"verdict": "refused", "class": cls, "reason": _shift_refused(cls, {})}
    path = "scheduler/scheduler_config.json"
    size = sizes.get(path)
    if not isinstance(size, int) or size > HUB_FILE_MOST:
        return {
            "verdict": "unknown",
            "class": cls,
            "reason": f"its {path} is not listed within the HUB_FILE_MOST = {HUB_FILE_MOST} "
            "bytes inspect fetches",
        }
    try:
        config = json.loads(_hub_file(hub, model, path, revision, HUB_FILE_MOST, token))
    except Exception as exc:  # noqa: BLE001 - not read, said
        return {"verdict": "unknown", "class": cls, "reason": f"its {path} was not read: {exc}"}
    if not isinstance(config, dict):
        return {"verdict": "unknown", "class": cls, "reason": f"its {path} is not a JSON object"}
    why = _shift_refused(cls, config)
    if why is not None:
        return {"verdict": "refused", "class": cls, "reason": why}
    key = SHIFTS[cls][0]
    default = config.get(key, 1.0)
    if isinstance(default, bool) or not isinstance(default, (int, float)):
        return {
            "verdict": "unknown",
            "class": cls,
            "reason": f"its {path} gives {key} as {json.dumps(default)}, not a number",
        }
    return {"verdict": "takes", "class": cls, "key": key, "default": default}


def _hub_refusals(
    request: dict[str, Any], host: Any, label: str
) -> Callable[[Any], Refusals]:
    """`refused_before_load` of a model not in the cache, from its
    repository's ``model_index.json`` and configs on the hub, as ``inspect``
    reads them (no weight fetched), once it is given diffusers; or why they
    were not read, raised as the error a question to the hub ends with
    (`_hub_failure`)."""
    hub = importlib.import_module("huggingface_hub")
    _keep_off_xet()
    model = str(request.get("model") or "")
    revision = str(request.get("revision") or "") or None
    try:
        token = _hub_token(request, host, label)
        info = _bounded(
            lambda: hub.HfApi().model_info(
                model, revision=revision, files_metadata=True, token=token, timeout=INFO_S
            ),
            INFO_S + 5,
            "INFO_S",
            model,
        )
        commit = str(getattr(info, "sha", "") or "") or revision or "main"
        sizes = {
            str(s.rfilename): getattr(s, "size", None)
            for s in getattr(info, "siblings", None) or []
        }
        index = _hub_index(hub, model, commit, token, label)
    except HostError as exc:
        why = f"the hub's files were not read: {exc.message}"
        raise HostError(exc.code, why, parts=exc.parts) from None
    except Exception as exc:  # noqa: BLE001 - not read, said
        if _gated(exc):
            said = gated_said(model, request.get("tokenEnv"), request=request)
            said = said.after("the hub's files were not read. ").with_detail(_first_line(exc))
            raise HostError("no-access", said) from None
        code = _hub_failure(exc, model, host, request).code
        raise HostError(code, f"the hub's files were not read: {_first_line(exc)}") from None

    def configs() -> tuple[Any, list[Any], Any]:
        read = _hub_configs(hub, model, commit, token, index, sizes)
        if isinstance(read, str):
            raise ConfigNotRead(read)
        return read

    def judged(diffusers: Any) -> Refusals:
        named = str(request["name"])  # the table, as in `look`
        refused = refused_before_load(diffusers, request, index, configs, named, host.name)
        return refused or Refusals()

    return judged


def _hub_index(hub: Any, model: str, revision: str, token: Any, label: str) -> dict[str, Any]:
    """A repository's ``model_index.json``, read as a load reads it
    (`_model_index`, its words), through a cache of its own, removed
    after."""
    folder = tempfile.mkdtemp(prefix="wfpy-hub-")
    try:
        path = hub.hf_hub_download(
            model, "model_index.json", revision=revision, cache_dir=folder, token=token
        )
        return _model_index(os.path.dirname(path), label, "the repository")
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def _top_weights(
    hub: Any, model: str, commit: str | None, sizes: dict[str, Any], token: Any, access: Any
) -> dict[str, Any] | None:
    """For a repository with no ``model_index.json``, its safetensors files
    at its top, and whether they are a LoRA's: a file whose header names a
    LoRA's layers (`_DOWN_KEYS`, as a load counts them) is one; ``lora``
    null where the headers were not read. ``weightName`` where exactly one
    file is a LoRA's: the file a ``[loras.*]`` table names."""
    files = sorted(n for n in sizes if "/" not in n and n.endswith(".safetensors"))
    if not files:
        return None
    said: dict[str, Any] = {"files": files, "lora": None, "loraFiles": [], "weightName": None}
    if access == "refused" or not commit:
        said["why"] = "the headers of a gated model's files are read only with access to it"
        return said
    if len(files) > LORA_FILES_MOST:
        said["why"] = f"{len(files)} files, more than the {LORA_FILES_MOST} inspect reads"
        return said
    api = hub.HfApi()
    lora_files = []
    for name in files:
        try:
            meta = api.parse_safetensors_file_metadata(
                model, name, revision=commit, token=token, timeout=HEADER_S
            )
        except Exception as exc:  # noqa: BLE001 - not read, said
            said["why"] = f"the header of {_plain(name)} was not read: {_first_line(exc)}"
            return said
        if any(str(key).endswith(_DOWN_KEYS) for key in meta.tensors):
            lora_files.append(name)
    said["lora"] = bool(lora_files)
    said["loraFiles"] = lora_files
    if len(lora_files) == 1:
        said["weightName"] = lora_files[0]
    elif lora_files:
        said["why"] = "more than one file of LoRA weights: a [loras.*] table names one of them"
    else:
        said["why"] = "no file's header names a LoRA's layers: a model in one file, not loaded"
    return said


def _hub_loaded(
    hub: Any,
    model: str,
    commit: str | None,
    weights: dict[str, Any],
    dtype: Any,
    token: Any,
    access: Any,
    parts: dict[str, str] | None = None,
) -> dict[str, Any]:
    """``loadedBytes``: the bytes the weights take loaded at ``dtype`` (a
    part's own where ``parts`` gives it), from
    the headers of the files a load reads, each read on the hub without its
    weights (the hub library's ``parse_safetensors_file_metadata``) and
    counted as a load counts a file in the cache (`_header_bytes`);
    ``loadedFrom`` ``headers``. Where they cannot all be read within
    ``HEADERS_S``, ``loadedBytes`` is null, ``loadedFrom`` ``sizes`` and
    ``loadedWhy`` says why."""
    parts = parts or {}
    at = _dtype_said(dtype, parts) if isinstance(dtype, str) else dtype

    def rough(why: str) -> dict[str, Any]:
        return {"loadedBytes": None, "loadedAt": at, "loadedFrom": "sizes", "loadedWhy": why}

    if not isinstance(dtype, str) or dtype not in _DTYPE_BYTES:
        return rough("the host's device, and so the dtype a load takes, is not known")
    if access == "refused":
        return rough("the headers of a gated model's files are read only with access to it")
    if not weights or not commit:
        return rough("no weight file of the model is known")
    files = [f"{c}/{n}" for c, w in weights.items() for n in w["files"]]
    if len(files) > HEADERS_MOST:
        return rough(f"{len(files)} weight files, more than the {HEADERS_MOST} inspect reads")
    api = hub.HfApi()
    deadline = time.monotonic() + HEADERS_S
    total = 0
    by_component: dict[str, int] = {}
    for name in files:
        left = deadline - time.monotonic()
        if left <= 0:
            return rough(f"the headers took longer than {HEADERS_S:g} s")
        try:
            meta = api.parse_safetensors_file_metadata(
                model, name, revision=commit, token=token, timeout=min(HEADER_S, left)
            )
            header = {
                key: {"dtype": t.dtype, "data_offsets": list(t.data_offsets)}
                for key, t in meta.tensors.items()
            }
            component = name.split("/", 1)[0]
            size = _header_bytes(header, _DTYPE_BYTES[parts.get(component, dtype)])
        except Exception as exc:  # noqa: BLE001 - the sizes, said why
            return rough(f"the header of {name} was not read: {_first_line(exc)}")
        total += size
        by_component[component] = by_component.get(component, 0) + size
    for component, size in by_component.items():
        weights[component]["loadedBytes"] = size
    said: dict[str, Any] = {"loadedBytes": total, "loadedAt": at, "loadedFrom": "headers"}
    if parts:
        said["loadedAtParts"] = {"default": dtype, **parts}
    return said


def _licence_named(info: Any, model: str, revision: str) -> dict[str, Any]:
    """The licence's own name and link, where the card's metadata gives
    them (``license_name``, ``license_link``): what a licence the hub calls
    ``other`` is. A link to a file of the repository is made the file's
    address on the hub; a link is kept only where it is http or https."""
    card = getattr(info, "card_data", None)
    name = getattr(card, "license_name", None) if card is not None else None
    link = getattr(card, "license_link", None) if card is not None else None
    if isinstance(link, str) and link and "://" not in link and ":" not in link and model:
        link = f"https://huggingface.co/{model}/blob/{revision}/{link.lstrip('./')}"
    if not (isinstance(link, str) and re.fullmatch(r"https?://[!-~]+", link)):
        link = None  # a file, a script, anything but a web page: not said
    return {
        "licenseName": name if isinstance(name, str) and name else None,
        "licenseLink": link,
        # Both are the card's metadata: the publisher's word, as the card is.
        "licenseBy": "publisher",
    }


def _licence(info: Any) -> str | None:
    card = getattr(info, "card_data", None)
    said = getattr(card, "license", None) if card is not None else None
    if isinstance(said, str) and said:
        return said
    for tag in getattr(info, "tags", None) or []:
        if isinstance(tag, str) and tag.startswith("license:"):
            return tag[len("license:") :]
    return None


def _when(value: Any) -> str | None:
    if value is None:
        return None
    iso = getattr(value, "isoformat", None)
    return str(iso() if callable(iso) else value)


def _listed_class(info: Any) -> Any:
    """The pipeline class the hub's listing says a model's
    ``model_index.json`` names, or None where it says none."""
    config = getattr(info, "config", None)
    said = config.get("diffusers") if isinstance(config, dict) else None
    return said.get("_class_name") if isinstance(said, dict) else None


def _memory_of(torch: Any, device: str) -> tuple[int | None, str]:
    """The memory a model's weights go in on ``device``, in bytes, and what
    it is: a CUDA card's, the Mac's working set for MPS, the machine's."""
    if device.startswith("cuda"):
        return int(torch.cuda.mem_get_info(device)[1]), "the card's memory"
    if device == "mps":
        recommended = getattr(getattr(torch, "mps", None), "recommended_max_memory", None)
        if callable(recommended):
            return int(recommended()), "the Mac's recommended working set for MPS"
    return _machine_memory(), "the machine's memory"


def _machine_memory() -> int | None:
    try:
        return int(os.sysconf("SC_PAGE_SIZE")) * int(os.sysconf("SC_PHYS_PAGES"))
    except (AttributeError, ValueError, OSError):
        return None


def _hub_search(engine: Any, request: dict[str, Any], host: Any) -> dict[str, Any]:
    """``wfpy models search``: the hub's listing of diffusers models for
    the words and the form, most downloaded first, each with the engine's
    verdict on the class the listing names."""
    _keep_off_xet()
    _torch, diffusers = engine._modules(host)
    hub = importlib.import_module("huggingface_hub")
    _keep_off_xet()
    form = str(request.get("task") or "text-to-image")
    if form not in HUB_TASKS:
        raise HostError("bad-request", f"task {form!r} is none of {', '.join(HUB_TASKS)}")
    words = " ".join(str(w) for w in request.get("words") or []) or None
    limit = max(1, min(int(request.get("limit") or 20), SEARCH_MOST))
    try:
        listed = _bounded(
            lambda: list(
                hub.HfApi().list_models(
                    filter="diffusers",
                    search=words,
                    pipeline_tag=HUB_TASKS[form][0],
                    sort="downloads",
                    limit=limit,
                    expand=_LISTED,
                    token=False,
                )
            ),
            LISTING_S,
            "LISTING_S",
            "the hub's listing",
        )
    except HostError:
        raise
    except Exception as exc:  # noqa: BLE001 - said in one line
        raise _hub_failure(exc, "the hub's listing", host, request) from None
    rows = []
    for info in listed:
        name = _listed_class(info)
        label = str(getattr(info, "id", ""))
        files = _sibling_names(info)
        if files is not None and "model_index.json" not in files:
            # What inspect says of it, from the listing's files: the load's
            # refusal of a repository with no model_index.json.
            said: dict[str, Any] = {
                "verdict": "refused",
                "code": "failed",
                "reason": _no_index(label),
            }
        elif name is None:
            said = {
                "verdict": "unknown",
                "reason": "the listing names no pipeline class: inspect reads its model_index.json",
            }
        else:
            said = _form_verdict(diffusers, name, form, label)
            if said["verdict"] == "runs":
                said = {
                    "verdict": "candidate",
                    "reason": f"its pipeline, {name}, is one the engine runs for {form}: "
                    "inspect checks its weights and its size",
                    "class": said["class"],
                }
        gated = getattr(info, "gated", None)
        rows.append(
            {
                "model": label,
                "listedAs": getattr(info, "pipeline_tag", None),
                "downloads": getattr(info, "downloads", None),
                "likes": getattr(info, "likes", None),
                "lastModified": _when(getattr(info, "last_modified", None)),
                "license": _licence(info),
                **_licence_named(info, str(getattr(info, "id", "") or ""), "main"),
                "gated": bool(gated),
                "pipeline": name if isinstance(name, str) else None,
                **said,
            }
        )
    return {"task": form, "words": request.get("words") or [], "models": rows}


def _hub_inspect(engine: Any, request: dict[str, Any], host: Any) -> dict[str, Any]:
    """``wfpy models inspect``: one repository's facts, and the engine's
    verdict on it, from its listing, its ``model_index.json`` and its card;
    no weight is fetched."""
    _keep_off_xet()
    torch, diffusers = engine._modules(host)
    hub = importlib.import_module("huggingface_hub")
    _keep_off_xet()
    model = str(request.get("model") or "")
    revision = str(request.get("revision") or "") or None
    variant = str(request.get("variant") or "") or None
    label = model
    token = _hub_token(request, host, label)
    try:
        info = _bounded(
            lambda: hub.HfApi().model_info(
                model, revision=revision, files_metadata=True, token=token, timeout=INFO_S
            ),
            INFO_S + 5,
            "INFO_S",
            model,
        )
    except HostError:
        raise
    except Exception as exc:  # noqa: BLE001 - said in one line
        if any("Timeout" in name for name in _class_names(exc)):
            raise HostError(
                "hub-unreachable", f"{model}: the hub did not answer within INFO_S = {INFO_S:g} s"
            ) from None
        raise _hub_failure(exc, model, host, request) from None
    commit = str(getattr(info, "sha", "") or "") or None
    sizes = {
        str(s.rfilename): getattr(s, "size", None) for s in getattr(info, "siblings", None) or []
    }
    listing = _hub_listing(list(sizes))
    gated = getattr(info, "gated", None)
    reply: dict[str, Any] = {
        "model": model,
        "revisionAsked": revision,
        "revision": commit,
        "lastModified": _when(getattr(info, "last_modified", None)),
        "downloads": getattr(info, "downloads", None),
        "likes": getattr(info, "likes", None),
        "license": _licence(info),
        **_licence_named(info, model, commit or "main"),
        "gated": bool(gated),
        "gatedHow": gated if isinstance(gated, str) else None,
        # ``open``; for a gated model ``granted`` where its files were read
        # with the token given, ``refused`` where they were not.
        "access": "granted" if gated else "open",
        "listedAs": getattr(info, "pipeline_tag", None),
        "library": getattr(info, "library_name", None),
    }
    index: dict[str, Any] | None = None
    index_why = ""
    # A repository the load refuses for its model_index.json: none, one that
    # is not JSON or not an object (`_model_index`, the load's words).
    index_refused: HostError | None = None
    index_size = sizes.get("model_index.json")
    if "model_index.json" not in sizes:
        index_refused = HostError("failed", _no_index(label))
    elif not isinstance(index_size, int) or index_size > HUB_FILE_MOST:
        index_why = (
            f"its model_index.json is {index_size} bytes, more than the HUB_FILE_MOST = "
            f"{HUB_FILE_MOST} inspect fetches"
            if isinstance(index_size, int)
            else "the hub lists no size of its model_index.json, which inspect fetches only "
            "within HUB_FILE_MOST"
        )
    else:
        try:
            index = _hub_index(hub, model, commit or "main", token, label)
        except HostError as exc:
            index_refused = exc
        except Exception as exc:  # noqa: BLE001 - gated, or the hub gone: said
            if "GatedRepoError" in _class_names(exc):
                index_why = str(gated_said(model, request.get("tokenEnv"), option=True))
                reply["access"] = "refused"
            else:
                raise _hub_failure(exc, model, host, request) from None
    pipeline = index.get("_class_name") if index is not None else _listed_class(info)
    reply["pipeline"] = pipeline if isinstance(pipeline, str) else None
    reply["pipelineFrom"] = (
        "model_index.json" if index is not None else ("listing" if pipeline is not None else None)
    )
    # The load's own checks of the files, without the weights.
    checked: dict[str, Any] = {"verdict": "runs", "code": None, "reason": ""}
    components: list[str] = []
    if index_refused is not None:
        checked = {
            "verdict": "refused",
            "code": index_refused.code,
            "reason": index_refused.message,
        }
        if "model_index.json" not in sizes:
            top = _top_weights(hub, model, commit, sizes, token, reply.get("access"))
            if top is not None:
                reply["topWeights"] = top
    elif index is None:
        checked = {"verdict": "unknown", "code": None, "reason": index_why}
    else:
        try:
            components = _check_listing(listing, index, label, diffusers, "the repository")
            _check_tokenizers(host, "", index, label, listing)
        except HostError as exc:
            checked = {"verdict": "refused", "code": exc.code, "reason": exc.message}
    if index is None and index_refused is None and isinstance(pipeline, str):
        # What the class alone says, for a model whose files are not read.
        try:
            _check_classes({"_class_name": pipeline}, label, diffusers)
        except HostError as exc:
            checked = {"verdict": "refused", "code": exc.code, "reason": exc.message}
    kind = None
    forms: dict[str, Any] = {}
    if isinstance(pipeline, str) or isinstance(pipeline, list):
        named = getattr(diffusers, str(pipeline), None) if isinstance(pipeline, str) else None
        kind = "video" if named is not None and _makes_frames(named) else "image"
        if named is not None and _makes_sound(named):
            kind = "audio"
        configs: Callable[[], tuple[Any, list[Any], Any] | str] | None = None
        if index is not None and checked["verdict"] == "runs":
            read_index = index
            once: list[tuple[Any, list[Any], Any] | str] = []

            def configs() -> tuple[Any, list[Any], Any] | str:
                # Read once, for the image-to-video form and the frames.
                if not once:
                    once.append(
                        _hub_configs(hub, model, commit or "main", token, read_index, sizes)
                    )
                return once[0]
        for form, (_tag, of_kind) in HUB_TASKS.items():
            if of_kind == kind:
                forms[form] = _form_verdict(diffusers, pipeline, form, label, configs)
    reply["kind"] = kind
    reply["forms"] = forms
    if isinstance(pipeline, str):
        # What its class, and its image-to-video form, call beyond the
        # engine's packages, and whether this host's interpreter has it.
        needs = packages_needed({"forms": [IMAGE_TO_VIDEO]}, pipeline, index)
        component_classes = _component_classes(index)
        reply["packages"] = [
            {
                "class": n["class"],
                "form": None if n["class"] in (pipeline, *component_classes) else IMAGE_TO_VIDEO,
                "package": n["package"],
                "installed": _found(n["module"]),
            }
            for n in needs
        ]
        lacking = packages_refused([pipeline, *component_classes], label, host.name)
        if lacking is not None and checked["verdict"] == "runs":
            checked = {"verdict": "refused", "code": "engine-missing", "reason": str(lacking)}
        # A form is refused as its load is: by its own class's packages, and
        # the model's (one rule with the run's check, `_check_packages`).
        for form, verdict in forms.items():
            if verdict.get("verdict") != "runs":
                continue
            made = str(verdict.get("class") or pipeline)
            said = lacking or (
                packages_refused([made], label, host.name, _TO_VIDEO_FROM_A_PICTURE)
                if made != pipeline
                else None
            )
            if said is not None:
                refusal = {"verdict": "refused", "code": "engine-missing", "reason": str(said)}
                forms[form] = refusal
    reply["checks"] = checked
    if index is not None and checked["verdict"] == "runs" and kind is not None:
        # The shift its scheduler reads (`SHIFTS`), from the scheduler's
        # config on the hub, and the frame counts a video comes back as.
        reply["shift"] = _hub_shift(hub, model, commit or "main", token, index, sizes)
        if isinstance(pipeline, str) and pipeline in ROUNDS_FRAMES:
            read = configs() if configs is not None else "not read"
            rule = None if isinstance(read, str) else _wan_frames_rule(pipeline, read[2])
            if rule is not None:
                reply["framesRule"] = rule
            factor = None if isinstance(read, str) else wan_size_factor(pipeline, read[1], read[2])
            if factor is not None:
                reply["sizeMultipleOf"] = factor
        if (
            isinstance(pipeline, str)
            and index is not None
            and kind == "video"
            and any(
                isinstance(index.get(part), list) and index[part] and index[part][0] is not None
                for part in VIDEO_SOUND_PARTS
            )
        ):
            reply["soundDropped"] = _sound_dropped(pipeline)
        if isinstance(pipeline, str) and pipeline in LONGEST_SOUND_FROM and configs is not None:
            read = configs()
            if not isinstance(read, str):
                try:
                    longest = longest_sound(pipeline, lambda: read)
                except ConfigNotRead:
                    longest = None
                if longest is not None:
                    reply["longestSound"] = {
                        "seconds": float(_seconds_said(longest[0])), "from": longest[1]
                    }  # fmt: skip
    # Its weights: safetensors only, by component, and their variants.
    safetensors = True
    variants: set[str] = set()
    weights: dict[str, Any] = {}
    found: dict[str, list[str]] = {}
    for component in components or sorted(
        {p.split("/", 1)[0] for p in sizes if "/" in p and p.endswith(_WEIGHT_EXTS)}
    ):
        safe, other = _weights_among(listing(component))
        if not safe and not other:
            continue  # a scheduler, a tokenizer: no weights
        if other and not safe:
            safetensors = False
        named = (_variant_of(n) for n in safe)
        variants.update(v for v in named if v and _VARIANT_NAME.fullmatch(v))
        found[component] = safe
    if variant is None and request.get("preferVariant") in variants:
        # The variant a table names where the repository has it (fp16): the
        # weights, the memory and the fetch said are that variant's.
        variant = str(request["preferVariant"])
    for component, safe in found.items():
        chosen = _chosen_weights(safe, variant)
        known = [sizes.get(f"{component}/{n}") for n in chosen]
        weights[component] = {
            "files": chosen,
            "bytes": sum(int(b) for b in known if isinstance(b, int))
            if all(isinstance(b, int) for b in known)
            else None,
        }
    reply["safetensors"] = safetensors
    reply["variants"] = sorted(variants)
    reply["variant"] = variant
    every = [w["bytes"] for w in weights.values()]
    reply["weights"] = {
        "components": weights,
        "bytes": sum(every) if every and all(b is not None for b in every) else None,
        "variantFound": variant is None or variant in variants,
    }
    # This machine: the host's device and its memory.
    machine: dict[str, Any] = {"device": None, "memoryBytes": None, "memoryOf": None}
    try:
        device = _torch_device(torch, host)
        total, of = _memory_of(torch, device)
        machine.update(
            device=device,
            memoryBytes=total,
            memoryOf=of,
            ramBytes=_machine_memory(),
            loadDtype=_dtype_name("auto", device),
        )
    except HostError as exc:
        machine["why"] = exc.message
    except Exception as exc:  # noqa: BLE001 - the memory unknown, said
        machine["why"] = f"{type(exc).__name__}: {exc}"
    reply["machine"] = machine
    # The parts of its pipeline a table may give a dtype of their own
    # (`PART_DTYPES`), among those it has.
    takes = PART_DTYPES.get(str(pipeline), {}) if isinstance(pipeline, str) else {}
    reply["partsWithDtype"] = [p for p in sorted(takes) if not components or p in components]
    # The memory the weights take once loaded, at the dtype a load takes
    # there (the table's ``auto``), or at the dtype asked (``--dtype``),
    # from each file's header on the hub.
    dtype = request.get("dtype") or machine.get("loadDtype")
    parts: dict[str, str] = {}
    if request.get("dtypeParts"):
        parts = _part_dtypes(
            request, str(machine.get("device") or "cpu"), str(pipeline),
            components or None, label,
        )  # fmt: skip
    reply["weights"].update(
        _hub_loaded(hub, model, commit, weights, dtype, token, reply.get("access"), parts)
    )
    # The card: the publisher's text, cut.
    card = None
    card_size = sizes.get("README.md")
    if "README.md" in sizes and (not isinstance(card_size, int) or card_size > HUB_FILE_MOST):
        card = {
            "text": None,
            "cut": False,
            "bytes": card_size,
            "why": f"the card is {card_size} bytes, more than the HUB_FILE_MOST = {HUB_FILE_MOST} "
            "inspect fetches"
            if isinstance(card_size, int)
            else "the hub lists no size of the card, which inspect fetches only within "
            "HUB_FILE_MOST",
        }
    elif "README.md" in sizes:
        try:
            data = _hub_file(hub, model, "README.md", commit or "main", CARD_BYTES, token)
            card = {
                "text": data[:CARD_BYTES].decode("utf-8", "ignore"),
                "cut": len(data) > CARD_BYTES,
                "bytes": sizes.get("README.md"),
            }
        except Exception as exc:  # noqa: BLE001 - a card not read: said
            card = {"text": None, "cut": False, "why": _first_line(exc)}
    reply["card"] = card
    return reply
