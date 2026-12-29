"""The diffusers engine on a real model and a real GPU: the check that pull
request 2 of 1.5.0 comes with (docs/proposals/generation-agents.md, The pull
requests of 1.5.0). It is not part of the test suite: pytest collects no
file of this name, and CI has no GPU, no model and no network.

What it does, and prints, with every local path replaced by a name:

1. compares the stand-ins of ``tests/model_host_stubs`` with the real
   libraries of the host's interpreter: every name they define exists there,
   every parameter of theirs is one the real function takes, and the image
   pipelines take the same arguments the engine looks for (``height``,
   ``width``, ``strength``, ``callback_on_step_end`` and the rest); the two
   messages of diffusers the host recognises are still diffusers' own;
2. ``wfpy models list --check``;
3. one run of four agents on one model: two text to image (one load between
   them), one image to image and one inpainting from the first image;
4. references read as they are shown (a JPEG with an EXIF orientation, a
   16-bit grey PNG), and a strength that leaves no step, refused; then, on
   one host, a size refused before the call for each of the three forms,
   each followed by a generation of that form on the model it kept;
5. a Ctrl-C in the middle of a generation;
6. a cancel at a step, then a generation on the model it left loaded;
7. a host killed in the middle of a step;
8. with ``--pull-cache``, a run that may download into that folder, which
   holds no weights of the model (an empty one, or one of a download that
   was stopped):
   stopped by a Ctrl-C in its download; a pull whose host is stopped,
   interrupted twice; a run whose host is killed alone in its download;
   each followed by the partial files and download processes left; then
   listed, pulled to its end, and listed;
9. with ``--memory-cases``, which take most of a GPU of 32 GB: a generation
   out of memory and the one after it (9a), a generation that waited for
   the model while another ran out of memory with it (9b), and the memory
   budget with ``memory_mb`` and with ``headroom_mb`` (9c), beside
   nvidia-smi's figures. ``--shared-card`` runs it in a smaller form: 9c
   alone, and a line each for 9a and 9b, which run the card out of memory,
   saying they were not run;
10. with ``--over-budget``, a host of ``memory_mb = 20000`` that generates
   at 2048 by 2048, then at 512 by 512, then at 1024 by 1024: the run's
   line for the generation past the budget, and none for the two after it,
   since the host gave PyTorch's cache back; nvidia-smi after each.
   ``--shared-card`` makes it ``memory_mb = 12000`` at 1792 by 1792, then
   512 and 1024: the 2048 run held up to 29 GB of the card.

11. with ``--video``, ``zai-org/CogVideoX-2b`` at revision 1137dac (part V):
   ``wfpy models list --check``, a run of two ports (``.mp4``, ``.gif``) of 9
   frames, runs of 5, 10 and 13 frames asked (8, 9 and 16 written, and said),
   the defaults tiled, the defaults untiled (out of memory at the decode on a
   GPU of 32 GB) and a run after it, the defaults with ``offload = "model"``,
   a cancel at a step followed by a generation on the model it kept, and a
   cancel in the decode; ``--video-small`` leaves out the two runs of the
   whole defaults; ``--shared-card`` leaves out the defaults untiled and the
   run after them, which run the card out of memory. The model must be in
   the Hugging Face cache, and the host's interpreter needs ``wfpy[video]``'s
   packages and ``sentencepiece`` and ``protobuf``.

12. one seed three times, Vega at ``--size`` and ``--steps``: in three
   hosts (the first call of each model's process, as three runs make it),
   then three times in one host; the files' sha256, the number of distinct
   files, and where they differ, the mean and largest difference of a pixel.

``--shared-card`` is for a card that other programs use too (a desktop's,
which a run out of memory would starve): no case runs it out of memory, and
the cases that held most of it run in a smaller form, said in 9, 10 and 11.
It needs ``--gpu-index``, and keeps a watchdog: nvidia-smi's figure of the
card's use is read every half second, and once it passes the card's memory
less ``WATCHDOG_FREE_MIB`` (30,720 MiB of a card of 32,768) every process
the script started is killed, the model hosts and their processes
included (each host is in a session of its own, which a kill of the
script's process group does not reach), and the script ends with status 3.
``--only download``, ``--only over-budget``, ``--only video``, ``--only
seed`` or ``--only budget`` runs that part alone (after the drift check of
1). ``--only budget`` is 9c alone, the memory budget: it holds the card's
use to ``memory_mb`` (20,000 at most) or leaves ``headroom_mb`` (20,000)
free, so it runs beside a desktop's programs on a card of 32 GB, where 9a
and 9b, which run the card out of memory, do not.

Run it::

    python tests/manual/check_real_model.py --python <interpreter of the host> \\
        --device cuda --gpu-index <the GPU as nvidia-smi numbers it> \\
        --work <an empty folder> [--pull-cache <a folder>] [--memory-cases] \\
        [--over-budget] [--video] [--shared-card] \\
        [--only download|over-budget|video|seed|budget]

The host's interpreter needs PyTorch and ``diffusers transformers accelerate
safetensors Pillow``; this one needs wfpy. ``segmind/Segmind-Vega`` at
revision 7714c43 must be in the Hugging Face cache of the host's
environment (``HF_HOME``), unless ``--pull-cache`` comes first and the
network is there. The prompts describe landscapes only.
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import dataclasses
import hashlib
import importlib
import importlib.util
import inspect
import io
import json
import os
import re
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
import zlib
from pathlib import Path
from typing import Any, Iterator

HERE = Path(__file__).resolve().parent
STUBS = HERE.parent / "model_host_stubs"
HOST_FILE = HERE.parents[1] / "src" / "wfpy" / "_model_host.py"
MODEL = "segmind/Segmind-Vega"
REVISION = "7714c4363e5856ff974a4f4b068e8691f26d0b40"
PROMPT = "a lighthouse on a rocky coast at dusk, watercolor"


# ── 1. The stand-ins against the real libraries (run on the host's python) ──

#: The arguments of an image pipeline's call the engine branches on, or
#: passes: the stand-in and the real pipeline must agree on each.
ENGINE_ARGUMENTS = (
    "prompt",
    "negative_prompt",
    "height",
    "width",
    "num_inference_steps",
    "guidance_scale",
    "strength",
    "image",
    "mask_image",
    "num_images_per_prompt",
    "generator",
    "output_type",
    "callback_on_step_end",
    # Given through options['extra'] in the tests: an argument SDXL's call has.
    "guidance_rescale",
    # A video pipeline's: its frame count (Sana Video's ``frames``), LTX's
    # frame rate, and the count of videos the engine sets to 1.
    "num_frames",
    "frames",
    "frame_rate",
    "num_videos_per_prompt",
    # Sana Video's binning of its size, which the engine turns off.
    "use_resolution_binning",
)
#: Names of the stand-ins with no real counterpart: an image pipeline that
#: cannot be cancelled (HunyuanVideo15Pipeline is the video one), one that
#: says no factor of its sides, one whose call takes no negative prompt, and
#: a video pipeline whose VAE cannot tile.
STUB_ONLY = {
    "diffusers.StubPipelineWithoutCallback",
    "diffusers.StubPipelineWithoutFactor",
    "diffusers.StubPipelineWithoutNegative",
    "diffusers.StubVideoPipelineWithoutTiling",
}
SKIPPED_METHODS = {"__init__", "__repr__", "__str__", "__enter__", "__exit__"}


def _stub_modules() -> Iterator[tuple[str, Path]]:
    for path in sorted(STUBS.rglob("*.py")):
        if path.name == "_wfpy_stub.py":
            continue
        parts = list(path.relative_to(STUBS).with_suffix("").parts)
        if parts[0] in ("_peft", "_video", "_sentencepiece", "_ftfy", "_torchsde"):
            # Folders of packages a test can leave off a host's path: peft,
            # the video extra's imageio and imageio-ffmpeg, sentencepiece
            # and protobuf, ftfy, torchsde.
            parts.pop(0)
        if parts[-1] == "__init__":
            parts.pop()
        yield ".".join(parts), path


def _defined(tree: ast.Module) -> Iterator[tuple[str, ast.AST]]:
    """The public names a stand-in module defines: functions, classes and
    their methods, and assigned names."""
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and not node.name.startswith("_"):
            yield node.name, node
        elif isinstance(node, ast.ClassDef) and not node.name.startswith("_"):
            yield node.name, node
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name not in SKIPPED_METHODS:
                    if not item.name.startswith("_") or item.name == "__call__":
                        yield f"{node.name}.{item.name}", item
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and not target.id.startswith("_"):
                    if target.id != "__version__":
                        yield target.id, node


def _parameters(node: ast.FunctionDef) -> list[str]:
    names = [a.arg for a in node.args.posonlyargs + node.args.args + node.args.kwonlyargs]
    return [n for n in names if n not in ("self", "cls")]


def drift() -> int:
    """Compare the stand-ins with the libraries of this interpreter; the
    number of differences."""
    differences: list[str] = []
    checked = 0
    for module_name, path in _stub_modules():
        if not list(_defined(ast.parse(path.read_text(encoding="utf-8")))):
            # A stand-in that defines nothing (torchsde's: found, never
            # called) has nothing to hold to a library this interpreter
            # may not have.
            continue
        try:
            real_module = importlib.import_module(module_name)
        except ImportError as exc:
            differences.append(f"{module_name}: the real module does not import: {exc}")
            continue
        for name, node in _defined(ast.parse(path.read_text())):
            if f"{module_name}.{name.split('.')[0]}" in STUB_ONLY:
                continue
            checked += 1
            real: Any = real_module
            try:
                for part in name.split("."):
                    real = getattr(real, part)
            except AttributeError:
                differences.append(f"{module_name}.{name}: not in the real library")
                continue
            if not isinstance(node, ast.FunctionDef):
                continue
            try:
                signature = inspect.signature(real)
            except (TypeError, ValueError):
                continue  # a builtin: its existence is what can be checked
            params = signature.parameters
            positional = [p for p in params.values() if p.name != "self"]
            if positional and all(p.kind is p.POSITIONAL_ONLY for p in positional):
                # A builtin of PyTorch, called by position: its count is what holds.
                if len(_parameters(node)) > len(positional):
                    differences.append(f"{module_name}.{name}: the stand-in takes more arguments")
                continue
            takes_any = any(p.kind is p.VAR_KEYWORD for p in params.values())
            for param in _parameters(node):
                if param not in params and not takes_any:
                    differences.append(
                        f"{module_name}.{name}: the stand-in takes {param}, the real one does not"
                    )
            if name.endswith(".__call__") and module_name == "diffusers":
                stub_params = set(_parameters(node))
                for argument in ENGINE_ARGUMENTS:
                    if (argument in stub_params) != (argument in params):
                        differences.append(
                            f"{module_name}.{name}: {argument} is "
                            + (
                                "in the stand-in only"
                                if argument in stub_params
                                else "in the real one only"
                            )
                        )
    # The two messages of diffusers the host matches, as diffusers writes them.
    spec = importlib.util.spec_from_file_location("wfpy_model_host", HOST_FILE)
    assert spec is not None and spec.loader is not None
    host = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(host)
    sources = {
        host._NO_SAFETENSORS: "diffusers.pipelines.pipeline_loading_utils",
        host._REMOTE_CODE: "diffusers.utils.dynamic_modules_utils",
    }
    # What the stand-in pipelines copy of SDXL's, and the engine's strength
    # check counts on: the steps a strength runs, the refusals, the upcast.
    xl = "diffusers.pipelines.stable_diffusion_xl.pipeline_stable_diffusion_xl"
    copied = [
        (
            "init_timestep = min(int(num_inference_steps * strength), num_inference_steps)",
            f"{xl}_img2img",
        ),
        (
            "init_timestep = min(int(num_inference_steps * strength), num_inference_steps)",
            f"{xl}_inpaint",
        ),
        ("The value of strength should in [0.0, 1.0] but is", f"{xl}_img2img"),
        ("the number of pipeline", f"{xl}_inpaint"),
        ("steps is {num_inference_steps} which is < 1 and not appropriate", f"{xl}_inpaint"),
        ("needs_upcasting = self.vae.dtype == torch.float16 and self.vae.config.force_upcast", xl),
        # The sides: SDXL's check of them, its factor, and image to image's cut.
        ("`height` and `width` have to be divisible by 8 but are {height} and {width}.", xl),
        (
            "`height` and `width` have to be divisible by 8 but are {height} and {width}.",
            f"{xl}_inpaint",
        ),
        ("self.image_processor = VaeImageProcessor(vae_scale_factor=self.vae_scale_factor)", xl),
        (
            "x - x % self.config.vae_scale_factor for x in (width, height)",
            "diffusers.image_processor",
        ),
        # When SDXL's pipelines drop the negative prompt, and what a
        # scheduler can be replaced by (the engine's sampler).
        *(
            (
                "return self._guidance_scale > 1 and self.unet.config.time_cond_proj_dim is None",
                module,
            )
            for module in (xl, f"{xl}_img2img", f"{xl}_inpaint")
        ),
        (
            "compatible_classes_str = list(set([cls.__name__] + cls._compatibles))",
            "diffusers.schedulers.scheduling_utils",
        ),
        # A multistep scheduler's flow sigmas, which its Karras sigmas come
        # before (the stand-in's black image), and a flow-match class that
        # lists no other scheduler.
        (
            "elif self.config.use_flow_sigmas:",
            "diffusers.schedulers.scheduling_dpmsolver_multistep",
        ),
        (
            "if self.config.use_karras_sigmas:",
            "diffusers.schedulers.scheduling_dpmsolver_multistep",
        ),
        ("_compatibles = []", "diffusers.schedulers.scheduling_flow_match_euler_discrete"),
        ("_compatibles = []", "diffusers.schedulers.scheduling_edm_euler"),
        # A LoRA: the warning of a model part it has no key of (the engine's
        # refusal of a LoRA that loads into nothing), the refusals of
        # set_adapters and of a model without peft, and the adapter that
        # peft takes out again when its load fails (the model kept).
        (
            "No LoRA keys associated to {model_class_name} found with the {prefix=}. ",
            "diffusers.loaders.peft",
        ),
        ("not in the list of present adapters: {all_adapters}.", "diffusers.loaders.lora_base"),
        (
            'raise ValueError("PEFT backend is required for this method.")',
            "diffusers.loaders.lora_base",
        ),
        ("module.delete_adapter(adapter_name)", "diffusers.loaders.peft"),
        ("self.peft_config.pop(adapter_name)", "diffusers.loaders.peft"),
        (
            "Make sure all LoRA param names contain `'lora'` substring.",
            "diffusers.loaders.lora_pipeline",
        ),
        # A LoRA of another model of the family: diffusers loads the layers
        # the model has and warns of the others' keys, joined by ", ", which
        # the engine counts; it counts the layers that took the adapter by
        # peft's lora_A, in the parts the pipeline loads a LoRA into.
        (
            "Loading adapter weights from state_dict led to unexpected keys found in the model:",
            "diffusers.utils.peft_utils",
        ),
        (
            "Loading adapter weights from state_dict led to missing keys in the model:",
            "diffusers.utils.peft_utils",
        ),
        ("f\" {', '.join(lora_unexpected_keys)}. \"", "diffusers.utils.peft_utils"),
        ("self.lora_A = nn.ModuleDict({})", "peft.tuners.lora.layer"),
        (
            "not found in the base model. Please check the target modules and try again.",
            "peft.utils.other",
        ),
        (
            '_lora_loadable_modules = ["unet", "text_encoder", "text_encoder_2"]',
            "diffusers.loaders.lora_pipeline",
        ),
        # The hub's look into its cache checks the listing's files that the
        # patterns leave: the engine's look gives the download's patterns.
        (
            "allow_patterns=allow_patterns, ignore_patterns=ignore_patterns",
            "huggingface_hub._snapshot_download",
        ),
        (
            "class LocalEntryNotFoundError(FileNotFoundError, EntryNotFoundError):",
            "huggingface_hub.errors",
        ),
        # A download's progress (``_model_host._Tally``): the hub's bars of a
        # snapshot, a file's own bars, a class not the hub's called with
        # the bar's keywords alone, and each file's bytes fed into the bar
        # of the bytes written.
        ('desc="Downloading bytes"', "huggingface_hub._snapshot_download"),
        ('desc="Reconstructing (incomplete total...)"', "huggingface_hub._snapshot_download"),
        (
            "reconstruct_progress.total = (reconstruct_progress.total or 0) + total",
            "huggingface_hub._snapshot_download",
        ),
        ("tqdm_class=_AggregatedTqdm", "huggingface_hub._snapshot_download"),
        (
            'transfer_desc=f"{displayed_filename}: downloading bytes"',
            "huggingface_hub.file_download",
        ),
        ("return cls(**kwargs)", "huggingface_hub.utils.tqdm"),
        ("cached_folder = snapshot_download(", "diffusers.pipelines.pipeline_utils"),
        # The model's model_index.json is fetched into the cache before the
        # snapshot, so a dry run of the snapshot leaves it there
        # (``_model_host._dry_look`` asks through a cache of its own).
        ("config_file = hf_hub_download(", "diffusers.pipelines.pipeline_utils"),
        # ``wfpy models search`` and ``inspect`` (``_model_host._form_verdict``):
        # the class each auto pipeline makes is diffusers' own look-up, which
        # the stand-in's ``auto_pipeline`` copies.
        (
            "def _get_task_class(mapping, pipeline_class_name, throw_error_if_not_exist: bool "
            "= True):",
            "diffusers.pipelines.auto_pipeline",
        ),
        (
            "text_2_image_cls = _get_task_class(AUTO_TEXT2IMAGE_PIPELINES_MAPPING, "
            "orig_class_name)",
            "diffusers.pipelines.auto_pipeline",
        ),
        (
            "image_2_image_cls = _get_task_class(AUTO_IMAGE2IMAGE_PIPELINES_MAPPING, "
            "original_cls_name)",
            "diffusers.pipelines.auto_pipeline",
        ),
        (
            "inpainting_cls = _get_task_class(AUTO_INPAINT_PIPELINES_MAPPING, original_cls_name)",
            "diffusers.pipelines.auto_pipeline",
        ),
        ('HF_HUB_OFFLINE = _is_true(os.environ.get("HF_HUB_OFFLINE")', "huggingface_hub.constants"),
        # Over plain HTTP as over Xet, each chunk received is fed into the
        # snapshot's bar of the bytes received (``bytesReceived``), which
        # grows its total past them; the stand-in's ``_Aggregated``.
        (
            'if callable(update_transfer := getattr(progress, "update_transfer", None)):',
            "huggingface_hub.file_download",
        ),
        ("update_transfer(len(chunk))", "huggingface_hub.file_download"),
        (
            "_update_transfer_bar(transfer_progress, int(n or 0))",
            "huggingface_hub._snapshot_download",
        ),
        (
            "transfer_progress.total = (transfer_progress.total or 0) + total",
            "huggingface_hub._snapshot_download",
        ),
        (
            "bar.total = max(current_total, int(n_after * 1.25) + 1)",
            "huggingface_hub.utils._xet_progress_reporting",
        ),
        # A model's download goes on from the bytes kept
        # (``_model_host._continued``): the hub's download into the cache
        # calls ``_download_to_tmp_and_move`` by its module's name, writes a
        # partial file of its own, takes the HTTP route where Xet is
        # disabled, and moves the file by ``_chmod_and_move``; ``http_get``
        # checks the size from ``resume_size`` on. The stand-in's
        # ``file_download``.
        ("_download_to_tmp_and_move(", "huggingface_hub.file_download"),
        (
            'tmp_path = incomplete_path.with_name(f"{incomplete_path.stem}.{uuid.uuid4().hex[:8]}'
            '.incomplete")',
            "huggingface_hub.file_download",
        ),
        ("_chmod_and_move(tmp_path, destination_path)", "huggingface_hub.file_download"),
        # ``--discard`` reads a download in flight from the hub's lock of
        # the file (an ``flock``, ``_model_host._partials_in_flight``).
        (
            "lock_path = os.path.join(locks_dir, repo_folder_name(repo_id=repo_id, "
            'repo_type=repo_type), f"{etag}.lock")',
            "huggingface_hub.file_download",
        ),
        ("    with WeakFileLock(lock_path):", "huggingface_hub.file_download"),
        # A file past the hub's bound for plain HTTP is refused at the plan
        # (``_Tally._past_http_bound``); a server's 200 to a range truncates
        # the file (``_Truncations``).
        ("MAX_HTTP_DOWNLOAD_SIZE = ", "huggingface_hub.constants"),
        (
            "elif expected_size and expected_size > constants.MAX_HTTP_DOWNLOAD_SIZE:",
            "huggingface_hub.file_download",
        ),
        ("temp_file.truncate()", "huggingface_hub.file_download"),
        (
            "if expected_size is not None and expected_size != new_resume_size:",
            "huggingface_hub.file_download",
        ),
        (
            'HF_HUB_DISABLE_XET: bool = _is_true(os.environ.get("HF_HUB_DISABLE_XET"))',
            "huggingface_hub.constants",
        ),
        # Video: CogVideoX's one video a call, its frame count floored to a
        # multiple of 4 plus one, its guidance decided inside the call, the
        # 8 its check of the sides writes (its factor is 16), the 49 frames
        # of its default; Wan's rounding with a warning and its check of 16;
        # LTX's and Sana Video's 32, LTX's factor in its video processor
        # alone, and the frame rate it takes.
        *(
            (text, f"diffusers.pipelines.cogvideo.pipeline_cogvideox{suffix}")
            for suffix in ("", "_image2video")
            for text in (
                "num_videos_per_prompt = 1",
                "latent_frames = (num_frames - 1) // self.vae_scale_factor_temporal + 1",
                "do_classifier_free_guidance = guidance_scale > 1.0",
                "`height` and `width` have to be divisible by 8 but are {height} and {width}.",
                "self.video_processor = "
                "VideoProcessor(vae_scale_factor=self.vae_scale_factor_spatial)",
            )
        ),
        (
            "num_frames = num_frames or self.transformer.config.sample_frames",
            "diffusers.pipelines.cogvideo.pipeline_cogvideox",
        ),
        (
            "num_frames = num_frames // self.vae_scale_factor_temporal * "
            "self.vae_scale_factor_temporal + 1",
            "diffusers.pipelines.wan.pipeline_wan",
        ),
        (
            "`height` and `width` have to be divisible by 16 but are {height} and {width}.",
            "diffusers.pipelines.wan.pipeline_wan",
        ),
        (
            "`height` and `width` have to be divisible by 32 but are {height} and {width}.",
            "diffusers.pipelines.ltx.pipeline_ltx",
        ),
        (
            "self.video_processor = "
            "VideoProcessor(vae_scale_factor=self.vae_spatial_compression_ratio)",
            "diffusers.pipelines.ltx.pipeline_ltx",
        ),
        (
            "`height` and `width` have to be divisible by 32 but are {height} and {width}.",
            "diffusers.pipelines.sana_video.pipeline_sana_video",
        ),
        # A video VAE's tiling, on and off (AutoencoderMixin's use_tiling),
        # and the mixin's refusal of a VAE that holds none.
        ("self.use_tiling = False", "diffusers.models.autoencoders.vae"),
        ("self.use_tiling = True", "diffusers.models.autoencoders.autoencoder_kl_cogvideox"),
        ('if not hasattr(self, "use_tiling"):', "diffusers.models.autoencoders.vae"),
        (
            "Tiling doesn't seem to be implemented for {self.__class__.__name__}.",
            "diffusers.models.autoencoders.vae",
        ),
        # CogVideoX's VAE decodes its latent frames two at a time, the first
        # three together when their count is odd (the stand-in's frame count).
        (
            "self.num_latent_frames_batch_size = 2",
            "diffusers.models.autoencoders.autoencoder_kl_cogvideox",
        ),
        (
            "start_frame = frame_batch_size * i + (0 if i == 0 else remaining_frames)",
            "diffusers.models.autoencoders.autoencoder_kl_cogvideox",
        ),
        # Sana Video bins its size by default and resizes the frames back;
        # its 480p table, which the stand-in copies.
        *(
            (text, "diffusers.pipelines.sana_video.pipeline_sana_video")
            for text in (
                "use_resolution_binning: bool = True,",
                "height, width = self.video_processor.classify_height_width_bin(height, width, "
                "ratios=aspect_ratio_bin)",
                "video = self.video_processor.resize_and_crop_tensor(video, orig_width, "
                "orig_height)",
                '"1.0": [624.0, 624.0],',
                '"1.75": [832.0, 480.0],',
            )
        ),
        # The frame rate each family's own example writes its video at
        # (_model_host.FAMILY_FPS).
        (
            'export_to_video(video, "output.mp4", fps=8)',
            "diffusers.pipelines.cogvideo.pipeline_cogvideox",
        ),
        ('export_to_video(output, "output.mp4", fps=16)', "diffusers.pipelines.wan.pipeline_wan"),
        (
            'export_to_video(output, "sana-video-output.mp4", fps=16)',
            "diffusers.pipelines.sana_video.pipeline_sana_video",
        ),
        (
            'export_to_video(output, "output.mp4", fps=24, quality=9)',
            "diffusers.pipelines.kandinsky5.pipeline_kandinsky",
        ),
        (
            'export_to_video(video, "output.mp4", fps=24)',
            "diffusers.pipelines.motif_video.pipeline_motif_video",
        ),
        # Wan's image to video made of a WanPipeline's modules
        # (_model_host._image_form_refused, the stand-in's
        # WanImageToVideoPipeline): the condition in the first frame's place
        # with expand_timesteps, the latents, the mask and the condition
        # together without, and the image encoder for a transformer with an
        # image_dim; from_pipe carries the pipeline's config values over.
        *(
            (text, "diffusers.pipelines.wan.pipeline_wan_i2v")
            for text in (
                "latent_model_input = (1 - first_frame_mask) * condition + first_frame_mask * "
                "latents",
                "latent_model_input = torch.cat([latents, condition], dim=1)"
                ".to(transformer_dtype)",
                "return latents, torch.concat([mask_lat_size, latent_condition], dim=1)",
                "mask_lat_size = mask_lat_size.view(batch_size, -1, "
                "self.vae_scale_factor_temporal, latent_height, latent_width)",
                "if self.transformer is not None and "
                "self.transformer.config.image_dim is not None:",
                '_optional_components = ["transformer", "transformer_2", "image_encoder", '
                '"image_processor"]',
            )
        ),
        (
            "self.register_to_config(expand_timesteps=expand_timesteps)",
            "diffusers.pipelines.wan.pipeline_wan",
        ),
        (
            "k in optional_kwargs and k not in passed_pipe_kwargs",
            "diffusers.pipelines.pipeline_utils",
        ),
        # Pillow keeps a GIF frame's time in hundredths of a second, and
        # merges a frame equal to the one before it.
        ('duration = int(im.encoderinfo["duration"] / 10)', "PIL.GifImagePlugin"),
        ("delta, bbox = _getbbox(previous_im, im_frame)", "PIL.GifImagePlugin"),
        # The writers: a GIF through Pillow at 1000 // fps, an MP4 through
        # imageio's ffmpeg, the error without imageio-ffmpeg and the legacy
        # path without imageio, and imageio-ffmpeg's error without an ffmpeg.
        ("duration=1000 // fps,", "diffusers.utils.export_utils"),
        ("imageio.plugins.ffmpeg.get_exe()", "diffusers.utils.export_utils"),
        (
            "Unable to find a compatible ffmpeg installation in your environment to use "
            "with imageio.",
            "diffusers.utils.export_utils",
        ),
        (
            "return _legacy_export_to_video(video_frames, output_video_path, fps)",
            "diffusers.utils.export_utils",
        ),
        ("No ffmpeg exe could be found. Install ffmpeg on your system, ", "imageio_ffmpeg._utils"),
        # transformers reads a tokenizer of one SentencePiece file through
        # sentencepiece and protobuf, and falls back to tiktoken without them.
        ('requires_backends(self, "sentencepiece")', "transformers.convert_slow_tokenizer"),
        ('requires_backends(self, "protobuf")', "transformers.convert_slow_tokenizer"),
        ("Falling back to TikToken extractor.", "transformers.tokenization_utils_tokenizers"),
        # A build of modules sets state of the whole process, which the
        # stand-ins' ``building`` keeps (one build at a time in a host):
        # diffusers builds a model under accelerate's init_empty_weights by
        # default, and peft a LoRA's layers under its own copy of it, each
        # putting back the function it read at its start.
        ("_LOW_CPU_MEM_USAGE_DEFAULT = True", "diffusers.models.modeling_utils"),
        *(
            (text, "diffusers.models.modeling_utils")
            for text in (
                "init_contexts.append(accelerate.init_empty_weights())",
                "dtype_orig = cls._set_default_torch_dtype(torch_dtype)",
            )
        ),
        *(
            (text, module)
            for module in ("accelerate.big_modeling", "peft.utils.integrations")
            for text in (
                "old_register_parameter = nn.Module.register_parameter",
                "nn.Module.register_parameter = register_empty_parameter",
                "nn.Module.register_parameter = old_register_parameter",
            )
        ),
        (
            "ctx = init_empty_weights if low_cpu_mem_usage else nullcontext",
            "peft.tuners.tuners_utils",
        ),
        ("init_contexts = [local_torch_dtype(dtype, cls.__name__)", "transformers.modeling_utils"),
        # A pipeline's call reads the default dtype a build on another
        # thread set: LCM's scalings, from an integer timestep (the
        # stand-ins' ``reads_build_state``, a grey picture with no error).
        (
            "scaled_timestep = timestep * self.config.timestep_scaling",
            "diffusers.schedulers.scheduling_lcm",
        ),
    ]
    # The parts a table may give a dtype of their own: the lines that cast
    # to each part's dtype (_model_host.PART_DTYPES), and diffusers' load of
    # a dtype by part, float32 for a part a dict without a default leaves out.
    copied += [
        (text, module)
        for parts in host.PART_DTYPES.values()
        for lines in parts.values()
        for module, text in lines
    ]
    copied.append(
        (
            'dtype.get(name, dtype.get("default", torch.float32)) if isinstance(dtype, dict) '
            "else dtype",
            "diffusers.pipelines.pipeline_utils",
        )
    )
    # The flow shift each scheduler reads (_model_host.SHIFTS), and the frame
    # count Wan's calls round (_model_host.ROUNDS_FRAMES).
    copied += [(text, module) for _, _, (module, text) in host.SHIFTS.values()]
    copied += [
        (
            "num_frames = num_frames // self.vae_scale_factor_temporal * "
            "self.vae_scale_factor_temporal + 1",
            f"diffusers.pipelines.wan.{module}",
        )
        for module in ("pipeline_wan", "pipeline_wan_i2v")
    ]
    differences += _shift_defaults_hold(host)
    for text, module_name in [*sources.items(), *copied]:
        checked += 1
        if text not in inspect.getsource(importlib.import_module(module_name)):
            differences.append(f"{module_name} no longer says {text!r}")
    checked += 1
    differences += _wan_defaults_hold(host)
    differences += _never_given_hold(host)
    checked += 1
    differences += _longest_sound_holds(host)
    checked += 1
    differences += _unguarded_packages_hold(host)
    checked += 1
    differences += _sound_pipelines_hold(host)
    checked += 1
    differences += _component_packages_hold(host)
    checked += 1
    differences += _lazy_import_error_holds()
    checked += 2
    differences += _download_progress_holds()
    differences += _hub_cache_rule_holds()
    checked += 1
    differences += _index_first_holds()
    # torch's words for a module of meta tensors moved to a device, which
    # the stand-ins' ``building`` raises for a build inside another's.
    stub_spec = importlib.util.spec_from_file_location("wfpy_stub_helper", STUBS / "_wfpy_stub.py")
    assert stub_spec is not None and stub_spec.loader is not None
    helper = importlib.util.module_from_spec(stub_spec)
    stub_spec.loader.exec_module(helper)
    torch = importlib.import_module("torch")
    checked += 1
    try:
        torch.nn.Linear(2, 2, device="meta").to("cpu")
        said = "nothing"
    except NotImplementedError as exc:
        said = str(exc)
    if said != helper.META_COPY:
        differences.append(f"torch says {said!r} of a meta module moved, not the stand-ins' words")
    # Under the default dtype a float16 build sets, LCM's scaling of its
    # first timestep overflows: c_skip and c_out are 0 and the picture grey.
    checked += 1
    scheduler = importlib.import_module("diffusers").LCMScheduler()
    found = torch.get_default_dtype()
    torch.set_default_dtype(torch.float16)
    try:
        c_skip, c_out = scheduler.get_scalings_for_boundary_condition_discrete(
            torch.tensor(999)
        )
    finally:
        torch.set_default_dtype(found)
    if not (float(c_skip) == 0.0 and float(c_out) == 0.0):
        differences.append(
            "LCMScheduler's scalings no longer overflow under a float16 default dtype "
            f"(c_skip {float(c_skip)}, c_out {float(c_out)}): the stand-ins' grey picture of a "
            "call beside a build stands on it"
        )
    versions = ", ".join(
        f"{name} {importlib.import_module(name).__version__}"
        for name in (
            "diffusers",
            "torch",
            "PIL",
            "huggingface_hub",
            "transformers",
            "imageio",
            "imageio_ffmpeg",
        )
    )
    print(f"stand-ins: {checked} names and messages checked against {versions}")
    for difference in differences:
        print(f"  DIFFERS: {difference}")
    if not differences:
        print("  no difference")
    return len(differences)


def _shift_defaults_hold(host: Any) -> list[str]:
    """Each scheduler of `_model_host.SHIFTS` takes its key, defaulting to
    1.0 (what inspect says where a config gives none), and its
    ``use_flow_sigmas`` and ``use_dynamic_shifting``, as the engine reads."""
    import diffusers

    said = []
    for cls, (key, sigmas, _) in host.SHIFTS.items():
        params = inspect.signature(getattr(diffusers, cls).__init__).parameters
        if key not in params or params[key].default != 1.0:
            said.append(f"{cls} no longer takes {key} defaulting to 1.0")
        for flag in ("use_dynamic_shifting", *(("use_flow_sigmas",) if sigmas else ())):
            if flag not in params or params[flag].default is not False:
                said.append(f"{cls} no longer takes {flag} defaulting to False")
    # The branches of `set_timesteps` read before use_flow_sigmas, each of
    # which then reads no flow_shift (`_model_host.SHIFT_BEFORE`): the flags
    # of the chain at the indent of its `elif self.config.use_flow_sigmas:`.
    for cls, before in host.SHIFT_BEFORE.items():
        lines = inspect.getsource(getattr(diffusers, cls).set_timesteps).splitlines()
        branch = re.compile(r"^(\s*)(if|elif) self\.config\.(use_\w+):\s*$")
        found = [(m.group(1), m.group(2), m.group(3)) for m in map(branch.match, lines) if m]
        flow = [f for f in found if f[1:] == ("elif", "use_flow_sigmas")]
        if len(flow) != 1:
            said.append(f"{cls}.set_timesteps has no one `elif self.config.use_flow_sigmas:`")
            continue
        chain = [f[2] for f in found if f[0] == flow[0][0]]
        read_first = tuple(chain[: chain.index("use_flow_sigmas")])
        if sorted(read_first) != sorted(before):
            said.append(
                f"{cls}.set_timesteps reads {read_first} before use_flow_sigmas, not {before}"
            )
        params = inspect.signature(getattr(diffusers, cls).__init__).parameters
        for flag in before:
            if flag not in params or params[flag].default is not False:
                said.append(f"{cls} no longer takes {flag} defaulting to False")
    return said


#: Classes whose module uses a guarded import outside its guard where no
#: call wfpy makes reaches it, with why: not entries of `CLASS_PACKAGES`.
_UNGUARDED_OFF_WFPYS_CALL = {
    # ``draw_kps`` (cv2) runs only for a ``kps_cond`` the call is given,
    # which wfpy never gives.
    "ConsisIDPipeline": ("cv2",),
}


def _is_guard(test: ast.AST) -> bool:
    """Whether ``test`` calls one of diffusers' ``is_<name>_available()``."""
    return any(
        isinstance(n, ast.Call)
        and isinstance(n.func, ast.Name)
        and n.func.id.startswith("is_")
        and n.func.id.endswith("_available")
        for n in ast.walk(test)
    )


def _unguarded_packages(path: Path) -> dict[str, set[str]]:
    """The packages each pipeline class of a module of diffusers needs
    beyond the engine's: the module imports a name only under ``if
    is_<name>_available():``, and a module-level function or a helper class
    (not a pipeline class's own method: Sana's and PixArt's ``_clean_caption``
    is guarded by its caller) uses it outside such a guard. Each pipeline
    class of the module (a class whose name ends ``Pipeline``) gets them:
    its prompt goes through the module's helpers. ``torch_xla`` and the
    engine's own packages are left out."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    guarded: dict[str, str] = {}
    for node in tree.body:
        if isinstance(node, ast.If) and _is_guard(node.test):
            for sub in node.body:
                if isinstance(sub, ast.Import):
                    for alias in sub.names:
                        local = (alias.asname or alias.name).split(".")[0]
                        guarded[local] = alias.name.split(".")[0]
                elif isinstance(sub, ast.ImportFrom) and sub.level == 0 and sub.module:
                    for alias in sub.names:
                        guarded[alias.asname or alias.name] = sub.module.split(".")[0]
    found: set[str] = set()

    def visit(node: ast.AST, inside: bool, guards: bool) -> None:
        if isinstance(node, ast.If) and _is_guard(node.test):
            for child in node.body:
                visit(child, inside, True)
            for child in node.orelse:
                visit(child, inside, guards)
            return
        if (
            inside
            and not guards
            and isinstance(node, ast.Name)
            and isinstance(node.ctx, ast.Load)
            and node.id in guarded
        ):
            found.add(guarded[node.id])
        for child in ast.iter_child_nodes(node):
            visit(child, inside, guards)

    # The second reading: a class the guard's ``else`` defines in place of
    # the guarded one, whose ``__init__`` raises ImportError (Cosmos's
    # ``CosmosSafetyChecker``), made by a pipeline class's ``__init__``: that
    # class needs the package at its start, the library's own guard or not.
    stand_ins: dict[str, str] = {}
    for node in tree.body:
        if isinstance(node, ast.If) and _is_guard(node.test):
            for sub in node.orelse:
                if (
                    isinstance(sub, ast.ClassDef)
                    and sub.name in guarded
                    and _raises_import_error(sub)
                ):
                    stand_ins[sub.name] = guarded[sub.name]
                    _STAND_INS_SEEN.setdefault(guarded[sub.name], set()).add(sub.name)
    pipelines = []
    made: dict[str, set[str]] = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            visit(node, True, False)
        elif isinstance(node, ast.ClassDef):
            if node.name.endswith("Pipeline"):
                pipelines.append(node.name)
                for item in node.body:
                    if isinstance(item, ast.FunctionDef) and item.name == "__init__":
                        made[node.name] = {
                            stand_ins[n.func.id]
                            for n in ast.walk(item)
                            if isinstance(n, ast.Call)
                            and isinstance(n.func, ast.Name)
                            and n.func.id in stand_ins
                        }
            else:
                visit(node, True, False)
    found -= {"torch_xla", "torch", "diffusers", "transformers", "accelerate"}
    needs = {name: set(found) | made.get(name, set()) for name in pipelines}
    return {name: packages for name, packages in needs.items() if packages}


#: What the second reading of `_unguarded_packages` found: each package and
#: the classes diffusers puts in place of its own without it.
_STAND_INS_SEEN: dict[str, set[str]] = {}


def _raises_import_error(cls: ast.ClassDef) -> bool:
    """Whether a class's ``__init__`` raises ImportError."""
    return any(
        isinstance(item, ast.FunctionDef)
        and item.name == "__init__"
        and any(
            isinstance(n, ast.Raise)
            and isinstance(n.exc, ast.Call)
            and isinstance(n.exc.func, ast.Name)
            and n.exc.func.id == "ImportError"
            for n in ast.walk(item)
        )
        for item in cls.body
    )


def _raised_without(fn: Any, given_none: set[str], checks: Any = None) -> list[str]:
    """The names of ``given_none`` (parameters of ``fn`` that are None where
    a call leaves them out) without which ``fn`` raises whatever else it is
    given: ``if X is None: raise``, or each of ``if X is None or Y is None:
    raise``, as a statement of the body itself, X not given a value before
    it; and the same of ``checks``, the class's ``check_inputs``, for the
    arguments ``fn`` passes on to it. A test that joins others by ``and`` or
    lies in another block is raised for some calls only, and is not read."""
    [body] = ast.parse(textwrap.dedent(inspect.getsource(fn))).body
    assert isinstance(body, ast.FunctionDef)
    open_, found = set(given_none), []
    for statement in body.body:
        if isinstance(statement, ast.If) and isinstance(statement.body[0], ast.Raise):
            test = statement.test
            either = isinstance(test, ast.BoolOp) and isinstance(test.op, ast.Or)
            for part in test.values if either else [test]:
                if (
                    isinstance(part, ast.Compare) and isinstance(part.ops[0], ast.Is)
                    and isinstance(part.left, ast.Name) and part.left.id in open_
                    and ast.unparse(part.comparators[0]) == "None"
                ):  # fmt: skip
                    found.append(part.left.id)
        for node in ast.walk(statement):
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
                open_.discard(node.id)
        call = statement.value if isinstance(statement, ast.Expr) else None
        if checks is None or not isinstance(call, ast.Call):
            continue
        if ast.unparse(call.func) == "self.check_inputs":
            named = {k.arg: k.value for k in call.keywords if k.arg}
            bound = inspect.signature(checks).bind(None, *call.args, **named).arguments
            passed = {
                there: value.id for there, value in bound.items()
                if isinstance(value, ast.Name) and value.id in open_
            }  # fmt: skip
            found += [passed[there] for there in _raised_without(checks, set(passed))]
    return found


def _extra_gives(annotation: Any) -> bool:
    """Whether ``options["extra"]`` can carry an argument of this type:
    text, a number, or a list of them, as JSON has them."""
    text = annotation if isinstance(annotation, str) else inspect.formatannotation(annotation)
    text = re.sub(r"typing\.|\s|'|\"", "", text).replace("List[", "list[")
    text = re.sub(r"^Optional\[(.*)\]$|^Union\[(.*)\]$", lambda m: m[1] or m[2], text)
    simple = r"(str|int|float|bool)"
    one = rf"({simple}|list\[{simple}\]|list\[list\[{simple}\]\])"
    return re.search(rf"(^|[|,]){one}($|[|,])", text) is not None


def _never_given(host: Any, cls: Any) -> list[str]:
    """The arguments the call of ``cls`` cannot do without and no agent
    gives: those its signature has no default for, and those it raises
    without (`_raised_without`); less what ``options["extra"]`` can carry,
    but only of a class that takes a ``prompt``, since wfpy's call gives one
    and fails on any other whatever ``extra`` says."""
    takes = host._call_parameters(cls)
    given = ("prompt",) if host._makes_sound(cls) else host._GIVEN_ARGUMENTS
    needs = host._arguments_never_given(cls)
    left_out = {a for a, p in takes.items() if p.default is None and a not in given}
    checks = getattr(cls, "check_inputs", None)
    needs += _raised_without(cls.__call__, left_out, checks)
    if checks is not None and "check_inputs" not in inspect.getsource(cls.__call__):
        # VisualCloze's call hands its arguments to a pipeline inside it,
        # whose check is the one its own class writes too.
        needs += _raised_without(checks, left_out & set(inspect.signature(checks).parameters))
    return [
        a for a in dict.fromkeys(needs)
        if "prompt" not in takes or not _extra_gives(takes[a].annotation)
    ]  # fmt: skip


def _never_given_hold(host: Any) -> list[str]:
    """`_model_host.NEVER_GIVEN` and `SOUND_NEVER_GIVEN` against the
    library: for each pipeline class diffusers exports, the class wfpy calls
    for it (the auto text-to-image class's where it has one, an image
    agent's; else its own, a video or sound agent's) and the arguments that
    call cannot do without and no agent gives (`_never_given`); and the
    image-to-image and inpainting forms of each auto class, which need no
    more. `NO_PROMPT` the same way: each other class whose call names no
    ``prompt``, a ``ModularPipeline`` apart. A class whose package this
    interpreter lacks is not read."""
    import diffusers

    images: dict[str, tuple[str, ...]] = {}
    sounds: dict[str, tuple[str, ...]] = {}
    without_prompt: set[str] = set()
    said = []
    for name in sorted(dir(diffusers)):
        if not name.endswith("Pipeline") or name == "DiffusionPipeline":
            continue
        try:
            cls = getattr(diffusers, name)
            if not isinstance(cls, type) or not inspect.isfunction(cls.__call__):
                continue
        except Exception:  # noqa: BLE001 - a dummy of a missing backend
            continue
        called, found = cls, sounds if host._makes_sound(cls) else images
        if found is images and not host._makes_frames(cls):
            auto = host._auto_class(diffusers, "text-to-image", name)
            if auto is not None:
                called = auto
                for form in ("image-to-image", "inpainting"):
                    made = host._auto_class(diffusers, form, auto.__name__)
                    if made is not None and _never_given(host, made):
                        said.append(
                            f"the {form} form of {name} ({made.__name__}) needs "
                            f"{_never_given(host, made)}, which NEVER_GIVEN does not hold"
                        )
        never = tuple(_never_given(host, called))
        if never:
            found[name] = never
        elif "prompt" not in host._call_parameters(called):
            if not issubclass(cls, diffusers.ModularPipeline):
                without_prompt.add(name)
    for name in sorted(without_prompt ^ set(host.NO_PROMPT)):
        said.append(
            f"{name}: the call wfpy makes takes "
            + ("no prompt, and NO_PROMPT lacks it" if name in without_prompt
               else "a prompt, or is not read, and NO_PROMPT holds it")
        )  # fmt: skip
    for table, read in (("NEVER_GIVEN", images), ("SOUND_NEVER_GIVEN", sounds)):
        holds = getattr(host, table)
        for name in sorted(set(read) | set(holds)):
            if read.get(name) != holds.get(name):
                said.append(
                    f"{name}: the call wfpy makes needs {read.get(name)}, {table} says "
                    f"{holds.get(name)}"
                )
    return said


def _unguarded_packages_hold(host: Any) -> list[str]:
    """`_model_host.CLASS_PACKAGES` against the library: each class of
    diffusers' pipelines whose module's helpers use a guarded import
    unguarded (`_unguarded_packages`) is an entry with those packages,
    unless `_UNGUARDED_OFF_WFPYS_CALL` says why not, and each entry is such
    a class."""
    import diffusers

    root = Path(diffusers.__file__).parent / "pipelines"
    library: dict[str, set[str]] = {}
    for path in sorted(root.rglob("pipeline_*.py")):
        library.update(_unguarded_packages(path))
    for name, packages in _UNGUARDED_OFF_WFPYS_CALL.items():
        if library.get(name) == set(packages):
            library.pop(name)
    # A class wfpy refuses before any weight (a call that needs an argument
    # no agent gives) needs no entry.
    for name in list(library):
        if name in host.NEVER_GIVEN:
            library.pop(name)
    table = {name: {module for module, _ in needs} for name, needs in host.CLASS_PACKAGES.items()}
    said = []
    # `MADE_AT_THE_LOAD`, whose words say the class a pipeline makes at its
    # start: each package of the second reading, with its class.
    seen = {package: sorted(classes) for package, classes in _STAND_INS_SEEN.items()}
    named = {package: [cls] for package, cls in host.MADE_AT_THE_LOAD.items()}
    if seen != named:
        said.append(f"diffusers makes {seen} at a pipeline's start, MADE_AT_THE_LOAD says {named}")
    for name in sorted(set(library) | set(table)):
        if library.get(name) != table.get(name):
            said.append(
                f"{name} uses {sorted(library.get(name, ()))} outside diffusers' guard, and "
                f"CLASS_PACKAGES says {sorted(table.get(name, ()))}"
            )
    return said


def _sound_pipelines_hold(host: Any) -> list[str]:
    """`_model_host._makes_sound` against the library: each argument of
    `_SECONDS_ARGUMENTS` is a length in seconds of a pipeline of diffusers
    whose call takes no frame count, every class of diffusers' text-to-audio
    auto mapping is one, and no class that makes frames is."""
    import diffusers
    from diffusers.pipelines import auto_pipeline

    said = []
    classes = [getattr(diffusers, n) for n in dir(diffusers) if n.endswith("Pipeline")]
    for argument in host._SECONDS_ARGUMENTS:
        if not any(
            argument in host._call_parameters(c) and not host._makes_frames(c) for c in classes
        ):
            said.append(f"no sound pipeline of diffusers takes {argument}")
    for name, cls in auto_pipeline.AUTO_TEXT2AUDIO_PIPELINES_MAPPING.items():
        if not host._makes_sound(cls):
            said.append(f"{cls.__name__} ({name}) is not read as a sound pipeline")
    for cls in classes:
        if host._makes_frames(cls) and host._makes_sound(cls):
            said.append(f"{cls.__name__} makes frames and is read as a sound pipeline")
    # Stable Audio's call: cancelled by its older callback (it has no
    # callback_on_step_end), guided where guidance_scale > 1 with no
    # attribute that says it (`_GUIDED_ABOVE_ONE`), its rate its VAE's.
    from diffusers.pipelines.stable_audio import pipeline_stable_audio as sao

    params = host._call_parameters(diffusers.StableAudioPipeline)
    if "callback_on_step_end" in params or not {"callback", "callback_steps"} <= set(params):
        said.append("StableAudioPipeline's call no longer takes callback and callback_steps alone")
    text = inspect.getsource(sao)
    for line in (
        "do_classifier_free_guidance = guidance_scale > 1.0",
        "callback(step_idx, t, latents)",
        "audio = audio[:, :, waveform_start:waveform_end]",
        "max_audio_length_in_s = self.transformer.config.sample_size * downsample_ratio / "
        "self.vae.config.sampling_rate",
        "is longer than the model maximum possible length",
    ):
        if line not in text:
            said.append(f"pipeline_stable_audio.py no longer says {line!r}")
    if not any(n.startswith("StableAudio") for n in host._GUIDED_ABOVE_ONE):
        said.append("_GUIDED_ABOVE_ONE leaves Stable Audio out")
    return said


def _component_packages_hold(host: Any) -> list[str]:
    """`_model_host.COMPONENT_PACKAGES` against the library: each class of
    ``utils/dummy_torch_and_torchsde_objects.py`` (a stand-in that raises
    without torchsde) is an entry, and each entry is such a class, with
    the words of its error."""
    from diffusers.utils import dummy_torch_and_torchsde_objects as dummies
    from diffusers.utils import import_utils

    library = {
        name
        for name, value in vars(dummies).items()
        if isinstance(value, type) and getattr(value, "_backends", None) == ["torch", "torchsde"]
    }
    table = {n for n, needs in host.COMPONENT_PACKAGES.items() if ("torchsde", "torchsde") in needs}
    said = []
    if library != table:
        said.append(
            f"torchsde's stand-ins are {sorted(library)}, COMPONENT_PACKAGES {sorted(table)}"
        )
    words = "requires the torchsde library but it was not found in your environment"
    if words not in import_utils.TORCHSDE_IMPORT_ERROR:
        said.append(f"TORCHSDE_IMPORT_ERROR no longer says {words!r}")
    return said


def _lazy_import_error_holds() -> list[str]:
    """The stand-in's error for a class whose module imports a package that
    is present and broken (``diffusers.__getattr__`` of the stubs): the
    lazy module's words, and the two Wan modules that import ftfy where its
    spec is found."""
    import diffusers
    import diffusers.utils.import_utils as import_utils

    said = []
    words = "because of the following error (look up to see its"
    if words not in inspect.getsource(import_utils._LazyModule):
        said.append(f"_LazyModule no longer says {words!r}")
    root = Path(diffusers.__file__).parent / "pipelines" / "wan"
    for module in ("pipeline_wan", "pipeline_wan_i2v"):
        if "if is_ftfy_available():\n    import ftfy" not in (root / f"{module}.py").read_text():
            said.append(f"diffusers.pipelines.wan.{module} no longer imports ftfy where found")
    return said


def _longest_sound_holds(host: Any) -> list[str]:
    """`_model_host.longest_sound`: the defaults `SOUND_CONFIG_DEFAULTS`
    gives a config that leaves a value out, against the library's
    ``__init__`` of each, the lines of Stable Audio's call and of its VAE
    that compute the longest sound, and the figure on Stable Audio Open's
    configs (47.55 s) by the engine and by the library's own expression."""
    import diffusers
    from diffusers.models.autoencoders import autoencoder_oobleck
    from diffusers.pipelines.stable_audio import pipeline_stable_audio

    owners = {
        "sample_size": diffusers.StableAudioDiTModel,
        "downsampling_ratios": diffusers.AutoencoderOobleck,
        "sampling_rate": diffusers.AutoencoderOobleck,
    }
    said = []
    for key, value in host.SOUND_CONFIG_DEFAULTS.items():
        real = inspect.signature(owners[key].__init__).parameters[key].default
        if (tuple(real) if isinstance(real, list) else real) != value:
            said.append(f"{owners[key].__name__}'s {key} defaults to {real!r}, not {value!r}")
    for name in host.LONGEST_SOUND_FROM:
        if not hasattr(diffusers, name):
            said.append(f"diffusers has no {name}")
    for module, line in (
        (pipeline_stable_audio, "downsample_ratio = self.vae.hop_length"),
        (pipeline_stable_audio, "max_audio_length_in_s = self.transformer.config.sample_size "
         "* downsample_ratio / self.vae.config.sampling_rate"),
        (autoencoder_oobleck, "self.hop_length = int(np.prod(downsampling_ratios))"),
    ):  # fmt: skip
        if line not in inspect.getsource(module):
            said.append(f"{module.__name__} no longer says {line!r}")
    longest = host.longest_sound(
        "StableAudioPipeline",
        lambda: ({}, [{"sample_size": 1024}],
                 {"downsampling_ratios": [2, 4, 4, 8, 8], "sampling_rate": 44100}),
    )  # fmt: skip
    vae = diffusers.AutoencoderOobleck()
    library = 1024 * vae.hop_length / vae.config.sampling_rate
    if longest is None or longest[0] != library:
        said.append(f"longest_sound says {longest!r} of Stable Audio Open, the library {library}")
    return said


def _wan_defaults_hold(host: Any) -> list[str]:
    """The defaults `_model_host.WAN_CONFIG_DEFAULTS` gives a config that
    leaves a value out, against the library's ``__init__`` of each, and
    the image-to-video class of each family `VIDEO_IMAGE_FORMS` names."""
    import diffusers

    owners = {
        "in_channels": diffusers.WanTransformer3DModel,
        "image_dim": diffusers.WanTransformer3DModel,
        "z_dim": diffusers.AutoencoderKLWan,
        "scale_factor_temporal": diffusers.AutoencoderKLWan,
        "scale_factor_spatial": diffusers.AutoencoderKLWan,
        "patch_size": diffusers.WanTransformer3DModel,
        "expand_timesteps": diffusers.WanImageToVideoPipeline,
    }
    said = []
    for key, value in host.WAN_CONFIG_DEFAULTS.items():
        real = inspect.signature(owners[key].__init__).parameters[key].default
        if real != value:
            said.append(f"{owners[key].__name__}'s {key} defaults to {real!r}, not {value!r}")
    for text_to_video, image_to_video in host.VIDEO_IMAGE_FORMS.items():
        for name in (text_to_video, image_to_video):
            if not hasattr(diffusers, name):
                said.append(f"diffusers has no {name}")
    said += _image_form_made_as_from_pipe(host)
    # `wan_size_factor`: the call's own reading of the two configs, and its
    # rounding down with a warning only.
    from diffusers.pipelines.wan import pipeline_wan, pipeline_wan_i2v

    for module in (pipeline_wan, pipeline_wan_i2v):
        text = inspect.getsource(module)
        for line in (
            "self.vae_scale_factor_spatial = self.vae.config.scale_factor_spatial",
            "h_multiple_of = self.vae_scale_factor_spatial * patch_size[1]",
            "w_multiple_of = self.vae_scale_factor_spatial * patch_size[2]",
            "calc_height = height // h_multiple_of * h_multiple_of",
            "logger.warning(",
        ):
            if line not in text:
                said.append(f"{module.__name__} no longer says {line!r}")
    return said


def _image_form_made_as_from_pipe(host: Any) -> list[str]:
    """The engine makes the image-to-video form by its constructor
    (`_model_host._made_of_its_modules`) because diffusers' own
    ``DiffusionPipeline.from_pipe`` ends by casting the modules it shares
    (the stand-in's from_pipe copies that cast), while the auto pipelines'
    ``from_pipe`` of an image model's forms makes none. Held on tiny random
    Wan modules on the CPU (nothing downloaded, no call): the form takes the
    modules and the config values from_pipe would give it, and no module of
    the loaded pipeline changes dtype; and the library's lines say so."""
    import torch
    from diffusers import (
        AutoencoderKLWan,
        FlowMatchEulerDiscreteScheduler,
        WanImageToVideoPipeline,
        WanPipeline,
        WanTransformer3DModel,
    )
    from diffusers.pipelines import auto_pipeline, pipeline_utils
    from transformers import UMT5Config, UMT5EncoderModel

    said = []
    source = inspect.getsource(pipeline_utils.DiffusionPipeline.from_pipe)
    for text in ("or torch.float32", "new_pipeline.to(dtype=dtype)"):
        if text not in source:
            said.append(f"DiffusionPipeline.from_pipe no longer says {text!r}")
    for auto in ("AutoPipelineForImage2Image", "AutoPipelineForInpainting"):
        if ".to(" in inspect.getsource(getattr(auto_pipeline, auto).from_pipe):
            said.append(f"{auto}.from_pipe now moves or casts its pipeline")
    torch.manual_seed(0)
    transformer = WanTransformer3DModel(
        patch_size=(1, 2, 2), num_attention_heads=2, attention_head_dim=8, in_channels=4,
        out_channels=4, text_dim=8, freq_dim=8, ffn_dim=8, num_layers=1,
    )  # fmt: skip
    vae = AutoencoderKLWan(
        base_dim=8, z_dim=4, dim_mult=[1, 1], num_res_blocks=1, temperal_downsample=[False]
    )
    encoder = UMT5EncoderModel(
        UMT5Config(d_model=8, num_layers=1, num_heads=1, d_kv=4, d_ff=8, vocab_size=32)
    )
    base = WanPipeline(
        tokenizer=None, text_encoder=encoder, vae=vae,
        scheduler=FlowMatchEulerDiscreteScheduler(), transformer=transformer,
        expand_timesteps=True,
    )  # fmt: skip
    base.to(dtype=torch.float16)
    # A load keeps the transformer's _keep_in_fp32_modules in float32.
    transformer.scale_shift_table.data = transformer.scale_shift_table.data.float()

    def dtypes() -> dict[str, Any]:
        found = {n: getattr(base, n).dtype for n in ("transformer", "vae", "text_encoder")}
        return {**found, "kept": transformer.scale_shift_table.dtype}

    before = dtypes()
    made = host._made_of_its_modules(WanImageToVideoPipeline, base)
    if dtypes() != before:
        said.append(f"the engine's image-to-video form changed the modules: {before} {dtypes()}")
    if any(made.components[n] is not base.components[n] for n in base.components):
        said.append("the engine's image-to-video form does not share every module")
    library = WanImageToVideoPipeline.from_pipe(base)
    ours = {k: v for k, v in made.config.items() if not k.startswith("_")}
    theirs = {k: v for k, v in library.config.items() if not k.startswith("_")}
    if ours != theirs:
        said.append(f"the engine's form has the config {ours}, from_pipe's {theirs}")
    if dtypes()["transformer"] != torch.float32:
        said.append("DiffusionPipeline.from_pipe no longer casts the modules it shares")
    return said


def _index_first_holds() -> list[str]:
    """The order of a model's download that the stand-in diffusers copies:
    ``DiffusionPipeline.download`` fetches the model's ``model_index.json``
    into the cache by the hub's ``hf_hub_download`` (bound at diffusers'
    import) before its ``snapshot_download``, so a dry run of the snapshot
    after it leaves a folder of the model; the hub writes the commit's file
    listing (``trees``) in a snapshot's download only, never in a dry run
    nor in ``hf_hub_download``. Read from the libraries' own source."""
    import huggingface_hub._snapshot_download as snapshot_module
    import huggingface_hub.file_download as file_module
    from diffusers.pipelines import pipeline_utils

    differences: list[str] = []
    download = inspect.getsource(pipeline_utils.DiffusionPipeline.download)
    first = download.find("config_file = hf_hub_download(")
    then = download.find("cached_folder = snapshot_download(")
    if first < 0 or then < 0 or first > then:
        differences.append(
            "DiffusionPipeline.download no longer fetches model_index.json by hf_hub_download "
            "before its snapshot_download"
        )
    if getattr(pipeline_utils, "hf_hub_download", None) is not file_module.hf_hub_download:
        differences.append("diffusers' pipeline_utils no longer binds the hub's hf_hub_download")
    if "if not dry_run:\n                    write_tree_cache(" not in inspect.getsource(
        snapshot_module
    ):
        differences.append("snapshot_download no longer writes its listing only outside a dry run")
    if "write_tree_cache" in inspect.getsource(file_module):
        differences.append("hf_hub_download's module now writes a repository's listing")
    return differences


def _hub_cache_rule_holds() -> list[str]:
    """``_model_host.hub_cache_of``, the hub's rule for its cache read
    without importing it (the host's look at a note, and wfpy's before it
    starts a host), against ``huggingface_hub.constants.HF_HUB_CACHE`` in a
    process of each environment."""
    host = _host_module()
    base = {k: v for k, v in os.environ.items() if not k.startswith(("HF_", "HUGGINGFACE_"))}
    base.pop("XDG_CACHE_HOME", None)
    cases = [
        {},
        {"XDG_CACHE_HOME": "/x"},
        {"HF_HOME": "~/hf"},
        {"HF_HOME": "$WFPY_D/hf", "WFPY_D": "/d"},
        {"HF_HOME": "${WFPY_UNSET}/hf"},
        {"HUGGINGFACE_HUB_CACHE": "/old"},
        {"HUGGINGFACE_HUB_CACHE": "/old", "HF_HUB_CACHE": "/c"},
        {"HF_HUB_CACHE": "~/c", "HF_HOME": "/h"},
        {"XDG_CACHE_HOME": ""},
    ]
    differences: list[str] = []
    for case in cases:
        env = {**base, **case}
        hub = subprocess.run(
            [sys.executable, "-I", "-c",
             "from huggingface_hub import constants; print(constants.HF_HUB_CACHE)"],
            env=env, capture_output=True, text=True, check=True,
        ).stdout.strip()  # fmt: skip
        ours = host.hub_cache_of(env)
        if ours != hub:
            differences.append(f"hub_cache_of({case}) is {ours!r}, the hub's {hub!r}")
    return differences


def _download_progress_holds() -> list[str]:
    """What a download's progress and the note of an unfinished one rest
    on, run against the real libraries without the network: diffusers takes
    the hub's ``snapshot_download`` by its name when it is imported (the
    download process replaces it before), a dry run says what the engine
    reads of each file, and the hub's scan of a cache whose model folder
    holds wfpy's note warns of nothing and counts nothing of it, and its
    delete of the model takes the note with it."""
    differences: list[str] = []
    bound = subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            "import huggingface_hub as h\n"
            "h.snapshot_download = mark = lambda *a, **k: None\n"
            "import diffusers.pipelines.pipeline_utils as p\n"
            "print(p.snapshot_download is mark)",
        ],
        capture_output=True,
        text=True,
        timeout=300,
    )
    if bound.stdout.strip() != "True":
        differences.append(
            "diffusers' pipeline_utils no longer takes the hub's snapshot_download by its name "
            f"at its import: {bound.stdout.strip() or bound.stderr.strip()[-500:]}"
        )
    hub = importlib.import_module("huggingface_hub")
    hub_file = importlib.import_module("huggingface_hub.file_download")
    for name, takes in (
        ("_download_to_tmp_and_move", _host_module()._TMP_AND_MOVE),
        ("_chmod_and_move", ("src", "dst")),
        ("http_get", ("url", "temp_file", "resume_size", "expected_size", "tqdm_class")),
        ("_check_disk_space", ("expected_size", "target_dir")),
    ):
        real = getattr(hub_file, name, None)
        if real is None:
            differences.append(f"huggingface_hub.file_download has no {name}")
            continue
        missing = set(takes) - set(inspect.signature(real).parameters)
        if missing:
            differences.append(f"huggingface_hub.file_download.{name} takes no {sorted(missing)}")
    info_fields = {f.name for f in dataclasses.fields(hub.DryRunFileInfo)}
    for name in ("file_size", "filename", "local_path", "is_cached"):
        if name not in info_fields:
            differences.append(f"huggingface_hub.DryRunFileInfo has no {name}")
    host = _host_module()
    scratch = HERE.parents[1] / ".tmp"
    scratch.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=scratch) as cache:
        commit = "a" * 40
        repo = Path(cache) / "models--org--noted"
        (repo / "blobs").mkdir(parents=True)
        (repo / "blobs" / ("b" * 64)).write_bytes(b"x" * 1000)
        (repo / "refs").mkdir()
        (repo / "refs" / "main").write_text(commit)
        (repo / "snapshots" / commit).mkdir(parents=True)
        (repo / "snapshots" / commit / "model_index.json").symlink_to(
            Path("..", "..", "blobs", "b" * 64)
        )
        (repo / host.PULL_NOTE).write_text('{"v": 1, "files": []}' + " " * 5000)
        scanned = hub.scan_cache_dir(cache)
        if scanned.warnings:
            differences.append(
                f"the hub's scan of a cache with wfpy's note warns: {scanned.warnings}"
            )
        (found,) = scanned.repos
        if (found.size_on_disk, found.nb_files) != (1000, 1):
            differences.append(
                "the hub's scan counts wfpy's note: "
                f"{found.size_on_disk} bytes, {found.nb_files} files for one file of 1000"
            )
        scanned.delete_revisions(commit).execute()
        if repo.exists():
            differences.append(
                "the hub's delete of a model leaves its folder: "
                f"{sorted(p.name for p in repo.iterdir())}"
            )
    return differences


def _host_module() -> Any:
    spec = importlib.util.spec_from_file_location("wfpy_model_host", HOST_FILE)
    assert spec is not None and spec.loader is not None
    host = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(host)
    return host


# ── The runs (on wfpy's python) ──────────────────────────────────────────


class Scrub:
    """Every local path of the run replaced by a name, for the output."""

    def __init__(self) -> None:
        self.paths: list[tuple[str, str]] = []

    def add(self, path: str | Path, name: str) -> None:
        self.paths.append((str(path), name))
        self.paths.sort(key=lambda pair: -len(pair[0]))

    def __call__(self, text: str) -> str:
        for path, name in self.paths:
            text = text.replace(path, name)
        return re.sub(r"\(pid \d+\)|pid \d+", "pid N", text)


SCRUB = Scrub()


def say(text: str = "") -> None:
    print(SCRUB(text), flush=True)


#: ``--shared-card``: the memory the watchdog keeps free on the card.
WATCHDOG_FREE_MIB = 2048


def _descendants(root: int) -> list[int]:
    """Every process below ``root``, by parent, as ``ps`` lists them: the
    model hosts too, which start in sessions of their own."""
    with subprocess.Popen(
        ["ps", "-A", "-o", "pid=,ppid="], stdout=subprocess.PIPE, text=True
    ) as ps:
        listed, _ = ps.communicate(timeout=30)
    children: dict[int, list[int]] = {ps.pid: []}
    for line in listed.splitlines():
        parts = line.split()
        if len(parts) == 2:
            children.setdefault(int(parts[1]), []).append(int(parts[0]))
    found: list[int] = []
    todo = [root]
    while todo:
        for child in children.get(todo.pop(), []):
            # Not the ps that listed them, which has ended.
            if child not in found and child != ps.pid:
                found.append(child)
                todo.append(child)
    return found


class Watchdog:
    """``--shared-card``: the card's use read every half second; past its
    memory less ``WATCHDOG_FREE_MIB``, every process of the script killed
    and the script ended, so that the other programs of the card keep
    their memory."""

    def __init__(self, index: int) -> None:
        self.index = index
        total = subprocess.run(
            [
                "nvidia-smi",
                f"--id={index}",
                "--query-gpu=memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=30,
        ).stdout.strip()
        self.limit = int(total) - WATCHDOG_FREE_MIB
        self.top = 0

    def start(self) -> None:
        threading.Thread(target=self._watch, name="watchdog", daemon=True).start()
        say(f"watchdog: GPU {self.index}'s use is held under {self.limit:,} MiB")

    def _watch(self) -> None:
        gpu = GpuMemory(self.index)
        while True:
            time.sleep(0.5)
            used = gpu.now()
            if used is None:
                continue
            self.top = max(self.top, used)
            if used > self.limit:
                self._trip(used)

    def _trip(self, used: int) -> None:
        pids = _descendants(os.getpid())
        for pid in pids:
            with contextlib.suppress(OSError):
                os.kill(pid, signal.SIGKILL)
        say(
            f"\nWATCHDOG: GPU {self.index} at {used:,} MiB, past {self.limit:,}: the check's "
            f"{len(pids)} processes were killed, and it ends here"
        )
        os._exit(3)


class GpuMemory:
    """The memory used on one GPU, as nvidia-smi gives it, sampled."""

    def __init__(self, index: int | None) -> None:
        self.index = index
        self.peak = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def now(self) -> int | None:
        if self.index is None:
            return None
        done = subprocess.run(
            [
                "nvidia-smi",
                f"--id={self.index}",
                "--query-gpu=memory.used",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
        return int(done.stdout.strip()) if done.returncode == 0 else None

    def processes(self) -> list[str]:
        if self.index is None:
            return []
        uuid = subprocess.run(
            ["nvidia-smi", f"--id={self.index}", "--query-gpu=uuid", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=30,
        ).stdout.strip()
        apps = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=30,
        ).stdout
        return [line for line in apps.splitlines() if line.startswith(uuid)]

    @contextlib.contextmanager
    def sampled(self) -> Iterator[GpuMemory]:
        self.peak = 0
        self._stop.clear()

        def sample() -> None:
            while not self._stop.wait(0.5):
                used = self.now()
                if used is not None:
                    self.peak = max(self.peak, used)

        self._thread = threading.Thread(target=sample, daemon=True)
        self._thread.start()
        try:
            yield self
        finally:
            self._stop.set()
            self._thread.join(10)


@contextlib.contextmanager
def captured() -> Iterator[io.StringIO]:
    """wfpy's lines, kept to be read and printed."""
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        yield out


def mask_png(path: Path, side: int) -> None:
    """A mask of ``side`` by ``side``: white in a centred square of half the
    side, black elsewhere."""
    rows = []
    for y in range(side):
        inside = side // 4 <= y < 3 * side // 4
        row = bytearray(side)
        if inside:
            row[side // 4 : 3 * side // 4] = b"\xff" * (side // 2)
        rows.append(b"\x00" + bytes(row))

    def chunk(kind: bytes, data: bytes) -> bytes:
        crc = struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)
        return struct.pack(">I", len(data)) + kind + data + crc

    header = struct.pack(">IIBBBBB", side, side, 8, 0, 0, 0, 0)
    path.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(b"".join(rows)))
        + chunk(b"IEND", b"")
    )


def project(root: Path, python: str, device: str, env: dict[str, str]) -> Path:
    (root / ".wfpy").mkdir(parents=True, exist_ok=True)
    (root / "pyproject.toml").write_text("[project]\nname = 'check'\n")
    pairs = ", ".join(f"{k} = {json.dumps(v)}" for k, v in env.items())
    (root / ".wfpy" / "connectors.toml").write_text(
        f"[hosts.gpu]\npython = {json.dumps(python)}\ndevice = {json.dumps(device)}\n"
        f"env = {{ {pairs} }}\n\n"
        f'[models.vega]\nmodel = "{MODEL}"\nrevision = "{REVISION}"\nvariant = "fp16"\n'
        'dtype = "float16"\nhost = "gpu"\n'
    )
    source = root / "check_flow.py"
    source.write_text("# the runs' source: its workspace holds the tables\n")
    return source


def wfpy_cli(args: list[str], cwd: Path, env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", "from wfpy.cli import main; main()", *args],
        cwd=str(cwd),
        env=env,
        capture_output=True,
        text=True,
        timeout=3600,
    )


def lines(text: str, *needles: str) -> list[str]:
    return [line for line in text.splitlines() if any(n in line for n in needles)]


def check_images(source: Path, out_dir: Path, gpu: GpuMemory, steps: int, size: str) -> None:
    from wfpy import File, Port, action, agent, connect, guard, run, task, workflow

    side = int(size.split("x")[0])
    mask = out_dir.parent / "mask.png"
    mask_png(mask, side)

    @task
    class Subject:
        _sent: bool = False

        class Ports:
            Out = Port[str](direction="out")

        @action(consumes={}, produces={"Out": 1})
        @guard(lambda self: not self._sent)
        def go(self) -> str:
            self._sent = True
            return PROMPT

    @task
    class Mask:
        _sent: bool = False

        class Ports:
            Out = Port[File](direction="out")

        @action(consumes={}, produces={"Out": 1})
        @guard(lambda self: not self._sent)
        def go(self) -> str:
            self._sent = True
            return str(mask)

    options = {"steps": steps, "size": size, "guidance": 5.0}

    @agent(prompt="{in.Subject}", transport="local", model="vega", options=options)
    class Painter:
        class Ports:
            Subject = Port[str](direction="in")
            Image = Port[File](direction="out", ext=".png")

    @agent(
        prompt="{in.Subject}",
        transport="local",
        model="vega",
        options={**options, "seed": 1},
    )
    class SecondPainter:
        class Ports:
            Subject = Port[str](direction="in")
            Image = Port[File](direction="out", ext=".png")

    @agent(
        prompt="the same coast at night under a full moon, oil painting",
        transport="local",
        model="vega",
        options={"steps": steps, "strength": 0.6},
    )
    class Night:
        class Ports:
            Reference = Port[File](direction="in", ext=".png")
            Image = Port[File](direction="out", ext=".png")

    @agent(
        prompt="a sailing boat on a calm sea",
        transport="local",
        model="vega",
        options={"steps": steps, "roles": {"Reference": "reference", "Mask": "mask"}},
    )
    class Boat:
        class Ports:
            Reference = Port[File](direction="in", ext=".png")
            Mask = Port[File](direction="in", ext=".png")
            Image = Port[File](direction="out", ext=".png")

    @workflow(outputs={"First": File, "Second": File, "Night": File, "Boat": File})
    def images() -> None:
        s, m = Subject(), Mask()
        first, second, night, boat = Painter(), SecondPainter(), Night(), Boat()
        connect(s.Out, first.Subject)
        connect(s.Out, second.Subject)
        connect(first.Image, night.Reference)
        connect(first.Image, boat.Reference)
        connect(m.Out, boat.Mask)
        connect(first.Image, "First")
        connect(second.Image, "Second")
        connect(night.Image, "Night")
        connect(boat.Image, "Boat")

    say(f"\n## 3. Four agents on one model ({size}, {steps} steps)")
    started = time.monotonic()
    with gpu.sampled(), captured() as log:
        out = run(images, out_dir=str(out_dir), run_id="images", source_path=str(source))
    took = time.monotonic() - started
    text = log.getvalue()
    for line in lines(text, "started (python", "loaded vega", "generated", "waiting for"):
        say(line)
    loads = len(lines(text, "loaded vega in"))
    say(f"loads of vega: {loads}; images: {sum(len(v) for v in out.values())}; run: {took:.1f} s")
    say(f"GPU memory used, sampled every 0.5 s: at most {gpu.peak:,} MiB")
    for port, paths in out.items():
        data = Path(paths[0]).read_bytes()
        say(f"{port}: a PNG of {len(data):,} bytes")
        shown = out_dir.parent / f"{port.lower()}.png"
        shutil.copyfile(paths[0], shown)


def check_interrupt(source: Path, out_dir: Path, gpu: GpuMemory, size: str) -> None:
    from wfpy import File, Port, agent, connect, run, workflow
    from wfpy._model_host_client import REGISTRY

    @agent(prompt=PROMPT, transport="local", model="vega", options={"steps": 400, "size": size})
    class Long:
        class Ports:
            Image = Port[File](direction="out", ext=".png")

    @workflow(outputs={"Image": File})
    def long() -> None:
        g = Long()
        connect(g.Image, "Image")

    say("\n## 5. A Ctrl-C in the middle of a generation of 400 steps")
    signal.signal(signal.SIGINT, signal.default_int_handler)
    hosts: list[Any] = []
    sent: dict[str, float] = {}

    def interrupt() -> None:
        while not hosts:
            time.sleep(0.01)
        hosts[0].wait_for_event("step", 5, timeout=600)
        sent["at"] = time.monotonic()
        sent["steps"] = hosts[0].event_counts["step"]
        os.kill(os.getpid(), signal.SIGINT)

    REGISTRY.on_start.append(hosts.append)
    threading.Thread(target=interrupt, daemon=True).start()
    try:
        with gpu.sampled(), captured():
            run(long, out_dir=str(out_dir), run_id="interrupted", source_path=str(source))
        say("NOT interrupted")
    except KeyboardInterrupt:
        after = time.monotonic() - sent["at"]
        say(f"interrupted at step {int(sent['steps'])}: KeyboardInterrupt {after:.2f} s later")
    finally:
        REGISTRY.on_start.remove(hosts.append)
    say(f"steps the host ran: {hosts[0].event_counts['step']}")
    left = sorted(p.name for p in (out_dir / "interrupted").rglob("*.png"))
    say(f"files left by the generation: {left or 'none'}")
    say(f"host still running: {hosts[0].running()}; GPU processes now: {len(gpu.processes())}")


def check_kill(source: Path, out_dir: Path, gpu: GpuMemory, size: str) -> None:
    from wfpy import File, Port, agent, connect, run, workflow
    from wfpy._model_host_client import REGISTRY, ModelHostDied

    @agent(prompt=PROMPT, transport="local", model="vega", options={"steps": 400, "size": size})
    class Long:
        class Ports:
            Image = Port[File](direction="out", ext=".png")

    @workflow(outputs={"Image": File})
    def long() -> None:
        g = Long()
        connect(g.Image, "Image")

    say("\n## 7. The host killed in the middle of a step")
    seen: dict[str, Any] = {}

    def kill(host: Any) -> None:
        def go() -> None:
            host.wait_for_event("step", 5, timeout=600)
            seen["at"] = time.monotonic()
            seen["host"] = host
            os.kill(host.pid, signal.SIGKILL)

        threading.Thread(target=go, daemon=True).start()

    REGISTRY.on_start.append(kill)
    try:
        with captured():
            run(long, out_dir=str(out_dir), run_id="killed", source_path=str(source))
        say("NOT failed")
    except ModelHostDied as exc:
        after = time.monotonic() - seen["at"]
        say(f"the run failed {after:.2f} s after the kill: {str(exc).splitlines()[0]}")
    finally:
        REGISTRY.on_start.remove(kill)
    left = sorted(p.name for p in (out_dir / "killed").rglob("*.png"))
    say(f"files left by the generation: {left or 'none'}")
    deadline = time.monotonic() + 30
    while gpu.processes() and time.monotonic() < deadline:
        time.sleep(0.5)
    say(f"GPU processes now: {len(gpu.processes())}; memory used: {gpu.now()} MiB")


# What the host's interpreter, which has Pillow, makes and reads of images.
PICTURES = r"""
import json, sys
from pathlib import Path
from PIL import Image
folder = Path(sys.argv[1])
if sys.argv[2] == "make":
    folder.mkdir(parents=True, exist_ok=True)
    # Stored 768 by 512, shown turned a quarter (EXIF orientation 6): a portrait.
    stored = Image.new("RGB", (768, 512), (190, 70, 60))
    stored.paste((40, 90, 170), (0, 0, 384, 512))
    exif = Image.Exif()
    exif[0x0112] = 6
    stored.save(folder / "portrait-exif6.jpg", exif=exif)
    # A 16-bit grey gradient, 0 to 65,535 from left to right.
    grey = Image.new("I;16", (512, 512))
    grey.putdata([x * 128 for y in range(512) for x in range(512)])
    grey.save(folder / "grey16.png")
else:
    facts = {}
    for path in sys.argv[3:]:
        with Image.open(path) as image:
            # Read plainly: a 16-bit image's mean is that of its values clipped.
            grey = image.convert("L")
            flat = getattr(grey, "get_flattened_data", grey.getdata)
            mean = round(sum(flat()) / (image.size[0] * image.size[1]), 1)
            facts[Path(path).name] = {"size": list(image.size), "mode": image.mode, "mean": mean}
    print(json.dumps(facts))
"""


def pictures(python: str, folder: Path, *paths: Path) -> dict[str, Any]:
    """Make the references in ``folder``, or (with paths) say the size, mode
    and mean grey of each image."""
    args = ["read", *map(str, paths)] if paths else ["make"]
    done = subprocess.run(
        [python, "-I", "-c", PICTURES, str(folder), *args],
        capture_output=True,
        text=True,
        timeout=300,
    )
    if done.returncode != 0:
        raise SystemExit(done.stderr[-2000:])
    return json.loads(done.stdout) if paths else {}


def check_references(source: Path, out_dir: Path, python: str) -> None:
    from wfpy import File, Port, agent, connect, run, workflow
    from wfpy._model_host_client import ModelHostError

    say("\n## 4. References as they are shown, and a strength that leaves no step")
    refs = out_dir.parent / "references"
    pictures(python, refs)
    options = {"steps": 8, "strength": 0.5}

    def restyle(name: str, opts: dict[str, Any]) -> Any:
        @agent(prompt="the same scene as a woodcut", transport="local", model="vega", options=opts)
        class Restyle:
            class Ports:
                Reference = Port[File](direction="in", ext=".png")
                Image = Port[File](direction="out", ext=".png")

        Restyle.__name__ = name
        return Restyle

    Exif, Grey = restyle("Exif", options), restyle("Grey", options)

    @workflow(inputs={"Photo": File, "Grey": File}, outputs={"Exif": File, "Grey": File})
    def references() -> None:
        e, g = Exif(), Grey()
        connect("Photo", e.Reference)
        connect("Grey", g.Reference)
        connect(e.Image, "Exif")
        connect(g.Image, "Grey")

    inputs = {"Photo": str(refs / "portrait-exif6.jpg"), "Grey": str(refs / "grey16.png")}
    with captured():
        out = run(references, inputs, out_dir=str(out_dir), run_id="refs", source_path=str(source))
    made = pictures(python, refs, refs / "portrait-exif6.jpg", refs / "grey16.png")
    for name, fact in made.items():
        say(f"reference {name}: stored {fact['size'][0]}x{fact['size'][1]} {fact['mode']}")
    for port, paths in out.items():
        shown = out_dir.parent / f"ref-{port.lower()}.png"
        shutil.copyfile(paths[0], shown)
        (fact,) = pictures(python, refs, shown).values()
        say(f"{port}: {fact['size'][0]}x{fact['size'][1]}, mean grey {fact['mean']}")

    Low = restyle("Low", {"steps": 4, "strength": 0.1})

    @workflow(inputs={"Photo": File}, outputs={"Image": File})
    def low() -> None:
        r = Low()
        connect("Photo", r.Reference)
        connect(r.Image, "Image")

    try:
        with captured():
            run(
                low,
                {"Photo": inputs["Photo"]},
                out_dir=str(out_dir),
                run_id="low",
                source_path=str(source),
            )
        say("strength 0.1 at 4 steps: NOT refused")
    except ModelHostError as exc:
        say(f"strength 0.1 at 4 steps: {exc.code}: {str(exc).splitlines()[-1]}")


def check_refusals(work: Path, python: str, device: str) -> None:
    say("\n## 4b. A size refused before the call, then a generation on the kept model")
    folder = work / "refusals"
    folder.mkdir(parents=True, exist_ok=True)
    refs = work / "out" / "references"
    pictures(python, refs)
    reference = str(refs / "portrait-exif6.jpg")
    mask = folder / "mask.png"
    mask_png(mask, 512)
    forms = {
        "text to image": {},
        "image to image": {"reference": reference},
        "inpainting": {"reference": reference, "mask": str(mask)},
    }
    host = _host(python, device)
    try:
        say(f"first: {_try(host, 'vega', folder / 'first.png', '512x512', 8)}")
        for form, inputs in forms.items():
            name = form.replace(" ", "-")
            said = _try(host, "vega", folder / f"{name}-refused.png", "100x60", 8, inputs)
            say(f"{form} at 100x60: {said}")
            said = _try(host, "vega", folder / f"{name}.png", "512x512", 8, inputs)
            say(f"{form} at 512x512, next: {said}")
    finally:
        host.close()
    made = [folder / f"{f.replace(' ', '-')}.png" for f in forms]
    for name, fact in pictures(python, folder, *made).items():
        say(f"{name}: {fact['size'][0]}x{fact['size'][1]} {fact['mode']}, mean grey {fact['mean']}")
    left = sorted(p.name for p in folder.glob("*-refused.png"))
    say(f"files of the refused generations: {left or 'none'}")


def _load_request(key: str, **fields: Any) -> dict[str, Any]:
    return {
        "op": "load",
        "key": key,
        "engine": "diffusers",
        "name": key,
        "model": MODEL,
        "revision": REVISION,
        "variant": "fp16",
        "dtype": "float16",
        "kind": "image",
        "offload": "none",
        "vaeTiling": False,
        "download": False,
        "tokenEnv": None,
        "settings": {},
        **fields,
    }


def _generate_request(
    key: str,
    path: Path,
    size: str | None,
    steps: int,
    seed: int = 1,
    inputs: dict[str, str] | None = None,
) -> dict[str, Any]:
    path.unlink(missing_ok=True)
    return {
        "op": "generate",
        "key": key,
        "label": path.stem,
        "prompt": PROMPT,
        "negativePrompt": None,
        "options": {"steps": steps, **({"size": size} if size else {})},
        "inputs": dict(inputs or {}),
        "outputs": [{"port": "Image", "ext": ".png", "seed": seed, "path": str(path)}],
        "parameters": {},
    }


def _host(python: str, device: str, name: str = "gpu", **table: Any) -> Any:
    from wfpy._model_host_client import HostSpec, ModelHost

    host = ModelHost(HostSpec(name=name, python=python, device=device, **table))
    host.start()
    return host


def _try(
    host: Any,
    key: str,
    path: Path,
    size: str | None,
    steps: int,
    inputs: dict[str, str] | None = None,
    on_released: Any = None,
    **load: Any,
) -> str:
    """Load ``key`` and generate one image with it; what came of it."""
    from wfpy._model_host_client import ModelHostError, generate

    started = time.monotonic()
    try:
        loaded, reply = generate(
            host,
            _load_request(key, **load),
            _generate_request(key, path, size, steps, inputs=inputs),
            timeout_s=600,
            on_released=on_released,
        )
    except ModelHostError as exc:
        return f"{exc.code} after {time.monotonic() - started:.1f} s: {exc}"
    return (
        f"ok in {time.monotonic() - started:.1f} s (load {loaded.get('loadMs')} ms, "
        f"peakMb {reply.get('peakMb')})"
    )


def check_cancel_then_generate(work: Path, python: str, device: str, size: str) -> None:
    say("\n## 6. A cancel at a step, then a generation on the model it left loaded")
    folder = work / "cancel"
    folder.mkdir(parents=True, exist_ok=True)
    host = _host(python, device)
    try:
        say(f"before: {_try(host, 'vega', folder / 'before.png', size, 25)}")
        rid = host.submit(_generate_request("vega", folder / "cancelled.png", size, 400))
        host.wait_for_event("step", host.event_counts["step"] + 3, timeout=600)
        host.cancel(rid)
        try:
            host.wait(rid, 120)
            say("the cancelled generation: NOT cancelled")
        except Exception as exc:  # noqa: BLE001 - said
            say(f"the cancelled generation: {exc}")
        host.forget(rid)
        say(f"after: {_try(host, 'vega', folder / 'after.png', size, 25)}")
    finally:
        host.close()
    facts = pictures(python, folder, folder / "before.png", folder / "after.png")
    for name, fact in facts.items():
        say(f"{name}: {fact['size'][0]}x{fact['size'][1]} {fact['mode']}, mean grey {fact['mean']}")
    say(f"the cancelled one left a file: {(folder / 'cancelled.png').exists()}")


RUN_SCRIPT = r"""
import signal, sys
from wfpy import File, Port, agent, connect, run, workflow

signal.signal(signal.SIGINT, signal.default_int_handler)


@agent(prompt="a lighthouse", transport="local", model="vega", options={"steps": 4})
class Still:
    class Ports:
        Image = Port[File](direction="out", ext=".png")


@workflow(outputs={"Image": File})
def flow():
    s = Still()
    connect(s.Image, "Image")


try:
    run(flow, out_dir=sys.argv[1], run_id="download", source_path=sys.argv[2],
        allow_model_download=True)
except KeyboardInterrupt:
    print("KeyboardInterrupt", flush=True)
    sys.exit(130)
"""


def _blob_bytes(cache: Path) -> int:
    """The bytes of the model's files in the cache, each once."""
    seen, total = set(), 0
    for path in cache.rglob("*"):
        if path.is_file() and "snapshots" in path.parts:
            real = path.resolve()
            if real not in seen:
                seen.add(real)
                total += real.stat().st_size
    return total


def _children(pid: int) -> list[int]:
    found: list[int] = []
    for task in Path(f"/proc/{pid}/task").glob("*"):
        try:
            found += [int(p) for p in (task / "children").read_text().split()]
        except OSError:
            pass
    return found


def _running(pid: int) -> bool:
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
    except OSError:
        return False
    return stat.rpartition(")")[2].split()[0] not in ("Z", "X")


def _left(cache: Path, pids: list[int]) -> str:
    """The partial files in ``cache``, and which of ``pids`` still run."""
    pieces = [p.name for p in cache.rglob("*.incomplete")]
    running = [pid for pid in pids if _running(pid)]
    return f"{len(pieces)} partial files (.incomplete), {len(running)} of its processes running"


def _download_started(proc: subprocess.Popen[str], seconds: float = 300) -> tuple[int, list[int]]:
    """Once ``proc``, a wfpy, has said how far its download is: its host,
    and the host's download process."""
    assert proc.stdout is not None
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        line = proc.stdout.readline()
        if not line:
            break
        if "so far" in line:
            (host,) = _children(proc.pid)
            return host, _children(host)
    raise SystemExit("the download never said how far it was")


def _spawn(args: list[str], root: Path, env: dict[str, str]) -> subprocess.Popen[str]:
    return subprocess.Popen(
        args,
        cwd=str(root),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )


PULL_SCRIPT = r"""
import signal, sys
signal.signal(signal.SIGINT, signal.default_int_handler)
sys.argv = ["wfpy", "models", "pull", "vega"]
from wfpy.cli import main
main()
"""


def check_download_ends(root: Path, source: Path, cache: Path, work: Path) -> None:
    """A pull whose host is stopped, interrupted twice; a run whose host is
    killed alone during its download."""
    env = {**os.environ, "PYTHONUNBUFFERED": "1"}
    env.pop("HF_TOKEN", None)
    script = root / "pull.py"
    script.write_text(PULL_SCRIPT)
    proc = _spawn([sys.executable, str(script)], root, env)
    host, download = _download_started(proc)
    os.kill(host, signal.SIGSTOP)
    before = _left(cache, download)
    proc.send_signal(signal.SIGINT)
    time.sleep(1)
    sent = time.monotonic()
    proc.send_signal(signal.SIGINT)
    _out, err = proc.communicate(timeout=120)
    took = time.monotonic() - sent
    say(
        f"a pull, its host stopped, two Ctrl-C: before them {before}; exit status "
        f"{proc.returncode} {took:.2f} s after the second; then {_left(cache, [host, *download])}"
    )
    for line in lines(err, "interrupted"):
        say(f"  {line.strip()}")

    run_args = [sys.executable, str(root / "download_run.py"), str(work / "out"), str(source)]
    proc = _spawn(run_args, root, env)
    host, download = _download_started(proc)
    before = _left(cache, download)
    killed = time.monotonic()
    os.kill(host, signal.SIGKILL)
    out, err = proc.communicate(timeout=120)
    took = time.monotonic() - killed
    say(
        f"a run, its host killed alone in the download: before it {before}; exit status "
        f"{proc.returncode} {took:.2f} s later; then {_left(cache, [host, *download])}"
    )
    for line in lines(err, "ModelHostDied", "died", "exited")[-2:]:
        say(f"  {line.strip()[:300]}")


def check_download(python: str, device: str, work: Path, cache: Path) -> None:
    say("\n## 8. A run's download into a cache without the model, stopped, listed, pulled")
    if any(p.suffix == ".safetensors" for p in cache.rglob("*") if "snapshots" in p.parts):
        raise SystemExit("--pull-cache must not hold the model's weights")
    root = work / "pull-project"
    # The one host that may reach the hub: its own cache, online.
    source = project(root, python, device, {"HF_HOME": str(cache), "HF_HUB_OFFLINE": "0"})
    script = root / "download_run.py"
    script.write_text(RUN_SCRIPT)
    env = {**os.environ, "PYTHONUNBUFFERED": "1"}
    env.pop("HF_TOKEN", None)
    proc = subprocess.Popen(
        [sys.executable, str(script), str(work / "out"), str(source)],
        cwd=str(root),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    assert proc.stdout is not None
    shown: list[str] = []
    while True:
        line = proc.stdout.readline()
        if not line:
            break
        if "download" in line:
            shown.append(line.rstrip())
        if "so far" in line:
            break
    sent = time.monotonic()
    proc.send_signal(signal.SIGINT)
    out, err = proc.communicate(timeout=120)
    after = time.monotonic() - sent
    pieces = [p.name for p in cache.rglob("*.incomplete")]
    for line in shown + lines(out, "download", "KeyboardInterrupt"):
        say(line)
    whole = [p.name for p in cache.rglob("*.safetensors") if "snapshots" in p.parts]
    say(
        f"Ctrl-C: exit status {proc.returncode} {after:.2f} s later; when it ended: "
        f"{len(whole)} whole weight files, {len(pieces)} partial files (.incomplete)"
    )
    check_download_ends(root, source, cache, work)
    for args in (["models", "list", "--check"], ["models", "pull", "vega"]):
        started = time.monotonic()
        done = wfpy_cli(args, root, env)
        took = time.monotonic() - started
        progress = lines(done.stdout, "so far")
        for line in done.stdout.splitlines():
            if ("cache" in line or "pull" in args) and line not in progress[1:-1]:
                say(line.strip())
        say(f"wfpy {' '.join(args)}: exit status {done.returncode} in {took:.1f} s")
    say(f"the model's files in the cache: {_blob_bytes(cache) / (1024 * 1024):,.0f} MB")
    done = wfpy_cli(["models", "list", "--check"], root, env)
    for line in lines(done.stdout, "cache"):
        say(line.strip())
    say(f"wfpy models list --check: exit status {done.returncode}")


def check_memory(work: Path, python: str, device: str, gpu: GpuMemory) -> None:
    check_out_of_memory(work, python, device, gpu)
    check_budget(work, python, device, gpu)


def check_out_of_memory(work: Path, python: str, device: str, gpu: GpuMemory) -> None:
    folder = work / "memory"
    folder.mkdir(parents=True, exist_ok=True)
    say("\n## 9a. A generation out of memory, and the one after it")
    host = _host(python, device)
    try:
        say(f"1024x1024: {_try(host, 'k16', folder / 'before.png', '1024x1024', 4)}")
        say(f"  nvidia-smi: {gpu.now():,} MiB used")
        say(f"3584x3584: {_try(host, 'k16', folder / 'oom.png', '3584x3584', 1)}")
        say(f"  nvidia-smi: {gpu.now():,} MiB used, the host running: {host.running()}")
        say(f"1024x1024 again: {_try(host, 'k16', folder / 'after.png', '1024x1024', 4)}")
        say(f"  nvidia-smi: {gpu.now():,} MiB used")
    finally:
        host.close()
    for name, fact in pictures(python, folder, folder / "before.png", folder / "after.png").items():
        say(f"{name}: {fact['size'][0]}x{fact['size'][1]}, mean grey {fact['mean']}")

    say("\n## 9b. A generation that waits for the model while another runs out of memory")
    host = _host(python, device)
    try:
        say(f"warm: {_try(host, 'k16', folder / 'warm.png', '512x512', 4)}")
        said: dict[str, str] = {}

        def big() -> None:
            said["big"] = _try(host, "k16", folder / "big.png", "3584x3584", 1)

        holder = threading.Thread(target=big)
        before = host.event_counts["started"]
        holder.start()
        host.wait_for_event("started", before + 1, timeout=120)
        released: list[str] = []
        waited = time.monotonic()
        said["waiter"] = _try(
            host,
            "k16",
            folder / "waiter.png",
            "512x512",
            4,
            on_released=lambda text, times: released.append(f"{times}: {text}"),
        )
        holder.join(timeout=600)
        say(f"3584x3584: {said['big']}")
        say(f"512x512, sent while it ran: {said['waiter']}")
        say(f"  it waited and generated in {time.monotonic() - waited:.1f} s in all")
        for line in released:
            say(f"  released under it: {line}; loaded again")
        say(f"  nvidia-smi: {gpu.now():,} MiB used")
    finally:
        host.close()
    for name, fact in pictures(python, folder, folder / "waiter.png").items():
        say(f"{name}: {fact['size'][0]}x{fact['size'][1]}, mean grey {fact['mean']}")


def check_budget(work: Path, python: str, device: str, gpu: GpuMemory) -> None:
    folder = work / "memory"
    folder.mkdir(parents=True, exist_ok=True)
    say("\n## 9c. The memory budget")
    say(f"  nvidia-smi before: {gpu.now():,} MiB used")
    cases = [
        ({"memory_mb": 12000}, [("a", "1024x1024", {}), ("b", "512x512", {"vaeTiling": True})]),
        (
            {"memory_mb": 20000},
            [
                ("x", "1024x1024", {}),
                ("y", "1024x1024", {"vaeTiling": True}),
                ("z", "1024x1024", {"dtype": "bfloat16"}),
            ],
        ),
        (
            {"headroom_mb": 20000},
            [("p", "1024x1024", {}), ("q", "512x512", {"vaeTiling": True})],
        ),
    ]
    for table, models in cases:
        host = _host(python, device, **table)
        try:
            say(f"host with {table}:")
            for key, size, load in models:
                with gpu.sampled():
                    said = _try(host, key, folder / f"{key}.png", size, 4, **load)
                say(f"  {key} at {size}: {said}")
                say(f"    nvidia-smi: {gpu.now():,} MiB used now, at most {gpu.peak:,} MiB")
        finally:
            host.close()


OVER_BUDGET_SCRIPT = r"""
import sys
import subprocess
from wfpy import File, Port, agent, connect, run, workflow
from wfpy._model_host_client import REGISTRY


def flow_of(side):
    @agent(prompt="a lighthouse on a rocky coast at dusk, watercolor", transport="local",
           model="vega", options={"steps": 4, "size": f"{side}x{side}"})
    class Still:
        class Ports:
            Image = Port[File](direction="out", ext=".png")

    @workflow(outputs={"Image": File})
    def flow():
        s = Still()
        connect(s.Image, "Image")

    return flow


def used(index):
    done = subprocess.run(
        ["nvidia-smi", f"--id={index}", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, timeout=30,
    )
    return done.stdout.strip() or "unknown"


# One host for the three runs: the model loads once, at the first size.
REGISTRY.run_started()
try:
    for side in [int(side) for side in sys.argv[4].split(",")]:
        print(f"== {side}x{side}", flush=True)
        run(flow_of(side), out_dir=sys.argv[1], run_id=f"over-{side}", source_path=sys.argv[2])
        print(f"== nvidia-smi after {side}x{side}: {used(sys.argv[3])} MiB used", flush=True)
finally:
    REGISTRY.run_finished()
"""


def check_over_budget(
    work: Path, python: str, device: str, gpu: GpuMemory, shared: bool = False
) -> None:
    budget, sides = (12000, "1792,512,1024") if shared else (20000, "2048,512,1024")
    say(f"\n## 10. A generation past memory_mb = {budget}, at {sides}")
    root = work / "over-project"
    source = project(root, python, device, {"HF_HUB_OFFLINE": "1"})
    toml = root / ".wfpy" / "connectors.toml"
    toml.write_text(
        toml.read_text().replace("[hosts.gpu]\n", f"[hosts.gpu]\nmemory_mb = {budget}\n")
    )
    script = root / "over_run.py"
    script.write_text(OVER_BUDGET_SCRIPT)
    with gpu.sampled():
        done = subprocess.run(
            [
                sys.executable,
                str(script),
                str(work / "over-out"),
                str(source),
                str(gpu.index),
                sides,
            ],
            cwd=str(root),
            env={**os.environ, "PYTHONUNBUFFERED": "1"},
            capture_output=True,
            text=True,
            timeout=3600,
        )
    for line in lines(done.stdout, "memory budget", "== ", "loaded"):
        say(line.strip())
    say(f"exit status {done.returncode}; nvidia-smi: at most {gpu.peak:,} MiB used during the run")
    if done.returncode:
        say(done.stderr[-3000:])


VIDEO_MODEL = "zai-org/CogVideoX-2b"
VIDEO_REVISION = "1137dacfc2c9c012bed6a0793f4ecf2ca8e7ba01"
VIDEO_PROMPT = "a small wooden boat drifting on a misty lake at dawn, slow camera pan"


def video_project(root: Path, python: str, device: str) -> Path:
    """A workspace of two tables of CogVideoX-2b: as it is, and with model
    offload (another key: another load)."""
    (root / ".wfpy").mkdir(parents=True, exist_ok=True)
    (root / "pyproject.toml").write_text("[project]\nname = 'check-video'\n")
    table = f'model = "{VIDEO_MODEL}"\nrevision = "{VIDEO_REVISION}"\ndtype = "float16"\n'
    (root / ".wfpy" / "connectors.toml").write_text(
        f"[hosts.gpu]\npython = {json.dumps(python)}\ndevice = {json.dumps(device)}\n\n"
        f'[models.cogvideo]\n{table}host = "gpu"\n\n'
        f'[models.cogvideo-offload]\n{table}host = "gpu"\noffload = "model"\n'
    )
    source = root / "check_video.py"
    source.write_text("# the runs' source: its workspace holds the tables\n")
    return source


def _video_run(source: Path, out_dir: Path, gpu: GpuMemory, title: str, **agent_kw: Any) -> Any:
    """One run of a video agent of ``agent_kw`` (its ``exts`` the output
    ports' extensions); its lines, time, the GPU's peak and the files."""
    from wfpy import File, Port, agent, connect, run, workflow

    exts = agent_kw.pop("exts", (".mp4",))
    ports: dict[str, Any] = {
        f"Video{n or ''}": Port[File](direction="out", ext=ext) for n, ext in enumerate(exts)
    }
    made = type("Film", (), {"Ports": type("Ports", (), ports)})
    Film = agent(prompt=VIDEO_PROMPT, transport="local", **agent_kw)(made)
    names = list(ports)
    # The boundary's own ext names the copy a run hands back.
    boundary = {name: File(ext=ext) for name, ext in zip(names, exts)}

    @workflow(outputs=boundary)
    def film() -> None:
        f = Film()
        for name in names:
            connect(getattr(f, name), name)

    say(f"\n### {title}")
    started = time.monotonic()
    error: Exception | None = None
    out: dict[str, Any] = {}
    with gpu.sampled(), captured() as log:
        try:
            out = run(
                film,
                out_dir=str(out_dir),
                run_id=re.sub(r"\W+", "-", title)[:40],
                source_path=str(source),
            )
        except Exception as exc:  # noqa: BLE001 - said
            error = exc
    took = time.monotonic() - started
    text = log.getvalue()
    for line in lines(text, "loaded cogvideo", "generated", "negative prompt", "vae_tiling"):
        say(line)
    if error is not None:
        say(f"the run failed: {type(error).__name__}: {error}")
    say(f"run: {took:.1f} s; GPU memory used, sampled every 0.5 s: at most {gpu.peak:,} MiB")
    for port, paths in out.items():
        path = Path(paths[0])
        kept = out_dir.parent / f"{re.sub(r'[^a-z0-9]+', '-', title.lower())[:40]}-{port}"
        kept = kept.with_suffix(path.suffix)
        shutil.copyfile(path, kept)
        say(f"{port}: {path.suffix} of {path.stat().st_size:,} bytes, kept as {kept}")
    return out


def _video_load(key: str, **fields: Any) -> dict[str, Any]:
    return _load_request(
        key,
        model=VIDEO_MODEL,
        revision=VIDEO_REVISION,
        variant=None,
        kind="video",
        **fields,
    )


def check_video(
    work: Path, python: str, device: str, gpu: GpuMemory, small: bool = False, shared: bool = False
) -> None:
    """CogVideoX-2b through the engine: ``wfpy models list --check``, two
    ports of a few frames (each with its own time; the GIF's rate as its
    file holds it), frame counts the model changes (5, 10 and 13 asked), the
    defaults tiled, the defaults untiled (out of memory, then the model
    loaded again), the defaults with ``offload = "model"``, a cancel at a
    step followed by a generation on the model it kept, and a cancel in the
    decode. ``small`` leaves out the two runs of the whole defaults (about 7
    minutes each on a GV100)."""
    from wfpy._model_host_client import Generations, ModelHostError, generate

    say(f"\n## V. Local video: {VIDEO_MODEL} at {VIDEO_REVISION[:7]}")
    source = video_project(work / "video-project", python, device)
    listed = wfpy_cli(["models", "list", "--check"], source.parent, dict(os.environ))
    for line in listed.stdout.splitlines():
        say(line)
    say(f"exit status {listed.returncode}")
    out_dir = work / "video" / "out"
    out_dir.mkdir(parents=True, exist_ok=True)
    few = {"steps": 8, "frames": 9, "fps": 8, "seed": 3}
    _video_run(
        source,
        out_dir,
        gpu,
        "two ports, 9 frames, 8 steps",
        model="cogvideo",
        exts=(".mp4", ".gif"),
        options=few,
    )
    for frames in (5, 10, 13):
        _video_run(
            source,
            out_dir,
            gpu,
            f"{frames} frames asked",
            model="cogvideo",
            options={**few, "frames": frames},
        )
    if not small:
        _video_run(source, out_dir, gpu, "defaults, tiled", model="cogvideo", options={"seed": 3})
    if shared:
        say("defaults with 2 steps, untiled, and the run after it: not run (--shared-card)")
    else:
        _video_run(
            source,
            out_dir,
            gpu,
            "defaults with 2 steps, untiled",
            model="cogvideo",
            options={"seed": 3, "steps": 2, "vae_tiling": False},
        )
        _video_run(
            source,
            out_dir,
            gpu,
            "defaults with 2 steps, tiled, after the error",
            model="cogvideo",
            options={"seed": 3, "steps": 2},
        )
    if not small:
        _video_run(
            source,
            out_dir,
            gpu,
            "defaults, tiled, offload model",
            model="cogvideo-offload",
            options={"seed": 3},
        )

    say("\n### a cancel at a step, then a generation on the model it kept")
    folder = work / "video" / "cancel"
    folder.mkdir(parents=True, exist_ok=True)
    host = _host(python, device)

    def request(name: str, steps: int) -> dict[str, Any]:
        path = folder / f"{name}.mp4"
        path.unlink(missing_ok=True)
        return {
            "op": "generate",
            "key": "cogvideo",
            "label": name,
            "prompt": VIDEO_PROMPT,
            "negativePrompt": None,
            "options": {"steps": steps, "frames": 9},
            "inputs": {},
            "outputs": [{"port": "Video", "ext": ".mp4", "seed": 1, "path": str(path)}],
            "parameters": {},
        }

    try:
        loaded, _ = generate(host, _video_load("cogvideo"), request("before", 4), timeout_s=900)
        say(f"before: loaded in {loaded.get('loadMs')} ms")
        rid = host.submit(request("cancelled", 400))
        host.wait_for_event("step", host.event_counts["step"] + 3, timeout=600)
        cancelled_at = time.monotonic()
        host.cancel(rid)
        try:
            host.wait(rid, 120)
            say("the cancelled generation: NOT cancelled")
        except ModelHostError as exc:
            took = time.monotonic() - cancelled_at
            say(f"the cancelled generation: {exc.code} {took:.1f} s after the cancel")
        host.forget(rid)
        again, reply = generate(host, _video_load("cogvideo"), request("after", 4), timeout_s=900)
        say(f"after: load {again.get('loadMs')} ms, frames {reply['outputs'][0]['frames']}")

        say("\n### a cancel in the decode (49 frames, 4 steps, tiled)")
        generations = Generations()
        decoding: list[float] = []
        caught: list[BaseException] = []

        def on_event(event: dict[str, Any]) -> None:
            if event.get("event") == "step" and event.get("step") == event.get("steps"):
                # The last step has ended: the decode is under way.
                decoding.append(time.monotonic())
                generations.interrupt()

        long = request("decoding", 4)
        long["options"] = {"steps": 4}

        def go() -> None:
            try:
                generate(
                    host,
                    _video_load("cogvideo"),
                    long,
                    timeout_s=900,
                    on_event=on_event,
                    generations=generations,
                )
            except BaseException as exc:  # noqa: BLE001 - said
                caught.append(exc)

        thread = threading.Thread(target=go)
        thread.start()
        thread.join(900)
        ended = time.monotonic()
        for exc in caught:
            say(f"the run's error: {type(exc).__name__}: {exc}")
        if decoding:
            say(f"it ended {ended - decoding[0]:.1f} s after the cancel at the last step")
        say(f"the cancelled one left a file: {(folder / 'decoding.mp4').exists()}")
    finally:
        host.close()
    say(f"the one cancelled at a step left a file: {(folder / 'cancelled.mp4').exists()}")


DIFFERENCES = r"""
import json, sys
from PIL import Image, ImageChops, ImageStat
first = Image.open(sys.argv[1]).convert("RGB")
facts = {}
for path in sys.argv[2:]:
    diff = ImageChops.difference(first, Image.open(path).convert("RGB"))
    mean = sum(ImageStat.Stat(diff).mean) / 3
    facts[path] = {"mean": round(mean, 3), "max": max(high for _low, high in diff.getextrema())}
print(json.dumps(facts))
"""


def check_same_seed(work: Path, python: str, device: str, size: str, steps: int) -> None:
    """One seed, three times: in three hosts (each the first call of its
    model's process, as three runs are), then three times in one host;
    the files' bytes compared, and where they differ, by how much."""
    say("\n## S. One seed three times: the same bytes?")
    folder = work / "same-seed"
    folder.mkdir(parents=True, exist_ok=True)
    seed = 1314792932
    made: list[Path] = []
    from wfpy._model_host_client import generate

    def one(host: Any, path: Path) -> str:
        started = time.monotonic()
        request = _generate_request("vega", path, size, steps, seed=seed)
        _loaded, reply = generate(host, _load_request("vega"), request, timeout_s=600)
        made.append(path)
        return f"{time.monotonic() - started:.1f} s, peakMb {reply.get('peakMb')}"

    for index in range(3):
        host = _host(python, device, name=f"seed{index}")
        try:
            say(f"host {index}: {one(host, folder / f'host{index}.png')}")
        finally:
            host.close()
    host = _host(python, device, name="seed-one")
    try:
        for index in range(3):
            say(f"one host, call {index}: {one(host, folder / f'one{index}.png')}")
    finally:
        host.close()
    sums = {path.name: hashlib.sha256(path.read_bytes()).hexdigest()[:16] for path in made}
    for name, digest in sums.items():
        say(f"{name}: sha256 {digest}")
    say(f"distinct files: {len(set(sums.values()))} of {len(sums)}")
    if len(set(sums.values())) > 1:
        done = subprocess.run(
            [python, "-I", "-c", DIFFERENCES, *map(str, made)],
            capture_output=True,
            text=True,
            timeout=300,
        )
        for path, fact in json.loads(done.stdout or "{}").items():
            say(f"{Path(path).name} against {made[0].name}: mean {fact['mean']}, max {fact['max']}")


def main() -> int:
    if sys.argv[1:] == ["--drift"]:
        return 1 if drift() else 0
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--python", required=True, help="the host's interpreter")
    parser.add_argument("--device", default="cuda", help="the host's device")
    parser.add_argument("--gpu-index", type=int, default=None, help="the GPU, for nvidia-smi")
    parser.add_argument("--work", required=True, type=Path, help="an empty folder")
    parser.add_argument(
        "--pull-cache", type=Path, default=None, help="a folder without the model's weights"
    )
    parser.add_argument(
        "--memory-cases", action="store_true", help="out of memory and the budget (32 GB)"
    )
    parser.add_argument(
        "--over-budget", action="store_true", help="a generation past memory_mb = 20000"
    )
    parser.add_argument(
        "--shared-card",
        action="store_true",
        help="a card other programs use: nothing out of memory, smaller over-budget and video",
    )
    parser.add_argument(
        "--video", action="store_true", help=f"{VIDEO_MODEL} through the engine (part V)"
    )
    parser.add_argument(
        "--video-small",
        action="store_true",
        help="part V without its two runs of the whole defaults (about 7 minutes each)",
    )
    parser.add_argument(
        "--only", choices=["download", "over-budget", "video", "seed", "budget"], default=None
    )
    parser.add_argument("--steps", type=int, default=25)
    parser.add_argument("--size", default="1024x1024")
    args = parser.parse_args()
    work = args.work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    SCRUB.add(work, "<work>")
    SCRUB.add(args.python, "<host python>")
    SCRUB.add(sys.executable, "<wfpy python>")
    SCRUB.add(Path.home(), "~")
    if os.environ.get("HF_HOME"):
        SCRUB.add(os.environ["HF_HOME"], "<HF_HOME>")
    if args.pull_cache is not None:
        SCRUB.add(args.pull_cache.resolve(), "<pull cache>")
    gpu = GpuMemory(args.gpu_index)
    say(f"GPU memory used before: {gpu.now()} MiB; GPU processes: {len(gpu.processes())}")
    watchdog: Watchdog | None = None
    if args.shared_card:
        if args.gpu_index is None:
            parser.error("--shared-card needs --gpu-index: its watchdog reads the card's use")
        watchdog = Watchdog(args.gpu_index)
        watchdog.start()

    say("## 1. The stand-ins against the real libraries")
    done = subprocess.run(
        [args.python, "-I", str(Path(__file__).resolve()), "--drift"],
        capture_output=True,
        text=True,
        timeout=600,
    )
    for line in done.stdout.splitlines():
        say(line)
    if done.returncode not in (0, 1):
        say(done.stderr[-2000:])

    # The user's connectors file is not read: the tables are the project's.
    os.environ["XDG_CONFIG_HOME"] = str(work / "config")
    if args.pull_cache is not None and args.only in (None, "download"):
        args.pull_cache.mkdir(parents=True, exist_ok=True)
        check_download(args.python, args.device, work, args.pull_cache.resolve())
    if args.only == "over-budget" or (args.only is None and args.over_budget):
        check_over_budget(work, args.python, args.device, gpu, shared=args.shared_card)
    if args.only == "video" or (args.only is None and args.video):
        check_video(
            work, args.python, args.device, gpu, small=args.video_small, shared=args.shared_card
        )
    if args.only in (None, "seed"):
        check_same_seed(work, args.python, args.device, args.size, args.steps)
    if args.only == "budget":
        check_budget(work, args.python, args.device, gpu)
    if args.only is not None:
        time.sleep(1)
        say(f"\nGPU memory used after: {gpu.now()} MiB; GPU processes: {len(gpu.processes())}")
        if watchdog is not None:
            say(f"watchdog: GPU {watchdog.index} at most {watchdog.top:,} MiB during the check")
        return 0

    source = project(work / "project", args.python, args.device, {})
    say("\n## 2. wfpy models list --check")
    listed = wfpy_cli(["models", "list", "--check"], source.parent, dict(os.environ))
    for line in listed.stdout.splitlines():
        say(line)
    say(f"exit status {listed.returncode}")
    out_dir = work / "out"
    check_images(source, out_dir, gpu, args.steps, args.size)
    check_references(source, out_dir, args.python)
    check_refusals(work, args.python, args.device)
    check_interrupt(source, out_dir, gpu, args.size)
    check_cancel_then_generate(work, args.python, args.device, args.size)
    check_kill(source, out_dir, gpu, args.size)
    if args.memory_cases and args.shared_card:
        say("\n## 9a. A generation out of memory, and the one after it: not run (--shared-card)")
        say(
            "\n## 9b. A generation that waits for the model while another runs out of memory: "
            "not run (--shared-card)"
        )
        check_budget(work, args.python, args.device, gpu)
    elif args.memory_cases:
        check_memory(work, args.python, args.device, gpu)
    time.sleep(1)
    say(f"\nGPU memory used after: {gpu.now()} MiB; GPU processes: {len(gpu.processes())}")
    if watchdog is not None:
        say(f"watchdog: GPU {watchdog.index} at most {watchdog.top:,} MiB during the check")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
